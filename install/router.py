"""`splash serve --switch-models`: one address for every installed model.

The router listens where `splash serve` would and runs the server of one
model at a time behind it, on a private UNIX socket. /v1/models lists every
model installed here, the loaded one first; a request that names another
installed model waits for the requests in flight to end, the loaded model is
stopped, the named one started, and the request goes on to it. Two models
are never loaded at once: on a Mac sized for one, two would exhaust memory.

A request that names no model, the loaded one, or a name the loaded server
answers to (--served-model-name) goes to the loaded server as it is; one
that names neither an installed model nor a name of the loaded one gets the
loaded server's own refusal.

The router keeps the launcher's pid, locks and serve record: the record says
loading, warming and ready for each model the router starts, so the app
follows a switch the API asked for as it follows one of its own. A switch
that fails answers its request with the failure and starts the model that
served before; a start of that one that fails too ends the router with the
failure, as a failed start ends `splash serve`.

Standard library and the launcher's modules alone, as the launcher.
"""

import argparse
import contextlib
import copy
import json
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from server import diagnostics, serve_options, serve_record

from . import edge0, families, launcher, paths
from . import models as model_artifacts

# How often a start's record is read while the server it started loads.
POLL_SECONDS = 0.2
# How long a server that was asked to stop has before it is killed: its
# engine flushes the SSD cache as it stops.
STOP_SECONDS = 60
# The resident OCR decoder allocates its whole context at startup.
PADDLEOCR_DEFAULT_CONTEXT = 8192
PADDLEOCR_MAX_CONTEXT = 131072
# The headers a proxy answers for itself rather than passing on (RFC 9110,
# 7.6.1), and the length, which the router sets for the body it read.
HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "content-length",
}


@dataclass(frozen=True)
class Installed:
    """A model the router can start: its ID, as requests name it, and the
    selection link `splash serve --model` would serve it from (or a local
    GGUF/MLX path when `local_source` is True)."""

    model: str
    link: Path
    language_only: bool = False
    local_source: bool = False
    edge0_draft: str | None = None
    abliterated: bool = False


ABLITERATED_SUFFIX = "-abliterated"


def _present(link):
    """The installation at `link`, while every file it names
    is on this Mac (as `present` in install/cached.py has it) and the
    assembly is one a server can start; else None. A server holds only an
    assembly Splash prepared, under its models root's .resolved
    (assembly.hold): a link made by hand to one elsewhere would be listed,
    then refused when a request names it."""
    try:
        if link.resolve().parent.name != ".resolved":
            return None
        record = json.loads((link / "model.json").read_text())
        model = record["model"]
        files = record["files"].values()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if not isinstance(model, str) or not all(
        isinstance(item, dict) and Path(str(item.get("path"))).exists()
        for item in files
    ):
        return None
    mode = None
    if "target/" + edge0.MANIFEST in record["files"]:
        mode = "mtp" if edge0.uses_mtp(record["files"]) else "dflash2"
    if link.parent.name != ".selections":
        return Installed(model, link, edge0_draft=mode)
    if model.startswith("/"):
        return None
    # Only the public Hub selections, not pinned revisions or local components.
    for text_only in (False, True) if mode == "mtp" else (True,):
        try:
            expected = model_artifacts.selection_link(
                link.parent.parent,
                model,
                language_only=text_only,
                edge0_draft=mode or "dflash2",
            )
        except model_artifacts.ModelError:
            return None
        if expected == link:
            return Installed(model, link, text_only, edge0_draft=mode)
    return None


def installed_models(models_root, *, options=None, edge0_draft="dflash2"):
    """Public Hub selections sorted by ID, preferring the requested predictor
    and then the full model over a language-only installation."""
    found = {}
    for link in model_artifacts.selection_links(Path(models_root)):
        if link.parent.name.startswith(".") and link.parent.name != ".selections":
            continue
        item = _present(link)
        if item is None:
            continue
        wanted = (options or {}).get(item.model, {}).get("edge0_draft", edge0_draft)
        rank = (item.edge0_draft != wanted, item.language_only)
        if item.model not in found or rank < found[item.model][0]:
            found[item.model] = (rank, item)
    return [found[model][1] for model in sorted(found)]


def installed_models_in(
    roots, *, preferred_roots=None, local_models=None, options=None, edge0_draft="dflash2"
):
    """Every installed model across `roots` (plus any explicit local `model-dir`
    entries in `local_models`). Missing directories are skipped quietly. Where
    `preferred_roots` names a model's configured `models-dir`, an installation
    there wins over copies in other roots."""
    preferred = preferred_roots or {}
    found: dict[str, Installed] = {}
    scanned_roots: list[Path] = []
    seen_roots: set[Path] = set()
    for root in roots:
        path = Path(root).expanduser()
        if path in seen_roots:
            continue
        seen_roots.add(path)
        scanned_roots.append(path)
    # Scan preferred roots first for their own models, then all roots in order.
    by_root: dict[Path, dict[str, Installed]] = {}
    for root in scanned_roots:
        if not root.is_dir():
            continue
        entries = installed_models(root, options=options, edge0_draft=edge0_draft)
        by_root[root] = {item.model: item for item in entries}
    for model_id, root in preferred.items():
        path = Path(root).expanduser()
        if model_id in by_root.get(path, ()):
            found[model_id] = by_root[path][model_id]
    for root in scanned_roots:
        for model_id, item in by_root.get(root, {}).items():
            current = found.get(model_id)
            if current is None:
                found[model_id] = item
            elif model_id not in preferred and item.edge0_draft:
                wanted = (options or {}).get(model_id, {}).get("edge0_draft", edge0_draft)
                if current.edge0_draft != wanted and item.edge0_draft == wanted:
                    found[model_id] = item
    for model_id, local_path in (local_models or {}).items():
        path = Path(local_path).expanduser()
        if path.exists():
            found[model_id] = Installed(model_id, path, local_source=True)
    return [found[model] for model in sorted(found)]


def _positive_int(value):
    return value if type(value) is int and value > 0 else None


def _config_context(link, configured=None):
    """The requested or default window before a model's first start, including
    local checkpoints for which the router has no family record yet."""
    try:
        config = json.loads((Path(link) / "config.json").read_text())
    except (OSError, ValueError, TypeError):
        return configured
    if not isinstance(config, dict):
        return configured
    if config.get("model_type") == "paddleocr_vl":
        return min(configured or PADDLEOCR_DEFAULT_CONTEXT, PADDLEOCR_MAX_CONTEXT)
    if configured is not None:
        return configured
    text = config.get("text_config")
    sources = (text, config) if isinstance(text, dict) else (config,)
    for source in sources:
        for key in ("max_position_embeddings", "model_max_length"):
            if (tokens := _positive_int(source.get(key))) is not None:
                return tokens
    return None


def _model_family(link):
    """The family name recorded in an installed model's model.json, or None."""
    try:
        record = json.loads((Path(link) / "model.json").read_text())
    except (OSError, ValueError, TypeError):
        return None
    family = families.recorded_name(record) if isinstance(record, dict) else None
    return family if isinstance(family, str) and family else None


def _family_report():
    """Family capability report from `splash families`, or empty on failure."""
    try:
        engine_facts = json.loads(
            model_artifacts.run_engine(["families"], "family report")
        )
        return families.option_report(engine_facts)
    except Exception:
        return {}


@dataclass(frozen=True)
class ModelAliases:
    """Per-model --served-model-name bindings under --switch-models.

    A bare name (`Qwen4-35B-A3B`) belongs only to the initial `--model`, so it
    does not leak onto other models when switching and requests naming it
    switch back. A scoped `ALIAS=MODEL` binding attaches `ALIAS` to `MODEL`.
    """

    by_model: dict[str, tuple[str, ...]]
    to_model: dict[str, str]

    @classmethod
    def parse(cls, entries, default_model):
        by_model: dict[str, list[str]] = {}
        to_model: dict[str, str] = {}
        for raw in entries or ():
            if "=" in raw:
                alias, target = raw.split("=", 1)
                if not alias or not target:
                    raise ValueError(
                        f"invalid --served-model-name mapping {raw!r}: use ALIAS=MODEL"
                    )
            else:
                alias, target = raw, default_model
            if not alias or not target:
                continue
            names = by_model.setdefault(target, [])
            if alias not in names:
                names.append(alias)
            to_model.setdefault(alias, target)
        return cls(
            by_model={model: tuple(names) for model, names in by_model.items()},
            to_model=to_model,
        )

    def for_model(self, model_id):
        return self.by_model.get(model_id, ())

    def resolve(self, name):
        return self.to_model.get(name)


_OPTION_BY_FLAG = {option.flag: option for option in serve_options.SERVE_OPTIONS}
# Router-level network and shared SSD cache root flags stay global; every other
# serve option can be overridden per model via --switch-config or --model-option.
_GLOBAL_ONLY_FLAGS = frozenset(
    {
        "--host",
        "--allowed-host",
        "--allowed-origin",
        "--api-key",
        "--no-webui",
        "--persistent-cache",
        "--cache-dir",
        "--max-cache-disk",
        "--max-cache-disk-writes",
    }
)
_PER_MODEL_OPTIONS = {
    flag: option
    for flag, option in _OPTION_BY_FLAG.items()
    if flag not in _GLOBAL_ONLY_FLAGS
}


# Projectors are consumed by local preparation, never forwarded to the native server.
_PER_MODEL_OPTIONS["--mmproj"] = serve_options.ServeOption(
    "--mmproj", "model", {"type": lambda path: str(_parse_path_value(path, "mmproj"))}
)


def _parse_path_value(value, key):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty directory or file path")
    path = Path(value.strip()).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{key} must be an absolute path, not {value!r}")
    return path


def _parse_models_dirs(value, source):
    if value is None:
        return ()
    raw_list = [value] if isinstance(value, str) else value
    if not isinstance(raw_list, list):
        raise ValueError(f"{source}: 'models-dirs' must be a path or list of paths")
    return tuple(_parse_path_value(item, "models-dirs") for item in raw_list)


def _resolve_model_option(raw_key):
    """Return the ServeOption for a per-model option key (with or without `--`,
    dashes or underscores), or raise ValueError."""
    if not isinstance(raw_key, str) or not raw_key.strip():
        raise ValueError("model option name must be non-empty")
    normalized = "--" + raw_key.strip().lstrip("-").replace("_", "-")
    if normalized in _GLOBAL_ONLY_FLAGS:
        raise ValueError(
            f"{normalized} is a global router option and cannot be set per model"
        )
    option = _PER_MODEL_OPTIONS.get(normalized)
    if option is None:
        raise ValueError(f"unknown per-model option {raw_key!r}")
    return option


def _parse_bool(value, flag):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in ("true", "1", "yes", "on"):
            return True
        if lower in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"{flag} expects a boolean (true or false), got {value!r}")


def _parse_scalar(option, value):
    if value is None:
        return copy.copy(option.default())
    if isinstance(value, bool):
        raise ValueError(f"{option.flag} does not accept a boolean value")
    text = str(value)
    parser = option.options.get("type")
    try:
        parsed = parser(text) if parser is not None else text
    except (ValueError, TypeError, argparse.ArgumentTypeError) as error:
        raise ValueError(f"{option.flag}: {error}") from None
    choices = option.options.get("choices")
    if choices is not None and parsed not in choices:
        allowed = ", ".join(map(str, choices))
        raise ValueError(f"{option.flag}: invalid choice {parsed!r} (choose from {allowed})")
    return parsed


def _parse_option_value(option, value, *, from_cli=False):
    action = option.options.get("action")
    if action == "store_true":
        if not from_cli and not isinstance(value, bool):
            raise ValueError(f"{option.flag} expects a boolean (true/false)")
        return _parse_bool(value, option.flag)
    if action == "append":
        if value is None:
            return []
        if option.flag == "--sampling-default" and isinstance(value, dict):
            items = [f"{k}={v}" for k, v in value.items()]
        elif isinstance(value, list):
            items = value
        else:
            items = [value]
        return [_parse_scalar(option, item) for item in items]
    return _parse_scalar(option, value)


@dataclass(frozen=True)
class ModelOverrides:
    """Validated per-model overrides, aliases, and custom storage paths from
    --served-model-name, --models-dir, --switch-config (JSON), and
    --model-option MODEL:OPTION=VALUE (CLI).

    Precedence: global CLI flags < --switch-config < --model-option.
    """

    aliases: ModelAliases
    options: dict[str, dict[str, object]]
    models_dirs: tuple[Path, ...] = ()
    per_model_models_dir: dict[str, Path] = None  # type: ignore[assignment]
    per_model_local_dir: dict[str, Path] = None  # type: ignore[assignment]
    abliterated_enabled: set[str] = None  # type: ignore[assignment]
    abliterated_lora: dict[str, Path] = None  # type: ignore[assignment]
    abliterated_steering: dict[str, Path] = None  # type: ignore[assignment]
    abliterated_scale: dict[str, float] = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.per_model_models_dir is None:
            object.__setattr__(self, "per_model_models_dir", {})
        if self.per_model_local_dir is None:
            object.__setattr__(self, "per_model_local_dir", {})
        if self.abliterated_enabled is None:
            object.__setattr__(self, "abliterated_enabled", set())
        if self.abliterated_lora is None:
            object.__setattr__(self, "abliterated_lora", {})
        if self.abliterated_steering is None:
            object.__setattr__(self, "abliterated_steering", {})
        if self.abliterated_scale is None:
            object.__setattr__(self, "abliterated_scale", {})

    @classmethod
    def empty(cls):
        return cls(ModelAliases({}, {}), {})

    @classmethod
    def load(
        cls,
        default_model,
        served_model_names=(),
        config_path=None,
        cli_options=(),
        extra_models_dirs=(),
    ):
        alias_entries = list(served_model_names or ())
        top_models_dirs: list[Path] = [
            _parse_path_value(str(p), "--models-dir") for p in (extra_models_dirs or ()) if p is not None
        ]
        raw_config: dict[str, dict[str, object]] = {}
        raw_models_dir: dict[str, Path] = {}
        raw_local_dir: dict[str, Path] = {}
        raw_abliterated: dict[str, bool] = {}
        raw_abliterated_lora: dict[str, Path] = {}
        raw_abliterated_steering: dict[str, Path] = {}
        raw_abliterated_scale: dict[str, float] = {}
        if config_path is not None:
            path = Path(config_path).expanduser()
            try:
                loaded = json.loads(path.read_text())
            except (OSError, ValueError) as error:
                raise ValueError(f"cannot read --switch-config {path}: {error}") from None
            if not isinstance(loaded, dict):
                raise ValueError(f"--switch-config {path}: root must be a JSON object")
            if "models-dirs" in loaded or "models_dirs" in loaded:
                top_models_dirs.extend(
                    _parse_models_dirs(
                        loaded.get("models-dirs", loaded.get("models_dirs")),
                        f"--switch-config {path}",
                    )
                )
            if "models-dir" in loaded or "models_dir" in loaded:
                top_models_dirs.extend(
                    _parse_models_dirs(
                        loaded.get("models-dir", loaded.get("models_dir")),
                        f"--switch-config {path}",
                    )
                )
            if "models" in loaded:
                models_section = loaded["models"]
            else:
                models_section = {
                    k: v
                    for k, v in loaded.items()
                    if k not in ("models-dirs", "models_dirs", "models-dir", "models_dir")
                }
            if not isinstance(models_section, dict):
                raise ValueError(f"--switch-config {path}: 'models' must be a JSON object")
            for model_key, settings in models_section.items():
                if not isinstance(model_key, str) or not model_key:
                    raise ValueError(f"--switch-config {path}: model key must be a non-empty string")
                if not isinstance(settings, dict):
                    raise ValueError(
                        f"--switch-config {path}: settings for {model_key!r} must be a JSON object"
                    )
                parsed_model = {}
                for raw_key, raw_value in settings.items():
                    norm = raw_key.strip().lstrip("-").replace("_", "-") if isinstance(raw_key, str) else ""
                    if norm == "models-dir":
                        if raw_value is not None:
                            raw_models_dir[model_key] = _parse_path_value(raw_value, "models-dir")
                        continue
                    if norm == "model-dir":
                        if raw_value is not None:
                            raw_local_dir[model_key] = _parse_path_value(raw_value, "model-dir")
                        continue
                    if norm == "abliterated":
                        raw_abliterated[model_key] = _parse_bool(raw_value, "abliterated")
                        continue
                    if norm == "abliterated-lora":
                        if raw_value is not None:
                            raw_abliterated_lora[model_key] = _parse_path_value(raw_value, "abliterated-lora")
                        continue
                    if norm == "abliterated-steering":
                        if raw_value is not None:
                            raw_abliterated_steering[model_key] = _parse_path_value(raw_value, "abliterated-steering")
                        continue
                    if norm == "abliterated-scale":
                        if raw_value is not None:
                            try:
                                raw_abliterated_scale[model_key] = float(raw_value)
                            except (ValueError, TypeError):
                                raise ValueError(f"abliterated-scale must be a number, got {raw_value!r}") from None
                        continue
                    option = _resolve_model_option(raw_key)
                    parsed = _parse_option_value(option, raw_value, from_cli=False)
                    if option.flag == "--served-model-name":
                        for alias in parsed:
                            alias_entries.append(f"{alias}={model_key}")
                    else:
                        parsed_model[option.dest] = parsed
                raw_config[model_key] = parsed_model

        raw_cli: list[tuple[str, serve_options.ServeOption, object]] = []
        raw_cli_models_dir: list[tuple[str, Path]] = []
        raw_cli_local_dir: list[tuple[str, Path]] = []
        for entry in cli_options or ():
            if "=" not in entry:
                raise ValueError(
                    f"invalid --model-option {entry!r}: use MODEL:OPTION=VALUE"
                )
            head, raw_value = entry.split("=", 1)
            if ":" not in head:
                raise ValueError(
                    f"invalid --model-option {entry!r}: use MODEL:OPTION=VALUE"
                )
            model_key, raw_key = head.rsplit(":", 1)
            if not model_key or not raw_key:
                raise ValueError(
                    f"invalid --model-option {entry!r}: use MODEL:OPTION=VALUE"
                )
            norm = raw_key.strip().lstrip("-").replace("_", "-")
            if norm == "models-dir":
                raw_cli_models_dir.append((model_key, _parse_path_value(raw_value, "models-dir")))
                continue
            if norm == "model-dir":
                raw_cli_local_dir.append((model_key, _parse_path_value(raw_value, "model-dir")))
                continue
            option = _resolve_model_option(raw_key)
            parsed = _parse_option_value(option, raw_value, from_cli=True)
            if option.flag == "--served-model-name":
                for alias in parsed:
                    alias_entries.append(f"{alias}={model_key}")
            else:
                raw_cli.append((model_key, option, parsed))

        aliases = ModelAliases.parse(alias_entries, default_model)
        # Resolve any alias used as a model key in --switch-config or --model-option.
        merged: dict[str, dict[str, object]] = {}
        for model_key, parsed_model in raw_config.items():
            canonical = aliases.resolve(model_key) or model_key
            merged.setdefault(canonical, {}).update(parsed_model)
        for model_key, option, parsed in raw_cli:
            canonical = aliases.resolve(model_key) or model_key
            target = merged.setdefault(canonical, {})
            if option.options.get("action") == "append":
                existing = list(target.get(option.dest, []))
                existing.extend(parsed)
                target[option.dest] = existing
            else:
                target[option.dest] = parsed
        per_model_models_dir: dict[str, Path] = {}
        for model_key, path in raw_models_dir.items():
            per_model_models_dir[aliases.resolve(model_key) or model_key] = path
        for model_key, path in raw_cli_models_dir:
            per_model_models_dir[aliases.resolve(model_key) or model_key] = path
        per_model_local_dir: dict[str, Path] = {}
        for model_key, path in raw_local_dir.items():
            per_model_local_dir[aliases.resolve(model_key) or model_key] = path
        for model_key, path in raw_cli_local_dir:
            per_model_local_dir[aliases.resolve(model_key) or model_key] = path
        for model_id, values in merged.items():
            if values.get("mmproj") is None:
                continue
            if model_id not in per_model_local_dir and model_id != default_model:
                raise ValueError(f"{model_id}: mmproj requires model-dir")
            if values.get("language_only"):
                raise ValueError(f"{model_id}: mmproj cannot be used with language-only")
        all_dirs = tuple(
            dict.fromkeys((*top_models_dirs, *per_model_models_dir.values()))
        )
        abliterated_enabled: set[str] = set()
        abliterated_lora: dict[str, Path] = {}
        abliterated_steering: dict[str, Path] = {}
        abliterated_scale: dict[str, float] = {}
        for model_key, path in raw_abliterated_lora.items():
            canonical = aliases.resolve(model_key) or model_key
            abliterated_lora[canonical] = path
            abliterated_enabled.add(canonical)
        for model_key, path in raw_abliterated_steering.items():
            canonical = aliases.resolve(model_key) or model_key
            abliterated_steering[canonical] = path
            abliterated_enabled.add(canonical)
        for model_key, enabled in raw_abliterated.items():
            canonical = aliases.resolve(model_key) or model_key
            if enabled:
                abliterated_enabled.add(canonical)
            else:
                abliterated_enabled.discard(canonical)
        for model_key, scale in raw_abliterated_scale.items():
            canonical = aliases.resolve(model_key) or model_key
            abliterated_scale[canonical] = scale
        return cls(
            aliases=aliases,
            options=merged,
            models_dirs=all_dirs,
            per_model_models_dir=per_model_models_dir,
            per_model_local_dir=per_model_local_dir,
            abliterated_enabled=abliterated_enabled,
            abliterated_lora=abliterated_lora,
            abliterated_steering=abliterated_steering,
            abliterated_scale=abliterated_scale,
        )

    def has_abliterated(self, model_id):
        return model_id in self.abliterated_enabled

    def abliterated_lora_for(self, model_id):
        return self.abliterated_lora.get(model_id)

    def abliterated_steering_for(self, model_id):
        return self.abliterated_steering.get(model_id)

    def abliterated_scale_for(self, model_id):
        return self.abliterated_scale.get(model_id, 1.0)

    def for_model(self, model_id):
        return self.options.get(model_id, {})

    def models_dir_for(self, model_id):
        return self.per_model_models_dir.get(model_id)

    def local_dir_for(self, model_id):
        return self.per_model_local_dir.get(model_id)


def _adapt_served_args(served, installed, family_info, overrides, family_name=None):
    """Tailor shared serve options for `installed` before spawning its server:
    apply explicit per-model overrides, attach only this model's aliases, and
    reset/clamp options its family does not support (such as --kv-format nvfp4
    on non-Qwen4 models or persistent-cache/KV options on resident targets)."""
    per_model = overrides.for_model(installed.model)
    for dest, value in per_model.items():
        setattr(served, dest, copy.copy(value))
    # Clear mutually exclusive inherited flags when a per-model override chose the other.
    if "reasoning_effort" in per_model and per_model["reasoning_effort"] is not None:
        served.default_reasoning_effort = None
    elif (
        "default_reasoning_effort" in per_model
        and per_model["default_reasoning_effort"] is not None
    ):
        served.reasoning_effort = None
    if per_model.get("disable_ane"):
        served.recalibrate_ane = False
        served.ane_weights = "int8"
    model_aliases = list(overrides.aliases.for_model(installed.model))
    if installed.abliterated:
        abliterated_aliases = [f"{installed.model}{ABLITERATED_SUFFIX}"] + [
            f"{alias}{ABLITERATED_SUFFIX}" for alias in model_aliases
        ]
        for entry in abliterated_aliases:
            if entry not in model_aliases:
                model_aliases.append(entry)
    served.served_model_name = model_aliases
    if not model_aliases:
        served.announce_served_name = False
    # Fixed layouts apply even if the native family report was unavailable.
    family_info = family_info or {}
    supported_kv = family_info.get("kv_formats") or ()
    max_tokens = _positive_int(family_info.get("max_context_tokens"))
    fixed = {}
    if family_name == families.PADDLEOCR_VL:
        fixed = serve_options.PADDLEOCR_OPTIONS
        max_tokens = max_tokens or PADDLEOCR_MAX_CONTEXT
        limit = serve_options.PADDLEOCR_MAX_CONCURRENT_REQUESTS
        if served.max_concurrent_requests > limit:
            if "max_concurrent_requests" in per_model:
                raise launcher.LauncherError(
                    f"{installed.model}: max-concurrent-requests must be between 1 and {limit}"
                )
            diagnostics.print_line(
                f"Note · {installed.model} caps --max-concurrent-requests to {limit}"
            )
            served.max_concurrent_requests = limit
    elif family_name == families.RESIDENT_NANO:
        fixed = serve_options.RESIDENT_OPTIONS
        supported_kv = supported_kv or ("int8", "bf16", "q4_gs32_zpf16")
        if served.max_concurrent_requests > 4:
            diagnostics.print_line(
                f"Note · {installed.model} caps --max-concurrent-requests to 4"
            )
            served.max_concurrent_requests = 4
    adjusted = []
    for flag, required in fixed.items():
        option = _OPTION_BY_FLAG[flag]
        default = option.default()
        current = getattr(served, option.dest)
        wanted = default if required is None else required
        if current == wanted or (family_name == families.RESIDENT_NANO and current == default):
            continue
        setattr(served, option.dest, copy.copy(wanted))
        adjusted.append(flag)
    if adjusted:
        diagnostics.print_line(
            f"Note · {installed.model} is a resident target; adapted {', '.join(adjusted)}"
        )
    if (
        supported_kv
        and getattr(served, "kv_format", None) is not None
        and served.kv_format not in supported_kv
    ):
        fallback = "int8" if "int8" in supported_kv else supported_kv[0]
        diagnostics.print_line(
            f"Note · {installed.model} does not support --kv-format "
            f"{served.kv_format}; using {fallback}"
        )
        served.kv_format = fallback
    for flag in family_info.get("unusable") or ():
        if flag in fixed:
            continue
        option = _OPTION_BY_FLAG.get(flag)
        if option is None or not hasattr(served, option.dest):
            continue
        default = option.default()
        if getattr(served, option.dest) != default:
            diagnostics.print_line(
                f"Note · {installed.model} does not use {flag}; using default"
            )
            setattr(served, option.dest, copy.copy(default))
    if (
        max_tokens is not None
        and getattr(served, "max_context", None) is not None
        and served.max_context > max_tokens
    ):
        diagnostics.print_line(
            f"Note · {installed.model} caps --max-context to {max_tokens}"
        )
        served.max_context = max_tokens


class SwitchFailed(Exception):
    """A model the router could not start: the failure its server recorded."""

    def __init__(self, failure):
        super().__init__(failure["message"])
        self.failure = failure


class Models:
    """The server of the one model loaded, which requests hold while they
    run and a switch waits for.

    `spawn(installed, socket_path, record_path)` starts the server of a
    model, listening on `socket_path` and writing its serve record at
    `record_path`, and returns its process."""

    def __init__(
        self,
        spawn,
        catalog,
        socket_path,
        record,
        own_record,
        *,
        max_context=None,
        aliases=None,
        overrides=None,
        announce_served_name=False,
        family_report=None,
        default_model=None,
        reload_overrides=None,
    ):
        self._spawn = spawn
        self._catalog = catalog
        self.socket_path = str(socket_path)
        self.record = Path(record)
        self.default_model = default_model
        self._reload_overrides = reload_overrides
        # The router's own, which the app follows.
        self._own_record = own_record
        self.max_context = _positive_int(max_context)
        self.overrides = overrides or ModelOverrides(aliases or ModelAliases({}, {}), {})
        self.aliases = aliases or self.overrides.aliases
        self.announce_served_name = bool(announce_served_name)
        self._family_report = family_report or {}
        self._condition = threading.Condition()
        self._process = None
        # The model loaded, or loading; None before the first start.
        self.loaded = None
        self._loaded_signature = None
        # The model a switch under way starts; None while none is.
        self.target = None
        self.ready = False
        self._active = 0
        self.closed = False
        # Why the router stops serving: a switch whose model, and the one
        # loaded before it, both failed to start. None while it serves.
        self.failure = None
        # Models that have reached ready in this router session, used to size
        # the persistent SSD cache's per-model share.
        self.served = set()
        # Last server-reported context length per model ID, so switching away
        # keeps reporting the real planned context in /v1/models.
        self._known_contexts = {}

    def remember_context(self, model_id, context):
        tokens = _positive_int(context)
        if isinstance(model_id, str) and tokens is not None:
            canonical = self.aliases.resolve(model_id) or model_id
            with self._condition:
                self._known_contexts[model_id] = tokens
                self._known_contexts[canonical] = tokens

    def family_info(self, installed):
        family = _model_family(installed.link)
        return self._family_report.get(family) if family else None

    def context_for(self, installed):
        """The context window to report in /v1/models for an unloaded model:
        its last server-reported context if it already ran, else its per-model
        or global --max-context (clamped to the family's limit), else the
        native window from config.json."""
        with self._condition:
            known = self._known_contexts.get(installed.model)
        if known is not None:
            return known
        per_model = self.overrides.for_model(installed.model)
        configured = (
            per_model["max_context"]
            if "max_context" in per_model
            else self.max_context
        )
        if configured is not None and not installed.local_source:
            info = self.family_info(installed) or {}
            cap = _positive_int(info.get("max_context_tokens"))
            return min(configured, cap) if cap is not None else configured
        return _config_context(installed.link, configured)

    def announces_alias(self, installed):
        per_model = self.overrides.for_model(installed.model)
        if "announce_served_name" in per_model:
            return bool(per_model["announce_served_name"])
        return self.announce_served_name

    def _model_signature(self, installed):
        """Stable fingerprint of the effective per-model settings for `installed`."""
        per = self.overrides.for_model(installed.model)
        aliases = self.aliases.for_model(installed.model)
        return (
            installed.model,
            str(installed.link),
            bool(installed.language_only),
            bool(installed.local_source),
            aliases,
            self.announces_alias(installed),
            tuple((key, repr(per[key])) for key in sorted(per)),
            str(self.overrides.models_dir_for(installed.model) or ""),
            str(self.overrides.local_dir_for(installed.model) or ""),
            bool(installed.abliterated),
            str(self.overrides.abliterated_lora_for(installed.model) or ""),
            str(self.overrides.abliterated_steering_for(installed.model) or ""),
            float(self.overrides.abliterated_scale_for(installed.model)),
        )

    def maybe_reload(self):
        """Hot-reload --switch-config if it changed on disk."""
        if self._reload_overrides is None:
            return False
        updated = self._reload_overrides()
        if updated is None:
            return False
        with self._condition:
            old = self.overrides
            for model_id in set(old.options) | set(updated.options):
                if old.for_model(model_id).get("max_context") != updated.for_model(
                    model_id
                ).get("max_context"):
                    self._known_contexts.pop(model_id, None)
                    for alias in old.aliases.for_model(model_id):
                        self._known_contexts.pop(alias, None)
            self.overrides = updated
            self.aliases = updated.aliases
        return True

    def installed(self):
        return self._catalog()

    def find(self, name):
        """The installed model `name` (or a configured alias or `-abliterated`
        variant for it) names, or None."""
        if not isinstance(name, str) or name == "":
            return None
        want_abliterated = False
        lookup = name
        if name.endswith(ABLITERATED_SUFFIX):
            base_name = name.removesuffix(ABLITERATED_SUFFIX)
            base_target = self.aliases.resolve(base_name) or base_name
            if self.overrides.has_abliterated(base_target):
                want_abliterated = True
                lookup = base_name
        target = self.aliases.resolve(lookup) or lookup
        found = next((item for item in self.installed() if item.model == target), None)
        if found is None:
            return None
        return replace(found, abliterated=True) if want_abliterated else found

    def start(self, installed):
        """Start `installed` as the first model: SwitchFailed where it cannot
        be."""
        with self._condition:
            self.target = installed
        self._change(installed, fallback=None, log_failure=False)

    def acquire(self, name):
        """Hold the loaded server for a request that names `name`, switching
        to the model it names first where that is another installed one (or
        reloading the active model if its settings in --switch-config changed).
        SwitchFailed where the switch fails."""
        self.maybe_reload()
        wanted = self.find(name)
        with self._condition:
            while True:
                if self.closed:
                    raise SwitchFailed(_stopping())
                if self.target is None:
                    # Another model, or the loaded one again where its
                    # server ended or its hot-reloaded config changed, or
                    # the default model on lazy start.
                    goal = wanted or (
                        self.find(self.loaded.model) or self.loaded
                        if self.loaded is not None
                        else self.default_model
                    )
                    if (
                        self.ready
                        and self.loaded is not None
                        and goal is not None
                        and goal.model == self.loaded.model
                        and goal.abliterated == self.loaded.abliterated
                        and self._model_signature(goal) == self._loaded_signature
                    ):
                        self._active += 1
                        return
                    if goal is None:
                        raise SwitchFailed(
                            serve_record.failure(
                                serve_record.STOPPED, "no model is loaded"
                            )
                        )
                    self.target = goal
                    # Said at once, as /status says it: the app follows a
                    # switch from here, the wait for the requests in flight
                    # included.
                    serve_record.entered(self._own_record, "loading")
                    break
                # Another request's switch: this one waits for its end.
                self._condition.wait()
            # The switch is this request's: it waits for those in flight,
            # while those that come wait for it.
            while self._active:
                self._condition.wait()
            previous = self.loaded if self.ready else None
        self._change(goal, fallback=previous, hold=True)

    def release(self):
        with self._condition:
            self._active -= 1
            self._condition.notify_all()

    def wait_ready(self):
        """Wait for a switch under way to end; whether a server serves."""
        with self._condition:
            while self.target is not None and not self.closed:
                self._condition.wait()
            return self.ready

    def _change(self, installed, *, fallback, hold=False, log_failure=True):
        """Stop the loaded server and start `installed`'s, held for the
        request that asked for it with `hold`; on failure start `fallback`'s,
        where there is another, and raise the failure."""
        started = False
        try:
            self._stop_process()
            try:
                self._launch(installed)
                started = True
                return
            except SwitchFailed as error:
                failure = error
            if fallback is None or fallback.model == installed.model:
                with self._condition:
                    self.loaded = None
                    self._loaded_signature = None
                    self.ready = False
                if log_failure:
                    diagnostics.print_line(
                        f"Failed to load {installed.model}: {failure}",
                        error=True,
                    )
                    serve_record.ready(self._own_record)
                raise failure
            diagnostics.print_line(
                f"Switch to {installed.model} failed: {failure}; "
                f"starting {fallback.model} again",
                error=True,
            )
            self._stop_process()
            try:
                self._launch(fallback)
            except SwitchFailed as again:
                # No model loads: the router stops, the failure in its record,
                # as a start of `splash serve` that fails does, rather than
                # say loading while it serves nothing.
                diagnostics.print_line(
                    f"{fallback.model} failed to start again: {again}", error=True
                )
                with self._condition:
                    self.failure = again.failure
                    self.closed = True
                    self._condition.notify_all()
            raise failure
        finally:
            with self._condition:
                self.target = None
                # Held before any request waiting for the switch's end can
                # start another.
                if started and hold:
                    self._active += 1
                self._condition.notify_all()

    def _launch(self, installed):
        with self._condition:
            signature = self._model_signature(installed)
            self.loaded = installed
            self._loaded_signature = None
            self.ready = False
        diagnostics.print_line(f"Loading · {installed.model}")
        serve_record.entered(self._own_record, "loading")
        # What a server of an earlier start left.
        for path in (self.record, Path(self.socket_path)):
            path.unlink(missing_ok=True)
        try:
            process = self._spawn(installed, self.socket_path, self.record)
        except (launcher.LauncherError, model_artifacts.ModelError) as error:
            failure = {
                "kind": getattr(error, "kind", serve_record.INSTALL),
                "message": str(error),
            }
            raise SwitchFailed(failure) from None
        with self._condition:
            self._process = process
        warmup = None
        while True:
            record = _read_record(self.record)
            if record is not None and record.get("pid") == process.pid:
                phase = record.get("phase")
                if phase == "ready":
                    break
                if phase == "failed":
                    self._stop_process()
                    raise SwitchFailed(record.get("failure") or _ended(installed))
                if phase == "warming" and record.get("warmup") != warmup:
                    warmup = record.get("warmup") or {}
                    serve_record.warming(
                        self._own_record,
                        warmup.get("steps_done", 0),
                        warmup.get("steps", 0),
                    )
            if process.poll() is not None:
                record = _read_record(self.record)
                failure = (
                    (record or {}).get("failure")
                    if (record or {}).get("pid") == process.pid
                    else None
                )
                with self._condition:
                    self._process = None
                raise SwitchFailed(failure or _ended(installed))
            with self._condition:
                if self.closed:
                    raise SwitchFailed(_stopping())
            time.sleep(POLL_SECONDS)
        with self._condition:
            self.ready = True
            self._loaded_signature = signature
            self.served.add(installed.model)
        serve_record.ready(self._own_record)
        diagnostics.print_line(f"Ready · {installed.model}")

    def exited(self):
        """Whether the loaded server ended unasked."""
        with self._condition:
            process = self._process
            return self.ready and process is not None and process.poll() is not None

    def _stop_process(self):
        with self._condition:
            process, self._process = self._process, None
            self.ready = False
        if process is None or process.poll() is not None:
            return
        # As the app stops `splash serve`: SIGINT, on which the server stops
        # its engine, its flush included.
        process.send_signal(signal.SIGINT)
        try:
            process.wait(STOP_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def close(self):
        with self._condition:
            self.closed = True
            self._condition.notify_all()
        self._stop_process()


def _stopping():
    return serve_record.failure(serve_record.STOPPED, "the server is stopping")


def _ended(installed):
    return serve_record.failure(
        serve_record.INTERNAL, f"the server of {installed.model} ended as it started"
    )


def _read_record(path):
    try:
        record = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


class RouterServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, models):
        super().__init__(address, RouterHandler)
        self.models = models


class RouterHandler(BaseHTTPRequestHandler):
    server_version = "Splash"
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        # The server behind logs every request.
        pass

    @property
    def models(self):
        return self.server.models

    def do_GET(self):
        self._route("GET")

    def do_HEAD(self):
        self._route("HEAD")

    def do_POST(self):
        self._route("POST")

    def do_PUT(self):
        self._route("PUT")

    def do_PATCH(self):
        self._route("PATCH")

    def do_DELETE(self):
        self._route("DELETE")

    def do_OPTIONS(self):
        self._route("OPTIONS")

    def _route(self, method):
        self.close_connection = True
        path = self.path.split("?", 1)[0]
        try:
            body = self._body()
        except ValueError as error:
            return self._error(400, str(error), "invalid_request_error")
        if method == "GET" and path == "/health":
            return self._json(200, {"status": "ok"})
        if method == "GET" and path == "/status" and self.models.target is not None:
            # While a switch is under way, which the app follows.
            target = self.models.target
            return self._json(
                503,
                {"status": "switching", "model": target and target.model},
            )
        if method == "GET" and path == "/status" and self.models.loaded is None:
            return self._json(200, {"status": "idle", "loaded": False, "model": None})
        if method == "GET" and path == "/v1/models":
            return self._list()
        if method == "GET" and path.startswith("/v1/models/"):
            return self._list(path.removeprefix("/v1/models/"))
        if method == "POST":
            return self._forward_held(method, body, self._requested(body))
        if not self.models.wait_ready():
            return self._error(503, "no model is loaded", "server_unavailable")
        self._forward(method, body)

    def _requested(self, body):
        """The model a request's JSON body names, or None."""
        if not body or "json" not in (self.headers.get("Content-Type") or "json"):
            return None
        try:
            value = json.loads(body)
        except ValueError:
            return None
        return value.get("model") if isinstance(value, dict) else None

    def _body(self):
        length = self.headers.get("Content-Length")
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            return self._chunked()
        if length is None:
            return b""
        try:
            count = int(length)
        except ValueError:
            raise ValueError("invalid Content-Length") from None
        if count < 0:
            raise ValueError("invalid Content-Length")
        return self.rfile.read(count)

    def _chunked(self):
        parts = []
        while True:
            line = self.rfile.readline(65537)
            try:
                size = int(line.split(b";", 1)[0].strip(), 16)
            except ValueError:
                raise ValueError("invalid chunked body") from None
            if size == 0:
                while self.rfile.readline(65537) not in (b"\r\n", b"\n", b""):
                    pass
                return b"".join(parts)
            parts.append(self.rfile.read(size))
            self.rfile.readline(65537)

    def _forward_held(self, method, body, requested):
        try:
            self.models.acquire(requested)
        except SwitchFailed as error:
            return self._error(
                503,
                f"cannot load {requested or 'the model'}: {error}",
                "model_load_failed",
            )
        try:
            self._forward(method, body)
        finally:
            self.models.release()

    def _list(self, name=None):
        """/v1/models: the loaded server's entries, first, then every other
        installed model, which a request may name to load it. The loaded
        server's answer is passed on where it refuses, as for an API key it
        does not take."""
        self.models.maybe_reload()
        if not self.models.wait_ready():
            loaded = []
        else:
            status, headers, raw = self._ask("GET", "/v1/models")
            if status != 200:
                return self._send(status, headers, raw)
            try:
                loaded = json.loads(raw)["data"]
            except (ValueError, KeyError, TypeError):
                loaded = []
        for item in loaded:
            item["loaded"] = True
            self.models.remember_context(
                item.get("id"),
                item.get("context_length") or item.get("max_model_len"),
            )
        names = {item.get("id") for item in loaded}
        others = []
        for installed in self.models.installed():
            model_aliases = self.models.aliases.for_model(installed.model)
            response_model = (
                model_aliases[0]
                if self.models.announces_alias(installed) and model_aliases
                else installed.model
            )
            listed_names = tuple(
                dict.fromkeys((response_model, installed.model, *model_aliases))
            )
            context = self.models.context_for(installed)
            for model_name in listed_names:
                if model_name in names:
                    continue
                names.add(model_name)
                entry = {
                    "id": model_name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "splash",
                    "loaded": False,
                    **(
                        {"input_modalities": ["text"]}
                        if installed.language_only
                        else {}
                    ),
                }
                if context is not None:
                    entry["max_model_len"] = context
                    entry["context_length"] = context
                if model_name != response_model:
                    entry["root"] = response_model
                others.append(entry)
            if self.models.overrides.has_abliterated(installed.model):
                abl_is_loaded = (
                    self.models.loaded is not None
                    and self.models.loaded.model == installed.model
                    and self.models.loaded.abliterated
                )
                for model_name in (f"{response_model}{ABLITERATED_SUFFIX}",):
                    if model_name in names:
                        continue
                    names.add(model_name)
                    entry = {
                        "id": model_name,
                        "object": "model",
                        "created": 0,
                        "owned_by": "splash",
                        "loaded": abl_is_loaded,
                        "abliterated": True,
                        "root": response_model,
                        **(
                            {"input_modalities": ["text"]}
                            if installed.language_only
                            else {}
                        ),
                    }
                    if context is not None:
                        entry["max_model_len"] = context
                        entry["context_length"] = context
                    others.append(entry)
        data = loaded + others
        if name is not None:
            item = next((item for item in data if item.get("id") == name), None)
            if item is None:
                return self._error(404, "model not found", "model_not_found")
            return self._json(200, item)
        self._json(
            200,
            {
                "object": "list",
                "data": data,
                # As the server lists them, for TypeSafe's SDK.
                "models": [
                    {
                        "name": item["id"],
                        "description": "Splash resident model"
                        if item["loaded"]
                        else "Splash installed model",
                        "release_date": "",
                    }
                    for item in data
                ],
            },
        )

    def _headers_out(self):
        """The request's headers for the server behind: those of the
        connection dropped, and a Host of the router's own address named as
        loopback, which the server serves on its socket; a page of that
        address is the server's own, so its Origin is dropped as well."""
        own = {self.server.server_address[0].lower(), self._local_host()}
        lines = []
        host = self.headers.get("Host", "")
        name = host.rsplit(":", 1)[0].strip("[]").lower() if host else ""
        rewrite = name in own and name not in ("127.0.0.1", "localhost", "::1")
        for key, value in self.headers.items():
            lower = key.lower()
            if lower in HOP_HEADERS:
                continue
            if rewrite and lower == "host":
                value = "127.0.0.1"
            if rewrite and lower == "origin" and name in value.lower():
                continue
            lines.append(f"{key}: {value}")
        return lines

    def _local_host(self):
        try:
            return self.connection.getsockname()[0].lower()
        except (OSError, IndexError, TypeError):
            return ""

    def _connect(self):
        child = socket.socket(socket.AF_UNIX)
        child.connect(self.models.socket_path)
        return child

    def _request_bytes(self, method, path, body, headers):
        head = [f"{method} {path} HTTP/1.1", *headers, "Connection: close"]
        if body or method in ("POST", "PUT", "PATCH"):
            head.append(f"Content-Length: {len(body)}")
        return ("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + body

    def _ask(self, method, path):
        """A whole answer of the server behind: status, headers and body."""
        try:
            with self._connect() as child:
                child.sendall(
                    self._request_bytes(method, path, b"", self._headers_out())
                )
                raw = b""
                while chunk := child.recv(65536):
                    raw += chunk
        except OSError:
            return 503, [], b""
        head, _, body = raw.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        try:
            status = int(lines[0].split(" ", 2)[1])
        except (IndexError, ValueError):
            return 502, [], b""
        headers = [line.split(":", 1) for line in lines[1:] if ":" in line]
        if any(k.strip().lower() == "transfer-encoding" for k, _ in headers):
            body = _dechunk(body)
        return status, [(k.strip(), v.strip()) for k, v in headers], body

    def _forward(self, method, body):
        """Pass the request to the server behind and its answer back as it
        comes, a stream's events as they are sent: the server closes the
        connection once it has answered."""
        try:
            child = self._connect()
        except OSError:
            return self._error(503, "no model is loaded", "server_unavailable")
        with child:
            try:
                child.sendall(
                    self._request_bytes(method, self.path, body, self._headers_out())
                )
            except OSError:
                return self._error(503, "the model stopped", "server_unavailable")
            while True:
                try:
                    chunk = child.recv(65536)
                except OSError:
                    return
                if not chunk:
                    return
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except OSError:
                    # The client left: closing the connection tells the
                    # server, which ends the request.
                    return

    def _send(self, status, headers, body):
        try:
            self.send_response(status)
            for key, value in headers:
                if key.lower() not in HOP_HEADERS:
                    self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except OSError:
            # The client already disconnected before the response was written.
            return

    def _json(self, status, value):
        self._send(
            status,
            [("Content-Type", "application/json")],
            json.dumps(value).encode(),
        )

    def _error(self, status, message, code):
        self._json(
            status,
            {"error": {"message": message, "type": code, "code": code}},
        )


def _dechunk(data):
    parts = []
    while data:
        line, _, rest = data.partition(b"\r\n")
        try:
            size = int(line.split(b";", 1)[0], 16)
        except ValueError:
            break
        if size == 0:
            break
        parts.append(rest[:size])
        data = rest[size + 2 :]
    return b"".join(parts)


def _spawner(
    args,
    *,
    cache_slots=None,
    aliases=None,
    overrides=None,
    get_overrides=None,
    family_report=None,
):
    """Start the server of a model as `splash serve --model` runs it, its
    options `args`', listening on a UNIX socket."""
    resolved_overrides = overrides or ModelOverrides.load(
        args.model,
        getattr(args, "served_model_name", ()),
        config_path=getattr(args, "switch_config", None),
        cli_options=getattr(args, "model_option", ()),
        extra_models_dirs=(
            (args.models_dir,) if getattr(args, "models_dir", None) is not None else ()
        ),
    )
    if aliases is not None:
        resolved_overrides = ModelOverrides(
            aliases=aliases,
            options=resolved_overrides.options,
            models_dirs=resolved_overrides.models_dirs,
            per_model_models_dir=resolved_overrides.per_model_models_dir,
            per_model_local_dir=resolved_overrides.per_model_local_dir,
        )
    families_by_name = family_report or {}

    def spawn(installed, socket_path, record):
        active_overrides = get_overrides() if get_overrides is not None else resolved_overrides
        served = copy.copy(args)
        served.model = installed.model
        served.language_only = installed.language_only
        served.host = f"unix:{socket_path}"
        link = installed.link
        per_model = active_overrides.for_model(installed.model)
        if installed.abliterated:
            abl_lora = active_overrides.abliterated_lora_for(installed.model)
            abl_steering = active_overrides.abliterated_steering_for(installed.model)
            if abl_lora is None and abl_steering is None:
                raise launcher.LauncherError(
                    f"{installed.model} has abliterated=true but neither "
                    "'abliterated-lora' nor 'abliterated-steering' is configured",
                    serve_record.MODEL,
                )
            if abl_lora is not None:
                served.lora = str(abl_lora)
            if abl_steering is not None:
                served.steering_vector = str(abl_steering)
                served.steering_scale = active_overrides.abliterated_scale_for(installed.model)
        served.edge0_draft = per_model.get("edge0_draft", args.global_edge0_draft)
        first = installed.model == args.model
        if not first:
            # Neither a local component nor a pack-specific option applies to
            # an unrelated model just because it was given for the first one.
            served.draft_model = served.draft_revision = None
            served.mmproj = None
            if not (installed.abliterated and active_overrides.abliterated_lora_for(installed.model) is not None):
                served.lora = None
            if (
                served.edge0_draft == "mtp"
                and "edge0_draft" not in per_model
                and installed.edge0_draft is None
                and not (
                    installed.local_source
                    and (link.name == edge0.SKELETON or (link / edge0.SKELETON).is_file())
                )
            ):
                served.edge0_draft = "dflash2"
        change_draft = installed.edge0_draft and served.edge0_draft != installed.edge0_draft
        if installed.local_source or (first and args.model_dir and change_draft):
            if first:
                served.mmproj = args.global_mmproj
            for prep_dest in ("draft_model", "mmproj", "lora", "language_only"):
                if prep_dest in per_model:
                    setattr(served, prep_dest, copy.copy(per_model[prep_dest]))
            if installed.local_source:
                served.model_dir = installed.link
            target_root = active_overrides.models_dir_for(installed.model) or getattr(
                args, "models_dir", None
            ) or paths.MODELS
            with contextlib.ExitStack() as locks:
                link = launcher._prepare_local_model(
                    served, locks, models_root=target_root
                )
        elif change_draft:
            # The requested mode has no installation here yet. Reuse the Hub
            # cache and its offline rules rather than relabelling an assembly.
            selection = model_artifacts.Selection.of(
                link.parent.parent,
                installed.model,
                revision=args.revision if first else None,
                language_only=installed.language_only,
                draft_model=served.draft_model,
                draft_revision=served.draft_revision,
                edge0_draft=served.edge0_draft,
            )
            launcher._install_selection(selection)
            link = selection.link
            if served.lora:
                with contextlib.ExitStack() as locks:
                    link = launcher._prepare_local_model(
                        served, locks, installed=link, models_root=selection.models_root
                    )
        family = _model_family(link)
        _adapt_served_args(
            served,
            installed,
            families_by_name.get(family) if family else None,
            active_overrides,
            family_name=family,
        )
        command, environment = launcher._server(served, link, record)
        if family == families.PADDLEOCR_VL:
            # The server also reads thinking options directly from its environment.
            for flag in serve_options.PADDLEOCR_OPTIONS:
                if key := _OPTION_BY_FLAG[flag].environment:
                    environment.pop(key, None)
        if getattr(served, "persistent_cache", False) and cache_slots is not None:
            slots = cache_slots(installed)
            if slots > 1:
                command.extend(("--cache-model-slots", str(slots)))
        # The server stops once the router has ended, a crash too.
        environment["SPLASH_APP_PID"] = str(os.getpid())
        return subprocess.Popen(command, env=environment, cwd=paths.ROOT)

    return spawn


def _watch(pid):
    """Stop the router once process `pid` (the app) has ended, as the server
    stops with it."""
    if not hasattr(select, "kqueue"):
        return

    def watch():
        queue = select.kqueue()
        exited = select.kevent(
            pid,
            filter=select.KQ_FILTER_PROC,
            flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
            fflags=select.KQ_NOTE_EXIT,
        )
        queue.control([exited], 1, None)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=watch, name="stop-with-app", daemon=True).start()


class _Stop(Exception):
    pass


def _stop(*_):
    # One stop: a second signal, as a stopping app's and the watch's, waits
    # for the first's cleanup rather than breaking it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise _Stop


def route(args, first_link, record, *, spawn=None, catalog=None):
    """Serve `args.host`:`args.port` for every installed model, starting
    with `args.model` from `first_link`. Returns the exit status."""
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, _stop)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGINT, signal.SIGTERM))
    if app := os.environ.get("SPLASH_APP_PID"):
        _watch(int(app))
    from . import assembly

    models_root = paths.MODELS
    config_path = getattr(args, "switch_config", None)
    extra_dirs = (
        (args.models_dir,) if getattr(args, "models_dir", None) is not None else ()
    )
    overrides = ModelOverrides.load(
        args.model,
        getattr(args, "served_model_name", ()),
        config_path=config_path,
        cli_options=getattr(args, "model_option", ()),
        extra_models_dirs=extra_dirs,
    )
    for root in (models_root, *overrides.models_dirs):
        assembly.relink(root)
    reload_lock = threading.Lock()
    config_state = {"stamp": None, "raw": None}
    if config_path is not None:
        try:
            st = Path(config_path).stat()
            config_state["stamp"] = (st.st_mtime_ns, st.st_size)
            config_state["raw"] = Path(config_path).read_bytes()
        except OSError:
            pass

    def reload_overrides():
        if config_path is None:
            return None
        with reload_lock:
            try:
                path = Path(config_path)
                st = path.stat()
                stamp = (st.st_mtime_ns, st.st_size)
                if stamp == config_state["stamp"]:
                    return None
                raw = path.read_bytes()
                if raw == config_state["raw"]:
                    config_state["stamp"] = stamp
                    return None
                updated = ModelOverrides.load(
                    args.model,
                    getattr(args, "served_model_name", ()),
                    config_path=path,
                    cli_options=getattr(args, "model_option", ()),
                    extra_models_dirs=extra_dirs,
                )
            except (OSError, ValueError) as error:
                config_state["stamp"] = (
                    (st.st_mtime_ns, st.st_size) if "st" in locals() else None
                )
                diagnostics.print_status(
                    f"Warning · cannot reload {config_path}: {error}; keeping previous config",
                    error=True,
                )
                return None
            for root in updated.models_dirs:
                assembly.relink(root)
            config_state["stamp"] = stamp
            config_state["raw"] = raw
            diagnostics.print_status(f"Config reloaded · {path}")
            return updated

    def current_overrides():
        return models.overrides if models is not None else overrides

    def every():
        if getattr(args, "switch_models", True) is False:
            return [first]
        active = current_overrides()
        scan_roots = (models_root, *active.models_dirs)
        found = (
            installed_models_in(
                scan_roots,
                preferred_roots=active.per_model_models_dir,
                local_models=active.per_model_local_dir,
                options=active.options,
                edge0_draft=args.global_edge0_draft,
            )
            if catalog is None
            else catalog()
        )
        # The first model, as `splash serve` was given it, stays one a
        # request may name: model files on this Mac have no link of their own.
        if not first.edge0_draft:
            if not any(item.model == first.model for item in found):
                found = [first, *found]
            return found
        desired = active.for_model(first.model).get("edge0_draft", args.global_edge0_draft)
        keep_source = args.model_dir or args.revision or args.draft_model or args.lora
        for index, item in enumerate(found):
            if item.model != first.model:
                continue
            if (
                active.local_dir_for(first.model) == overrides.local_dir_for(first.model)
                and active.models_dir_for(first.model) == overrides.models_dir_for(first.model)
                and active.for_model(first.model).get("mmproj") == overrides.for_model(first.model).get("mmproj")
                and (first.edge0_draft == desired or keep_source)
            ):
                found[index] = first
            return found
        return [first, *found]

    first_link = Path(first_link)
    mode = None
    if (first_link / "target" / edge0.MANIFEST).is_file():
        mode = "mtp" if (first_link / "draft/dense.txt").is_file() else "dflash2"
    first = Installed(args.model, first_link, bool(args.language_only), edge0_draft=mode)
    runtime = paths.RUNTIME
    family_report = {} if spawn is not None else _family_report()
    models = None

    def cache_slots(installed):
        seen = (models.served if models is not None else set()) | {installed.model}
        installed_count = max(len(seen), len(every()))
        if installed_count < 2:
            return 1
        return min(installed_count, max(2, len(seen)))

    models = Models(
        spawn
        or _spawner(
            args,
            cache_slots=cache_slots,
            overrides=overrides,
            get_overrides=current_overrides,
            family_report=family_report,
        ),
        every,
        runtime / f"serve-{args.port}-model.sock",
        runtime / f"serve-{args.port}-model.json",
        record,
        max_context=getattr(args, "max_context", None),
        overrides=overrides,
        announce_served_name=getattr(args, "announce_served_name", False),
        family_report=family_report,
        default_model=first,
        reload_overrides=reload_overrides if config_path is not None else None,
    )
    server = None
    lazy = bool(getattr(args, "lazy_load", False))
    try:
        server = RouterServer((args.host, args.port), models)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        if lazy:
            serve_record.ready(record)
            mode = (
                "Switching models lazily on first request"
                if getattr(args, "switch_models", False)
                else f"Lazy-loading {first.model} on first request"
            )
            diagnostics.print_line(f"{mode} · http://{args.host}:{args.port}")
        else:
            try:
                models.start(first)
            except SwitchFailed as error:
                serve_record.failed(record, error.failure)
                diagnostics.print_line(f"Error · {error}", error=True)
                return 1
            diagnostics.print_line(
                f"Switching models on request · http://{args.host}:{args.port}"
            )
        while True:
            time.sleep(1)
            if models.failure is not None:
                serve_record.failed(record, models.failure)
                diagnostics.print_line(
                    f"Error · {models.failure['message']}", error=True
                )
                return 1
            if models.loaded is not None and models.exited() and models.target is None:
                # Its server stopped serving: the router does too, as the
                # server would have.
                record_failure = _read_record(models.record) or {}
                failure = record_failure.get("failure") or serve_record.failure(
                    serve_record.STOPPED, f"{models.loaded.model} stopped serving"
                )
                serve_record.failed(record, failure)
                diagnostics.print_line(f"Error · {failure['message']}", error=True)
                return 1
    except _Stop:
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if server is not None:
            server.shutdown()
            server.server_close()
        models.close()


def main(argv=None):
    """Run as `splash serve --switch-models` executes it: the serve command
    line, the first model's prepared directory in SPLASH_ROUTER_MODEL_DIR."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = launcher.parse_args(argv)
    first_link = os.environ.pop("SPLASH_ROUTER_MODEL_DIR")
    return route(args, first_link, launcher._serve_record(args.port))


if __name__ == "__main__":
    raise SystemExit(main())
