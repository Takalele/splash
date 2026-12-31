import http.client
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from install import models as model_artifacts
from install import router

# A server of one model, as `splash serve` behind the router runs one: it
# listens on the socket, says ready in its record, names its model in every
# answer, and stops on SIGINT. A model named fail/... records a failed start.
FAKE_SERVER = r"""
import json, os, signal, socket, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer

model, path, record = sys.argv[1:4]

def write(phase, **more):
    Path = record + ".tmp"
    with open(Path, "w") as file:
        json.dump({"pid": os.getpid(), "phase": phase, **more}, file)
    os.replace(Path, record)

write("loading")
if model.startswith("fail/"):
    write("failed", failure={"kind": "model", "message": "cannot load " + model})
    sys.exit(1)

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def answer(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Authorization") == "Bearer wrong":
            return self.answer(401, {"error": "unauthorized"})
        if self.path == "/v1/models":
            return self.answer(200, {"object": "list", "data": [
                {"id": model, "object": "model", "context_length": 4096}]})
        if self.path == "/status":
            return self.answer(200, {"model": model})
        self.answer(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body.get("slow"):
            time.sleep(body["slow"])
        if self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for index in range(3):
                self.wfile.write(f"data: {index}\n\n".encode())
                self.wfile.flush()
            return
        self.answer(200, {"served_by": model, "asked": body.get("model"),
                          "host": self.headers.get("Host")})

class Server(HTTPServer):
    address_family = socket.AF_UNIX

    def server_bind(self):
        self.socket.bind(self.server_address)

    def get_request(self):
        connection, _ = self.socket.accept()
        return connection, ("unix", 0)

server = Server(path, Handler)
signal.signal(signal.SIGINT, lambda *_: os._exit(0))
write("warming", warmup={"steps_done": 1, "steps": 2})
write("ready")
server.serve_forever()
"""


class Fakes:
    """Model servers the router starts, each counted as it starts."""

    def __init__(self):
        self.started = []
        # Models whose next starts fail, as a model that no longer fits does.
        self.broken = set()
        self.lock = threading.Lock()

    def spawn(self, installed, socket_path, record):
        with self.lock:
            self.started.append(installed.model)
            broken = installed.model in self.broken
        return subprocess.Popen(
            [
                sys.executable,
                "-c",
                FAKE_SERVER,
                f"fail/{installed.model}" if broken else installed.model,
                socket_path,
                str(record),
            ]
        )


def installed(*names):
    return [router.Installed(name, Path("/models") / name) for name in names]


class RouterTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.catalog = installed("a/one", "b/two", "fail/three")
        self.fakes = Fakes()
        self.own_record = self.directory / "serve.json"
        self.models = router.Models(
            self.fakes.spawn,
            lambda: self.catalog,
            self.directory / "model.sock",
            self.directory / "model.json",
            self.own_record,
        )
        self.addCleanup(self.models.close)
        self.models.start(self.catalog[0])
        self.server = router.RouterServer(("127.0.0.1", 0), self.models)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_address[1], timeout=30
        )
        data = None if body is None else json.dumps(body).encode()
        connection.request(
            method,
            path,
            body=data,
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        response = connection.getresponse()
        raw = response.read()
        connection.close()
        return response.status, raw

    def post(self, body, path="/v1/chat/completions"):
        status, raw = self.request("POST", path, body)
        return status, json.loads(raw)

    def test_lists_every_installed_model_the_loaded_one_first(self):
        status, raw = self.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        listed = json.loads(raw)
        self.assertEqual(
            [(item["id"], item["loaded"]) for item in listed["data"]],
            [("a/one", True), ("b/two", False), ("fail/three", False)],
        )
        # The loaded server's own entry, as it gives it.
        self.assertEqual(listed["data"][0]["context_length"], 4096)
        self.assertEqual(
            [item["name"] for item in listed["models"]],
            ["a/one", "b/two", "fail/three"],
        )
        status, raw = self.request("GET", "/v1/models/b/two")
        self.assertEqual((status, json.loads(raw)["loaded"]), (200, False))
        status, _ = self.request("GET", "/v1/models/c/none")
        self.assertEqual(status, 404)

    def test_unloaded_models_report_context_length_and_max_model_len(self):
        # 1. Observed context from a previously loaded model is remembered after switching away.
        status, raw = self.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(self.post({"model": "b/two"})[0], 200)
        listed = json.loads(self.request("GET", "/v1/models")[1])["data"]
        by_id = {item["id"]: item for item in listed}
        self.assertEqual(by_id["a/one"]["loaded"], False)
        self.assertEqual(by_id["a/one"]["context_length"], 4096)
        self.assertEqual(by_id["a/one"]["max_model_len"], 4096)

        # 2. Explicit --max-context applies to unloaded models before they have run.
        self.models.max_context = 524288
        listed = json.loads(self.request("GET", "/v1/models")[1])["data"]
        by_id = {item["id"]: item for item in listed}
        self.assertEqual(by_id["fail/three"]["context_length"], 524288)
        self.assertEqual(by_id["fail/three"]["max_model_len"], 524288)
        # Observed context for a/one still takes precedence over --max-context.
        self.assertEqual(by_id["a/one"]["context_length"], 4096)

        # 3. With auto (--max-context None), fall back to config.json on disk.
        self.models.max_context = None
        model_dir = self.directory / "cfg-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps({"text_config": {"max_position_embeddings": 262144}})
        )
        self.catalog.append(router.Installed("c/config", model_dir))
        listed = json.loads(self.request("GET", "/v1/models")[1])["data"]
        by_id = {item["id"]: item for item in listed}
        self.assertEqual(by_id["c/config"]["context_length"], 262144)
        self.assertEqual(by_id["c/config"]["max_model_len"], 262144)

    def test_unloaded_local_ocr_reports_the_effective_context_before_preparation(self):
        folder = self.directory / "ocr"
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({
            "model_type": "paddleocr_vl", "max_position_embeddings": 131072,
        }))
        installed = router.Installed("local/ocr", folder, local_source=True)
        self.assertEqual(self.models.context_for(installed), 8192)
        self.models.max_context = 16384
        self.assertEqual(self.models.context_for(installed), 16384)
        self.models.max_context = 524288
        self.assertEqual(self.models.context_for(installed), 131072)

    def test_scoped_aliases_list_and_route_to_their_model(self):
        self.models.aliases = router.ModelAliases.parse(
            ["alias-one", "alias-two=b/two"], "a/one"
        )
        # /v1/models lists unloaded alias-two with root b/two and resolves GET /v1/models/alias-two.
        listed = json.loads(self.request("GET", "/v1/models")[1])["data"]
        by_id = {item["id"]: item for item in listed}
        self.assertEqual(by_id["alias-two"]["loaded"], False)
        self.assertEqual(by_id["alias-two"]["root"], "b/two")
        status, raw = self.request("GET", "/v1/models/alias-two")
        self.assertEqual((status, json.loads(raw)["id"]), (200, "alias-two"))

        # Requesting alias-two switches to b/two; requesting alias-one switches back to a/one.
        status, answer = self.post({"model": "alias-two"})
        self.assertEqual((status, answer["served_by"]), (200, "b/two"))
        status, answer = self.post({"model": "alias-one"})
        self.assertEqual((status, answer["served_by"]), (200, "a/one"))
        self.assertEqual(self.fakes.started, ["a/one", "b/two", "a/one"])

    def test_a_listing_the_loaded_server_refuses_is_refused(self):
        status, _ = self.request(
            "GET", "/v1/models", headers={"Authorization": "Bearer wrong"}
        )
        self.assertEqual(status, 401)

    def test_a_request_for_another_installed_model_switches_to_it(self):
        self.assertEqual(self.post({"model": "a/one"})[1]["served_by"], "a/one")
        self.assertEqual(self.post({})[1]["served_by"], "a/one")
        status, answer = self.post({"model": "b/two"})
        self.assertEqual((status, answer["served_by"]), (200, "b/two"))
        # Requests naming none go on to the model loaded now.
        self.assertEqual(self.post({})[1]["served_by"], "b/two")
        self.assertEqual(self.fakes.started, ["a/one", "b/two"])
        listed = json.loads(self.request("GET", "/v1/models")[1])["data"]
        self.assertEqual(listed[0]["id"], "b/two")
        self.assertEqual(
            json.loads(self.request("GET", "/status")[1]), {"model": "b/two"}
        )
        # The router's record says ready again once the switch ended.
        self.assertEqual(json.loads(self.own_record.read_text())["phase"], "ready")

    def test_a_name_no_installed_model_has_goes_to_the_loaded_server(self):
        status, answer = self.post({"model": "gpt-4o"})
        self.assertEqual((status, answer["served_by"]), (200, "a/one"))
        self.assertEqual(self.fakes.started, ["a/one"])

    def test_a_switch_waits_for_the_requests_in_flight(self):
        results = {}

        def slow():
            results["slow"] = self.post({"slow": 1.0})[1]["served_by"]

        thread = threading.Thread(target=slow)
        thread.start()
        time.sleep(0.3)
        self.assertEqual(self.post({"model": "b/two"})[1]["served_by"], "b/two")
        thread.join()
        self.assertEqual(results["slow"], "a/one")

    def test_concurrent_requests_for_one_model_switch_once(self):
        answers = []

        def ask():
            answers.append(self.post({"model": "b/two"})[1]["served_by"])

        threads = [threading.Thread(target=ask) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(answers, ["b/two"] * 4)
        self.assertEqual(self.fakes.started, ["a/one", "b/two"])

    def test_a_failed_switch_says_why_and_starts_the_model_before_again(self):
        status, answer = self.post({"model": "fail/three"})
        self.assertEqual(status, 503)
        self.assertIn("cannot load fail/three", answer["error"]["message"])
        self.assertEqual(self.post({})[1]["served_by"], "a/one")
        self.assertEqual(self.fakes.started, ["a/one", "fail/three", "a/one"])

    def test_a_switch_whose_model_before_fails_too_stops_serving(self):
        self.fakes.broken.add("a/one")
        status, answer = self.post({"model": "fail/three"})
        self.assertEqual(status, 503)
        self.assertIn("cannot load fail/three", answer["error"]["message"])
        self.assertEqual(self.fakes.started, ["a/one", "fail/three", "a/one"])
        # The router no longer says it loads: its failure is the second start's.
        self.assertTrue(self.models.closed)
        self.assertIn("cannot load fail/a/one", self.models.failure["message"])
        status, answer = self.post({})
        self.assertEqual(status, 503)
        self.assertEqual(self.fakes.started, ["a/one", "fail/three", "a/one"])

    def test_a_stream_passes_through_as_it_comes(self):
        status, raw = self.request("POST", "/stream", {})
        self.assertEqual(status, 200)
        self.assertEqual(raw, b"data: 0\n\ndata: 1\n\ndata: 2\n\n")

    def test_a_loopback_host_reaches_the_server_as_it_is(self):
        port = self.server.server_address[1]
        self.assertEqual(self.post({})[1]["host"], f"127.0.0.1:{port}")


class RouteTest(unittest.TestCase):
    def test_route_ends_with_the_failure_once_no_model_starts(self):
        import argparse
        import signal
        import socket

        from install import paths

        handlers = {n: signal.getsignal(n) for n in (signal.SIGINT, signal.SIGTERM)}
        self.addCleanup(lambda: [signal.signal(n, h) for n, h in handlers.items()])
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        fakes = Fakes()
        catalog = installed("a/one", "fail/three")
        with tempfile.TemporaryDirectory() as directory:
            runtime = Path(directory)
            record = runtime / "serve.json"
            args = argparse.Namespace(
                model="a/one", language_only=False, host="127.0.0.1", port=port
            )
            answers = []

            def client():
                deadline = time.monotonic() + 20
                while (
                    not record.exists()
                    or json.loads(record.read_text())["phase"] != "ready"
                ):
                    if time.monotonic() > deadline:
                        return
                    time.sleep(0.05)
                fakes.broken.add("a/one")
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                connection.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({"model": "fail/three"}),
                    headers={"Content-Type": "application/json"},
                )
                answers.append(connection.getresponse().status)

            thread = threading.Thread(target=client)
            thread.start()
            with mock.patch.object(paths, "RUNTIME", runtime):
                status = router.route(
                    args,
                    "/models/a/one",
                    record,
                    spawn=fakes.spawn,
                    catalog=lambda: catalog,
                )
            thread.join()
            written = json.loads(record.read_text())
        self.assertEqual(status, 1)
        self.assertEqual(answers, [503])
        self.assertEqual(written["phase"], "failed")
        self.assertIn("cannot load fail/a/one", written["failure"]["message"])


class InstalledModelsTest(unittest.TestCase):
    def test_lists_the_installations_a_server_can_start(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "models"
            weights = Path(directory) / "weights.gguf"
            weights.write_bytes(b"x")

            def install(link, model, files, assemblies=root / ".resolved"):
                target = assemblies / f"{len(list(assemblies.glob('*')))}"
                target.mkdir(parents=True)
                (target / "model.json").write_text(
                    json.dumps({"model": model, "files": files})
                )
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(target)

            present = {"model.gguf": {"path": str(weights), "bytes": 1}}
            install(root / "owner" / "named:Q4", "owner/named:Q4", present)
            install(
                model_artifacts.selection_link(root, "owner/text", language_only=True),
                "owner/text",
                present,
            )
            install(
                root / "owner" / "gone",
                "owner/gone",
                {"model.gguf": {"path": str(Path(directory) / "missing"), "bytes": 1}},
            )
            # A link made by hand to an assembly outside .resolved, which a
            # server refuses to start (assembly.hold): not listed.
            install(
                root / "owner" / "by-hand",
                "owner/by-hand",
                present,
                assemblies=Path(directory) / "elsewhere",
            )
            found = router.installed_models(root)
        self.assertEqual(
            [(item.model, item.language_only) for item in found],
            [("owner/named:Q4", False), ("owner/text", True)],
        )

    def test_scans_multiple_models_dirs_and_prefers_per_model_root(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            default_root = base / "default-models"
            usb_root = base / "usb-models"
            local_gguf = base / "custom.gguf"
            weights = base / "weights.gguf"
            weights.write_bytes(b"x")
            local_gguf.write_bytes(b"y")

            def install(root, link_rel, model):
                assemblies = root / ".resolved"
                target = assemblies / f"{len(list(assemblies.glob('*')))}"
                target.mkdir(parents=True)
                (target / "model.json").write_text(
                    json.dumps(
                        {"model": model, "files": {"w.gguf": {"path": str(weights), "bytes": 1}}}
                    )
                )
                link = root / link_rel
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(target)
                return link

            default_a = install(default_root, "owner/shared:Q4", "owner/shared:Q4")
            usb_a = install(usb_root, "owner/shared:Q4", "owner/shared:Q4")
            usb_b = install(usb_root, "owner/on-usb:Q2", "owner/on-usb:Q2")

            found = router.installed_models_in(
                (default_root, usb_root, base / "missing-drive"),
                preferred_roots={"owner/shared:Q4": usb_root},
                local_models={"custom/local": local_gguf},
            )
            by_id = {item.model: item for item in found}
            self.assertEqual(set(by_id), {"owner/shared:Q4", "owner/on-usb:Q2", "custom/local"})
            self.assertEqual(by_id["owner/shared:Q4"].link, usb_a)
            self.assertNotEqual(by_id["owner/shared:Q4"].link, default_a)
            self.assertEqual(by_id["owner/on-usb:Q2"].link, usb_b)
            self.assertEqual((by_id["custom/local"].link, by_id["custom/local"].local_source), (local_gguf, True))

            # Config file models-dirs + per-model models-dir + CLI --model-option models-dir.
            config = base / "models.json"
            config.write_text(
                json.dumps(
                    {
                        "models-dirs": [str(usb_root)],
                        "models": {
                            "owner/on-usb:Q2": {
                                "served-model-name": "USB-Model",
                                "models-dir": str(usb_root),
                            },
                            "custom/local": {
                                "model-dir": str(local_gguf),
                            },
                        },
                    }
                )
            )
            overrides = router.ModelOverrides.load(
                "owner/shared:Q4",
                config_path=config,
                cli_options=[f"owner/shared:Q4:models-dir={usb_root}"],
            )
            self.assertIn(usb_root, overrides.models_dirs)
            self.assertEqual(overrides.models_dir_for("owner/on-usb:Q2"), usb_root)
            self.assertEqual(overrides.models_dir_for("owner/shared:Q4"), usb_root)
            self.assertEqual(overrides.local_dir_for("custom/local"), local_gguf)

            # The list command's router view uses those same roots, paths and aliases.
            with (
                mock.patch.object(router.paths, "MODELS", default_root),
                mock.patch("sys.stdout", io.StringIO()) as output,
            ):
                status = router.launcher.main(["list", "--switch-config", str(config), "--json"])
            self.assertEqual(status, 0)
            entries = {item["model"]: item for item in json.loads(output.getvalue())}
            self.assertEqual(entries["owner/on-usb:Q2"]["aliases"], ["USB-Model"])
            self.assertEqual(entries["custom/local"]["path"], str(local_gguf))


class LauncherTest(unittest.TestCase):
    def test_switch_models_runs_the_router_with_the_serve_command_line(self):
        from install import launcher

        argv = ["serve", "--model", "owner/repo", "--switch-models", "--port", "8123"]
        args = launcher.parse_args(argv)
        self.assertTrue(args.switch_models)
        with mock.patch.dict(os.environ, {}, clear=False):
            command, environment = launcher._router(args, Path("/prepared"))
        self.assertEqual(command[-len(argv) - 1 :], ["install.router", *argv])
        self.assertEqual(environment["SPLASH_ROUTER_MODEL_DIR"], "/prepared")
        routed = launcher.parse_args(command[command.index("install.router") + 1 :])
        self.assertEqual((routed.model, routed.port), ("owner/repo", 8123))

    def test_spawner_passes_cache_model_slots_for_persistent_cache(self):
        from install import launcher

        with_cache = launcher.parse_args(
            [
                "serve",
                "--model",
                "a/one",
                "--switch-models",
                "--persistent-cache",
                "--max-cache-disk",
                "16G",
            ]
        )
        without_cache = launcher.parse_args(
            ["serve", "--model", "a/one", "--switch-models"]
        )
        commands = []
        with mock.patch("subprocess.Popen", side_effect=lambda cmd, **_: commands.append(cmd)):
            spawn_two = router._spawner(with_cache, cache_slots=lambda _: 2)
            spawn_two(router.Installed("a/one", Path("/m/a")), "/tmp/s.sock", Path("/tmp/r.json"))
            spawn_one = router._spawner(with_cache, cache_slots=lambda _: 1)
            spawn_one(router.Installed("a/one", Path("/m/a")), "/tmp/s.sock", Path("/tmp/r.json"))
            spawn_off = router._spawner(without_cache, cache_slots=lambda _: 2)
            spawn_off(router.Installed("a/one", Path("/m/a")), "/tmp/s.sock", Path("/tmp/r.json"))
        self.assertEqual(commands[0][-2:], ["--cache-model-slots", "2"])
        self.assertNotIn("--cache-model-slots", commands[1])
        self.assertNotIn("--cache-model-slots", commands[2])

    def test_served_models_tracks_only_models_that_reached_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fakes = Fakes()
            catalog = installed("a/one", "b/two", "fail/three")
            models = router.Models(
                fakes.spawn,
                lambda: catalog,
                root / "model.sock",
                root / "model.json",
                root / "serve.json",
            )
            self.addCleanup(models.close)
            models.start(catalog[0])
            self.assertEqual(models.served, {"a/one"})
            models.acquire("b/two")
            models.release()
            self.assertEqual(models.served, {"a/one", "b/two"})
            with self.assertRaises(router.SwitchFailed):
                models.acquire("fail/three")
            self.assertEqual(models.served, {"a/one", "b/two"})

    def test_spawner_adapts_family_options_and_scopes_aliases(self):
        from install import launcher

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            qwen4 = root / "qwen4"
            bonsai = root / "bonsai"
            flint = root / "flint"
            for folder, family in (
                (qwen4, "Qwen4-35B-A3B"),
                (bonsai, "Qwen3.8-27B"),
                (flint, "Flint"),
            ):
                folder.mkdir()
                (folder / "model.json").write_text(json.dumps({"family": family}))

            family_report = {
                "Qwen4-35B-A3B": {
                    "kv_formats": ["int8", "bf16", "nvfp4"],
                    "unusable": ["--disable-ane"],
                    "max_context_tokens": 1048576,
                },
                "Qwen3.8-27B": {
                    "kv_formats": ["int8", "bf16"],
                    "unusable": ["--ple-memory", "--expert-memory", "--expert-cache-bias"],
                    "max_context_tokens": 1010000,
                },
                "Flint": {
                    "kv_formats": ["int8", "bf16"],
                    "unusable": ["--state-format", "--ple-memory"],
                    "max_context_tokens": 262144,
                },
            }
            args = launcher.parse_args(
                [
                    "serve",
                    "--model",
                    "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
                    "--served-model-name",
                    "Qwen4-35B-A3B",
                    "--served-model-name",
                    "Ternary-Bonsai-2.5-27B=prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0",
                    "--announce-served-name",
                    "--max-context",
                    "512K",
                    "--kv-format",
                    "nvfp4",
                    "--ple-memory",
                    "2G",
                    "--expert-cache-bias",
                    "0.3",
                    "--switch-models",
                ]
            )
            commands = []
            with mock.patch(
                "subprocess.Popen", side_effect=lambda cmd, **_: commands.append(cmd)
            ):
                spawn = router._spawner(args, family_report=family_report)
                spawn(
                    router.Installed("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M", qwen4),
                    "/tmp/s.sock",
                    Path("/tmp/r.json"),
                )
                spawn(
                    router.Installed(
                        "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0", bonsai
                    ),
                    "/tmp/s.sock",
                    Path("/tmp/r.json"),
                )
                spawn(
                    router.Installed("owner/Flint", flint),
                    "/tmp/s.sock",
                    Path("/tmp/r.json"),
                )
            # Qwen4 keeps nvfp4, ple-memory, 512K, and only its own alias.
            self.assertIn("--kv-format=nvfp4", commands[0])
            self.assertIn("--ple-memory=2147483648", commands[0])
            self.assertIn("--expert-cache-bias=0.3", commands[0])
            self.assertIn("--served-model-name=Qwen4-35B-A3B", commands[0])
            self.assertIn("--announce-served-name", commands[0])
            self.assertNotIn("--served-model-name=Ternary-Bonsai-2.5-27B", commands[0])

            # Bonsai drops nvfp4 (falls back to default int8) and --ple-memory, and gets only its alias.
            self.assertFalse(any(arg.startswith("--kv-format=") for arg in commands[1]))
            self.assertFalse(any(arg.startswith("--ple-memory=") for arg in commands[1]))
            self.assertFalse(any(arg.startswith("--expert-cache-bias=") for arg in commands[1]))
            self.assertIn("--served-model-name=Ternary-Bonsai-2.5-27B", commands[1])
            self.assertIn("--announce-served-name", commands[1])
            self.assertNotIn("--served-model-name=Qwen4-35B-A3B", commands[1])

            # Flint has no alias (drops --announce-served-name) and clamps --max-context to 262144.
            self.assertFalse(any(arg.startswith("--served-model-name=") for arg in commands[2]))
            self.assertNotIn("--announce-served-name", commands[2])
            self.assertIn("--max-context=262144", commands[2])
            self.assertIn("--expert-cache-bias=0.3", commands[2])

    def test_switch_config_and_cli_model_options_override_per_model(self):
        from install import launcher

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_file = root / "switch.json"
            config_file.write_text(
                json.dumps(
                    {
                        "models": {
                            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M": {
                                "served-model-name": "Qwen4-35B-A3B",
                                "announce-served-name": True,
                                "kv-format": "nvfp4",
                                "max-context": "512K",
                                "expert-cache-bias": 0.3,
                                "token-weights": "q8_0",
                                "expert-top-p": 0.8,
                                "expert-min-k": 4,
                                "loop-pass-top-k": 6,
                                "max-concurrent-requests": 8,
                            },
                            "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0": {
                                "served-model-name": "Ternary-Bonsai-2.5-27B",
                                "announce-served-name": True,
                                "kv-format": "int8",
                                "max-context": "256K",
                                "expert_cache_bias": 0.4,
                                "max-concurrent-requests": 4,
                                "sampling-default": {"temperature": 0.6},
                            },
                        }
                    }
                )
            )
            args = launcher.parse_args(
                [
                    "serve",
                    "--model",
                    "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
                    "--max-context",
                    "512K",
                    "--switch-models",
                    "--switch-config",
                    str(config_file),
                    "--expert-cache-bias",
                    "0.2",
                    # CLI --model-option overrides --switch-config (even using the alias!).
                    "--model-option",
                    "Ternary-Bonsai-2.5-27B:expert-cache-bias=0",
                    "--model-option",
                    "Ternary-Bonsai-2.5-27B:kv-format=bf16",
                    "--model-option",
                    "Ternary-Bonsai-2.5-27B:max-concurrent-requests=2",
                    "--model-option",
                    "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0:default-reasoning-effort=low",
                ]
            )
            commands = []
            with mock.patch(
                "subprocess.Popen", side_effect=lambda cmd, **_: commands.append(cmd)
            ):
                spawn = router._spawner(args)
                spawn(
                    router.Installed(
                        "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M", root / "qwen4"
                    ),
                    "/tmp/s.sock",
                    Path("/tmp/r.json"),
                )
                spawn(
                    router.Installed(
                        "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0", root / "bonsai"
                    ),
                    "/tmp/s.sock",
                    Path("/tmp/r.json"),
                )
            # Qwen4 gets its config file settings.
            for flag in (
                "--token-weights=q8_0",
                "--expert-top-p=0.8",
                "--expert-min-k=4",
                "--loop-pass-top-k=6",
            ):
                self.assertIn(flag, commands[0])
                self.assertNotIn(flag, commands[1])
            self.assertIn("--expert-cache-bias=0.3", commands[0])
            self.assertIn("--kv-format=nvfp4", commands[0])
            self.assertIn("--max-context=524288", commands[0])
            self.assertIn("--max-concurrent-requests=8", commands[0])
            self.assertIn("--served-model-name=Qwen4-35B-A3B", commands[0])
            self.assertIn("--announce-served-name", commands[0])
            # Bonsai gets config file values overridden by CLI --model-option.
            self.assertFalse(any(arg.startswith("--expert-cache-bias=") for arg in commands[1]))
            self.assertIn("--kv-format=bf16", commands[1])
            self.assertIn("--max-context=262144", commands[1])
            self.assertIn("--max-concurrent-requests=2", commands[1])
            self.assertIn("--default-reasoning-effort=low", commands[1])
            self.assertIn("--sampling-default=temperature=0.6", commands[1])
            self.assertIn("--served-model-name=Ternary-Bonsai-2.5-27B", commands[1])
            self.assertIn("--announce-served-name", commands[1])

            # Models.context_for immediately reflects each unloaded model's configured max-context.
            overrides = router.ModelOverrides.load(
                args.model,
                args.served_model_name,
                config_path=args.switch_config,
                cli_options=args.model_option,
            )
            models = router.Models(
                lambda *_: None,
                lambda: [],
                root / "m.sock",
                root / "m.json",
                root / "own.json",
                max_context=args.max_context,
                overrides=overrides,
            )
            self.assertEqual(
                models.context_for(
                    router.Installed("prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0", root / "bonsai")
                ),
                262144,
            )

    def test_switch_config_and_model_option_validation_errors(self):
        from install import launcher

        for bad in (
            ["serve", "--model", "a/one", "--model-option", "a/one:kv-format=bf16"],
            [
                "serve",
                "--model",
                "a/one",
                "--switch-models",
                "--model-option",
                "a/one:host=0.0.0.0",
            ],
            [
                "serve",
                "--model",
                "a/one",
                "--switch-models",
                "--model-option",
                "a/one:not-a-real-flag=1",
            ],
            [
                "serve",
                "--model",
                "a/one",
                "--switch-models",
                "--model-option",
                "a/one:max-concurrent-requests=99",
            ],
            ["serve", "--model", "a/one", "--switch-models", "--model-option", "a/one:expert-cache-bias=nan"],
        ):
            with self.subTest(argv=bad), self.assertRaises(launcher.ArgumentRefusal):
                launcher.parse_args(bad)

    def test_spawn_adapts_resident_nemochonk_options(self):
        from install import launcher

        args = launcher.parse_args(
            [
                "serve",
                "--model",
                "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
                "--switch-models",
                "--kv-format",
                "nvfp4",
                "--max-concurrent-requests",
                "8",
                "--persistent-cache",
                "--cache-dir",
                "/tmp/splash-cache",
                "--max-cache-disk",
                "128G",
                "--expert-cache-bias",
                "0.3",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nemo = root / "nemochonk"
            nemo.mkdir()
            (nemo / "model.json").write_text(
                json.dumps({"family": "NemoChonk-Nano-95B-A7B-Resident"}), encoding="utf-8"
            )
            commands = []

            def fake_popen(command, **_kwargs):
                commands.append(list(command))
                return mock.Mock()

            spawn = router._spawner(args, cache_slots=lambda _installed: 2)
            with mock.patch("subprocess.Popen", side_effect=fake_popen):
                spawn(
                    router.Installed("NemoChonk-oQ3h", nemo),
                    "/tmp/s.sock",
                    Path("/tmp/r.json"),
                )
            cmd = commands[0]
            # Inherited nvfp4 adapts to int8 (default), so serve_argv omits --kv-format.
            self.assertFalse(any(a.startswith("--kv-format") for a in cmd))
            self.assertIn("--max-cache-disk=0", cmd)
            self.assertFalse(any(a.startswith("--expert-cache-bias=") for a in cmd))
            # 4 is the default --max-concurrent-requests, so serve_argv omits it.
            self.assertFalse(any(a.startswith("--max-concurrent-requests") for a in cmd))
            self.assertNotIn("--persistent-cache", cmd)
            self.assertFalse(any(a.startswith("--cache-dir") for a in cmd))
            self.assertNotIn("--cache-model-slots", cmd)

            # Explicit q4_gs32_zpf16 and expert-memory overrides are preserved for NemoChonk.
            commands.clear()
            overrides = router.ModelOverrides.load(
                args.model,
                (),
                cli_options=(
                    "NemoChonk-oQ3h:kv-format=q4_gs32_zpf16",
                    "NemoChonk-oQ3h:expert-memory=8G",
                ),
            )
            spawn_q4 = router._spawner(
                args, cache_slots=lambda _installed: 2, overrides=overrides
            )
            with mock.patch("subprocess.Popen", side_effect=fake_popen):
                spawn_q4(
                    router.Installed("NemoChonk-oQ3h", nemo),
                    "/tmp/s.sock",
                    Path("/tmp/r.json"),
                )
            cmd_q4 = commands[0]
            self.assertIn("--kv-format=q4_gs32_zpf16", cmd_q4)
            self.assertIn("--expert-memory=8589934592", cmd_q4)

    def test_switch_launcher_error_rolls_back(self):
        from install import launcher

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = router.Installed("a/one", root / "a")
            b = router.Installed("b/bad", root / "b")
            started = []

            def spawn(installed, socket_path, record_path):
                if installed.model == "b/bad":
                    raise launcher.LauncherError("unsupported checkpoint format")
                started.append(installed.model)
                proc = mock.Mock()
                proc.pid = 100 + len(started)
                proc.poll.return_value = None
                Path(record_path).write_text(
                    json.dumps(
                        {
                            "pid": proc.pid,
                            "phase": "ready",
                            "model": installed.model,
                            "endpoint": f"unix:{socket_path}",
                            "max_context_tokens": 65536,
                        }
                    ),
                    encoding="utf-8",
                )
                return proc

            models = router.Models(
                spawn,
                lambda: [a, b],
                root / "m.sock",
                root / "m.json",
                root / "own.json",
            )
            models.start(a)
            self.assertEqual(started, ["a/one"])
            with self.assertRaises(router.SwitchFailed) as caught:
                models.acquire("b/bad")
            self.assertIn("unsupported checkpoint format", str(caught.exception))
            # Rolled back cleanly to a/one instead of crashing the request handler.
            self.assertEqual(started, ["a/one", "a/one"])
            self.assertEqual(models.loaded, a)
            models.close()

    def test_send_ignores_broken_pipe_after_client_disconnect(self):
        handler = router.RouterHandler.__new__(router.RouterHandler)
        handler.command = "POST"
        handler.send_response = mock.Mock()
        handler.send_header = mock.Mock()
        handler.end_headers = mock.Mock(side_effect=BrokenPipeError("Broken pipe"))
        handler.wfile = mock.Mock()
        # Must swallow client disconnect errors without raising.
        handler._error(503, "cannot load model", "model_load_failed")
        handler.wfile.write.assert_not_called()

    def test_hot_reload_updates_aliases_and_restarts_changed_active_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = router.Installed("a/one", root / "a")
            b = router.Installed("b/two", root / "b")
            cfg = root / "models.json"
            cfg.write_text(
                json.dumps(
                    {
                        "models": {
                            "a/one": {"served-model-name": "One", "decode-gap": 500},
                            "b/two": {"served-model-name": "Two", "decode-gap": 500},
                        }
                    }
                ),
                encoding="utf-8",
            )
            current = [router.ModelOverrides.load("a/one", (), config_path=cfg)]
            last_raw = [cfg.read_bytes()]

            def reload_cb():
                raw = cfg.read_bytes()
                if raw == last_raw[0]:
                    return None
                try:
                    updated = router.ModelOverrides.load("a/one", (), config_path=cfg)
                except ValueError:
                    return None
                last_raw[0] = raw
                current[0] = updated
                return updated

            launches = []

            def spawn(installed, socket_path, record_path):
                launches.append(
                    (
                        installed.model,
                        dict(current[0].for_model(installed.model)),
                    )
                )
                proc = mock.Mock()
                proc.pid = 200 + len(launches)
                proc.poll.return_value = None
                Path(record_path).write_text(
                    json.dumps(
                        {
                            "pid": proc.pid,
                            "phase": "ready",
                            "model": installed.model,
                            "endpoint": f"unix:{socket_path}",
                            "max_context_tokens": 65536,
                        }
                    ),
                    encoding="utf-8",
                )
                return proc

            models = router.Models(
                spawn,
                lambda: [a, b],
                root / "m.sock",
                root / "m.json",
                root / "own.json",
                overrides=current[0],
                reload_overrides=reload_cb,
            )
            models.start(a)
            self.assertEqual(len(launches), 1)
            self.assertEqual(launches[-1][1]["decode_gap"], 500)

            # 1. Editing only b/two must NOT restart active a/one.
            cfg.write_text(
                json.dumps(
                    {
                        "models": {
                            "a/one": {"served-model-name": "One", "decode-gap": 500},
                            "b/two": {
                                "served-model-name": "TwoNew",
                                "decode-gap": 5000,
                                "cache-preserving-reasoning": True,
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            models.acquire("One")
            models.release()
            self.assertEqual(len(launches), 1)
            self.assertEqual(models.find("TwoNew"), b)

            # 2. Invalid JSON keeps previous config without crashing.
            cfg.write_text("{broken json", encoding="utf-8")
            models.acquire("One")
            models.release()
            self.assertEqual(len(launches), 1)

            # 3. Editing active a/one reloads it on the next request.
            cfg.write_text(
                json.dumps(
                    {
                        "models": {
                            "a/one": {
                                "served-model-name": "One",
                                "decode-gap": 5000,
                                "cache-preserving-reasoning": True,
                            },
                            "b/two": {"served-model-name": "TwoNew", "decode-gap": 5000},
                        }
                    }
                ),
                encoding="utf-8",
            )
            models.acquire("One")
            models.release()
            self.assertEqual(len(launches), 2)
            self.assertEqual(launches[-1][0], "a/one")
            self.assertEqual(launches[-1][1]["decode_gap"], 5000)
            self.assertTrue(launches[-1][1]["cache_preserving_reasoning"])
            models.close()

    def test_lazy_failed_load_logs_and_resets_state(self):
        from io import StringIO
        from unittest import mock

        from install import launcher

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bad = router.Installed("bad/one", root / "bad")
            bad2 = router.Installed("bad/two", root / "bad2")
            good = router.Installed("good/three", root / "good")
            own_record = root / "own.json"
            launches = []

            def spawn(installed, socket_path, record_path):
                launches.append(installed.model)
                if installed.model.startswith("bad/"):
                    raise launcher.LauncherError(f"cannot prepare {installed.model}")
                proc = mock.Mock()
                proc.pid = 300 + len(launches)
                proc.poll.return_value = None
                Path(record_path).write_text(
                    json.dumps({"pid": proc.pid, "phase": "ready"}),
                    encoding="utf-8",
                )
                return proc

            models = router.Models(
                spawn,
                lambda: [bad, bad2, good],
                root / "m.sock",
                root / "m.json",
                own_record,
                default_model=good,
            )
            buf = StringIO()
            with mock.patch("sys.stderr", buf):
                with self.assertRaises(router.SwitchFailed):
                    models.acquire("bad/one")
                # Failed lazy load must log the error, clear loaded state, and not trap the router.
                self.assertIn("Failed to load bad/one", buf.getvalue())
                self.assertIsNone(models.loaded)
                self.assertFalse(models.ready)
                self.assertFalse(models.closed)
                self.assertEqual(json.loads(own_record.read_text())["phase"], "ready")
                # A second failing model must not try to fall back to the first failed model.
                with self.assertRaises(router.SwitchFailed):
                    models.acquire("bad/two")
                self.assertEqual(launches, ["bad/one", "bad/two"])
                self.assertFalse(models.closed)
                self.assertIsNone(models.loaded)
                # Loading a valid model afterwards succeeds cleanly.
                models.acquire("good/three")
                models.release()
                self.assertTrue(models.ready)
                self.assertEqual(models.loaded, good)
            models.close()

    def test_abliterated_variant_overrides_and_routing(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = root / "models.json"
            lora_dir = root / "abl-lora"
            lora_dir.mkdir()
            steer_file = root / "refusal.bin"
            steer_file.write_bytes(b"\x00" * 16)
            cfg.write_text(
                json.dumps(
                    {
                        "models": {
                            "owner/gguf": {
                                "served-model-name": "MyGGUF",
                                "abliterated": True,
                                "abliterated-lora": str(lora_dir),
                            },
                            "owner/oqh": {
                                "served-model-name": "MyOQH",
                                "abliterated": True,
                                "abliterated-steering": str(steer_file),
                                "abliterated-scale": 0.75,
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            overrides = router.ModelOverrides.load("owner/gguf", (), config_path=cfg)
            self.assertTrue(overrides.has_abliterated("owner/gguf"))
            self.assertTrue(overrides.has_abliterated("owner/oqh"))
            self.assertEqual(overrides.abliterated_lora_for("owner/gguf"), lora_dir)
            self.assertEqual(overrides.abliterated_steering_for("owner/oqh"), steer_file)
            self.assertAlmostEqual(overrides.abliterated_scale_for("owner/oqh"), 0.75)

            gguf = router.Installed("owner/gguf", root / "gguf")
            oqh = router.Installed("owner/oqh", root / "oqh")
            launches = []

            def spawn(installed, socket_path, record_path):
                launches.append((installed.model, installed.abliterated))
                proc = mock.Mock()
                proc.pid = 400 + len(launches)
                proc.poll.return_value = None
                Path(record_path).write_text(
                    json.dumps({"pid": proc.pid, "phase": "ready"}),
                    encoding="utf-8",
                )
                return proc

            models = router.Models(
                spawn,
                lambda: [gguf, oqh],
                root / "m.sock",
                root / "m.json",
                root / "own.json",
                overrides=overrides,
            )
            self.assertEqual(models.find("MyGGUF").abliterated, False)
            self.assertEqual(models.find("MyGGUF-abliterated").abliterated, True)
            self.assertEqual(models.find("MyOQH-abliterated").abliterated, True)
            # Switching between normal and -abliterated must restart with isolated state.
            models.acquire("MyGGUF")
            models.release()
            models.acquire("MyGGUF-abliterated")
            models.release()
            models.acquire("MyOQH-abliterated")
            models.release()
            self.assertEqual(
                launches,
                [
                    ("owner/gguf", False),
                    ("owner/gguf", True),
                    ("owner/oqh", True),
                ],
            )
            models.close()


if __name__ == "__main__":
    unittest.main()
