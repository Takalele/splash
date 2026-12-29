import io
import json
import os
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dev.tests.install.test_edge0 import mtp_pack
from dev.tests.installer_fixtures import (
    DENSE,
    DRAFT_COMMIT,
    GGML,
    MOE,
    cached_snapshot,
    draft_dir,
    fixture,
    mlx_target,
    paddleocr_target,
    tensor_table,
    vision_fixture,
    write_gguf,
    write_target,
)
from dev.tests.server_fixtures import (
    console_written,
    keep_stop_signals,
    server_arguments,
)
from install import assembly, hub, launcher, local, router
from server import server as api


class LocalServeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch.dict(os.environ))
        os.environ.pop("SPLASH_PORT", None)
        os.environ["HF_HUB_CACHE"] = str(self.root / "cache")
        # Pin records go to the home's Application Support: the test's.
        os.environ["HOME"] = str(self.root / "home")
        keep_stop_signals(self)
        self.enterContext(mock.patch.object(launcher, "RUNTIME_DIR", self.root / "run"))
        self.enterContext(
            mock.patch.object(launcher.paths, "MODELS", self.root / "models")
        )
        self.enterContext(mock.patch.object(launcher, "_check_port"))
        self.enterContext(mock.patch.object(launcher, "_version", return_value="test"))

    @staticmethod
    def prepared_towers():
        """The engine's vision-check refuses the fixtures' towers."""
        run = launcher._run_held
        helper = (
            "import runpy; from unittest import mock; from install import upstream; "
            "mock.patch.object(upstream, 'check_vision').start(); "
            "runpy.run_module('install.local', run_name='__main__', alter_sys=True)"
        )

        def run_held(command, **options):
            module = command.index("-m")
            return run(
                [*command[:module], "-c", helper, *command[module + 2 :]], **options
            )

        return mock.patch.object(launcher, "_run_held", run_held)

    def gguf(self):
        return write_target(
            self.root / "my model.gguf", fixture(native=True), tensor_table()
        )

    def serve(self, target, *options):
        with (
            # Hosted runners expose a virtual GPU; local preparation is real.
            mock.patch.object(launcher, "_ensure_runtime") as setup,
            mock.patch.object(
                launcher,
                "_ensure_installed",
                side_effect=AssertionError("Hub installation"),
            ),
            mock.patch.object(launcher.os, "execve") as execute,
        ):
            result = launcher.main(
                [
                    "serve",
                    "--model",
                    "local/my-model",
                    "--model-dir",
                    str(target),
                    *options,
                ]
            )
        setup.assert_called_once_with()
        return result, execute

    def test_desktop_prepares_the_same_local_selection_before_fetching_options(self):
        target = self.gguf()
        draft = draft_dir(self.root / "my draft", MOE)
        result = subprocess.run(
            [
                str(launcher.paths.PYTHON),
                "-I",
                "-B",
                "-u",
                str(launcher.ROOT / "install/local.py"),
                "--models",
                str(launcher.paths.MODELS),
                "--draft-model",
                str(draft),
                "--",
                str(target),
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=True,
        )
        selection = Path(result.stdout.strip())
        record = assembly.verify(selection, full=True)
        self.assertEqual(record["family"], MOE.name)
        self.assertIn("quantizable_weights", record)
        self.assertIn("reasoning", record)
        _, execute = self.serve(target, "--draft-model", str(draft))
        self.assertEqual(
            Path(server_arguments(execute.call_args.args[1])[0]), selection
        )

    def test_local_gguf_is_prepared_by_splash_python_and_served_without_the_hub(self):
        target = self.gguf()
        draft = draft_dir(self.root / "my draft", MOE)
        result, execute = self.serve(
            target, "--draft-model", str(draft), "--max-context", "8K"
        )
        self.assertIsNone(result)
        execute.assert_called_once()
        binary, command, environment = execute.call_args.args
        self.assertEqual(binary, str(launcher.paths.PYTHON))
        with mock.patch.dict(os.environ, environment):
            served = api.parse_args(server_arguments(command))
        self.assertEqual(served.model, "local/my-model")
        self.assertEqual(served.max_context, 8192)
        prepared = Path(server_arguments(command)[0])
        record = assembly.verify(prepared, full=True)
        self.assertEqual(record["sources"]["target"]["repo"], str(target))
        self.assertEqual(record["sources"]["draft"]["repo"], str(draft))
        self.assertEqual(record["vision_format"], "none")

    def test_switch_to_local_paddleocr_clears_inherited_text_options(self):
        target = paddleocr_target(self.root / "OCR checkpoint")
        config = self.root / "models.json"
        config.write_text(
            json.dumps(
                {
                    "models": {
                        "PaddlePaddle/PaddleOCR-VL-1.8": {
                            "model-dir": str(target),
                            "doc-layout": str(self.root / "Layout model"),
                            "max-concurrent-requests": 2,
                        }
                    }
                }
            )
        )
        os.environ["SPLASH_THINKING_TOKEN_BUDGET"] = "2048"
        args = launcher.parse_args(
            [
                "serve", "--model", "local/first", "--switch-models",
                "--switch-config", str(config), "--kv-format", "nvfp4",
                "--activations", "auto", "--weights", "auto", "--max-context", "512K",
                "--max-concurrent-requests", "8", "--reasoning-effort", "high",
                "--persistent-cache", "--cache-dir", str(self.root / "cache"),
                "--expert-memory", "1G", "--disable-ane",
            ]
        )
        overrides = router.ModelOverrides.load(args.model, config_path=config)
        (installed,) = router.installed_models_in([], local_models=overrides.per_model_local_dir)
        run = subprocess.Popen
        started = []

        def start(command, **options):
            if "server.server" in command:
                started.append((command, options["env"]))
                return
            return run(command, **options)

        spawn = router._spawner(
            args, overrides=overrides, family_report=router._family_report(),
            cache_slots=lambda _: 2,
        )
        with mock.patch.object(subprocess, "Popen", start):
            spawn(installed, "/tmp/model.sock", self.root / "record")
        ((command, environment),) = started
        self.assertNotIn("SPLASH_THINKING_TOKEN_BUDGET", environment)
        with mock.patch.dict(os.environ, environment, clear=True):
            served = api.parse_args(server_arguments(command))
        self.assertEqual(assembly.verify(Path(served.model_root))["family"], "PaddleOCR-VL-1.8")
        self.assertEqual(served.doc_layout, self.root / "Layout model")
        self.assertEqual(served.max_concurrent_requests, 2)
        self.assertEqual(served.max_context, 131072)
        self.assertEqual(served.kv_format, "bf16")
        self.assertEqual(served.activations, "bf16")
        self.assertEqual(served.weights, "original")
        self.assertIsNone(served.reasoning_effort)
        self.assertIsNone(served.thinking_token_budget)
        self.assertFalse(served.persistent_cache)
        self.assertIsNone(served.cache_dir)
        self.assertEqual(served.max_cache_disk, 0)
        self.assertNotIn("--cache-model-slots", command)
        self.assertNotIn("--disable-ane", command)
        self.assertFalse(any(arg.startswith("--expert-memory=") for arg in command))

    def test_router_caps_inherited_ocr_lanes_but_rejects_an_invalid_profile(self):
        model = "local/ocr"
        installed = router.Installed(model, self.root, local_source=True)
        args = launcher.parse_args(
            ["serve", "--model", model, "--max-concurrent-requests", "16"]
        )
        router._adapt_served_args(
            args, installed, None, router.ModelOverrides.load(model), "PaddleOCR-VL-1.8"
        )
        self.assertEqual(args.max_concurrent_requests, 8)
        overrides = router.ModelOverrides.load(
            model, cli_options=[f"{model}:max-concurrent-requests=9"]
        )
        with self.assertRaisesRegex(launcher.LauncherError, "between 1 and 8"):
            router._adapt_served_args(
                args, installed, None, overrides, "PaddleOCR-VL-1.8"
            )

    def test_switch_config_prepares_the_first_local_edge0_without_dflash(self):
        target = mtp_pack(self.root / "edge0", native=True)
        config = self.root / "switch.json"
        config.write_text(json.dumps({"local/my-model": {"edge0-draft": "mtp"}}))
        result, execute = self.serve(
            target, "--offline", "--switch-models", "--switch-config", str(config)
        )
        self.assertIsNone(result)
        prepared = Path(execute.call_args.args[2]["SPLASH_ROUTER_MODEL_DIR"])
        record = assembly.verify(prepared, full=True, edge0_draft="mtp")
        self.assertEqual(set(record["sources"]), {"target"})
        self.assertEqual(
            (prepared / "draft/experts.bin").readlink(), target / "mtp/experts.bin"
        )

    def test_switch_prepares_the_second_local_pack_with_its_own_draft_mode(self):
        target = mtp_pack(self.root / "edge0", native=True)
        args = launcher.parse_args(
            [
                "serve",
                "--model",
                "local/first",
                "--switch-models",
                "--model-option",
                f"local/second:model-dir={target}",
                "--model-option",
                "local/second:edge0-draft=mtp",
            ]
        )
        second = router.Installed("local/second", target, local_source=True)
        run = subprocess.Popen
        commands = []

        def start(command, **options):
            if "server.server" in command:
                commands.append(command)
                return
            return run(command, **options)

        with mock.patch.object(subprocess, "Popen", start):
            router._spawner(args)(second, "/tmp/model.sock", self.root / "record")
        (command,) = commands
        served = api.parse_args(server_arguments(command))
        self.assertEqual(served.edge0_draft, "mtp")
        prepared = Path(served.model_root)
        assembly.verify(prepared, full=True, edge0_draft="mtp")
        self.assertEqual(
            (prepared / "draft/dense.bin").readlink(), target / "mtp/dense.bin"
        )

    def test_switch_uses_each_local_models_projector(self):
        target = self.gguf()
        first, second = [
            write_gguf(self.root / f"{name} projector.gguf", vision_fixture(), [("v.patch_embd.weight", GGML["F32"])])
            for name in ("first", "second")
        ]
        config = self.root / "models.json"
        config.write_text(json.dumps({"models": {
            "local/my-model": {"model-dir": str(target), "mmproj": str(first)},
            "local/second": {"model-dir": str(target), "mmproj": str(second)},
        }}))
        options = ["--switch-models", "--switch-config", str(config)]
        draft = draft_dir(self.root / "draft", MOE)
        with self.prepared_towers():
            result, execute = self.serve(target, "--draft-model", str(draft), *options)
        self.assertIsNone(result)
        prepared = Path(execute.call_args.args[2]["SPLASH_ROUTER_MODEL_DIR"])
        self.assertEqual((prepared / assembly.GGUF_VISION).readlink(), first)
        args = launcher.parse_args(["serve", "--model", "local/my-model", *options])
        installed = router.Installed("local/second", target, local_source=True)
        with mock.patch.object(launcher, "_prepare_local_model", return_value=prepared) as prepare, \
             mock.patch.object(subprocess, "Popen"):
            router._spawner(args)(installed, "/tmp/model.sock", self.root / "record")
        self.assertEqual(Path(prepare.call_args.args[0].mmproj), second)

    def test_switch_projector_requires_absolute_path_and_local_model(self):
        with self.assertRaisesRegex(ValueError, "absolute"):
            router.ModelOverrides.load("local/first", cli_options=["local/first:mmproj=relative.gguf"])
        with self.assertRaisesRegex(ValueError, "requires model-dir"):
            router.ModelOverrides.load("local/first", cli_options=["local/second:mmproj=/tmp/vision.gguf"])

    def test_local_gguf_filename_symlink_and_projector_are_preserved(self):
        blob = self.gguf().rename(self.root / "blob-digest")
        target = self.root / "snapshot" / "named-model.gguf"
        target.parent.mkdir()
        target.symlink_to(blob)
        projector = write_gguf(
            self.root / "my projector.gguf",
            vision_fixture(),
            [("v.patch_embd.weight", GGML["F32"])],
        )
        draft = draft_dir(self.root / "draft", MOE)
        with (
            mock.patch("os.getcwd", return_value=str(self.root)),
            self.prepared_towers(),
        ):
            result, execute = self.serve(
                "snapshot/named-model.gguf",
                "--draft-model",
                str(draft),
                "--mmproj",
                "my projector.gguf",
            )
        self.assertIsNone(result)
        prepared = Path(server_arguments(execute.call_args.args[1])[0])
        record = assembly.verify(prepared, full=True)
        self.assertEqual(record["sources"]["target"]["repo"], str(target))
        self.assertEqual(record["vision_format"], "gguf")
        self.assertEqual((prepared / assembly.GGUF_VISION).readlink(), projector)

    def test_local_mlx_directory_and_language_only_are_forwarded(self):
        target = mlx_target(self.root / "MLX model", DENSE)
        draft = draft_dir(self.root / "draft", DENSE)
        result, execute = self.serve(
            target, "--draft-model", str(draft), "--language-only"
        )
        self.assertIsNone(result)
        record = assembly.verify(
            Path(server_arguments(execute.call_args.args[1])[0]), full=True
        )
        self.assertEqual(record["target_format"], "mlx-affine")
        self.assertEqual(record["vision_format"], "none")

    def test_local_gguf_directory_uses_the_cached_default_draft(self):
        target = self.gguf()
        cache = self.root / "cache"
        cached_snapshot(
            cache, MOE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, MOE)
        )
        refs = cache / hub.folder_name(MOE.draft_repo) / "refs"
        refs.mkdir(parents=True)
        (refs / "main").write_text(DRAFT_COMMIT)
        result, execute = self.serve(target.parent)
        self.assertIsNone(result)
        record = assembly.verify(
            Path(server_arguments(execute.call_args.args[1])[0]), full=True
        )
        self.assertEqual(
            record["sources"]["draft"],
            {"repo": MOE.draft_repo, "revision": DRAFT_COMMIT},
        )

    def test_conflicting_local_options_are_refused_before_setup(self):
        for options, reason in (
            (["--mmproj", "tower.gguf"], "--mmproj requires --model-dir"),
            (
                ["--model-dir", "model", "--revision", "main"],
                "--revision cannot be used with --model-dir",
            ),
            (
                ["--model-dir", "model", "--draft-revision", "main"],
                "--draft-revision cannot be used with --model-dir",
            ),
            (
                ["--model-dir", "model", "--draft-model", "owner/draft"],
                "--draft-model must be a local DFlash2 draft directory",
            ),
            (
                ["--model-dir", "model", "--mmproj", "tower.gguf", "--language-only"],
                "--mmproj cannot be used with --language-only",
            ),
        ):
            with (
                self.subTest(options=options),
                mock.patch.object(launcher, "_ensure_runtime") as setup,
                mock.patch("sys.stderr", io.StringIO()) as error,
                self.assertRaises(SystemExit) as refused,
            ):
                launcher.main(["serve", "--model", "local/my-model", *options])
            self.assertEqual(refused.exception.code, 2)
            self.assertIn(reason, error.getvalue())
            setup.assert_not_called()

    def test_failed_local_preparation_does_not_start_the_server(self):
        """The line names the files refused, the record the reason alone."""
        target = self.root / "missing.gguf"
        with mock.patch("sys.stderr", io.StringIO()) as error:
            result, execute = self.serve(self.root / "absent" / ".." / target.name)
        self.assertEqual(result, 1)
        execute.assert_not_called()
        console_written()
        self.assertEqual(
            error.getvalue(), f"error: cannot prepare {target}: it does not exist\n"
        )
        record = json.loads((self.root / "run/serve-8000.json").read_text())
        self.assertEqual(
            record["failure"], {"kind": "model", "message": "it does not exist"}
        )


class LocalPreparationCommandTests(unittest.TestCase):
    def setUp(self):
        keep_stop_signals(self)

    def test_helper_prints_only_the_public_interfaces_result(self):
        def prepare(*args, **options):
            print("Preparing the model...")
            return Path("/prepared/model with spaces")

        with (
            mock.patch.object(
                local, "_prepare_paths", side_effect=prepare
            ) as prepare_model,
            mock.patch("sys.stdout", io.StringIO()) as output,
            mock.patch("sys.stderr", io.StringIO()) as progress,
        ):
            result = local._main(
                [
                    "/target",
                    "--draft-model",
                    "/draft",
                    "--mmproj",
                    "/projector",
                    "--lora",
                    "/adapter",
                    "--models",
                    "/models",
                ]
            )
        self.assertEqual(result, 0)
        self.assertEqual(output.getvalue(), "/prepared/model with spaces\n")
        self.assertEqual(progress.getvalue(), "Preparing the model...\n")
        prepare_model.assert_called_once_with(
            Path("/target"),
            "/draft",
            "/projector",
            "/adapter",
            False,
            Path("/models"),
            "dflash2",
        )

    def test_helper_reports_refusals_and_interruptions_without_a_traceback(self):
        for failure, status, refusal in (
            (
                local.ModelError("bad model"),
                1,
                {"kind": "model", "message": "bad model"},
            ),
            (OSError("unreadable"), 1, {"kind": "internal", "message": "unreadable"}),
            (local.models.Stopped(signal.SIGINT), 130, None),
            (local.models.Stopped(signal.SIGTERM), 143, None),
        ):
            with (
                self.subTest(failure=type(failure).__name__),
                mock.patch.object(local, "_prepare_paths", side_effect=failure),
                mock.patch("sys.stdout", io.StringIO()) as output,
                mock.patch("sys.stderr", io.StringIO()) as error,
            ):
                self.assertEqual(local._main(["/target"]), status)
            self.assertEqual(
                json.loads(output.getvalue()) if output.getvalue() else None, refusal
            )
            self.assertEqual(error.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
