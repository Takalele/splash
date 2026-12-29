import io
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from install import families, launcher, models
from server import serve_options

ROOT = Path(__file__).resolve().parents[3]

# The options of `splash serve` the models of each family cannot use.
UNUSABLE = {
    "PaddleOCR-VL-1.8": {
        "--language-only",
        "--edge0-draft",
        "--expert-memory",
        "--expert-file-cache",
        "--expert-cache-bias",
        "--max-cache-disk",
        "--activations",
        "--verify-rows",
        "--chat-template-file",
        "--persistent-cache",
        "--cache-dir",
        "--max-cache-disk-writes",
        "--cache-history-spacing",
        "--sparse-kv-memory",
        "--state-format",
        "--cached-states",
        "--disable-ane",
        "--ane-weights",
        "--recalibrate-ane",
        "--ple-memory",
        "--ple-file-cache",
        "--loop-adapter",
        "--moe-topk",
        "--weights",
        "--kv-format",
        "--reasoning-effort",
        "--default-reasoning-effort",
        "--cache-preserving-reasoning",
        "--thinking-token-budget",
        "--strict-thinking",
        "--thinking-end-text",
    },
    "NemoChonk-Nano-95B-A7B-Resident": {
        "--expert-cache-bias",
        "--max-cache-disk",
        "--activations",
        "--verify-rows",
        "--chat-template-file",
        "--persistent-cache",
        "--cache-dir",
        "--max-cache-disk-writes",
        "--cache-history-spacing",
        "--sparse-kv-memory",
        "--state-format",
        "--cached-states",
        "--recalibrate-ane",
        "--ple-memory",
        "--ple-file-cache",
        "--loop-adapter",
        "--moe-topk",
    },
    "Qwen3.8-27B": {
        "--expert-memory",
        "--expert-file-cache",
        "--expert-cache-bias",
        "--ple-memory",
        "--ple-file-cache",
        "--sparse-kv-memory",
        "--loop-adapter",
        "--moe-topk",
    },
    "Qwen3.6-35B-A3B": {
        "--ple-memory",
        "--ple-file-cache",
        "--sparse-kv-memory",
        "--recalibrate-ane",
        "--loop-adapter",
    },
    "Qwen3.5-122B-A10B": {
        "--ple-memory",
        "--ple-file-cache",
        "--sparse-kv-memory",
        "--recalibrate-ane",
        "--loop-adapter",
    },
    "Qwen3.8-Flash-Next": {"--recalibrate-ane", "--loop-adapter"},
    "Qwen4-35B-A3B": {"--recalibrate-ane"},
    "Flint": {
        "--language-only",
        "--state-format",
        "--cached-states",
        "--ple-memory",
        "--ple-file-cache",
        "--sparse-kv-memory",
        "--disable-ane",
        "--recalibrate-ane",
        "--ane-weights",
        "--max-image-pixels",
        "--reasoning-effort",
        "--default-reasoning-effort",
        "--cache-preserving-reasoning",
        "--strict-thinking",
        "--loop-adapter",
    },
    # The template tells the model its effort, but the model opens its reasoning itself.
    "Inkling-2-Mini": {
        "--state-format",
        "--cached-states",
        "--ple-memory",
        "--ple-file-cache",
        "--sparse-kv-memory",
        "--disable-ane",
        "--recalibrate-ane",
        "--ane-weights",
        "--strict-thinking",
        "--loop-adapter",
    },
    # Its template tells the model its effort too.
    "NemoChonk-Nano-95B-A7B": {
        "--sparse-kv-memory",
        "--disable-ane",
        "--recalibrate-ane",
        "--ane-weights",
        "--strict-thinking",
        "--loop-adapter",
    },
    # The same, in a message to itself.
    "Muse-Glimmer-1.5-30B": {
        "--expert-memory",
        "--expert-file-cache",
        "--expert-cache-bias",
        "--state-format",
        "--cached-states",
        "--ple-memory",
        "--ple-file-cache",
        "--sparse-kv-memory",
        "--strict-thinking",
        "--loop-adapter",
        "--moe-topk",
    },
}
for name, flags in UNUSABLE.items():
    if "--expert-cache-bias" in flags:
        flags.update({"--expert-top-p", "--expert-min-k", "--loop-pass-top-k"})
    if name in ("PaddleOCR-VL-1.8", "NemoChonk-Nano-95B-A7B-Resident"):
        flags.add("--token-weights")
    if name != "PaddleOCR-VL-1.8":
        flags.add("--doc-layout")

# The native window, and the most past it, with YaRN or as validated.
CONTEXT = {
    "PaddleOCR-VL-1.8": (131072, 131072),
    "NemoChonk-Nano-95B-A7B-Resident": (1048576, 1048576),
    "Flint": (262144, 262144),
    "Inkling-2-Mini": (1010000, 1010000),
    "Qwen4-35B-A3B": (1048576, 1048576),
    "Muse-Glimmer-1.5-30B": (1048576, 1048576),
    "NemoChonk-Nano-95B-A7B": (1048576, 1048576),
}


class OptionReportTests(unittest.TestCase):
    def test_each_family_is_offered_the_options_its_models_can_use(self):
        # The engine's own facts, as the app reads them through the script.
        engine_facts = json.loads(models.run_engine(["families"], "family report"))
        report = families.option_report(engine_facts)
        self.assertEqual(
            {name: set(family["unusable"]) for name, family in report.items()},
            UNUSABLE,
        )
        self.assertEqual(
            {
                name: (family["context_tokens"], family["max_context_tokens"])
                for name, family in report.items()
            },
            {name: CONTEXT.get(name, (262144, 1010000)) for name in UNUSABLE},
        )
        # The drafts each family named before, whose installations the app updates.
        self.assertEqual(
            {name: family["former_drafts"] for name, family in report.items()},
            {
                name: ["RadixArk/Qwen4-35B-A3B-Dflash2"]
                if name == "Qwen4-35B-A3B"
                else []
                for name in UNUSABLE
            },
        )
        self.assertEqual(
            {family["tower_sources"] for family in report.values()},
            {families.TOWER_SOURCES},
        )
        # Each family's default --activations, which the app's menu names.
        self.assertEqual(
            {name: family["activations"] for name, family in report.items()},
            {
                name: "bf16"
                if name in {
                    "Inkling-2-Mini",
                    "NemoChonk-Nano-95B-A7B-Resident",
                    "PaddleOCR-VL-1.8",
                }
                else "auto"
                for name in UNUSABLE
            },
        )
        # The app offers each 4-bit KV format only to its own family.
        formats = {name: ["int8", "bf16"] for name in UNUSABLE}
        formats["PaddleOCR-VL-1.8"] = ["bf16"]
        formats["Qwen4-35B-A3B"].append("nvfp4")
        formats["Muse-Glimmer-1.5-30B"].append("q4_gs32_zpf16")
        formats["NemoChonk-Nano-95B-A7B-Resident"].append("q4_gs32_zpf16")
        self.assertEqual(
            {name: family["kv_formats"] for name, family in report.items()},
            formats,
        )
        # The sampling a request gets, which the app's fields show.
        self.assertEqual(
            report["PaddleOCR-VL-1.8"]["sampling"],
            {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0},
        )
        self.assertEqual(
            report["Inkling-2-Mini"]["sampling"],
            {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0},
        )
        self.assertEqual(
            report["Qwen3.6-35B-A3B"]["sampling"],
            {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        )
        self.assertEqual(
            report["Qwen3.5-122B-A10B"]["sampling"],
            {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        )
        self.assertEqual(report["NemoChonk-Nano-95B-A7B"]["sampling"]["min_p"], 0.005)
        # --max-context takes at most the most context any family serves.
        self.assertEqual(
            serve_options.MAX_CONTEXT_TOKENS,
            max(facts["max_context_tokens"] for facts in engine_facts.values()),
        )

    def test_every_option_that_needs_a_fact_is_an_option_of_splash_serve(self):
        needs = {
            option.flag: option.needs
            for option in serve_options.SERVE_OPTIONS
            if option.needs is not None
        } | families.LAUNCHER_NEEDS
        with (
            mock.patch("sys.stdout", io.StringIO()) as output,
            self.assertRaises(SystemExit),
        ):
            launcher.parse_args(["serve", "--help"])
        flags = set(re.findall(r"(?m)^  (--[a-z-]+)", output.getvalue()))
        self.assertLessEqual(set(needs), flags)

    def test_the_script_prints_the_report(self):
        # As the app runs it: isolated, from its own folder.
        output = subprocess.run(
            [sys.executable, "-I", "-B", str(ROOT / "install/families.py")],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        report = json.loads(output.splitlines()[-1])
        self.assertEqual(
            {name: set(family["unusable"]) for name, family in report.items()},
            UNUSABLE,
        )


if __name__ == "__main__":
    unittest.main()
