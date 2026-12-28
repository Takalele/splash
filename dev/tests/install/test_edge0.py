import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from dev.tests.install.test_cached import cached_main
from dev.tests.installer_fixtures import (
    DRAFT_COMMIT,
    FLASH_NEXT,
    GGML,
    FakeHub,
    draft_dir,
    fixture,
    listing,
    prepared_towers,
    selection,
    small_vocabularies,
    tensor_table,
    vision_fixture,
    write_gguf,
    write_target,
)
from install import assembly, cached, hub, local, models, upstream


def pack(root, size, build):
    """An Edge0 release with only the GGUF headers; the PLE is opaque to Python."""
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "family": "Edge0",
        "base_model": FLASH_NEXT.name,
        "model_name": f"edge0-{size}-{'q3k' if build == 'Q3_K' else 'fp4'}",
        "build": build,
        "pack_format": "strata pack index v3",
        "latent_dim": {"120b": 1280, "145b": 1792}[size],
        "layers": 48,
        "experts": 512,
        "args": ["--pack", "../other"],
        "env": {"STRATA_LATENT_DENSE": "./latent_dense_q4.bin"},
    }
    (root / "model.json").write_text(json.dumps(manifest))
    tensors = [
        (name, shape, GGML["Q8_0"] if name.endswith((".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight")) else kind)
        for name, shape, kind in tensor_table(FLASH_NEXT)
        if name != "per_layer_token_embd.weight" and not name.endswith("_exps.weight")
    ]
    write_target(root / "model-skeleton.gguf", fixture(family=FLASH_NEXT), tensors)
    for name in (
        "ple-fp8.gguf",
        "experts.bin",
        "labels.bin",
        "latent_dense_q8.bin",
        "native_experts.txt",
    ):
        (root / name).write_bytes(name.encode())
    if build == "Q3_K":
        (root / "scales").mkdir()
        for layer in range(48):
            (root / "scales" / f"l{layer}.f32").write_bytes(b"scale")
    return root


class Edge0Test(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cache = self.root / "hub"
        self.models = self.root / "models"
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        prepared_towers(self)
        small_vocabularies(self)

    def test_metadata_distinguishes_builds_sharing_one_skeleton(self):
        self.models.mkdir()
        with models.installation_lock(self.models):
            for size, build, expected in (
                ("120b", "Q3_K", "edge0-120b-q3k"),
                ("145b", "Q3_K", "edge0-145b-q3k"),
                ("120b", "NVFP4", "edge0-120b-fp4"),
                ("145b", "NVFP4", "edge0-145b-fp4"),
            ):
                root = pack(self.root / expected, size, build)
                files = {"target/" + n: root / n for n in listing(root)}
                records = {p: assembly.file_record(p) for p in files.values()}
                key, derived = assembly.derived_metadata(self.models, files, records)
                config = models.read_json(derived["config.json"])
                self.assertEqual(config["edge0"], expected)
                self.assertNotIn("env", config)
                self.assertNotIn("args", config)
                # A changed embedding alone requires no new tokenizer.
                ple = root / "ple-fp8.gguf"
                ple.write_bytes(b"another embedding")
                self.assertEqual(
                    assembly.metadata_key(
                        {n: assembly.file_record(p) for n, p in files.items()}
                    ),
                    key,
                )

    def test_incomplete_or_inconsistent_packs_are_refused_before_download(self):
        root = pack(self.root / "pack", "120b", "Q3_K")
        for missing in ("scales/l47.f32", "labels.bin", "ple-fp8.gguf", "model.json"):
            repo = hub.Repository.local_directory(root)
            repo.files.remove(missing)
            with (
                self.subTest(missing=missing),
                self.assertRaisesRegex(models.ModelError, missing),
            ):
                upstream.inspect_target(repo, None, True, self.root)
        manifest = root / "model.json"
        manifest.write_text(
            json.dumps(models.read_json(manifest) | {"latent_dim": 1792})
        )
        with self.assertRaisesRegex(models.ModelError, "unsupported Edge0 manifest"):
            local.prepare_local_model(root, models_dir=self.models)

    def test_local_directory_links_the_pack_and_reuses_the_cached_draft(self):
        fake = FakeHub(self, self.cache)
        cached_main(
            self.cache,
            FLASH_NEXT.draft_repo,
            DRAFT_COMMIT,
            lambda path: draft_dir(path, FLASH_NEXT),
        )
        root = pack(self.root / "local", "120b", "Q3_K")
        prepared = local.prepare_local_model(root, models_dir=self.models)
        record = assembly.verify(prepared, full=True)
        self.assertEqual(record["family"], FLASH_NEXT.name)
        self.assertEqual(record["sources"]["draft"]["repo"], FLASH_NEXT.draft_repo)
        self.assertEqual(
            models.read_json(prepared / "config.json")["edge0"], "edge0-120b-q3k"
        )
        for name in listing(root):
            self.assertEqual((prepared / "target" / name).readlink(), root / name)
        self.assertEqual(
            local.prepare_local_model(root, models_dir=self.models), prepared
        )
        self.assertEqual(fake.requests, [])

    def test_hub_installs_only_native_weights_and_the_actual_projector(self):
        model = "Edge0/Edge0-145B-NVFP4"
        fake = FakeHub(self, self.cache)
        fake.publish(
            FLASH_NEXT.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, FLASH_NEXT)
        )

        def release(path):
            pack(path, "145b", "NVFP4")
            for other in ("latent_dense_q4.bin", "dense.bin", "index.txt", "start.sh"):
                (path / other).touch()
            write_gguf(
                path / "mmproj-BF16.gguf",
                vision_fixture() | {"clip.vision.projection_dim": 2560},
                [("v.patch_embd.weight", GGML["BF16"])],
            )

        fake.publish(model, "b" * 40, release)
        chosen = selection(self.root, model, language_only=False)
        self.assertEqual(upstream.prepare(chosen), upstream.UPDATED)
        record = assembly.verify(chosen.link, full=True)
        self.assertEqual(record["vision_format"], "gguf")
        config = models.read_json(chosen.link / "config.json")
        self.assertIn("vision_config", config)
        self.assertEqual(config["edge0"], "edge0-145b-fp4")
        self.assertNotIn(f"{model}/ple-fp8.gguf", fake.range_reads)
        snapshot = fake.snapshot(model, "b" * 40)
        self.assertEqual(
            set(listing(snapshot)),
            {
                "model.json",
                "model-skeleton.gguf",
                "ple-fp8.gguf",
                "native_experts.txt",
                "experts.bin",
                "labels.bin",
                "latent_dense_q8.bin",
                "mmproj-BF16.gguf",
            },
        )
        self.assertEqual(cached.candidates(model, listing(snapshot), {}), [model])
        self.assertEqual(upstream.prepare(chosen), upstream.UP_TO_DATE)
