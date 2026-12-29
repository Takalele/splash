"""The Edge0 releases: a Flash-Next skeleton and separate embedding and expert files."""

from . import models

SKELETON = "model-skeleton.gguf"
MANIFEST = "model.json"
PLE = "ple-fp8.gguf"
MTP_CONFIG = {"model_type": "edge0_mtp"}
MTP_FILES = {
    "draft/" + name: "mtp/" + name
    for name in ("dense.bin", "dense.txt", "experts.bin", "draft_vocab.bin")
}
COMPANIONS = {
    MANIFEST,
    PLE,
    "experts.bin",
    "labels.bin",
    "latent_dense_q8.bin",
    "native_experts.txt",
}
SCALES = {f"scales/l{layer}.f32" for layer in range(48)}
BUILDS = {
    "edge0-120b-q3k": (1280, "Q3_K"),
    "edge0-120b-fp4": (1280, "NVFP4"),
    "edge0-145b-q3k": (1792, "Q3_K"),
    "edge0-145b-fp4": (1792, "NVFP4"),
}


def uses_mtp(files):
    """Whether the assembly links the pack's MTP files instead of DFlash2."""
    return "draft/dense.txt" in files


def model_name(path):
    """The native layout named by the manifest. Never use its commands or paths."""
    manifest = models.read_json(path)
    name = manifest.get("model_name")
    if (
        not isinstance(name, str)
        or BUILDS.get(name) != (manifest.get("latent_dim"), manifest.get("build"))
        or manifest.get("family") != "Edge0"
        or manifest.get("base_model") != "Qwen3.8-Flash-Next"
        or manifest.get("pack_format") != "strata pack index v3"
        or manifest.get("layers") != 48
        or manifest.get("experts") != 512
    ):
        raise models.ModelError(f"unsupported Edge0 manifest: {path}")
    return name


def inspect(repo, headers):
    """Link the manifest for model-check and require the pack before downloading."""
    if MANIFEST in repo.sizes and repo.sizes[MANIFEST][0] > models.MAX_JSON_BYTES:
        raise models.ModelError(f"JSON metadata is too large: {MANIFEST}")
    manifest = repo.file(MANIFEST)
    name = model_name(manifest)
    files = COMPANIONS | SCALES if BUILDS[name][1] == "Q3_K" else COMPANIONS
    if missing := files - repo.files:
        raise models.ModelError(f"{name} lacks " + ", ".join(sorted(missing)))
    (headers / MANIFEST).symlink_to(manifest.absolute())
    return name, files
