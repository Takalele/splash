"""oMLX mistral_large5 / omlx_oqh v2 (Trellis) NemoChonk-Nano-95B support:
HF tokenizer.json -> Tekken v15 derivation, upstream/local detection, and
end-to-end prepare_local_model + engine --model-check / --vision-check."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from dev.tests.install.test_gguf_nemochonk import (
    DENSE_BLOCKS,
    MOE_BLOCKS,
    SPARSE_BLOCKS,
    cached_tekken_vocab,
)
from install import assembly, gguf, hub, local, upstream
from server.tekken import Tekken


def _hf_tokenizer_json_bytes() -> bytes:
    tokens, _ = cached_tekken_vocab()
    added = [
        {"id": i, "content": tokens[i], "special": True}
        for i in range(gguf.TEKKEN_SPECIAL_TOKENS)
    ]
    vocab = {tok: idx for idx, tok in enumerate(tokens)}
    payload = {
        "version": "1.0",
        "added_tokens": added,
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    return json.dumps(payload).encode("utf-8")


def _write_synthetic_omlx_oq3h(root: Path, *, include_vision: bool = True) -> None:
    """Write a minimal header-only oMLX mistral_large5 oQ3h checkpoint matching
    real oMLX v0.8.7 shards (tq_words/tq_rscale/tq_isign/tq_osign + MLX 8-bit
    affine embed/lm_head/mtp + MXFP4 MTP experts + Pixtral vision tower)."""
    header: dict[str, dict] = {}
    oqh: dict[str, dict[str, str]] = {}
    cursor = 0

    def add(name: str, dtype: str, shape: list[int]) -> None:
        nonlocal cursor
        elem = 4 if dtype in ("F32", "U32") else (1 if dtype == "U8" else 2)
        nbytes = elem
        for dim in shape:
            nbytes *= dim
        start = cursor
        cursor += nbytes
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, cursor]}

    def add_trellis(
        path: str,
        out: int,
        inp: int,
        code_name: str,
        code_w: int,
        experts: int = 0,
        shared_in: bool = True,
    ) -> None:
        rot_in = min(4096, inp & -inp)
        oqh[path] = {"code": code_name}
        if not experts:
            add(f"{path}.tq_words", "U32", [out, inp * code_w // 256])
            add(f"{path}.tq_rscale", "F32", [out])
            add(f"{path}.tq_isign", "U32", [inp // rot_in, rot_in // 32])
            add(f"{path}.tq_osign", "U32", [out // 128, 4])
        else:
            add(f"{path}.tq_words", "U32", [experts, out, inp * code_w // 256])
            add(f"{path}.tq_rscale", "F32", [experts, out])
            if shared_in:
                add(f"{path}.tq_isign", "U32", [inp // rot_in, rot_in // 32])
            else:
                add(f"{path}.tq_isign", "U32", [experts, inp // rot_in, rot_in // 32])
            add(f"{path}.tq_osign", "U32", [experts, out // 128, 4])

    def add_affine8(path: str, out: int, inp: int) -> None:
        add(f"{path}.weight", "U32", [out, inp // 4])
        add(f"{path}.scales", "BF16", [out, inp // 64])
        add(f"{path}.biases", "BF16", [out, inp // 64])

    def add_wide(prefix: str) -> None:
        add(f"{prefix}read_logit", "F32", [3])
        add(f"{prefix}write_logit", "F32", [3])
        add(f"{prefix}retention_logit", "F32", [3])

    add_affine8("language_model.model.embed_tokens", 262144, 3072)
    add_affine8("language_model.lm_head", 262144, 3072)
    add("language_model.model.norm.weight", "BF16", [3072])
    add("language_model.model.wide_residual_readout.read_logit", "F32", [3])

    for i in range(40):
        p = f"language_model.model.layers.{i}."
        add_wide(f"{p}attention_wide_residual.")
        add(f"{p}input_layernorm.weight", "BF16", [3072])
        if i in SPARSE_BLOCKS:
            add_trellis(f"{p}self_attn.qkv_proj", 4608, 3072, "t6", 48)
            add_trellis(f"{p}self_attn.o_proj", 3072, 4096, "t6", 48)
            add_trellis(f"{p}self_attn.indexer.wq_b", 512, 3072, "t6", 48)
            add(f"{p}self_attn.indexer.wk.weight", "BF16", [128, 3072])
            add(f"{p}self_attn.indexer.weights_proj.weight", "BF16", [4, 3072])
            add(f"{p}self_attn.indexer.q_input_norm.weight", "BF16", [3072])
            add(f"{p}self_attn.indexer.q_input_norm.bias", "BF16", [3072])
            add(f"{p}self_attn.indexer.k_norm.weight", "BF16", [128])
            add(f"{p}self_attn.indexer.k_norm.bias", "BF16", [128])
        else:
            add_trellis(f"{p}self_attn.wqkv_gate", 18432, 3072, "t6", 48)
            add(f"{p}self_attn.w_decay_beta.weight", "BF16", [96, 3072])
            add_trellis(f"{p}self_attn.o_proj", 3072, 1536, "t6", 48)
            add(f"{p}self_attn.conv1d.weight", "BF16", [16896, 4, 1])
            add(f"{p}self_attn.A_log", "F32", [24])
            add(f"{p}self_attn.dt_bias", "F32", [24])
            add(f"{p}self_attn.o_norm.weight", "BF16", [1536])
        if i in DENSE_BLOCKS:
            add_wide(f"{p}ffn_wide_residual.")
            add(f"{p}post_attention_layernorm.weight", "BF16", [3072])
            add_trellis(f"{p}mlp.w1", 12288, 3072, "t6", 48)
            add_trellis(f"{p}mlp.w2", 3072, 12288, "t6", 48)
        elif i in MOE_BLOCKS:
            add_wide(f"{p}ffn_wide_residual.")
            add(f"{p}post_attention_layernorm.weight", "BF16", [3072])
            add(f"{p}mlp.shortcut_wide_residual.read_logit", "F32", [3])
            add(f"{p}mlp.shortcut_norm.weight", "BF16", [3072])
            add_trellis(f"{p}mlp.shared_experts.w1", 4096, 3072, "t6", 48)
            add_trellis(f"{p}mlp.shared_experts.w2", 3072, 4096, "t6", 48)
            add(f"{p}mlp.gate.weight", "BF16", [512, 3072])
            add(f"{p}mlp.router_biases", "F32", [512])
            add_trellis(f"{p}mlp.routed_expert_down_proj", 768, 3072, "t6", 48)
            add_trellis(f"{p}mlp.routed_expert_up_proj", 3072, 768, "t6", 48)
            add(f"{p}mlp.routed_expert_norm.weight", "BF16", [768])
            add_trellis(
                f"{p}mlp.switch_mlp.gate_up_proj", 4096, 768, "t3p5", 28, 512, True
            )
            add_trellis(
                f"{p}mlp.switch_mlp.down_proj", 768, 4096, "t3p5", 28, 512, False
            )

    # MTP layer 0.
    mp = "language_model.mtp.layers.0."
    add_affine8("language_model.mtp.eagle_linear", 3072, 6144)
    add("language_model.mtp.norm_e.weight", "BF16", [3072])
    add("language_model.mtp.norm_h.weight", "BF16", [3072])
    add("language_model.mtp.norm.weight", "BF16", [3072])
    add(f"{mp}input_layernorm.weight", "BF16", [3072])
    add_affine8(f"{mp}self_attn.qkv_proj", 4608, 3072)
    add_affine8(f"{mp}self_attn.o_proj", 3072, 4096)
    add_affine8(f"{mp}self_attn.indexer.wq_b", 512, 3072)
    add(f"{mp}self_attn.indexer.wk.weight", "BF16", [128, 3072])
    add(f"{mp}self_attn.indexer.weights_proj.weight", "BF16", [4, 3072])
    add(f"{mp}self_attn.indexer.q_input_norm.weight", "BF16", [3072])
    add(f"{mp}self_attn.indexer.q_input_norm.bias", "BF16", [3072])
    add(f"{mp}self_attn.indexer.k_norm.weight", "BF16", [128])
    add(f"{mp}self_attn.indexer.k_norm.bias", "BF16", [128])
    add(f"{mp}mlp.shortcut_norm.weight", "BF16", [3072])
    add(f"{mp}post_attention_layernorm.weight", "BF16", [3072])
    add_affine8(f"{mp}mlp.shared_experts.w1", 4096, 3072)
    add_affine8(f"{mp}mlp.shared_experts.w2", 3072, 4096)
    add(f"{mp}mlp.gate.weight", "BF16", [512, 3072])
    add(f"{mp}mlp.router_biases", "F32", [512])
    add_affine8(f"{mp}mlp.routed_expert_down_proj", 768, 3072)
    add_affine8(f"{mp}mlp.routed_expert_up_proj", 3072, 768)
    add(f"{mp}mlp.routed_expert_norm.weight", "BF16", [768])
    add(f"{mp}mlp.switch_mlp.w1.weight", "U32", [512, 4096, 96])
    add(f"{mp}mlp.switch_mlp.w1.scales", "U8", [512, 4096, 24])
    add(f"{mp}mlp.switch_mlp.w2.weight", "U32", [512, 768, 512])
    add(f"{mp}mlp.switch_mlp.w2.scales", "U8", [512, 768, 128])

    if include_vision:
        add("vision_tower.patch_conv.weight", "BF16", [2048, 14, 14, 3])
        add("vision_tower.ln_pre.weight", "BF16", [2048])
        for i in range(30):
            vp = f"vision_tower.transformer.layers.{i}."
            add(f"{vp}attention_norm.weight", "BF16", [2048])
            add(f"{vp}ffn_norm.weight", "BF16", [2048])
            add(f"{vp}attention.q_proj.weight", "BF16", [2048, 2048])
            add(f"{vp}attention.k_proj.weight", "BF16", [2048, 2048])
            add(f"{vp}attention.v_proj.weight", "BF16", [2048, 2048])
            add(f"{vp}attention.o_proj.weight", "BF16", [2048, 2048])
            add(f"{vp}feed_forward.gate_proj.weight", "BF16", [6144, 2048])
            add(f"{vp}feed_forward.up_proj.weight", "BF16", [6144, 2048])
            add(f"{vp}feed_forward.down_proj.weight", "BF16", [2048, 6144])
        add("multi_modal_projector.norm.weight", "BF16", [2048])
        add("multi_modal_projector.patch_merger.merging_layer.weight", "BF16", [2048, 8192])
        add("multi_modal_projector.linear_1.weight", "BF16", [3072, 2048])
        add("multi_modal_projector.linear_2.weight", "BF16", [3072, 3072])

    config: dict = {
        "architectures": ["MistralLarge5ForConditionalGeneration"],
        "model_type": "mistral_large5",
        "eos_token_id": 2,
        "text_config": {
            "model_type": "mistral_large5",
            "vocab_size": 262144,
            "hidden_size": 3072,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "v_head_dim": 256,
            "intermediate_size": 12288,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 1048576,
            "tie_word_embeddings": False,
            "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
            "activation_tanh_clamp_scale": 16.0,
            "num_residual_streams": 3,
            "linear_num_key_heads": 24,
            "linear_num_value_heads": 24,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "linear_num_householder": 3,
            "n_routed_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 4096,
            "moe_latent_size": 768,
            "n_shared_experts": 1,
            "routed_scaling_factor": 3.16,
            "index_topk": 2048,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "indexer_norm_eps": 1e-6,
            "num_nextn_predict_layers": 1,
        },
        "omlx_oqh": {"version": 2, "tensors": oqh},
    }
    if include_vision:
        config["vision_config"] = {
            "model_type": "pixtral",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "head_dim": 128,
            "image_size": 1540,
            "patch_size": 14,
        }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "tokenizer.json").write_bytes(_hf_tokenizer_json_bytes())

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    max_end = max(v["data_offsets"][1] for v in header.values())
    with (root / "model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.seek(8 + len(header_bytes) + max_end - 1)
        f.write(b"\x00")


class TestOmlxNemochonk(unittest.TestCase):
    def test_tekken_from_hf_tokenizer_round_trip(self) -> None:
        tekken_bytes = gguf.tekken_from_hf_tokenizer(_hf_tokenizer_json_bytes())
        parsed = json.loads(tekken_bytes)
        self.assertEqual(parsed["config"]["version"], "v15")
        self.assertEqual(parsed["config"]["default_vocab_size"], 262144)
        self.assertEqual(len(parsed["special_tokens"]), 1000)
        self.assertEqual(len(parsed["vocab"]), 261144)
        with tempfile.TemporaryDirectory() as tmp:
            tk_path = Path(tmp) / "tekken.json"
            tk_path.write_bytes(tekken_bytes)
            tok = Tekken(tk_path)
            ids = tok.tok.encode("Hello NemoChonk 95B!", bos=False, eos=False)
            self.assertEqual(tok.tok.decode(ids), "Hello NemoChonk 95B!")

    def test_is_omlx_mistral_large5_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(
                upstream.is_omlx_mistral_large5(hub.Repository.local_directory(root))
            )
            (root / "config.json").write_text(
                json.dumps({"model_type": "qwen3_next"}), encoding="utf-8"
            )
            self.assertFalse(
                upstream.is_omlx_mistral_large5(hub.Repository.local_directory(root))
            )
            (root / "config.json").write_text(
                json.dumps({"model_type": "mistral_large5"}), encoding="utf-8"
            )
            self.assertFalse(
                upstream.is_omlx_mistral_large5(hub.Repository.local_directory(root))
            )
            (root / "config.json").write_text(
                json.dumps({"model_type": "mistral_large5", "omlx_oqh": {"version": 2}}),
                encoding="utf-8",
            )
            self.assertTrue(
                upstream.is_omlx_mistral_large5(hub.Repository.local_directory(root))
            )

    def test_legacy_trellis_is_distinct_from_affine_mlx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text('{"model_type":"mistral_large5"}')
            index = root / "model.safetensors.index.json"
            for suffix, resident in (("weight", False), ("tq_words", True)):
                weights = {f"layer.proj.{suffix}": "model-00001.safetensors"}
                index.write_text(json.dumps({"weight_map": weights}))
                self.assertEqual(
                    upstream.is_omlx_mistral_large5(hub.Repository.local_directory(root)),
                    resident,
                )

    def test_prepare_local_model_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "NemoChonk-oQ3h"
            src.mkdir()
            models_dir = Path(tmp) / "models"
            _write_synthetic_omlx_oq3h(src, include_vision=True)

            prepared = local.prepare_local_model(
                src, language_only=False, models_dir=models_dir
            )
            self.assertTrue((prepared / "config.json").exists())
            self.assertTrue((prepared / "target" / "config.json").exists())
            self.assertTrue((prepared / "target" / "model.safetensors").exists())
            self.assertTrue((prepared / "tokenizer" / "tekken.json").exists())
            self.assertEqual(assembly.vocabulary(prepared), 262144)
            self.assertEqual(
                assembly._read(prepared)["vision_format"], "safetensors"
            )
            tok = Tekken(prepared / "tokenizer" / "tekken.json")
            self.assertEqual(
                tok.tok.decode(tok.tok.encode("oQ3h ready!", bos=False, eos=False)),
                "oQ3h ready!",
            )
            # Preparing a second time reuses the exact prepared directory.
            again = local.prepare_local_model(
                src, language_only=False, models_dir=models_dir
            )
            self.assertEqual(again, prepared)
            # Language-only preparation drops vision metadata.
            text_only = local.prepare_local_model(
                src, language_only=True, models_dir=models_dir
            )
            self.assertEqual(
                assembly._read(text_only)["vision_format"], "none"
            )


if __name__ == "__main__":
    unittest.main()
