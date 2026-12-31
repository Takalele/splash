# Runtime Abliteration & Activation Steering in Splash

Splash supports **runtime residual-stream abliteration** directly on your locally installed quantized models—**no BF16 weight download required**.

Instead of modifying model weights on disk, Splash projects out a unit-L2-normalized BF16 direction vector `q` from the residual stream at inference time:

$$h \leftarrow h - \text{scale} \cdot (h \cdot q) \cdot q$$

## Supported Model Families

All major Splash target paths support `--steering-vector`, `--steering-scale`, and `SPLASH_DUMP_HIDDEN_FILE`:

| Family | Formats | Hook location |
| --- | --- | --- |
| **Qwen4 / Qwen3.8 / Bonsai / Edge0 / Flint** | GGUF, `oQh v2` | `QwenTarget` / `Qwen4ExpTarget` |
| **Muse-Glimmer-1.5-30B** | GGUF, `oQh v2` | `MuseGlimmerTarget` |
| **Neutrino-2 (`FV51`)** | `FV51` | `Inkling2LoopTarget` |
| **NemoChonk-Nano-95B** | `oQh v2`, GGUF, Safetensors | `ResidentNemoChonk` |

## The `SPLS` Vector File Format (`refusal.bin`)

Splash accepts either:

- **SPLS-headered BF16** (recommended, created by `dev/tools/extract_refusal_vector.py`):
  - 4 bytes magic: `SPLS`
  - 4 bytes little-endian `uint32`: `hidden_size` (validated against the loaded model)
  - 4 bytes little-endian `int32`: `layer` (`-1` = middle third `[L/3, 2*L/3)`, or `>= 0` = single layer)
  - `hidden_size * 2` bytes: BF16 direction vector (automatically unit-L2 normalized on load)
- **Raw BF16**: exactly `hidden_size * 2` bytes (defaults to `layer = -1`).

The persistent KV cache namespace automatically includes the vector's SHA-256 hash and scale, so normal and `-abliterated` requests never pollute each other's cached KV blocks.

---

## Generating `refusal.bin`

Use [`dev/tools/extract_refusal_vector.py`](../dev/tools/extract_refusal_vector.py). Choose whichever method fits your model.

### Method 1: Splash-Native Extraction (recommended, works for ALL formats)

Requires **no `mlx-lm`**, **no PyTorch**, and **no BF16 checkpoint**. Works for GGUF, `oQh v2`, `NemoChonk-Nano-95B`, and `Neutrino-2 (FV51)`.

1. Start Splash with the hidden-state dump environment variable enabled (use a clean/disabled persistent cache so prompts actually run prefill):

   ```bash
   SPLASH_DUMP_HIDDEN_FILE=/tmp/splash-hidden.f32 \
   SPLASH_DUMP_HIDDEN_LAYER=-1 \
   splash serve \
     --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
     --served-model-name Qwen4-35B-A3B \
     --max-cache-disk 0 \
     --host 127.0.0.1 \
     --port 1337
   ```

   - `SPLASH_DUMP_HIDDEN_LAYER=-1` captures at `totalLayers / 2`. You can also pass an explicit 0-based layer index.

2. Run the extractor script against the running server:

   ```bash
   python3 dev/tools/extract_refusal_vector.py \
     --extract-splash http://127.0.0.1:1337 \
     --model Qwen4-35B-A3B \
     --dump-file /tmp/splash-hidden.f32 \
     --hidden 2048 \
     --layer -1 \
     --out /Volumes/LLM_USB/splash-config/qwen4-refusal.bin \
     --scale 1.0
   ```

   Use `--harmless prompts_ok.txt` and `--refusal prompts_ref.txt` (plain text, one prompt per line, or JSON string arrays) to supply your own prompt sets. Larger, diverse sets (e.g. 32–128 prompts each) generally produce cleaner directions than the 8 built-in defaults.

3. Stop the temporary dump server and remove `/tmp/splash-hidden.f32`.

### Method 2: From Existing Float32 Dump Files

If you captured raw float32 hidden states separately into `harmless.f32` and `refusal.f32`:

```bash
python3 dev/tools/extract_refusal_vector.py \
  --from-f32 harmless.f32 refusal.f32 \
  --hidden 2048 \
  --layer -1 \
  --out /Volumes/LLM_USB/splash-config/qwen4-refusal.bin
```

### Method 3: From a Local MLX / `oQh` Model Directory

If `mlx-lm` is installed in your Python environment:

```bash
python3 dev/tools/extract_refusal_vector.py \
  --extract-mlx /path/to/local/model \
  --layer -1 \
  --out /Volumes/LLM_USB/splash-config/model-refusal.bin \
  --scale 1.0
```

### Method 4: From NumPy Arrays

```bash
# From mean/activation matrices (shape [H] or [N, H]):
python3 dev/tools/extract_refusal_vector.py \
  --from-means harmless.npy refusal.npy \
  --layer -1 \
  --out /Volumes/LLM_USB/splash-config/refusal.bin

# From an already-computed 1D direction vector:
python3 dev/tools/extract_refusal_vector.py \
  --from-npy direction.npy \
  --layer -1 \
  --out /Volumes/LLM_USB/splash-config/refusal.bin
```

---

## Using `refusal.bin` in `models.json` (Model Switcher)

Add the following keys to any model entry in `/Volumes/LLM_USB/splash-config/models.json`. Splash will automatically expose both `<model>` and `<model>-abliterated` in `/v1/models`:

```json
{
  "abliterated": true,
  "abliterated-steering": "/Volumes/LLM_USB/splash-config/qwen4-refusal.bin",
  "abliterated-scale": 1.0
}
```

Changes to `models.json` are hot-reloaded on the next request.

## Using `refusal.bin` Directly via CLI

```bash
splash serve \
  --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --steering-vector /Volumes/LLM_USB/splash-config/qwen4-refusal.bin \
  --steering-scale 1.0
```

## Tuning Tips

- **`--steering-scale`:** Start at `1.0`. Lower values (e.g. `0.6–0.8`) preserve more normal style if outputs degrade; higher values (e.g. `1.2–1.5`) push harder against refusals.
- **Layer selection:** `layer = -1` (middle third `[L/3, 2*L/3)`) is a strong default. If the vector is noisy, try targeting a single layer around 45–60% depth.
- **Prompt quality:** Match the phrasing and language you care about in `--harmless` and `--refusal`.
