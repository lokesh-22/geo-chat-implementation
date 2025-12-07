# CLIP local downloader + encoder

This small project downloads a CLIP ViT model (512-dim image embeddings) and encodes images from `examples/` into numpy embeddings saved in `embeddings/`.

Chosen model: `openai/clip-vit-base-patch32` — its image embeddings are 512 dimensions.

Quick start

1. Create and activate a Python virtual environment (recommended):

```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies

Option A — simple (may work on many systems):

```bash
pip install -r requirements.txt
```

Option B — recommended for PyTorch (choose this if you need GPU support or a specific build): follow the instructions at https://pytorch.org/get-started/locally to get the right `pip` command for your OS/CUDA version. Example CPU-only command:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt --no-deps
```

Notes:
- `requirements.txt` lists `torch` and other packages, but installing the correct `torch` wheel for your machine (CUDA vs CPU) is often platform-specific; use the PyTorch website if you need GPU support.
- On macOS you can typically use the CPU wheel or the official instructions on the PyTorch site.

3. Where to store images

- Put input images you want encoded into the `examples/` folder at the project root.
- Supported extensions: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`.
- Recommended: add human-readable filenames (e.g., `cat_01.jpg`, `scene_park.png`).

4. Download and save the CLIP model locally (only once)

```bash
python download_model.py --model-name openai/clip-vit-base-patch32 --save-dir models/clip-vit-base-patch32
```

This will store the model and processor under `models/clip-vit-base-patch32/` so future runs load from disk instead of re-downloading.

5. Encode images (produces 512-dim embeddings)

```bash
# CPU example
python encode_images.py --model-dir models/clip-vit-base-patch32 --examples-dir examples --out-dir embeddings --device cpu

# GPU example (if torch with CUDA is installed)
python encode_images.py --model-dir models/clip-vit-base-patch32 --examples-dir examples --out-dir embeddings --device cuda
```

Output

- Per-image embeddings: `embeddings/<image_basename>.npy` (512-dim)
- All embeddings: `embeddings/all_embeddings.npy` (N x 512)
- Index: `embeddings/index.txt` (list of filenames in same order)

Tips and troubleshooting

- If `encode_images.py` prints "No images found in examples", ensure you added image files into the `examples/` folder and they have supported extensions.
- If downloading the model fails due to network or rate limits, retry later or set the `TRANSFORMERS_CACHE` environment variable to a disk path with enough space.
- For faster encoding, run with `--device cuda` on a machine with NVIDIA GPU and a matching `torch` build.

Sequence summary (short)

1. Create & activate venv
2. Install dependencies (see Option A/B above)
3. Run `download_model.py` to save model locally
4. Put images into `examples/`
5. Run `encode_images.py` to generate embeddings in `embeddings/`
