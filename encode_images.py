#!/usr/bin/env python3
"""
Encode images from `examples/` using locally saved CLIP model.
Saves per-image .npy files into `embeddings/` and an index file.
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor
from PIL import Image


def list_images(folder):
    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(exts)]


def main(model_dir: str = "models/clip-vit-base-patch32", examples_dir: str = "examples", out_dir: str = "embeddings", device: str = "cpu"):
    os.makedirs(out_dir, exist_ok=True)
    print(f"Loading model from {model_dir} ...")
    model = CLIPModel.from_pretrained(model_dir).to(device)
    processor = CLIPProcessor.from_pretrained(model_dir)
    adapter = None
    adapter_active = False
    image_paths = list_images(examples_dir)
    if not image_paths:
        print(f"No images found in {examples_dir}. Add images and re-run.")
        return
    index = []
    all_embs = []
    model.eval()
    # Optionally, if an adapter path was provided via env var ADAPTER_PATH or CLI arg,
    # it will be loaded below and applied to the 512-dim CLIP image features to produce
    # adapter outputs (expected 2880-dim).
    adapter_path = os.environ.get("ADAPTER_PATH", None)
    # also allow CLI arg override
    # (we'll parse --adapter-path in __main__ and set env if provided)
    if adapter_path and os.path.exists(adapter_path):
        print(f"Loading adapter from {adapter_path} ...")
        ad_obj = torch.load(adapter_path, map_location="cpu")
        # ad_obj may be a state_dict or a module
        if hasattr(ad_obj, "state_dict") and callable(ad_obj.state_dict):
            ad_state = ad_obj.state_dict()
        else:
            ad_state = ad_obj

        # recursive walker to find tensor entries
        def _walk(obj, prefix=""):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    full = f"{prefix}.{k}" if prefix else k
                    yield from _walk(v, full)
            elif isinstance(obj, torch.Tensor):
                yield (prefix, obj)
            elif isinstance(obj, (list, tuple)):
                for i, v in enumerate(obj):
                    full = f"{prefix}.{i}" if prefix else f"[{i}]"
                    yield from _walk(v, full)
            else:
                return

        tensors = list(_walk(ad_state))
        candidates = []
        for k, v in tensors:
            shape = tuple(v.shape)
            if shape in [(2880, 512), (512, 2880)]:
                score = 0
                kl = k.lower()
                if 'model' in kl:
                    score += 4
                if 'proj' in kl or 'adapter' in kl:
                    score += 2
                if kl.startswith('optimizer') or 'optim' in kl:
                    score -= 10
                if 'weight' in kl:
                    score += 1
                candidates.append((score, k, v))

        if not candidates:
            print("No suitable adapter weight found (expected shape (2880,512) or (512,2880)). Adapter will not be used.")
        else:
            candidates.sort(key=lambda x: x[0], reverse=True)
            _, weight_key, w = candidates[0]
            # find bias by nearby key
            bias_key = None
            prefix = weight_key.rsplit('.', 1)[0] if '.' in weight_key else ''
            search_bias_key = f"{prefix}.bias" if prefix else 'bias'
            for k, v in tensors:
                if k == search_bias_key and tuple(v.shape) == (2880,):
                    bias_key = k
                    break
            if bias_key is None:
                for k, v in tensors:
                    if tuple(v.shape) == (2880,) and k != weight_key:
                        bias_key = k
                        break

            if tuple(w.shape) == (512, 2880):
                w = w.T
            linear = nn.Linear(512, 2880, bias=True)
            linear.weight.data = w.clone().to(linear.weight.data.dtype)
            if bias_key:
                bval = None
                for k, v in tensors:
                    if k == bias_key:
                        bval = v
                        break
                if bval is not None:
                    linear.bias.data = bval.clone().to(linear.bias.data.dtype)
            adapter = linear.to(device)
            adapter_active = True
            adapter.eval()
    with torch.no_grad():
        for p in image_paths:
            img = Image.open(p).convert("RGB")
            inputs = processor(images=img, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            feats = model.get_image_features(**inputs)
            feats_np = feats.cpu().numpy()[0]
            base = os.path.splitext(os.path.basename(p))[0]
            # Save raw CLIP 512-dim embedding
            np.save(os.path.join(out_dir, base + ".npy"), feats_np)
            index.append(os.path.basename(p))
            all_embs.append(feats_np)
            print(f"Encoded {p} -> {base}.npy (512-d)")

            # If adapter is present, apply it and save adapter output
            if adapter_active and adapter is not None:
                feats_device = feats.to(device)
                adapter_out = adapter(feats_device)
                adapter_out_np = adapter_out.cpu().numpy()[0]
                np.save(os.path.join(out_dir, base + "_adapter.npy"), adapter_out_np)
                print(f"Adapter output saved {base}_adapter.npy (2880-d)")
    all_embs = np.stack(all_embs)
    np.save(os.path.join(out_dir, "all_embeddings.npy"), all_embs)
    if adapter_active:
        # collect adapter outputs too
        adapter_list = []
        for p in image_paths:
            base = os.path.splitext(os.path.basename(p))[0]
            arr = np.load(os.path.join(out_dir, base + "_adapter.npy"))
            adapter_list.append(arr)
        adapter_all = np.stack(adapter_list)
        np.save(os.path.join(out_dir, "all_embeddings_adapter.npy"), adapter_all)
    with open(os.path.join(out_dir, "index.txt"), "w") as f:
        f.write("\n".join(index))
    print(f"Saved {len(image_paths)} embeddings to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/clip-vit-base-patch32")
    parser.add_argument("--examples-dir", default="examples")
    parser.add_argument("--out-dir", default="embeddings")
    parser.add_argument("--device", default="cpu", help="Device to run on, e.g., cpu or cuda")
    parser.add_argument("--adapter-path", default=None, help="Optional adapter path (e.g., models/adapter.pt). If provided it will be loaded and applied to CLIP features.")
    args = parser.parse_args()
    # allow adapter path via CLI; set env ADAPTER_PATH for internal loading
    if args.adapter_path:
        os.environ["ADAPTER_PATH"] = args.adapter_path
    main(args.model_dir, args.examples_dir, args.out_dir, args.device)
