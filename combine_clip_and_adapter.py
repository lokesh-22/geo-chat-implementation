#!/usr/bin/env python3
"""
Combine CLIP image encoder and a linear adapter (512->2880) into a single small wrapper
module that can be loaded later. This script verifies shapes, creates a wrapper and saves
the adapter weights packed with a small descriptor. It does NOT re-save the whole CLIP
model (that would be large); instead it ensures the adapter is compatible and can save
`models/adapter_processed.pt` for quick loading.
"""
import argparse
import os
import torch
import torch.nn as nn
from collections.abc import Mapping, Sequence
from transformers import CLIPModel, CLIPProcessor


class AdapterWrapper(nn.Module):
    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.adapter = linear

    def forward(self, x):
        return self.adapter(x)


def build_adapter(adapter_path: str, out_path: str = "models/adapter_processed.pt"):
    ad_obj = torch.load(adapter_path, map_location="cpu")
    if hasattr(ad_obj, "state_dict") and callable(ad_obj.state_dict):
        ad_state = ad_obj.state_dict()
    elif isinstance(ad_obj, dict):
        ad_state = ad_obj
    else:
        raise ValueError(f"Unsupported adapter object type: {type(ad_obj)}")

    # Recursively walk the ad_state to find tensor entries and preferred candidates.
    def _walk(obj, prefix=""):
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                full = f"{prefix}.{k}" if prefix else k
                yield from _walk(v, full)
        elif isinstance(obj, torch.Tensor):
            yield (prefix, obj)
        elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
            for i, v in enumerate(obj):
                full = f"{prefix}.{i}" if prefix else f"[{i}]"
                yield from _walk(v, full)
        else:
            return

    candidates = []
    tensors = list(_walk(ad_state))
    for k, v in tensors:
        shape = tuple(v.shape) if isinstance(v, torch.Tensor) else None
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
        raise RuntimeError("Could not find a linear weight for adapter with shape (2880,512) or (512,2880)")

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, weight_key, w = candidates[0]

    # find bias by nearby key (same prefix), else any 2880-shaped tensor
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
    linear = nn.Linear(512, 2880)
    linear.weight.data = w.clone().to(linear.weight.data.dtype)
    if bias_key:
        # find the bias tensor value
        bval = None
        for k, v in tensors:
            if k == bias_key:
                bval = v
                break
        if bval is not None:
            linear.bias.data = bval.clone().to(linear.bias.data.dtype)

    wrapper = AdapterWrapper(linear)
    # save state_dict of wrapper for quick loading later
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(wrapper.state_dict(), out_path)
    print(f"Saved processed adapter state_dict to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-path", required=True, help="Path to adapter.pt")
    parser.add_argument("--out-path", default="models/adapter_processed.pt", help="Where to save processed adapter state_dict")
    args = parser.parse_args()
    build_adapter(args.adapter_path, args.out_path)
