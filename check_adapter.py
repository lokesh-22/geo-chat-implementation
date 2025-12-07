#!/usr/bin/env python3
"""
Quick inspector for an adapter saved as `adapter.pt` (or any .pt file).
It prints the parameter names and shapes and tries to detect a linear layer
that maps 512 -> 2880 (weight shape [2880, 512] or transposed).
"""
import argparse
import torch
from collections.abc import Mapping, Sequence


def _walk(obj, prefix=""):
    """Recursively walk obj (which may be a dict, module.state_dict, list/tuple)
    and yield (full_key, tensor) pairs for tensor-like entries."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            full = f"{prefix}.{k}" if prefix else k
            yield from _walk(v, full)
    elif isinstance(obj, torch.Tensor):
        yield (prefix, obj)
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        for i, v in enumerate(obj):
            full = f"{prefix}[{i}]" if prefix else f"[{i}]"
            yield from _walk(v, full)
    else:
        # unknown leaf; skip
        return


def inspect_adapter(path: str):
    obj = torch.load(path, map_location="cpu")
    # If it's an nn.Module saved directly, try to get state_dict
    if hasattr(obj, "state_dict") and callable(obj.state_dict):
        state = obj.state_dict()
    else:
        state = obj

    items = list(_walk(state))
    print(f"Found {len(items)} tensor entries in adapter file '{path}':\n")
    candidate = None
    for k, v in items:
        try:
            shape = tuple(v.shape)
        except Exception:
            shape = None
        print(f"{k}: {shape}  (type={type(v).__name__})")
        if shape == (2880, 512):
            candidate = (k, False)
        elif shape == (512, 2880):
            candidate = (k, True)

    if candidate:
        k, transposed = candidate
        print(f"\nDetected linear weight tensor candidate: '{k}'")
        if transposed:
            print("It appears to be transposed (512,2880); you'll need to transpose to (2880,512)")
        else:
            print("Shape matches (2880,512) which is out_features x in_features")
    else:
        print("\nNo obvious (2880,512) weight tensor found. Check the printed list above for close matches.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="Path to adapter file, e.g., models/adapter.pt")
    args = parser.parse_args()
    inspect_adapter(args.path)
