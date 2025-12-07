#!/usr/bin/env python3
"""
Download CLIP ViT model and save locally for reuse.
Model chosen: openai/clip-vit-base-patch32 (512-dim image embeddings)
"""
import argparse
from transformers import CLIPModel, CLIPProcessor


def main(model_name: str = "openai/clip-vit-base-patch32", save_dir: str = "models/clip-vit-base-patch32"):
    print(f"Downloading model {model_name}...")
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)
    print(f"Saving model and processor to {save_dir}...")
    model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="openai/clip-vit-base-patch32", help="Hugging Face model id to download")
    parser.add_argument("--save-dir", default="models/clip-vit-base-patch32", help="Directory to save the model and processor")
    args = parser.parse_args()
    main(args.model_name, args.save_dir)
