#!/usr/bin/env python3
"""
VeloSlab: Export MobileCLIP2-S0 to ONNX and generate Java parity test golden vectors.

Requirements:
    pip install open_clip_torch torch torchvision onnx onnxruntime pillow numpy

Usage:
    python scripts/export_mobileclip.py --output-dir models/

This script:
  1. Downloads MobileCLIP2-S0 weights via open_clip
  2. Exports vision_model.onnx and text_model.onnx
  3. Saves tokenizer.json
  4. Runs inference on a test image and text, saves golden_image_vec.bin and golden_text_vec.bin
     as raw float32 little-endian binary files for Java parity verification.
"""

import argparse
import struct
import numpy as np
from pathlib import Path

def export_models(output_dir: Path):
    import torch
    import open_clip

    print("Loading MobileCLIP2-S0...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        'MobileCLIP-S2', pretrained='datacompdr'
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer('MobileCLIP-S2')

    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Export Vision Model ---
    print("Exporting vision_model.onnx...")
    dummy_image = torch.zeros(1, 3, 256, 256)
    torch.onnx.export(
        model.visual, dummy_image,
        str(output_dir / "vision_model.onnx"),
        input_names=["pixel_values"],
        output_names=["image_embeds"],
        dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
        opset_version=18
    )
    print("  -> vision_model.onnx saved")

    # --- Export Text Model ---
    print("Exporting text_model.onnx...")
    dummy_tokens = torch.zeros(1, 77, dtype=torch.long)
    # Wrap text encoder to output the final embedding
    class TextEncoderWrapper(torch.nn.Module):
        def __init__(self, model): super().__init__(); self.model = model
        def forward(self, input_ids): return self.model.encode_text(input_ids)
    
    text_wrapper = TextEncoderWrapper(model)
    torch.onnx.export(
        text_wrapper, dummy_tokens,
        str(output_dir / "text_model.onnx"),
        input_names=["input_ids"],
        output_names=["text_embeds"],
        dynamic_axes={"input_ids": {0: "batch"}, "text_embeds": {0: "batch"}},
        opset_version=18
    )
    print("  -> text_model.onnx saved")

    # --- Save tokenizer ---
    import json
    merges = [f"{a} {b}" for (a, b), _ in sorted(tokenizer.bpe_ranks.items(), key=lambda kv: kv[1])]
    tok_data = {
        "type": "clip_bpe",
        "sot_token_id": tokenizer.sot_token_id,
        "eot_token_id": tokenizer.eot_token_id,
        "context_length": tokenizer.context_length,
        "encoder": tokenizer.encoder,
        "merges": merges,
    }
    with open(output_dir / "tokenizer.json", "w", encoding="utf-8") as f:
        json.dump(tok_data, f)
    print(f"  -> tokenizer.json saved ({len(tokenizer.encoder)} vocab, {len(merges)} merges)")

    # --- Generate golden parity vectors ---
    print("Generating golden parity vectors...")
    from PIL import Image
    import io

    # Create a test image (or load one if available)
    test_img = Image.new("RGB", (256, 256), color=(128, 64, 200))
    img_bytes = io.BytesIO()
    test_img.save(img_bytes, format="JPEG")
    test_img.save(str(output_dir / "test_image.jpg"))

    # Vision embedding
    img_tensor = preprocess(test_img).unsqueeze(0)
    with torch.no_grad():
        img_embed = model.encode_image(img_tensor)
        img_embed = img_embed / img_embed.norm(dim=-1, keepdim=True)
    img_vec = img_embed.squeeze().numpy().astype(np.float32)
    img_vec.tofile(str(output_dir / "golden_image_vec.bin"))
    print(f"  -> golden_image_vec.bin saved (norm={np.linalg.norm(img_vec):.6f})")

    # Text embedding
    text = "a photo of a colorful abstract shape"
    tokens = tokenizer([text])
    with torch.no_grad():
        text_embed = model.encode_text(tokens)
        text_embed = text_embed / text_embed.norm(dim=-1, keepdim=True)
    text_vec = text_embed.squeeze().numpy().astype(np.float32)
    text_vec.tofile(str(output_dir / "golden_text_vec.bin"))
    print(f"  -> golden_text_vec.bin saved (norm={np.linalg.norm(text_vec):.6f})")

    print("\nAll done! Place models/ directory next to the JAR when running.")
    print("Run parity test: mvnw test -Dtest=EmbeddingParityTest")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="models", type=Path)
    args = parser.parse_args()
    export_models(args.output_dir)
