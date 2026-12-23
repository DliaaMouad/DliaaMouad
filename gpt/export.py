"""Shrink a trained checkpoint to 8-bit numbers so the Solenne app can run it on a phone.

    python export.py business.pt ../solenne/gpt.json
"""
import base64
import json
import sys

import torch


def quantize(w):
    """Each row keeps one scale and stores its weights as whole numbers from -127 to 127."""
    w = torch.atleast_2d(w.float().cpu())
    scale = w.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
    return scale, (w / scale).round().to(torch.int8)


def export(ckpt, path):
    b64 = lambda t: base64.b64encode(t.contiguous().numpy().tobytes()).decode()
    tensors = {}
    for name, w in ckpt["model"].items():
        if name != "head.weight":  # the same numbers as tok_emb.weight
            scale, small = quantize(w)
            tensors[name] = [*small.shape, b64(scale), b64(small)]
    with open(path, "w") as f:
        json.dump({"config": ckpt["config"], "merges": ckpt["merges"], "tensors": tensors}, f)


if __name__ == "__main__":
    export(torch.load(sys.argv[1], map_location="cpu", weights_only=True), sys.argv[2])
