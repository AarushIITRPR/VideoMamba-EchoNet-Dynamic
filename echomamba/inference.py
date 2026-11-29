"""Inference for the complete full-tuning checkpoint."""
import hashlib
import json
import math
from pathlib import Path
import torch
from .model import VideoMambaEF
from .data import decode_frames, normalized_views

ROOT = Path(__file__).resolve().parents[1]

def load_model(path, device="cpu"):
    path = Path(path)
    expected = json.loads((ROOT/"models/manifest.json").read_text())["full-best.pt"]["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Expected the released full-best.pt checkpoint")
    model = VideoMambaEF()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    return model.eval().to(device)

@torch.inference_mode()
def estimate(model, path):
    frames = decode_frames(path, max_frames=2400)
    end = max(0, len(frames)-63)
    offsets = [0, end//2, end]
    views = normalized_views(frames, offsets)
    device = next(model.parameters()).device
    scores = []
    for view in views:
        scores.append(float(model(view.unsqueeze(0).to(device)).item()))
    if not all(math.isfinite(s) for s in scores):
        raise RuntimeError("Non-finite model output")
    return {"ef":sum(scores)/3, "clip_ef":scores, "start_frames":offsets,
            "frames":len(frames), "model":"VideoMamba-Tiny / full"}
