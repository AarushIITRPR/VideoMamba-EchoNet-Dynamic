"""One target per video, with reproducible clip offsets and nested training subsets."""
import csv
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None, None]


def stable_key(seed, name):
    return hashlib.sha256(f"{seed}/{name}".encode()).digest()


def manifest(root):
    splits = {s: [] for s in ("TRAIN", "VAL", "TEST")}
    seen = set()
    with (Path(root) / "FileList.csv").open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            split = row["Split"].strip().upper()
            name = row["FileName"].strip()
            if not name.lower().endswith(".avi"):
                name += ".avi"
            ef = float(row["EF"])
            if split not in splits or name in seen or not 0 <= ef <= 100:
                raise ValueError(f"Invalid split, repeated video or invalid EF for {name}")
            path = Path(root) / "Videos" / name
            if not path.is_file():
                raise FileNotFoundError(path)
            splits[split].append((path, ef))
            seen.add(name)
    if not all(splits.values()):
        raise ValueError("FileList.csv needs TRAIN, VAL and TEST rows")
    return splits


class EchoVideos(Dataset):
    def __init__(self, rows, training, seed, fraction=1., frames=32, stride=2, size=112):
        if not 0 < fraction <= 1 or (not training and fraction != 1):
            raise ValueError("Only the training split can be subsampled")
        ordered = sorted(rows, key=lambda row: stable_key(seed, row[0].name))
        self.rows = ordered[:max(1, math.floor(len(rows) * fraction))]
        self.training, self.seed, self.epoch = training, seed, 0
        self.frames, self.stride, self.size = frames, stride, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, ef = self.rows[i]
        frames = decode_frames(path, self.size)
        end = max(0, len(frames) - 1 - (self.frames - 1) * self.stride)
        if self.training:
            key = stable_key(self.seed, f"{self.epoch}/{path.name}")
            starts = [int.from_bytes(key[:8], "little") % (end + 1)]
        else:
            starts = [0, end // 2, end]
        return normalized_views(frames, starts, self.frames, self.stride), torch.tensor(ef, dtype=torch.float32), path.name

def decode_frames(path, size=112, max_frames=None):
    video = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if gray.shape != (size, size):
                gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
            frames.append(gray)
            if max_frames and len(frames)>max_frames:
                raise ValueError('Video exceeds the frame limit')
    finally:
        video.release()
    if not frames:
        raise ValueError(f"No decodable frames in {path}")
    return frames

def normalized_views(frames, starts, num_frames=32, stride=2):
    offsets = np.arange(num_frames) * stride
    frames = np.stack(frames)
    clips = []
    for start in starts:
        ids = np.minimum(start + offsets, len(frames) - 1)
        gray = torch.from_numpy(frames[ids]).float().div_(255)
        clips.append((gray.unsqueeze(0) - MEAN) / STD)
    return torch.stack(clips)
