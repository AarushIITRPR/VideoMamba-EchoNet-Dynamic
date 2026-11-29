import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import EchoVideos, manifest
from .metrics import accuracy
from .model import PLACEMENTS, adapt, merge, pretrained_model


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    rows = []
    for clips, labels, names in loader:
        # Sequential views cap peak memory. Every video contributes exactly once.
        values = torch.stack([model(view.to(device)) for view in clips.unbind(1)]).mean(0).cpu()
        rows.extend(dict(video=n, ef=y, prediction=p) for n, y, p in zip(names, labels.tolist(), values.tolist()))
    return rows


@torch.inference_mode()
def latency(model, sample, device):
    sample = sample[:1, 0].to(device)
    for _ in range(5):
        model(sample)
    times = []
    for _ in range(20):
        sync(device)
        start = time.perf_counter()
        model(sample)
        sync(device)
        times.append(1000 * (time.perf_counter() - start))
    return float(np.median(times))


def restore_parameters(trained, snapshot):
    if set(snapshot) != set(trained):
        raise ValueError("Trainable checkpoint schema mismatch")
    with torch.no_grad():
        for name, parameter in trained.items():
            parameter.copy_(snapshot[name])


def run(args, model_factory=pretrained_model, dataset_factory=EchoVideos, epoch_limit=None):
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        raise ValueError("Epochs, batch size and learning rate must be positive")
    out = Path(args.out)
    if epoch_limit is not None and epoch_limit < 1:
        raise ValueError("The per-session epoch limit must be positive")
    resume_path = out / "resume.pt"
    out.mkdir(parents=True, exist_ok=resume_path.exists() and not (out / "result.json").exists())
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    splits = manifest(args.data)
    train_set = dataset_factory(splits["TRAIN"], True, args.seed, args.fraction)
    eval_sets = [dataset_factory(splits[s], False, args.seed) for s in ("VAL", "TEST")]
    common = dict(batch_size=args.batch_size, num_workers=args.workers)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train_set, shuffle=True, generator=generator, **common)
    val, test = [DataLoader(s, shuffle=False, **common) for s in eval_sets]
    model = model_factory(args.weights)
    full_count = sum(p.numel() for p in model.parameters())
    adapt(model, args.method, args.placement, args.rank)
    model.to(device)
    trained = {n: p for n, p in model.named_parameters() if p.requires_grad}
    n_train = sum(p.numel() for p in trained.values())
    optimizer = torch.optim.AdamW(trained.values(), lr=args.lr, weight_decay=0.)
    best = math.inf
    history = []
    peak = 0
    checkpoint = out / "best.pt"
    config = vars(args).copy()
    data_digest = hashlib.sha256((Path(args.data) / "FileList.csv").read_bytes()).hexdigest()
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    best_state = {}
    best_epoch = 0
    if resume_path.exists():
        state = torch.load(resume_path, weights_only=True, map_location="cpu")
        # Mount points can change between Kaggle sessions and local clones.
        # The manifest digest and pretrained weight checksum identify the inputs.
        path_fields = {"data", "out", "weights"}
        saved_settings = {k: v for k, v in state["config"].items() if k not in path_fields}
        settings = {k: v for k, v in config.items() if k not in path_fields}
        if (saved_settings, state["data_digest"], state["hardware"]) != (settings, data_digest, hardware):
            raise ValueError("The checkpoint requires matching settings, manifest and device model.")
        restore_parameters(trained, state["current"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["sampler_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        best, best_epoch, best_state = state["best"], state["best_epoch"], state["best_state"]
        history, peak = state["history"], state["peak"]
        del state
        print(f"Restored {len(history)} completed epochs from {resume_path}", flush=True)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    write_csv(out / "train_videos.csv", [dict(video=p.name) for p, _ in train_set.rows])
    stop = args.epochs if epoch_limit is None else min(args.epochs, len(history) + epoch_limit)
    for epoch in range(len(history), stop):
        train_set.epoch = epoch
        model.train()
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for clips, labels, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = (model(clips[:, 0].to(device)) - labels.to(device)).square().mean()
            loss.backward()
            optimizer.step()
        sync(device)
        elapsed = time.perf_counter() - start
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        validation = predict(model, val, device)
        score = float(np.mean([abs(r["prediction"] - r["ef"]) for r in validation]))
        if not math.isfinite(score):
            raise ValueError("Non-finite validation MAE")
        history.append(dict(epoch=epoch + 1, train_seconds=elapsed, val_mae=score,
                            train_and_val_seconds=time.perf_counter() - start))
        current = {name: p.detach().to("cpu", copy=True) for name, p in trained.items()}
        if score < best:
            best, best_epoch, best_state = score, epoch + 1, current
        # Commit the best and latest weights, optimizer and sampler together.
        temp = resume_path.with_suffix(".tmp")
        torch.save(dict(current=current, optimizer=optimizer.state_dict(), sampler_rng=generator.get_state(),
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device)
                        if device.type == "cuda" else None, best=best, best_epoch=best_epoch,
                        best_state=best_state, history=history, peak=peak, config=config,
                        data_digest=data_digest, hardware=hardware), temp)
        temp.replace(resume_path)
        write_csv(out / "epochs.csv", history)
        print(f"{out.name} epoch {epoch+1}/{args.epochs} | validation MAE {score:.2f} | "
              f"training + validation {history[-1]['train_and_val_seconds']/60:.1f} min", flush=True)
    if stop < args.epochs:
        return None
    torch.save(best_state, checkpoint)
    restore_parameters(trained, best_state)
    model.eval()
    sample = next(iter(val))[0]
    with torch.inference_mode():
        before = model(sample[:1, 0].to(device))
    merge(model)
    with torch.inference_mode():
        torch.testing.assert_close(model(sample[:1, 0].to(device)), before, atol=1e-4, rtol=1e-4)
    rows = predict(model, test, device)
    write_csv(out / "test_predictions.csv", rows)
    result = accuracy([r["ef"] for r in rows], [r["prediction"] for r in rows])
    seconds = sum(e["train_seconds"] for e in history)
    result.update(method=args.method, placement=args.placement if args.method == "lora" else None,
                  rank=args.rank if args.method == "lora" else None, fraction=args.fraction,
                  train_videos=len(train_set), test_videos=len(rows), best_epoch=best_epoch,
                  val_mae=best, trainable=n_train, trainable_pct=100*n_train/full_count,
                  mean_epoch_s=seconds/len(history), training_s=seconds,
                  peak_gpu_mib=peak/2**20 if device.type == "cuda" else None,
                  inference_ms_clip=latency(model, sample, device), checkpoint_bytes=checkpoint.stat().st_size,
                  device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  torch_version=str(torch.__version__))
    temp = out / "result.json.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False))
    temp.replace(out / "result.json")
    resume_path.unlink(missing_ok=True)
    return result


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="EchoNet-Dynamic root containing FileList.csv and Videos/")
    p.add_argument("--out", required=True, help="New output directory for this run")
    p.add_argument("--weights", help="Local path to the official pretrained checkpoint")
    p.add_argument("--method", choices=["full", "lora", "head"], default="lora")
    p.add_argument("--placement", choices=PLACEMENTS, default="proposed")
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--fraction", type=float, default=1.)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    return p


if __name__ == "__main__":
    print(json.dumps(run(parser().parse_args()), indent=2))
