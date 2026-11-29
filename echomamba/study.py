"""Run the prespecified study and summarize its per-video test predictions."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .model import PLACEMENTS
from .train import parser, run, write_csv


def experiments():
    yield "full", "full", "proposed", 4, 1.
    yield "head", "head", "proposed", 4, 1.
    for rank in (1, 2, 4, 8, 16, 32):
        yield f"lora-r{rank}", "lora", "proposed", rank, 1.
    for placement in PLACEMENTS[1:]:
        yield f"lora-{placement}", "lora", placement, 4, 1.
    for fraction in (0.1, 0.25, 0.5):
        for method in ("full", "lora"):
            yield f"{method}-p{int(100*fraction)}", method, "proposed", 4, fraction


def render(root, runs):
    rows = []
    for name, folder in runs.items():
        result = json.loads((folder / "result.json").read_text())
        rows.append(dict(experiment=name, **result))
    write_csv(root / "all_experiments.csv", rows)
    main = [r for r in rows if r["experiment"] in ("full", "lora-r4")]
    write_csv(root / "main_comparison.csv", main)
    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    ranks = sorted((r for r in rows if r["fraction"] == 1 and r["placement"] == "proposed"),
                   key=lambda r: r["rank"])
    ax.plot([r["trainable"] for r in ranks], [r["mae"] for r in ranks], "o-", label="Proposed LoRA")
    for r in ranks:
        ax.annotate(f'r{r["rank"]}', (r["trainable"], r["mae"]), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=8)
    for r in rows:
        if r["experiment"] in ("head", "full"):
            ax.scatter(r["trainable"], r["mae"], marker="s", label=r["method"])
    ax.set(xscale="log", xlabel="Trainable parameters (log scale)", ylabel="Test MAE (EF percentage points)")
    ax.grid(alpha=.2)
    ax.margins(y=.2)
    ax.legend()
    fig.savefig(root / "efficiency.png", dpi=200)
    plt.close(fig)

    predictions = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True, layout="constrained")
    for ax, row in zip(axes, main):
        name = row["experiment"]
        with (runs[name] / "test_predictions.csv").open() as f:
            records = sorted(csv.DictReader(f), key=lambda r: r["video"])
        ids = [r["video"] for r in records]
        y, p = np.array([(float(r["ef"]), float(r["prediction"])) for r in records]).T
        predictions.append((ids, y, p))
        ax.scatter((y+p)/2, p-y, alpha=.3, s=9)
        for key, style in (("bias", "-"), ("loa_lower", "--"), ("loa_upper", "--")):
            ax.axhline(row[key], linestyle=style, color="tab:red", linewidth=1)
        ax.set(title=name, xlabel="Mean of prediction and reference EF (%)")
    axes[0].set_ylabel("Prediction minus reference (EF points)")
    fig.savefig(root / "agreement.png", dpi=200)
    plt.close(fig)
    (ids, y, full), (other_ids, other_y, lora) = predictions
    if ids != other_ids or not np.array_equal(y, other_y):
        raise ValueError("Main models must be compared on the same videos and labels")
    delta = np.abs(lora-y) - np.abs(full-y)
    rng = np.random.default_rng(42)
    boots = [rng.choice(delta, size=len(delta), replace=True).mean() for _ in range(5000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    storage = main[1]["checkpoint_bytes"]/main[0]["checkpoint_bytes"]
    text = (f"# EchoNet-Dynamic test results\n\n"
            f"The official test split contains {len(y):,} videos. The models use the epoch with "
            f"the lowest validation MAE.\n\n"
            f"| Measurement | Full fine-tuning | Proposed LoRA |\n|---|---:|---:|\n")
    fields = [("Test MAE (EF points)", "mae"), ("Test RMSE (EF points)", "rmse"),
              ("Test R²", "r2"), ("Pearson r", "pearson_r"), ("Bias (EF points)", "bias"),
              ("Lower 95% limit of agreement", "loa_lower"), ("Upper 95% limit of agreement", "loa_upper"),
              ("Predictions within 5 EF points (%)", "within_5_pp_pct"), ("Trainable parameters", "trainable"),
              ("Trainable parameters vs full (%)", "trainable_pct"), ("Mean seconds per epoch", "mean_epoch_s"),
              ("Total training seconds", "training_s"), ("Peak GPU memory (MiB)", "peak_gpu_mib"),
              ("Inference per clip (ms)", "inference_ms_clip"), ("Checkpoint bytes", "checkpoint_bytes")]
    for title, key in fields:
        values = ["undefined" if r[key] is None else format(r[key], ",.4g") if isinstance(r[key], float)
                  else f"{r[key]:,}" for r in main]
        text += f"| {title} | {values[0]} | {values[1]} |\n"
    text += (f"\nLoRA minus full MAE averaged {delta.mean():.3f} EF points, with a paired video-bootstrap "
             f"95% interval of [{lo:.3f}, {hi:.3f}]. Positive values favor full fine-tuning. "
             f"The interval captures test-sample uncertainty for these two fitted models. "
             f"The adapter and head occupy {100*storage:.2f}% of the full checkpoint.\n\n"
             "![Test MAE by parameter count](efficiency.png)\n\n"
             "![Bland–Altman plots](agreement.png)\n\n"
             "Measurements from the completed experiments appear in all_experiments.csv.\n")
    (root / "results.md").write_text(text)


def run_study(args, selected="all", epoch_limit=None):
    plan = list(experiments())
    primary = ("full", "lora-r4")
    plan.sort(key=lambda entry: primary.index(entry[0]) if entry[0] in primary else len(primary))
    if selected == "primary":
        plan = [entry for entry in plan if entry[0] in primary]
    elif selected != "all":
        plan = [entry for entry in plan if entry[0] == selected]
        if not plan:
            raise ValueError(f"Unknown experiment: {selected}")
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    runs = {}
    for name, method, placement, rank, fraction in plan:
        cfg = argparse.Namespace(**vars(args))
        cfg.method, cfg.placement, cfg.rank, cfg.fraction = method, placement, rank, fraction
        folder = root / name
        # Keep incomplete runs for inspection and start the next attempt in a fresh folder.
        attempt = 1
        while folder.exists() and not any((folder / f).is_file() for f in ("result.json", "resume.pt")):
            attempt += 1
            folder = root / f"{name}-attempt{attempt}"
        cfg.out = str(folder)
        if folder.exists():
            if json.loads((folder / "config.json").read_text()) != vars(cfg):
                raise ValueError(f"Settings differ for {folder}. Choose a new study output directory.")
        if not (folder / "result.json").exists():
            outcome = run(cfg) if epoch_limit is None else run(cfg, epoch_limit=epoch_limit)
            if outcome is None:
                print(f"Saved progress in {folder}. Attach this version's runs folder to continue.", flush=True)
                break
        runs[name] = folder
    if selected in ("primary", "all") and all(n in runs for n in primary):
        render(root, runs)
    return runs


if __name__ == "__main__":
    run_study(parser().parse_args())
