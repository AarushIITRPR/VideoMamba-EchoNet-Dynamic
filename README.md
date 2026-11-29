# VideoMamba · EchoNet-Dynamic

Estimate left ventricular ejection fraction (EF) from an apical four-chamber ultrasound video. The application serves the **completed full fine-tune** of VideoMamba-Tiny. It averages three clip estimates and returns EF as a percentage. On 1,277 held-out EchoNet-Dynamic videos, the checkpoint achieved **7.79 EF points MAE** and **10.85 EF points RMSE**.

**Course materials:** [Project statement](docs/project-statement.pdf) · [Presentation](docs/project-presentation.pdf) · [Final report with references](docs/project-report.pdf)

**Model downloads:** [Version 1.0.0 release](https://github.com/AarushIITRPR/VideoMamba-EchoNet-Dynamic/releases/tag/v1.0.0) · [SHA-256 manifest](models/manifest.json)

## Run the application

![The React workspace connected to the running EF model](docs/figures/workspace.png)

### Use the prebuilt app

Download the [Linux/amd64 Docker image](https://github.com/AarushIITRPR/VideoMamba-EchoNet-Dynamic/releases/download/v1.0.0/videomamba-echo-1.0.0-linux-amd64.tar.gz) from the release. The image includes the React interface, API, and full trained checkpoint. Use Docker Desktop in Linux-container mode on Windows, or Docker on x86-64 Linux. From the download directory:

```sh
docker load -i videomamba-echo-1.0.0-linux-amd64.tar.gz
docker run --rm -p 127.0.0.1:8000:8000 videomamba-echo:1.0.0
```

### Build from source

From the repository root, with Python 3 and Docker Compose installed:

```sh
python models/download.py
docker compose up --build
```

Open [localhost:8000](http://localhost:8000). Select an AVI, MP4 or MOV video and click **Analyze video**. The React/Tailwind frontend shows the overall EF and the start, middle and end clip values. FastAPI loads the hash-verified weights at startup and uses PyTorch for all three forward passes. The default container runs on CPU, accepts one study at a time, and deletes temporary uploads after processing. Use a video of up to 64 MiB and 2,400 frames. A CPU pass can take longer than the archived T4 timing.

### Local development

Use Python 3.12+ and Node 22+. Install the CPU build of PyTorch first if appropriate for the host.

```sh
python -m pip install -r requirements.txt
python models/download.py
cd web
npm ci
npm run build
cd ..
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

For frontend development, run `npm run dev` in `web/` with FastAPI on port 8000. Vite proxies API requests. To verify the service end to end, install `httpx` and run `python tests/smoke_inference.py`. This creates a synthetic moving clip, runs the released model and checks three-view aggregation. It needs no patient data.

| Endpoint | Use |
| --- | --- |
| `GET /api/health` | Readiness and inference device |
| `POST /api/estimate` | Send video bytes as `application/octet-stream`. Returns `ef`, `clip_ef`, zero-based `start_frames`, `frames` and `model` |
| `GET /docs` | Interactive API documentation |

```sh
curl --fail -H "Content-Type: application/octet-stream" --data-binary "@echo.avi" http://localhost:8000/api/estimate
```

## Which study produced the checkpoints?

The accompanying archive and the final presentation describe **two different training protocols**. They share a VideoMamba backbone. Their adapter placements, trainable parameter counts and EF heads differ.

| Protocol | Updated weights | Available evidence |
| --- | --- | --- |
| Archived full tuning · deployed | Entire backbone and EF head, 6,933,121 parameters | Completed 20 epochs, best weights at epoch 20, 1,277 paired test estimates |
| Archived rank-4 LoRA | Input-projection content rows in blocks 1–12 and gate rows in blocks 13–24, plus a trainable EF head. 55,489 trainables | Resume state after epoch 17 of 20. Lowest saved validation MAE 5.338 at epoch 15. Test evaluation is pending |
| Four-target course study | Patch kernel, state-write, state-read and step-expansion weights in both directions. Fixed EF head | Report tables, a reproducible 33-fit design and separate notebooks. The archive contains no trained checkpoints for this protocol |

The full and partial rank-4 runs both use all 7,465 training videos. Comparing the LoRA validation score to the full model's test score would mix splits. Use their validation curves for the comparison the archive supports. The course study has a separate [rank-by-fraction heatmap](docs/figures/course/rank-fraction.pdf) and [adapter-cost comparison](docs/figures/course/variant-costs.pdf).

![Validation MAE across completed epochs for the archived full and LoRA runs](docs/figures/validation.png)

## Model architecture

![Bidirectional VideoMamba and spatiotemporal scan, reproduced from presentation slide 10](docs/figures/video-sequence.png)

1. **Sample the clip.** Decode the ultrasound to grayscale, resize to 112 × 112, sample 32 frames at stride two, repeat grayscale across three channels and apply ImageNet normalization. Indices past the final frame repeat the last frame. Test offsets are start, middle and end.
2. **Make tokens.** A 3D convolution with kernel and stride (1, 16, 16) yields 49 patches per frame, each 192-dimensional. Spatial and temporal positions and a class token give a sequence of 1,569 tokens. The pretrained 14 × 14 spatial grid is interpolated to 7 × 7 during transfer from Kinetics-400.
3. **Mix forward and backward.** Each of 24 RMS-normalized residual blocks projects to a content and a gate branch. A depthwise convolution mixes neighboring tokens. Each direction learns input-dependent write and read vectors and positive time steps. A selective scan carries 16 state coordinates per inner channel. Summing the aligned directions lets the class token receive information from later frames.
4. **Read out EF.** A scalar head projects the normalized final class token to a clip estimate. The video estimate is the arithmetic mean of the three clip estimates, expressed in EF percentage points.

![Mamba projections and the selective state update, adapted from presentation slide 6](docs/figures/selective-state.png)

For one state coordinate, the recurrence is `h[t] = exp(Δ[t] A) h[t−1] + Δ[t] B[t] u[t]`. The readout weights C[t] turn that state into an output; a skip term and a gate control what passes to the residual stream. The slide identifies candidate targets. The table above specifies which targets each training protocol actually updates. See [VideoMamba](https://arxiv.org/abs/2403.06977), [Mamba](https://arxiv.org/abs/2312.00752) and the [EchoNet-Dynamic study](https://doi.org/10.1038/s41586-020-2145-8).

## Held-out evaluation

| Full model metric | Value |
| --- | ---: |
| Test MAE / RMSE (EF points) | 7.793 / 10.854 |
| R² / Pearson r | 0.212 / 0.515 |
| Mean signed error (estimate minus reference) | +1.315 EF points |
| Bland–Altman lower / upper limit | −19.810 / +22.440 EF points |
| Within 5 EF points | 44.95% |
| Training time / peak allocated GPU memory | 5.39 h / 2,388 MiB |
| Median inference latency on Tesla T4 | 33.08 ms per clip |

![Estimated versus reference EF on the test split](docs/figures/reference-vs-estimate.png)

![Bland–Altman agreement on the same held-out videos](docs/figures/agreement.png)

Both plots display binned video counts; the agreement lines use the original unbinned errors. The wide limits matter when interpreting any single video. This is a research demonstration, with no clinical deployment validation. Exact metrics are in [the archived result](results/full/result.json).

## Notebooks and training

Install `requirements-study.txt` in the training environment. CUDA training additionally needs a matching CUDA-enabled PyTorch installation and the Mamba selective-scan extension. The archived run used PyTorch 2.11.0+cu130 on one Tesla T4. For the four-target study, install `ninja packaging wheel`, then `python -m pip install --no-build-isolation mamba-ssm==2.3.2.post1` against the active Torch/CUDA combination. The CPU inference container needs no CUDA extension.

Obtain the dataset through the [EchoNet-Dynamic project](https://echonet.github.io/dynamic/). Set `ECHO_DATA` to the extracted directory containing `FileList.csv` and `Videos/`. Run `python models/download.py --all`. Start Jupyter from the cloned project; each notebook imports modules from the checkout.

| Notebook | Purpose |
| --- | --- |
| [01 · Data and clips](notebooks/01_data_and_clips.ipynb) | Audit official split sizes and visualize a normalized frame |
| [02 · Backbone and adapters](notebooks/02_backbone_and_adapters.ipynb) | Inspect layers and parameter budgets |
| [03 · Archived training](notebooks/03_archive_training.ipynb) | Train or resume full tuning and content/gate LoRA |
| [04 · Restricted ablations](notebooks/04_restricted_ablation.ipynb) | Run the report's 33-fit design with an epoch budget |
| [05 · Results and agreement](notebooks/05_results_and_agreement.ipynb) | Inspect saved metrics, curves and comparison plots |
| [06 · Checkpoint inference](notebooks/06_checkpoint_inference.ipynb) | Score a local research video with the deployed weights |

For a particular four-target study run, set `ECHO_PRETRAINED` to the downloaded K400 file, `ECHO_RUNS` to a writable directory and optionally `ECHO_PRIOR_RUNS` to a previously saved restricted-study directory **before importing training modules**. The study compares dense tuning and LoRA across 1, 10, 25, 50 and 100% labels, ranks 1, 2, 4, 8 and 12, plus DoRA, Conv-LoRA and AdaLoRA at 50% and target rank 4. Select by validation MAE; each test video contributes one three-view estimate.

## Checkpoints

| Release attachment | Contents |
| --- | --- |
| [full-best.pt](https://github.com/AarushIITRPR/VideoMamba-EchoNet-Dynamic/releases/download/v1.0.0/full-best.pt) | Standalone state dictionary for the deployed EF model |
| [lora-r4-resume.pt](https://github.com/AarushIITRPR/VideoMamba-EchoNet-Dynamic/releases/download/v1.0.0/lora-r4-resume.pt) | Current and best adapter/head tensors, optimizer, sampler and RNG state |
| [lora-r4-partial-merged.pt](https://github.com/AarushIITRPR/VideoMamba-EchoNet-Dynamic/releases/download/v1.0.0/lora-r4-partial-merged.pt) | Standalone research export of the best saved LoRA epoch (15); no held-out metrics |
| [K400 pretrained weights](https://github.com/AarushIITRPR/VideoMamba-EchoNet-Dynamic/releases/download/v1.0.0/videomamba_t16_k400_f32_res224.pth) | Original [OpenGVLab VideoMamba-Tiny initialization](https://huggingface.co/OpenGVLab/VideoMamba) |

To resume archived LoRA training, put a copy of `artifacts/lora-r4-resume.pt` at `runs/lora-r4/resume.pt` and select LoRA in notebook 03. Use the original data manifest, Tesla T4 and training settings. The training loader verifies the manifest digest. To reconstruct the merged partial model, run `python models/export_lora.py`. The release stores the large binary files separately from Git history.

## Reproduce the figures

From the repository root:

```sh
python plots/validation.py
python plots/regression.py
python plots/agreement.py
python plots/restricted_study.py results/course-table.csv docs/figures/course --course-table
```

The validation figure uses the two epoch logs. The paired and agreement figures use [binned counts](results/density.json). To recreate those counts and check metrics from an authorized copy of the archive, run `python plots/prepare_density.py /path/to/results.zip`. To render a completed four-target study, run `python plots/restricted_study.py /path/to/measured_ablation.csv figures/`. Raw videos and dataset filenames are excluded from this repository.


## Source layout

- [echomamba/](echomamba/) — VideoMamba backbone, datasets, evaluation, archived training and inference.
- [echomamba/restricted/](echomamba/restricted/) — four-target adapters, resource accounting and resumable training.
- [api/](api/) and [web/](web/) — FastAPI inference and the React/Tailwind client.
- [models/](models/) — downloads, integrity checks and adapter export.
- [plots/](plots/), [results/](results/) and [docs/](docs/) — reproducible plots, aggregate results and course deliverables.

**Project team:** Aarush Gupta and Arjun Aggarwal · AI512, IIT Ropar. Project presentation images retain the original diagram credits.
**Mentor** Sahil Sir
**Faculty** Vandana Bharti Ma'am & Abhinav Sir
