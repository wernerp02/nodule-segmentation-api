# Lung Nodule Segmentation — HTTP API

A minimal, self-contained FastAPI service that runs a two-stage lung
nodule segmentation pipeline on a raw chest CT and returns a binary
nodule mask.

- **Stage 1 — ROI**: 2D per-slice SwinUNETR predicts a lung mask on
  each axial slice, from which a 3D lung bounding box is derived.
- **Stage 2 — Nodule**: the CT is cropped to the lung bbox, resampled
  to 256³, and a 3D DynUNet segments nodules inside that crop. The
  prediction is then resampled back to the input volume.

Model weights are pulled from HuggingFace on first startup and cached.
The default combo is the one reported as the paper's best test-set
model pairing:

| Stage | Repo | Test mIoU |
|---|---|---|
| ROI (2D lung) | [`szabopeter/roi-swinunetr-2d`](https://huggingface.co/szabopeter/roi-swinunetr-2d) | 0.983 |
| Nodule (3D)   | [`szabopeter/nodule-dynunet-3d`](https://huggingface.co/szabopeter/nodule-dynunet-3d) | 0.759 |

Both are public — no HuggingFace token required.

## Quickstart

```bash
git clone https://github.com/wernerp02/nodule-segmentation-api.git
cd nodule-segmentation-api
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8000
```

Then, from another terminal:

```bash
curl -X POST http://localhost:8000/predict \
     -F "file=@your_ct_scan.npz" \
     -D headers.txt -o nodule_mask.npz
```

`your_ct_scan.npz` must contain a `data` array of shape `(1, H, W, D)`,
`float32`, values in `[0, 1]` (see [Input format](#input-format)
below). The response body is another `.npz` with the same shape,
`uint8`, values in `{0, 1}`. Metadata (lung bbox, voxel counts, per-stage
timings) is returned in the `X-*` response headers.

## Install

Python 3.10+ recommended.

```bash
pip install -r requirements.txt
```

Installs `torch`, `monai`, `numpy`, `pyyaml`, `fastapi`, `uvicorn`,
`huggingface_hub`, `python-multipart`. If you already have PyTorch with
CUDA installed, pip will keep your existing build.

## Run

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

On first startup the ROI and nodule model weights are downloaded from
HuggingFace (~150 MB combined) into your local `huggingface_hub`
cache. Subsequent starts reuse the cached weights and are instant.

The service uses CUDA if available, CPU otherwise. GPU is strongly
recommended for anything beyond a smoke test (see [Deployment
notes](#deployment-notes)).

### Environment variables

| Var | Purpose |
|---|---|
| `ROI_DIR` | Path to a local directory containing `model.pth` + `config.yaml` for the ROI model. Overrides the HuggingFace download. |
| `NODULE_DIR` | Same, for the nodule model. |
| `HF_TOKEN` | Only needed if you point at a *private* HuggingFace repo. The default public repos require no token. |
| `ROI_REPO` / `NODULE_REPO` | Override the HuggingFace repo ids. |
| `ROI_REVISION` / `NODULE_REVISION` | Pin a HF revision (branch/tag/commit, default `main`). Pin a commit hash to freeze the served model — otherwise a new upload to the repo silently changes behaviour. |
| `DEVICE` | Force `cuda` or `cpu` (default: `cuda` if available, silent CPU fallback otherwise). |
| `BBOX_PADDING` | Lung-bbox padding in voxels (default 20). |
| `ROI_BATCH` | ROI slices per forward pass (default 32). |
| `MIN_LUNG_VOXELS` | Minimum predicted lung voxels for bbox derivation (default 1000); below it `/predict` returns 422. |
| `MAX_UPLOAD_MB` | Reject uploads larger than this (default 512, HTTP 413). |
| `API_KEY` | When set, clients must send it as the `X-API-Key` header (401 otherwise). Unset = no auth. |
| `CORS_ORIGINS` | Comma-separated origins to allow. Unset = CORS disabled. |

Example — pointing at a locally cached lighter nodule model to reduce
VRAM pressure:

```bash
huggingface-cli download szabopeter/nodule-segresnet-3d-small \
    --local-dir ./ckpts/nodule_small
NODULE_DIR=./ckpts/nodule_small uvicorn server:app --host 0.0.0.0 --port 8000
```

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Service + loaded model info (device, HF repos, params) |
| GET | `/health` | Readiness probe — HTTP 200 `{"status": "ok"}` when the models are loaded, HTTP 503 (`loading` / `error` + detail) otherwise |
| POST | `/predict` | Full pipeline. Body: multipart form, field `file` = one `.npz` |
| GET | `/docs` | Auto-generated Swagger UI (FastAPI default) |

`POST /predict` returns the nodule mask as a binary `.npz` body plus
these metadata headers:

```
X-CT-Shape            "(H,W,D)"
X-Bbox                "h0,h1,w0,w1,d0,d1"     lung bbox in input coords
X-Lung-Voxels         int
X-Nodule-Voxels       int
X-Duration-Roi-Ms     float
X-Duration-Nodule-Ms  float
X-Duration-Total-Ms   float
```

## Calling it

### curl

```bash
curl -X POST http://localhost:8000/predict \
     -F "file=@path/to/case.npz" \
     -D headers.txt \
     -o nodule_mask.npz

cat headers.txt   # see the X-Nodule-Voxels / X-Duration-* etc.
```

### Python

Minimal:

```python
import requests, numpy as np

with open("case.npz", "rb") as f:
    r = requests.post("http://localhost:8000/predict", files={"file": f})
r.raise_for_status()

open("nodule_mask.npz", "wb").write(r.content)
mask = np.load("nodule_mask.npz")["data"]      # (1, H, W, D) uint8
print(f"nodule voxels: {r.headers['X-Nodule-Voxels']}")
```

Or use the bundled client:

```bash
python client_example.py path/to/case.npz --out nodule_mask.npz
```

## Input format

The `.npz` you upload must contain a `data` key with:

- **shape** `(1, H, W, D)` — channel-first, single CT channel
- **dtype** `float32`
- **value range** `[0, 1]` — Hounsfield Units clipped to `[-1000, +400]`
  and linearly rescaled to `[0, 1]`

Any spacing / affine metadata in the `.npz` is ignored by the API; the
returned mask is at the input's native voxel grid.

Sample preprocessing from a raw DICOM series is not included here; the
API expects data already in the format the training pipeline uses. See
the [training demo repo](https://github.com/wernerp02/nodule-segmentation-demo)
for a preprocessing script.

## Output format

The response body is a `.npz` with:

- `data`: shape `(1, H, W, D)`, dtype `uint8`, binary `{0=background, 1=nodule}`
- Same voxel grid as the input

Metadata in the HTTP response headers (see [Endpoints](#endpoints)).

## Model options

The default DynUNet nodule model gives the paper's best test-set
metrics but has ~6 GB of peak activations at 256³. On memory-tight
GPUs you can swap to the lighter SegResNet-small:

| Nodule model | HF repo | Params | Peak VRAM (256³, fp32) | Test mIoU | Test Dice (micro) |
|---|---|---:|---:|---:|---:|
| **DynUNet** (default) | `szabopeter/nodule-dynunet-3d` | 31.2 M | ~6 GB | **0.759** | **0.684** |
| SegResNet small | `szabopeter/nodule-segresnet-3d-small` | 20.7 M | ~2 GB | 0.739 | 0.648 |
| SegResNet wide | `szabopeter/nodule-segresnet-3d-wide` | 82.7 M | ~8 GB | 0.748 | 0.664 |

Swap via the `NODULE_DIR` env var (see [Environment variables](#environment-variables)).

## Deployment notes

- **Model loading is one-shot at startup**; the boot itself waits for
  the models to download (first time) and load onto the device. The
  very first `/predict` still pays a one-off CUDA-context/cuDNN
  warm-up of a few seconds; subsequent requests are steady-state.
- **GPU is strongly recommended.** A single 340×340×304 volume takes
  ~4 s end-to-end on an RTX-class GPU with the default DynUNet, and
  60+ seconds on CPU. CPU also uses substantial RAM (~10 GB peak) at
  256³ inference and may be OOM-killed on tight machines.
- **Peak VRAM is set by the nodule model**, not the ROI model. The 2D
  SwinUNETR ROI stage runs slice-batches (~256²) that fit in <200 MB.
- **Concurrency**: `/predict` runs on the threadpool and inference is
  serialized with an internal lock (the models are shared), so one slow
  request no longer blocks `/health`. For throughput, scale out with
  multiple uvicorn workers (`--workers N`) — each loads its own copy of
  the models, so watch VRAM.
- **Error responses**: 400 malformed input · 401 bad/missing API key ·
  413 upload too large · 422 too few lung voxels for a bbox ·
  500 inference error (sanitized; full traceback only in the server
  log) · 503 models not loaded (body carries the startup error).
- **Security defaults**: no auth and no CORS unless `API_KEY` /
  `CORS_ORIGINS` are set, and no rate limiting at all — do not expose
  the service on a public interface without a reverse proxy in front.
- **CLI alternative**: `inference.py` runs the same two-stage pipeline
  (and additionally a single-model 3-class joint pipeline via
  `--joint-dir`) offline, without the HTTP layer — see its `--help`.
- **No batching**: each `POST /predict` runs the pipeline on a single
  volume. If you need throughput on many small CTs, front the service
  with a queue rather than trying to batch inside a single request.

## Related repositories

- **Training demo** — [`wernerp02/nodule-segmentation-demo`](https://github.com/wernerp02/nodule-segmentation-demo):
  the full training pipeline, configs, and reports that produced the
  weights this API serves.
- **Model weights** — [`szabopeter` on HuggingFace](https://huggingface.co/szabopeter):
  all 9 published model repos (2× ROI, 3× two-stage nodule, 4× joint).

## License

Apache 2.0 — see [LICENSE](LICENSE).

The model weights on HuggingFace are separately licensed by their
respective repos (also Apache 2.0 at time of writing).

**Not a medical device. Research use only.**
