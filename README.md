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
| ROI (2D lung) | [`szabopeter/roi-swinunetr-2d`](https://huggingface.co/szabopeter/roi-swinunetr-2d) | 0.985 |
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
| GET | `/health` | Liveness probe — `{"status": "ok"}` when the models are loaded |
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
metrics but has ~4 GB of peak activations at 256³. On memory-tight
GPUs you can swap to the lighter SegResNet-small:

| Nodule model | HF repo | Params | Peak VRAM (256³, fp32) | Test mIoU | Test Dice (micro) |
|---|---|---:|---:|---:|---:|
| **DynUNet** (default) | `szabopeter/nodule-dynunet-3d` | 31.2 M | ~6 GB | **0.759** | **0.684** |
| SegResNet small | `szabopeter/nodule-segresnet-3d-small` | 20.7 M | ~2 GB | 0.739 | 0.648 |
| SegResNet wide | `szabopeter/nodule-segresnet-3d-wide` | 82.7 M | ~8 GB | 0.748 | 0.664 |

Swap via the `NODULE_DIR` env var (see [Environment variables](#environment-variables)).

## Deployment notes

- **Model loading is one-shot at startup**, so the first request after
  boot is instant — but the boot itself waits for the models to
  download (first time) and load onto the device.
- **GPU is strongly recommended.** A single 340×340×304 volume takes
  ~4 s end-to-end on an RTX-class GPU with the default DynUNet, and
  60+ seconds on CPU. CPU also uses substantial RAM (~10 GB peak) at
  256³ inference and may be OOM-killed on tight machines.
- **Peak VRAM is set by the nodule model**, not the ROI model. The 2D
  SwinUNETR ROI stage runs slice-batches (~256²) that fit in <200 MB.
- **Concurrency**: uvicorn's async handling is fine for I/O, but
  the actual inference is CUDA/CPU-bound and holds the GIL. For
  throughput, scale out with multiple uvicorn workers (`--workers N`)
  — each loads its own copy of the models, so watch VRAM.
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
