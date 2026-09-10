"""FastAPI service that runs the two-stage nodule pipeline on a raw CT.

Default model combo (paper's best test-set numbers):
    - ROI:    szabopeter/roi-swinunetr-2d           (test mIoU 0.983)
    - Nodule: szabopeter/nodule-dynunet-3d          (test mIoU 0.759)

Endpoints:
    GET  /                → { name, status, models, device }
    GET  /health          → { status }   (HTTP 503 until models are ready)
    POST /predict         → binary .npz body (out['data'] uint8 {0,1})
                            plus metadata in HTTP response headers.

Request body: multipart/form-data with field `file` = one .npz whose
`data` key has shape (1, H, W, D), float32, values in [0, 1].

Environment variables (all optional):
    ROI_DIR / NODULE_DIR      local dir with model.pth + config.yaml
                              (skips the HuggingFace download)
    ROI_REPO / NODULE_REPO    override the HuggingFace repo ids
    ROI_REVISION / NODULE_REVISION
                              pin a HF revision (branch, tag or commit
                              hash; default "main"). Pin a commit hash to
                              freeze the served model.
    HF_TOKEN                  HuggingFace token for private repos
    DEVICE                    "cuda" | "cpu" (default: cuda if available)
    BBOX_PADDING              bbox padding in voxels        (default 20)
    ROI_BATCH                 ROI slices per forward        (default 32)
    MIN_LUNG_VOXELS           bbox derivation threshold     (default 1000)
    MAX_UPLOAD_MB             reject larger uploads         (default 512)
    API_KEY                   when set, clients must send it in the
                              X-API-Key request header
    CORS_ORIGINS              comma-separated origins to allow (CORS is
                              off when unset)

Run:
    pip install -r requirements.txt
    uvicorn server:app --host 0.0.0.0 --port 8000
"""

import io
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

# Make the co-located inference.py and model.py importable regardless of cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import (          # noqa: E402
    compute_bbox,
    load_config,
    load_weights,
    run_nodule,
    run_roi,
)
from model import build_model    # noqa: E402

log = logging.getLogger("uvicorn.error")

ROI_REPO    = os.environ.get("ROI_REPO",    "szabopeter/roi-swinunetr-2d")
NODULE_REPO = os.environ.get("NODULE_REPO", "szabopeter/nodule-dynunet-3d")

BBOX_PADDING    = int(os.environ.get("BBOX_PADDING", "20"))
ROI_BATCH       = int(os.environ.get("ROI_BATCH", "32"))
MIN_LUNG_VOXELS = int(os.environ.get("MIN_LUNG_VOXELS", "1000"))
MAX_UPLOAD_MB   = int(os.environ.get("MAX_UPLOAD_MB", "512"))
API_KEY         = os.environ.get("API_KEY")


# ── model state ─────────────────────────────────────────────────────────────

class ModelBundle:
    def __init__(self):
        self.roi_model = None
        self.roi_cfg   = None
        self.roi_size  = (256, 256)
        self.nod_model = None
        self.nod_cfg   = None
        self.nod_size  = (256, 256, 256)
        self.device    = None
        self.info      = {}
        self.error     = None          # startup failure message, if any
        self.lock      = threading.Lock()


STATE = ModelBundle()


def _resolve_dir(env_var: str, hf_repo: str, rev_var: str) -> Path:
    """Return a local directory containing model.pth + config.yaml, downloading
    from HuggingFace if necessary."""
    override = os.environ.get(env_var)
    if override:
        p = Path(override)
        if not p.is_dir():
            raise RuntimeError(f"{env_var}={p} is not a directory")
        return p
    # Lazy import so the API can run without huggingface_hub installed if the
    # user pre-downloads via ROI_DIR / NODULE_DIR.
    from huggingface_hub import snapshot_download
    token = os.environ.get("HF_TOKEN")
    revision = os.environ.get(rev_var, "main")
    print(f"[startup] downloading {hf_repo}@{revision} from HuggingFace ...", flush=True)
    local = snapshot_download(repo_id=hf_repo, token=token, revision=revision,
                              allow_patterns=["config.yaml", "model.pth"])
    return Path(local)


def _target_size(cfg: dict, default: tuple) -> tuple:
    ts = cfg.get("preprocessing", {}).get("target_size", list(default))
    return tuple(int(v) for v in ts)


def load_models():
    device_env = os.environ.get("DEVICE")
    device = torch.device(device_env) if device_env else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ROI
    roi_dir = _resolve_dir("ROI_DIR", ROI_REPO, "ROI_REVISION")
    roi_cfg = load_config(roi_dir / "config.yaml")
    roi_model = build_model(roi_cfg["model"]).to(device).eval()
    load_weights(roi_model, roi_dir / "model.pth")

    # Nodule
    nod_dir = _resolve_dir("NODULE_DIR", NODULE_REPO, "NODULE_REVISION")
    nod_cfg = load_config(nod_dir / "config.yaml")
    nod_model = build_model(nod_cfg["model"]).to(device).eval()
    load_weights(nod_model, nod_dir / "model.pth")

    STATE.roi_model = roi_model
    STATE.roi_cfg   = roi_cfg
    STATE.roi_size  = _target_size(roi_cfg, (256, 256))
    STATE.nod_model = nod_model
    STATE.nod_cfg   = nod_cfg
    STATE.nod_size  = _target_size(nod_cfg, (256, 256, 256))
    STATE.device    = device
    STATE.info = {
        "device":        str(device),
        "roi_repo":      ROI_REPO,
        "roi_dir":       str(roi_dir),
        "roi_arch":      roi_cfg["model"].get("name"),
        "roi_params":    sum(p.numel() for p in roi_model.parameters()),
        "nodule_repo":   NODULE_REPO,
        "nodule_dir":    str(nod_dir),
        "nodule_arch":   nod_cfg["model"].get("name"),
        "nodule_params": sum(p.numel() for p in nod_model.parameters()),
    }
    print(f"[startup] ready. device={device}  "
          f"roi={STATE.info['roi_arch']} ({STATE.info['roi_params']/1e6:.1f} M)  "
          f"nodule={STATE.info['nodule_arch']} ({STATE.info['nodule_params']/1e6:.1f} M)",
          flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Models may be pre-injected (tests); don't reload or fail over them.
    if STATE.roi_model is None:
        try:
            load_models()
        except Exception as e:                    # keep serving: /health says why
            STATE.error = f"{type(e).__name__}: {e}"
            log.exception("model loading failed")
    yield


app = FastAPI(
    title="Lung Nodule Segmentation API",
    description=(
        "Two-stage nodule segmentation: 2D ROI (SwinUNETR) predicts a lung "
        "bbox, then a 3D nodule model (DynUNet) segments nodules inside "
        "that crop. See POST /predict."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

_cors = os.environ.get("CORS_ORIGINS")
if _cors:
    from fastapi.middleware.cors import CORSMiddleware
    app.add_middleware(CORSMiddleware,
                       allow_origins=[o.strip() for o in _cors.split(",")],
                       allow_methods=["*"], allow_headers=["*"])


def require_api_key(x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "missing or invalid X-API-Key header")


# ── routes ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    ready = STATE.roi_model is not None and STATE.nod_model is not None
    return {"service": "Lung Nodule Segmentation API",
            "version": app.version,
            "status": "ok" if ready else ("error" if STATE.error else "loading"),
            **STATE.info}


@app.get("/health")
def health():
    ready = STATE.roi_model is not None and STATE.nod_model is not None
    if ready:
        return {"status": "ok"}
    body = {"status": "error" if STATE.error else "loading"}
    if STATE.error:
        body["detail"] = STATE.error
    return JSONResponse(status_code=503, content=body)


@app.post("/predict",
          responses={200: {"content": {"application/octet-stream": {}}}},
          response_class=Response,
          dependencies=[Depends(require_api_key)])
def predict(file: UploadFile = File(...)):
    """Full pipeline: raw CT .npz → binary nodule mask .npz.

    Response headers include:
        X-CT-Shape           input volume shape "(H,W,D)"
        X-Bbox               lung bbox "h0,h1,w0,w1,d0,d1"
        X-Lung-Voxels        int
        X-Nodule-Voxels      int
        X-Duration-Roi-Ms    float
        X-Duration-Nodule-Ms float
        X-Duration-Total-Ms  float

    Errors: 400 malformed input · 401 bad API key · 413 upload too large ·
    422 bbox derivation failed · 500 inference error · 503 models not loaded.
    """
    if STATE.roi_model is None or STATE.nod_model is None:
        raise HTTPException(503, STATE.error or "models not loaded yet")

    t_start = time.time()

    # Read the uploaded .npz (sync handler → runs on the threadpool)
    raw = file.file.read()
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"upload exceeds MAX_UPLOAD_MB={MAX_UPLOAD_MB}")
    try:
        npz = np.load(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(400, f"could not parse .npz: {e}")
    if "data" not in npz:
        raise HTTPException(400, f"missing 'data' key; keys={list(npz.keys())}")
    ct = npz["data"]
    if ct.ndim != 4 or ct.shape[0] != 1:
        raise HTTPException(400, f"expected data shape (1, H, W, D), got {ct.shape}")
    ct3d = ct[0].astype(np.float32)
    if not np.isfinite(ct3d).all():
        raise HTTPException(400, "input contains NaN or Inf values")
    H, W, D = ct3d.shape

    try:
        # One inference at a time: the models are shared, unlocked modules.
        with STATE.lock:
            t0 = time.time()
            lung_mask = run_roi(STATE.roi_model, ct3d, STATE.device,
                                roi_size=STATE.roi_size, batch_size=ROI_BATCH)
            t_roi = (time.time() - t0) * 1000

            bbox = compute_bbox(lung_mask, padding=BBOX_PADDING,
                                min_lung_voxels=MIN_LUNG_VOXELS)

            t0 = time.time()
            nodule_mask = run_nodule(STATE.nod_model, ct3d, bbox, STATE.device,
                                     nod_size=STATE.nod_size)
            t_nod = (time.time() - t0) * 1000
    except ValueError as e:
        # compute_bbox raises if <MIN_LUNG_VOXELS — surface as 4xx
        raise HTTPException(422, f"bbox derivation failed: {e}")
    except HTTPException:
        raise
    except Exception as e:
        log.exception("inference failed")           # full traceback → server log
        raise HTTPException(500, f"inference error: {type(e).__name__}: {e}")

    # Encode result as .npz bytes
    buf = io.BytesIO()
    np.savez_compressed(buf, data=nodule_mask[None])   # (1, H, W, D) uint8
    body = buf.getvalue()

    dt_total = (time.time() - t_start) * 1000
    headers = {
        "X-CT-Shape":           f"({H},{W},{D})",
        "X-Bbox":               ",".join(str(x) for x in bbox),
        "X-Lung-Voxels":        str(int(lung_mask.sum())),
        "X-Nodule-Voxels":      str(int(nodule_mask.sum())),
        "X-Duration-Roi-Ms":    f"{t_roi:.1f}",
        "X-Duration-Nodule-Ms": f"{t_nod:.1f}",
        "X-Duration-Total-Ms":  f"{dt_total:.1f}",
        "Content-Disposition":  'attachment; filename="nodule_mask.npz"',
    }
    return Response(content=body,
                    media_type="application/octet-stream",
                    headers=headers)
