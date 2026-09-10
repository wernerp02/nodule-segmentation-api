"""API tests with tiny dummy models — no GPU, no HuggingFace download.

Run:  pip install -r requirements-dev.txt && pytest
"""

import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import server                                             # noqa: E402
from inference import compute_bbox, run_nodule            # noqa: E402


class DummyRoi(torch.nn.Module):
    """1-channel logits: positive (lung) inside the central half of the slice."""
    def forward(self, x):                                 # (B, 1, h, w)
        b, _, h, w = x.shape
        out = torch.full((b, 1, h, w), -10.0)
        out[:, :, h // 4: 3 * h // 4, w // 4: 3 * w // 4] = 10.0
        return out


class DummyNodule(torch.nn.Module):
    """2-class logits: class 1 (nodule) wins in a small corner block."""
    def forward(self, x):                                 # (B, 1, h, w, d)
        b, _, h, w, d = x.shape
        out = torch.zeros(b, 2, h, w, d)
        out[:, 0] = 10.0
        out[:, 1, : h // 8, : w // 8, : d // 8] = 20.0
        return out


@pytest.fixture()
def client():
    server.STATE.roi_model = DummyRoi().eval()
    server.STATE.nod_model = DummyNodule().eval()
    server.STATE.roi_size = (64, 64)
    server.STATE.nod_size = (32, 32, 32)
    server.STATE.device = torch.device("cpu")
    server.STATE.error = None
    with TestClient(server.app) as c:
        yield c


def _npz_bytes(arr):
    buf = io.BytesIO()
    np.savez_compressed(buf, data=arr)
    return buf.getvalue()


def _post(client, payload):
    return client.post("/predict", files={"file": ("ct.npz", payload)})


# ── unit ────────────────────────────────────────────────────────────────────

def test_compute_bbox_raises_on_empty_mask():
    with pytest.raises(ValueError):
        compute_bbox(np.zeros((32, 32, 32), np.uint8), padding=2)


def test_compute_bbox_pads_and_clamps():
    mask = np.zeros((32, 32, 32), np.uint8)
    mask[10:20, 12:22, 14:24] = 1
    h0, h1, w0, w1, d0, d1 = compute_bbox(mask, padding=4, min_lung_voxels=10)
    assert (h0, h1, w0, w1, d0, d1) == (6, 24, 8, 26, 10, 28)


def test_run_nodule_survives_size1_axis():
    """A degenerate bbox with a 1-voxel axis must not lose its shape (the old
    unqualified squeeze() dropped it and crashed the embedding step)."""
    ct = np.random.rand(24, 24, 24).astype(np.float32)
    out = run_nodule(DummyNodule().eval(), ct, (0, 24, 0, 24, 5, 6),
                     torch.device("cpu"), nod_size=(16, 16, 16))
    assert out.shape == (24, 24, 24)


# ── HTTP integration ────────────────────────────────────────────────────────

def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_health_503_when_loading_fails(monkeypatch):
    server.STATE.roi_model = None
    server.STATE.nod_model = None
    server.STATE.error = None
    def boom():
        raise RuntimeError("download failed")
    monkeypatch.setattr(server, "load_models", boom)
    with TestClient(server.app) as c:
        r = c.get("/health")
        assert r.status_code == 503
        assert r.json() == {"status": "error", "detail": "RuntimeError: download failed"}
        # /predict surfaces the same failure instead of hanging
        r = c.post("/predict", files={"file": ("ct.npz", b"x")})
        assert r.status_code == 503


def test_predict_rejects_garbage(client):
    r = _post(client, b"definitely not an npz")
    assert r.status_code == 400 and "could not parse" in r.json()["detail"]


def test_predict_rejects_missing_key(client):
    buf = io.BytesIO()
    np.savez_compressed(buf, other=np.zeros((1, 4, 4, 4), np.float32))
    r = _post(client, buf.getvalue())
    assert r.status_code == 400 and "missing 'data' key" in r.json()["detail"]


def test_predict_rejects_bad_shape(client):
    r = _post(client, _npz_bytes(np.zeros((4, 4, 4), np.float32)))
    assert r.status_code == 400 and "expected data shape" in r.json()["detail"]


def test_predict_rejects_nan(client):
    arr = np.full((1, 8, 8, 8), np.nan, np.float32)
    r = _post(client, _npz_bytes(arr))
    assert r.status_code == 400 and "NaN" in r.json()["detail"]


def test_predict_422_on_too_few_lung_voxels(client):
    server.STATE.roi_size = (4, 4)   # central-half lung → far below 1000 voxels
    arr = np.random.rand(1, 16, 16, 4).astype(np.float32)
    r = _post(client, _npz_bytes(arr))
    assert r.status_code == 422 and "bbox derivation failed" in r.json()["detail"]


def test_predict_happy_path(client):
    arr = np.random.rand(1, 48, 48, 40).astype(np.float32)
    r = _post(client, _npz_bytes(arr))
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/octet-stream"
    out = np.load(io.BytesIO(r.content))["data"]
    assert out.shape == (1, 48, 48, 40) and out.dtype == np.uint8
    assert set(np.unique(out)).issubset({0, 1})
    assert int(r.headers["X-Nodule-Voxels"]) == int(out.sum()) > 0
    assert len(r.headers["X-Bbox"].split(",")) == 6


def test_api_key_guard(client, monkeypatch):
    monkeypatch.setattr(server, "API_KEY", "secret")
    arr = np.random.rand(1, 48, 48, 40).astype(np.float32)
    r = _post(client, _npz_bytes(arr))
    assert r.status_code == 401
    r = client.post("/predict", files={"file": ("ct.npz", _npz_bytes(arr))},
                    headers={"X-API-Key": "secret"})
    assert r.status_code == 200
