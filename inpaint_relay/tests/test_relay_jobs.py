"""`POST /jobs`, the editor-page/image/meta routes, result polling,
pruning and deletion."""

from __future__ import annotations

import base64
import json
import time

import pytest
from conftest import png_bytes


def _create(auth_client, meta: dict | None = None, image: bytes | None = None, **files):
    parts = {"image": ("image.png", image if image is not None else png_bytes(), "image/png")}
    parts.update(files)
    data = {} if meta is None else {"meta": json.dumps(meta)}
    return auth_client.post("/jobs", files=parts, data=data)


def test_create_returns_a_token_and_the_job_is_served_back(auth_client):
    image = png_bytes(color=(0, 255, 0))
    resp = _create(auth_client, image=image)
    assert resp.status_code == 200
    token = resp.json()["token"]
    assert len(token) >= 20  # unguessable, per-job

    got = auth_client.get(f"/jobs/{token}/image")
    assert got.content == image
    assert got.headers["content-type"] == "image/png"
    meta = auth_client.get(f"/jobs/{token}/meta").json()
    assert meta["mode"] == "mask"
    assert meta["has_initial_mask"] is False


def test_create_requires_an_image_part(auth_client):
    assert auth_client.post("/jobs", data={"meta": "{}"}).status_code == 400
    resp = auth_client.post("/jobs", data={"image": "not-a-file"})
    assert resp.status_code == 400


def test_create_rejects_an_empty_image(auth_client):
    resp = _create(auth_client, image=b"")
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Empty image"


def test_create_rejects_an_unknown_mode(auth_client):
    """M-12: an unknown mode (bot-side typo or incompatible build) must
    400 — silently degrading to the plain canvas hides the mismatch."""
    resp = _create(auth_client, meta={"mode": "kontext"})
    assert resp.status_code == 400
    assert "Unknown job mode" in resp.json()["detail"]
    for mode in ("mask", "mask_prompt", "regions", "pose"):
        assert _create(auth_client, meta={"mode": mode}).status_code == 200


def test_create_caps_image_and_initial_mask_sizes(auth_client):
    """M-11: jobs live in RAM, so a leaked shared secret must not buy
    unbounded memory."""
    big = b"\x89PNG\r\n\x1a\n" + b"x" * (50 * 1024 * 1024 + 1)
    resp = _create(auth_client, image=big)
    assert resp.status_code == 413

    token = _create(auth_client).json()["token"]
    resp = _create(auth_client, initial_mask=("m.png", big))
    assert resp.status_code == 413
    assert token  # the first (capped) request doesn't poison the store


def test_initial_mask_round_trips(auth_client):
    mask = png_bytes(color=(255, 255, 255))
    token = _create(auth_client, initial_mask=("m.png", mask)).json()["token"]
    assert auth_client.get(f"/jobs/{token}/meta").json()["has_initial_mask"] is True
    got = auth_client.get(f"/jobs/{token}/initial-mask")
    assert got.content == mask
    # a job without one 404s rather than serving an empty body
    plain_token = _create(auth_client).json()["token"]
    assert auth_client.get(f"/jobs/{plain_token}/initial-mask").status_code == 404


def test_malformed_meta_is_treated_as_no_meta(auth_client):
    resp = auth_client.post(
        "/jobs",
        files={"image": ("image.png", png_bytes(), "image/png")},
        data={"meta": "{not json"},
    )
    assert resp.status_code == 200
    meta = auth_client.get(f"/jobs/{resp.json()['token']}/meta").json()
    assert meta["mode"] == "mask"


def test_editor_page_is_served_with_a_csp(auth_client):
    token = _create(auth_client).json()["token"]
    resp = auth_client.get(f"/jobs/{token}")
    assert resp.status_code == 200
    assert "content-security-policy" in resp.headers
    assert resp.headers["cache-control"] == "no-cache"

    pose_token = _create(auth_client, meta={"mode": "pose"}).json()["token"]
    assert "pose" in auth_client.get(f"/jobs/{pose_token}").text.lower()


def test_content_type_is_sniffed_not_trusted(auth_client):
    resp = _create(auth_client, image=b"GIF89a" + b"\x00" * 20)
    token = resp.json()["token"]
    assert auth_client.get(f"/jobs/{token}/image").headers["content-type"] == (
        "application/octet-stream"
    )


def test_result_polls_pending_then_submitted(auth_client):
    token = _create(auth_client).json()["token"]
    assert auth_client.get(f"/jobs/{token}/result").json() == {"status": "pending"}

    mask = png_bytes(color=(255, 255, 255))
    resp = auth_client.post(
        f"/jobs/{token}/mask",
        files={"mask": ("m.png", mask, "image/png")},
        data={"init_data": "x"},
    )
    assert resp.status_code == 200

    result = auth_client.get(f"/jobs/{token}/result").json()
    assert result["status"] == "submitted"
    assert base64.b64decode(result["mask_base64"]) == mask
    assert result["init_data"] == "x"


def test_expired_jobs_are_pruned_on_the_next_request(auth_client, monkeypatch):
    import server

    monkeypatch.setattr(server, "JOB_TTL_SECONDS", 0.0)
    token = _create(auth_client).json()["token"]
    assert auth_client.get(f"/jobs/{token}/image").status_code == 404
    assert not server._jobs


def test_delete_is_idempotent(auth_client):
    token = _create(auth_client).json()["token"]
    assert auth_client.delete(f"/jobs/{token}").json() == {"ok": True}
    assert auth_client.delete(f"/jobs/{token}").json() == {"ok": True}
    assert auth_client.get(f"/jobs/{token}/image").status_code == 404


def test_job_created_at_uses_wall_clock():
    # the prune cutoff compares against time.time(); a monotonic clock
    # here would prune every job instantly
    assert (
        time.time() - 1
        < __import__("server").Job(image=b"x", image_content_type="image/png").created_at
        <= time.time()
    )


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        ({"denoise_default": 0.4}, 0.4),
        ({"denoise_default": "0.4"}, None),
        ({"denoise_default": 1.5}, None),
        ({"denoise_default": "nonsense"}, None),
    ],
)
def test_denoise_default_is_validated(auth_client, meta, expected):
    token = _create(auth_client, meta=meta).json()["token"]
    assert auth_client.get(f"/jobs/{token}/meta").json()["denoise_default"] == expected
