"""`POST /jobs/{token}/mask` (both editor kinds), the embedding round
trip, and the submitted-field parsing the result endpoint hands back."""

from __future__ import annotations

import json

from conftest import png_bytes

MAX_MASK_BYTES_HINT = "Mask too large"


def _token(auth_client, meta: dict | None = None) -> str:
    data = {} if meta is None else {"meta": json.dumps(meta)}
    resp = auth_client.post(
        "/jobs",
        files={"image": ("image.png", png_bytes(), "image/png")},
        data=data,
    )
    assert resp.status_code == 200
    return resp.json()["token"]


def _submit(client, token: str, **kwargs):
    files = kwargs.pop("files", {})
    data = kwargs.pop("data", {})
    return client.post(f"/jobs/{token}/mask", files=files, data=data)


def test_mask_submission_round_trip(auth_client, plain_client):
    token = _token(auth_client)
    mask = png_bytes(color=(255, 255, 255))
    resp = _submit(
        plain_client, token, files={"mask": ("m.png", mask)}, data={"init_data": "signed"}
    )
    assert resp.status_code == 200
    result = auth_client.get(f"/jobs/{token}/result").json()
    assert result["status"] == "submitted"
    assert result["positive"] is None and result["denoise"] is None


def test_mask_and_init_data_are_both_required(auth_client, plain_client):
    token = _token(auth_client)
    assert _submit(plain_client, token, data={"init_data": "x"}).status_code == 400
    assert _submit(plain_client, token, files={"mask": ("m.png", png_bytes())}).status_code == 400
    assert auth_client.get(f"/jobs/{token}/result").json() == {"status": "pending"}


def test_empty_mask_is_rejected(auth_client, plain_client):
    """M-13: an empty mask would come back as a "successful" submission
    and the bot would run its detailer over nothing."""
    token = _token(auth_client)
    resp = _submit(plain_client, token, files={"mask": ("m.png", b"")}, data={"init_data": "x"})
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Empty mask"
    assert auth_client.get(f"/jobs/{token}/result").json() == {"status": "pending"}


def test_oversized_mask_is_413(auth_client, plain_client):
    import server

    token = _token(auth_client)
    big = b"x" * (server.MAX_MASK_BYTES + 1)
    resp = _submit(plain_client, token, files={"mask": ("m.png", big)}, data={"init_data": "x"})
    assert resp.status_code == 413
    assert resp.json()["detail"] == MAX_MASK_BYTES_HINT


def test_one_submission_per_job(auth_client, plain_client):
    token = _token(auth_client)
    mask = png_bytes()
    first = _submit(plain_client, token, files={"mask": ("m.png", mask)}, data={"init_data": "x"})
    assert first.status_code == 200
    second = _submit(
        plain_client,
        token,
        files={"mask": ("m.png", png_bytes(color=(0, 0, 0)))},
        data={"init_data": "x"},
    )
    assert second.status_code == 409
    # the first submission is still what comes back
    import base64

    result = auth_client.get(f"/jobs/{token}/result").json()
    assert base64.b64decode(result["mask_base64"]) == mask


def test_mask_prompt_fields_are_parsed(auth_client, plain_client):
    token = _token(auth_client, meta={"mode": "mask_prompt"})
    resp = _submit(
        plain_client,
        token,
        files={"mask": ("m.png", png_bytes())},
        data={
            "init_data": "x",
            "positive": "a fox",
            "negative": "",
            "denoise": "0.6",
            "tile_controlnet": "true",
        },
    )
    assert resp.status_code == 200
    result = auth_client.get(f"/jobs/{token}/result").json()
    assert result["positive"] == "a fox"
    assert result["negative"] is None  # blank means "no override"
    assert result["denoise"] == 0.6
    assert result["tile_controlnet"] is True


def test_bad_denoise_leaves_the_job_untouched(auth_client, plain_client):
    token = _token(auth_client, meta={"mode": "mask_prompt"})
    for bad in ("0", "1.5", "nonsense"):
        resp = _submit(
            plain_client,
            token,
            files={"mask": ("m.png", png_bytes())},
            data={"init_data": "x", "denoise": bad},
        )
        assert resp.status_code == 400
        assert auth_client.get(f"/jobs/{token}/result").json() == {"status": "pending"}


def test_regions_submission_carries_both_prompts(auth_client, plain_client):
    token = _token(auth_client, meta={"mode": "regions"})
    resp = _submit(
        plain_client,
        token,
        files={"mask": ("m.png", png_bytes())},
        data={
            "init_data": "x",
            "positive": "scene",
            "region_painted": "the fox",
            "region_rest": "the rest",
        },
    )
    assert resp.status_code == 200
    result = auth_client.get(f"/jobs/{token}/result").json()
    assert result["region_prompts"] == ["the fox", "the rest"]


def test_pose_submission_takes_json_not_a_mask(auth_client, plain_client):
    token = _token(auth_client, meta={"mode": "pose"})
    resp = _submit(plain_client, token, data={"init_data": "x", "pose": '{"people": []}'})
    assert resp.status_code == 200
    result = auth_client.get(f"/jobs/{token}/result").json()
    assert result["pose"] == '{"people": []}'
    assert result["mask_base64"] is None

    # pose JSON is capped too
    import server

    big = "x" * (server.MAX_POSE_BYTES + 1)
    token2 = _token(auth_client, meta={"mode": "pose"})
    resp = _submit(plain_client, token2, data={"init_data": "x", "pose": big})
    assert resp.status_code == 413


def test_embedding_round_trip_with_caps(auth_client, plain_client):
    token = _token(auth_client)
    assert plain_client.get(f"/jobs/{token}/embedding").status_code == 204

    resp = auth_client.put(f"/jobs/{token}/embedding", content=b"tensor-bytes")
    assert resp.status_code == 200
    got = plain_client.get(f"/jobs/{token}/embedding")
    assert got.content == b"tensor-bytes"

    assert auth_client.put(f"/jobs/{token}/embedding", content=b"").status_code == 400
    import server

    big = b"x" * (server.MAX_EMBEDDING_BYTES + 1)
    resp = auth_client.put(f"/jobs/{token}/embedding", content=big)
    assert resp.status_code == 413
    # the rejected upload didn't clobber the good one
    assert plain_client.get(f"/jobs/{token}/embedding").content == b"tensor-bytes"
