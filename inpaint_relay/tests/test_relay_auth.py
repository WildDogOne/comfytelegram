"""The two trust tiers from the module docstring: the shared-secret-gated
job-management routes, and the token-only routes the editor page calls."""

from __future__ import annotations

from conftest import TEST_SECRET, png_bytes


def _create_job(client, image: bytes) -> str:
    resp = client.post(
        "/jobs", files={"image": ("image.png", image, "image/png")}, data={"meta": "{}"}
    )
    assert resp.status_code == 200
    return resp.json()["token"]


def test_missing_secret_fails_closed_with_503(client, monkeypatch):
    """A deployment that forgot `INPAINT_RELAY_SHARED_SECRET` must reject
    everything loudly, not run with `None`-vs-`None` auth."""
    monkeypatch.delenv("INPAINT_RELAY_SHARED_SECRET")
    resp = client.post("/jobs", files={"image": ("image.png", png_bytes(), "image/png")})
    assert resp.status_code == 503


def test_wrong_or_missing_bearer_token_is_401(client):
    resp = client.post("/jobs", files={"image": ("image.png", png_bytes(), "image/png")})
    assert resp.status_code == 401
    resp = client.post(
        "/jobs",
        files={"image": ("image.png", png_bytes(), "image/png")},
        headers={"Authorization": "Bearer not-the-secret"},
    )
    assert resp.status_code == 401
    resp = client.post(
        "/jobs",
        files={"image": ("image.png", png_bytes(), "image/png")},
        headers={"Authorization": TEST_SECRET},  # no "Bearer" scheme
    )
    assert resp.status_code == 401


def test_editor_tier_routes_need_only_the_token(auth_client, plain_client):
    token = _create_job(auth_client, png_bytes())
    # no Authorization header on any of these
    assert plain_client.get(f"/jobs/{token}/image").status_code == 200
    assert plain_client.get(f"/jobs/{token}/meta").status_code == 200
    assert plain_client.get(f"/jobs/{token}/embedding").status_code == 204
    assert plain_client.get(f"/jobs/{token}").status_code == 200


def test_unknown_token_is_404_everywhere(auth_client, client):
    assert auth_client.get("/jobs/nosuchtoken/result").status_code == 404
    assert client.get("/jobs/nosuchtoken/image").status_code == 404
    assert client.get("/jobs/nosuchtoken").status_code == 404
    assert client.post("/jobs/nosuchtoken/mask", files={"mask": ("m.png", b"x")}).status_code == 404


def test_docs_routes_are_not_served(client):
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_security_headers_on_every_response(client):
    resp = client.get("/jobs/whatever/image")  # even the 404 body
    assert resp.headers["Referrer-Policy"] == "no-referrer"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
