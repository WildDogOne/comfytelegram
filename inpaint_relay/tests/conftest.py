"""Shared fixtures for the inpaint_relay test suite.

Run from the repo root with
`uv run --project inpaint_relay pytest inpaint_relay/tests` (the relay is
a standalone service with its own venv — these tests deliberately never
import anything from `src/comfytelegram`).
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from PIL import Image
from starlette.testclient import TestClient

RELAY_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELAY_DIR))

TEST_SECRET = "test-shared-secret"


@pytest.fixture(autouse=True)
def _relay_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The secret is read fresh from the environment per request (see
    `_shared_secret`), so this controls the auth tier for every test."""
    monkeypatch.setenv("INPAINT_RELAY_SHARED_SECRET", TEST_SECRET)


@pytest.fixture(autouse=True)
def _fresh_jobs():
    """Job state is a module-level dict — start every test empty."""
    import server

    server._jobs.clear()
    yield
    server._jobs.clear()


@pytest.fixture()
def client() -> TestClient:
    from server import app

    return TestClient(app)


@pytest.fixture()
def auth_client() -> TestClient:
    from server import app

    return TestClient(app, headers={"Authorization": f"Bearer {TEST_SECRET}"})


@pytest.fixture()
def plain_client() -> TestClient:
    """The editor tier: no default Authorization header at all."""
    from server import app

    return TestClient(app)


def png_bytes(size: tuple[int, int] = (8, 8), color: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()
