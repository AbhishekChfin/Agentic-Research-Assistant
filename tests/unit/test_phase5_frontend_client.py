"""Phase 5 unit tests: Streamlit API client and module import verification."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests

from app.frontend.api_client import ApiClientError, ResearchApiClient


def test_api_client_success_and_error_extraction() -> None:
    client = ResearchApiClient(base_url="http://127.0.0.1:8000/")

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.content = b'{"status":"ok"}'
    ok_resp.json.return_value = {"status": "ok"}

    with patch("app.frontend.api_client.requests.request", return_value=ok_resp) as req_mock:
        assert client.health() == {"status": "ok"}
        req_mock.assert_called_once()

    err_resp = MagicMock()
    err_resp.status_code = 422
    err_resp.content = b'{"error":"document_processing_error","message":"Token limit exceeded"}'
    err_resp.json.return_value = {
        "error": "document_processing_error",
        "message": "Token limit exceeded",
    }

    with patch("app.frontend.api_client.requests.request", return_value=err_resp):
        with pytest.raises(ApiClientError, match="Token limit exceeded"):
            client.upload_pdf("huge.pdf", b"%PDF-1.4")


def test_api_client_network_error_raises_api_client_error() -> None:
    client = ResearchApiClient(base_url="http://127.0.0.1:9999")
    with patch(
        "app.frontend.api_client.requests.request",
        side_effect=requests.ConnectionError("connection refused"),
    ):
        with pytest.raises(ApiClientError, match="Cannot reach backend API"):
            client.list_history()


def test_streamlit_app_imports_cleanly() -> None:
    import app.frontend.streamlit_app as ui

    assert callable(ui.main)
    assert callable(ui.render_research_tab)


def test_streamlit_script_runs_without_pythonpath() -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "app/frontend/streamlit_app.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
