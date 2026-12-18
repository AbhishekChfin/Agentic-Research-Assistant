"""Thin HTTP client connecting the Streamlit frontend to the FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import requests


class ApiClientError(Exception):
    """Raised when the FastAPI backend returns an error or is unreachable."""


class ResearchApiClient:
    """Synchronous HTTP client for the Agentic Research Assistant API."""

    def __init__(self, base_url: str | None = None, timeout: int = 30) -> None:
        raw = base_url or os.getenv("RESEARCH_API_URL", "http://127.0.0.1:8000")
        self.base_url = raw.rstrip("/")
        self.api_v1 = f"{self.base_url}/api/v1"
        self.timeout = timeout

    def _request(self, method: str, url: str, **kwargs: Any) -> Any:
        try:
            resp = requests.request(method, url, timeout=self.timeout, **kwargs)
        except requests.RequestException as exc:
            raise ApiClientError(f"Cannot reach backend API at {self.base_url}: {exc}") from exc

        if resp.status_code >= 400:
            detail = self._extract_error_message(resp)
            raise ApiClientError(detail)

        if resp.status_code == 204 or not resp.content:
            return None
        return resp.json()

    @staticmethod
    def _extract_error_message(resp: requests.Response) -> str:
        try:
            payload = resp.json()
            if isinstance(payload, dict):
                return str(payload.get("message") or payload.get("detail") or payload)
        except ValueError:
            pass
        return f"HTTP {resp.status_code}: {resp.text}"

    def health(self) -> dict[str, Any]:
        return self._request("GET", f"{self.base_url}/health")

    def upload_pdf(self, filename: str, content: bytes) -> dict[str, Any]:
        return self._request(
            "POST",
            f"{self.api_v1}/documents/upload",
            files={"file": (filename, content, "application/pdf")},
        )

    def ingest_text(self, title: str, text: str) -> dict[str, Any]:
        return self._request(
            "POST",
            f"{self.api_v1}/documents/text",
            json={"title": title, "text": text},
        )

    def list_documents(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._request("GET", f"{self.api_v1}/documents", params={"limit": limit})

    def start_research(
        self,
        *,
        query: str,
        user_id: str = "default",
        document_id: str | None = None,
        pasted_text: str | None = None,
        pasted_text_title: str = "Pasted Research Context",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query,
            "user_id": user_id,
            "document_id": document_id,
            "pasted_text": pasted_text or None,
            "pasted_text_title": pasted_text_title,
            "run_async": True,
        }
        return self._request("POST", f"{self.api_v1}/research", json=payload)

    def get_task_detail(self, task_id: str) -> dict[str, Any]:
        return self._request("GET", f"{self.api_v1}/research/{task_id}")

    def list_history(self, user_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if user_id:
            params["user_id"] = user_id
        return self._request("GET", f"{self.api_v1}/research", params=params)

    def save_report(self, *, task_id: str, user_id: str, title: str | None = None) -> dict[str, Any]:
        return self._request(
            "POST",
            f"{self.api_v1}/reports",
            json={"task_id": task_id, "user_id": user_id, "title": title},
        )

    def list_saved_reports(self, user_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if user_id:
            params["user_id"] = user_id
        return self._request("GET", f"{self.api_v1}/reports", params=params)

    def delete_saved_report(self, report_id: str) -> None:
        self._request("DELETE", f"{self.api_v1}/reports/{report_id}")
