"""Thin HTTP client for the detection API."""
from __future__ import annotations

from typing import Any

import requests


class APIError(Exception):
    """Anything that prevents a usable answer from the API, with a human-readable message."""

    def __init__(self, message: str, status: int | None = None, details: Any = None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.details = details


def _error_from_response(resp: requests.Response) -> APIError:
    try:
        detail = resp.json().get("detail")
    except ValueError:
        detail = None
    if isinstance(detail, dict):
        msg = detail.get("message") or str(detail)
    elif isinstance(detail, list):  # FastAPI request-validation errors
        msg = "; ".join(f"{'.'.join(str(p) for p in d.get('loc', []))}: {d.get('msg')}" for d in detail)
    elif isinstance(detail, str):
        msg = detail
    else:
        msg = f"HTTP {resp.status_code}"
    return APIError(msg, resp.status_code, detail)


class APIClient:
    def __init__(self, base_url: str, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, timeout: float | None = None, **kwargs) -> Any:
        try:
            resp = requests.request(method, f"{self.base_url}{path}", timeout=timeout or self.timeout, **kwargs)
        except requests.ConnectionError as exc:
            raise APIError(
                f"Cannot reach the API at {self.base_url}. Start it with: "
                "uvicorn backend.main:app --host 127.0.0.1 --port 8000"
            ) from exc
        except requests.Timeout as exc:
            raise APIError("The API took too long to answer (timeout).") from exc
        if resp.status_code >= 400:
            raise _error_from_response(resp)
        return resp.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health", timeout=5)

    def model_info(self) -> dict[str, Any]:
        return self._request("GET", "/model/info", timeout=30)

    def predict_csv(self, content: bytes, filename: str, threshold: float | None = None,
                    explain_limit: int = 25) -> dict[str, Any]:
        params: dict[str, Any] = {"explain_limit": explain_limit}
        if threshold is not None:
            params["threshold"] = threshold
        return self._request("POST", "/predict/csv", params=params,
                             files={"file": (filename, content, "text/csv")})

    def explain(self, flow: dict[str, Any], target_class: str | None = None, top_k: int = 8,
                threshold: float | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"flow": flow, "top_k": top_k}
        if target_class:
            body["target_class"] = target_class
        if threshold is not None:
            body["threshold"] = threshold
        return self._request("POST", "/explain", json=body, timeout=120)
