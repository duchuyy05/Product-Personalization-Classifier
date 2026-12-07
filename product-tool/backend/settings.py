from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("/data")
    worker_mode: str = "real"
    api_token: str = ""
    allow_insecure_mock: bool = False
    app_mode: str = "http"
    max_gpus: int = 1
    http_host: str = "0.0.0.0"
    http_port: int = 8000
    info_wait_seconds: float = 240
    max_download_mb: int = 100
    max_source_pixels: int = 250_000_000
    download_deadline_seconds: float = 30
    read_timeout_seconds: float = 8
    body_enabled: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        mode = os.getenv("WORKER_MODE", "real").strip().lower()
        body_switch = os.getenv("WORKER_BODY_ENABLED", "1").strip()
        if body_switch not in {"0", "1"}:
            raise ValueError("WORKER_BODY_ENABLED must be 0 or 1")
        return cls(
            data_dir=Path(os.getenv("WORKER_DATA_DIR", "/data")),
            worker_mode=mode,
            api_token=os.getenv("WORKER_API_TOKEN", ""),
            allow_insecure_mock=os.getenv("WORKER_ALLOW_INSECURE_MOCK", "0") == "1",
            app_mode=os.getenv("APP_MODE", "http").strip().lower(),
            max_gpus=int(os.getenv("WORKER_MAX_GPUS", "1")),
            http_host=os.getenv("HTTP_HOST", "127.0.0.1" if mode == "mock" else "0.0.0.0"),
            http_port=int(os.getenv("PORT", "8000")),
            info_wait_seconds=float(os.getenv("WORKER_INFO_WAIT_SECONDS", "240")),
            max_download_mb=int(os.getenv("WORKER_MAX_DOWNLOAD_MB", "100")),
            max_source_pixels=int(os.getenv("WORKER_MAX_SOURCE_PIXELS", "250000000")),
            download_deadline_seconds=float(os.getenv("WORKER_DOWNLOAD_DEADLINE_SECONDS", "30")),
            read_timeout_seconds=float(os.getenv("WORKER_READ_TIMEOUT_SECONDS", "8")),
            body_enabled=body_switch == "1",
        )

    def image_limits(self) -> dict:
        return {"max_download_mb": int(self.max_download_mb), "max_source_pixels": int(self.max_source_pixels),
                "download_deadline_seconds": float(self.download_deadline_seconds),
                "read_timeout_seconds": float(self.read_timeout_seconds)}

    def validate(self, *, http: bool = True) -> None:
        if self.worker_mode not in {"real", "mock"}:
            raise ValueError("WORKER_MODE must be real or explicit test-only mock")
        if not isinstance(self.body_enabled, bool):
            raise ValueError("body_enabled must be boolean")
        if self.app_mode not in {"http", "serverless"}:
            raise ValueError("APP_MODE must be http or serverless")
        if not 1 <= self.max_gpus <= 8:
            raise ValueError("WORKER_MAX_GPUS must be between 1 and 8")
        if not 0 <= self.info_wait_seconds <= 1800:
            raise ValueError("WORKER_INFO_WAIT_SECONDS must be between 0 and 1800")
        if not 1 <= self.max_download_mb <= 512:
            raise ValueError("WORKER_MAX_DOWNLOAD_MB must be between 1 and 512")
        if not 1 <= self.max_source_pixels <= 500_000_000:
            raise ValueError("WORKER_MAX_SOURCE_PIXELS must be between 1 and 500000000")
        if not 0 < self.read_timeout_seconds <= 60:
            raise ValueError("WORKER_READ_TIMEOUT_SECONDS must be greater than 0 and at most 60")
        if not self.read_timeout_seconds <= self.download_deadline_seconds <= 300:
            raise ValueError("WORKER_DOWNLOAD_DEADLINE_SECONDS must cover read timeout and be at most 300")
        if http and not self.api_token and not (self.worker_mode == "mock" and self.allow_insecure_mock):
            raise ValueError("WORKER_API_TOKEN is required for HTTP mode")
        if http and self.worker_mode == "mock" and self.http_host not in {"127.0.0.1", "::1", "localhost"}:
            raise ValueError("Test-only mock HTTP worker must bind to loopback")

