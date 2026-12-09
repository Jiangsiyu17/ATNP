"""Standard-library configuration for the optional reranker service."""

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse
import math
import os


class RerankerConfigurationError(ValueError):
    """The optional reranker configuration is invalid."""


def _positive_int(name, value):
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise RerankerConfigurationError(
            f"{name} must be a positive integer"
        ) from exc
    if parsed < 1:
        raise RerankerConfigurationError(
            f"{name} must be a positive integer"
        )
    return parsed


def _positive_float(name, value):
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise RerankerConfigurationError(
            f"{name} must be a positive number"
        ) from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise RerankerConfigurationError(
            f"{name} must be a positive number"
        )
    return parsed


@dataclass(frozen=True)
class RerankerClientConfig:
    url: str
    connect_timeout_seconds: float
    timeout_seconds: float
    max_candidates: int

    @classmethod
    def from_environment(cls, environment: Mapping[str, str] | None = None):
        env = os.environ if environment is None else environment
        url = env.get(
            "ATNP_RERANK_URL", "http://127.0.0.1:18081"
        ).strip().rstrip("/")
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise RerankerConfigurationError(
                "ATNP_RERANK_URL must be an absolute HTTP(S) URL"
            )
        return cls(
            url=url,
            connect_timeout_seconds=_positive_float(
                "ATNP_RERANK_CONNECT_TIMEOUT_SECONDS",
                env.get("ATNP_RERANK_CONNECT_TIMEOUT_SECONDS", "2"),
            ),
            timeout_seconds=_positive_float(
                "ATNP_RERANK_TIMEOUT_SECONDS",
                env.get("ATNP_RERANK_TIMEOUT_SECONDS", "30"),
            ),
            max_candidates=_positive_int(
                "ATNP_RERANK_MAX_CANDIDATES",
                env.get("ATNP_RERANK_MAX_CANDIDATES", "40"),
            ),
        )


@dataclass(frozen=True)
class RerankerServerConfig:
    model_path: Path | None
    device: str
    batch_size: int
    max_length: int
    max_documents: int
    cpu_threads: int
    concurrency: int
    queue_wait_seconds: float
    host: str
    port: int

    @classmethod
    def from_environment(cls, environment: Mapping[str, str] | None = None):
        env = os.environ if environment is None else environment
        raw_path = env.get("ATNP_RERANK_MODEL_PATH", "").strip()
        device = env.get("ATNP_RERANK_DEVICE", "cpu").strip()
        host = env.get("ATNP_RERANK_HOST", "127.0.0.1").strip()
        if not device:
            raise RerankerConfigurationError(
                "ATNP_RERANK_DEVICE cannot be empty"
            )
        if not host:
            raise RerankerConfigurationError(
                "ATNP_RERANK_HOST cannot be empty"
            )
        return cls(
            model_path=Path(raw_path).expanduser() if raw_path else None,
            device=device,
            batch_size=_positive_int(
                "ATNP_RERANK_BATCH_SIZE",
                env.get("ATNP_RERANK_BATCH_SIZE", "2"),
            ),
            max_length=_positive_int(
                "ATNP_RERANK_MAX_LENGTH",
                env.get("ATNP_RERANK_MAX_LENGTH", "384"),
            ),
            max_documents=_positive_int(
                "ATNP_RERANK_MAX_CANDIDATES",
                env.get("ATNP_RERANK_MAX_CANDIDATES", "40"),
            ),
            cpu_threads=_positive_int(
                "ATNP_RERANK_CPU_THREADS",
                env.get("ATNP_RERANK_CPU_THREADS", "2"),
            ),
            concurrency=_positive_int(
                "ATNP_RERANK_CONCURRENCY",
                env.get("ATNP_RERANK_CONCURRENCY", "1"),
            ),
            queue_wait_seconds=_positive_float(
                "ATNP_RERANK_QUEUE_WAIT_SECONDS",
                env.get("ATNP_RERANK_QUEUE_WAIT_SECONDS", "1"),
            ),
            host=host,
            port=_positive_int(
                "ATNP_RERANK_PORT",
                env.get("ATNP_RERANK_PORT", "18081"),
            ),
        )
