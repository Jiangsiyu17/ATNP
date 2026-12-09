"""Provider-neutral client for OpenAI-compatible chat-completion APIs.

The public ``call_llm`` contract intentionally remains a prompt-in/string-out
function. Response usage and other non-sensitive metadata are retained in the
request performance span and through ``get_last_response_metadata``.

No request is retried here. A caller must explicitly decide whether to retry a
request that may already have been billed by the provider.
"""

from contextvars import ContextVar
from copy import deepcopy
import os
import threading
from urllib.parse import urlparse

import requests

from app.budget import (
    BudgetConfig,
    BudgetError,
    BudgetManager,
    BudgetUnavailableError,
    conservative_input_token_estimate,
)
from app.performance import model_span
from app.provider_errors import ModelInputLimitError, ProviderPolicyError
from app.request_queue import check_cancelled


def _environment(primary, legacy=None, default=None):
    value = os.getenv(primary)
    if value is None and legacy:
        value = os.getenv(legacy)
    return default if value is None else value


def _positive_float(name, value):
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive number")
    return parsed


def _positive_int(name, value):
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


def _boolean(name, value):
    normalised = str(value).strip().lower()
    if normalised in {"1", "true", "yes", "on"}:
        return True
    if normalised in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false")


LLM_BASE_URL = _environment(
    "ATNP_LLM_BASE_URL", "VLLM_BASE_URL", "http://127.0.0.1:8000"
).rstrip("/")
LLM_API_KEY = _environment("ATNP_LLM_API_KEY", "VLLM_API_KEY", "")
LLM_MODEL = _environment(
    "ATNP_LLM_MODEL", "VLLM_MODEL", "qwen32b-atnp"
).strip()
LLM_CHAT_PATH = _environment(
    "ATNP_LLM_CHAT_PATH", default="/v1/chat/completions"
).strip()
LLM_MODELS_PATH = _environment(
    "ATNP_LLM_MODELS_PATH", default="/v1/models"
).strip()
LLM_TIMEOUT_SECONDS = _positive_float(
    "ATNP_LLM_TIMEOUT_SECONDS",
    _environment("ATNP_LLM_TIMEOUT_SECONDS", default="180"),
)
LLM_CONNECT_TIMEOUT_SECONDS = _positive_float(
    "ATNP_LLM_CONNECT_TIMEOUT_SECONDS",
    _environment("ATNP_LLM_CONNECT_TIMEOUT_SECONDS", default="10"),
)
LLM_MAX_CONCURRENCY = _positive_int(
    "ATNP_LLM_MAX_CONCURRENCY",
    _environment(
        "ATNP_LLM_MAX_CONCURRENCY",
        default=os.getenv("ATNP_QUEUE_MAX_RUNNING", "1"),
    ),
)
LLM_CONCURRENCY_WAIT_SECONDS = _positive_float(
    "ATNP_LLM_CONCURRENCY_WAIT_SECONDS",
    _environment(
        "ATNP_LLM_CONCURRENCY_WAIT_SECONDS",
        default=str(LLM_TIMEOUT_SECONDS),
    ),
)
LLM_MODEL_DISCOVERY = _boolean(
    "ATNP_LLM_MODEL_DISCOVERY",
    _environment("ATNP_LLM_MODEL_DISCOVERY", default="true"),
)
LLM_HEALTHCHECK_MODE = _environment(
    "ATNP_LLM_HEALTHCHECK_MODE", default="models"
).strip().lower()
if LLM_HEALTHCHECK_MODE not in {"models", "configuration"}:
    raise ValueError(
        "ATNP_LLM_HEALTHCHECK_MODE must be models or configuration"
    )

_thinking_value = os.getenv("ATNP_LLM_ENABLE_THINKING")
LLM_ENABLE_THINKING = (
    None
    if _thinking_value is None or not _thinking_value.strip()
    else _boolean("ATNP_LLM_ENABLE_THINKING", _thinking_value)
)
OPENAI_COMPATIBLE_PRICED_INPUT_LIMIT = 128_000
LLM_MAX_PRICED_INPUT_TOKENS = _positive_int(
    "ATNP_LLM_MAX_PRICED_INPUT_TOKENS",
    _environment(
        "ATNP_LLM_MAX_PRICED_INPUT_TOKENS",
        default=str(OPENAI_COMPATIBLE_PRICED_INPUT_LIMIT),
    ),
)
if LLM_MAX_PRICED_INPUT_TOKENS > OPENAI_COMPATIBLE_PRICED_INPUT_LIMIT:
    raise ValueError(
        "ATNP_LLM_MAX_PRICED_INPUT_TOKENS cannot exceed 128000 until a "
        "higher input pricing tier is configured"
    )

_allowed_value = _environment("ATNP_LLM_ALLOWED_MODELS", default="")
if _allowed_value.strip():
    LLM_ALLOWED_MODELS = tuple(dict.fromkeys(
        item.strip() for item in _allowed_value.split(",") if item.strip()
    ))
    if LLM_MODEL not in LLM_ALLOWED_MODELS:
        raise ValueError(
            "ATNP_LLM_MODEL must be included in ATNP_LLM_ALLOWED_MODELS"
        )
else:
    LLM_ALLOWED_MODELS = (LLM_MODEL,)

_base_parts = urlparse(LLM_BASE_URL)
if _base_parts.scheme not in {"http", "https"} or not _base_parts.netloc:
    raise ValueError("ATNP_LLM_BASE_URL must be an absolute HTTP(S) URL")
if not LLM_MODEL:
    raise ValueError("ATNP_LLM_MODEL cannot be empty")
if not LLM_CHAT_PATH:
    raise ValueError("ATNP_LLM_CHAT_PATH cannot be empty")
if not LLM_MODELS_PATH:
    raise ValueError("ATNP_LLM_MODELS_PATH cannot be empty")

# Backwards-compatible names for local vLLM deployments and external imports.
VLLM_BASE_URL = LLM_BASE_URL
VLLM_API_KEY = LLM_API_KEY
VLLM_MODEL = LLM_MODEL

_model_slots = threading.BoundedSemaphore(LLM_MAX_CONCURRENCY)
_budget_manager_lock = threading.Lock()
_budget_manager = None
_budget_manager_initialized = False
_last_response_metadata = ContextVar(
    "atnp_last_model_response_metadata", default=None
)


class ModelResponseError(RuntimeError):
    """The provider returned a response that is not OpenAI-compatible."""


def _get_budget_manager():
    """Return the process-local handle to the shared SQLite budget ledger.

    The ledger itself is shared across every worker process through SQLite.
    Initialization is lazy so a disabled budget preserves the previous model
    client behaviour and does not require timezone data or create a database.
    """
    global _budget_manager, _budget_manager_initialized
    if _budget_manager_initialized:
        return _budget_manager
    with _budget_manager_lock:
        if not _budget_manager_initialized:
            try:
                config = BudgetConfig.from_environment()
                _budget_manager = (
                    BudgetManager(config) if config.enabled else None
                )
            except BudgetError:
                raise
            except Exception as exc:
                raise BudgetUnavailableError(
                    "API budget ledger initialization failed"
                ) from exc
            _budget_manager_initialized = True
    return _budget_manager


def _finalize_budget(manager, reservation, usage, outcome):
    if manager is None or reservation is None:
        return None
    try:
        return manager.settle(
            reservation.reservation_id,
            usage,
            outcome=outcome,
        )
    except BudgetError:
        raise
    except Exception as exc:
        raise BudgetUnavailableError(
            "API budget ledger settlement failed"
        ) from exc


def _reserve_budget(manager, *, model, prompt, max_output_tokens):
    if manager is None:
        return None
    try:
        return manager.reserve_for_call(
            model=model,
            prompt=prompt,
            max_output_tokens=max_output_tokens,
        )
    except BudgetError:
        raise
    except Exception as exc:
        raise BudgetUnavailableError(
            "API budget ledger reservation failed"
        ) from exc


def _release_budget(manager, reservation, outcome):
    if manager is None or reservation is None:
        return None
    try:
        return manager.release(
            reservation.reservation_id,
            outcome=outcome,
        )
    except BudgetError:
        raise
    except Exception as exc:
        raise BudgetUnavailableError(
            "API budget ledger release failed"
        ) from exc


def _usage_outcome(usage):
    if not isinstance(usage, dict) or not usage:
        return "usage_missing"
    input_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
    output_tokens = usage.get(
        "completion_tokens", usage.get("output_tokens")
    )
    if (
        type(input_tokens) is int
        and input_tokens >= 0
        and type(output_tokens) is int
        and output_tokens >= 0
    ):
        return "success"
    return "usage_incomplete"


def _endpoint(path):
    parsed = urlparse(path)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return path
    return f"{LLM_BASE_URL}/{path.lstrip('/')}"


def _headers():
    headers = {"Content-Type": "application/json"}
    # Local vLLM commonly runs without authentication. Never invent, log or
    # persist an API key when one was not explicitly configured.
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    return headers


def _request_timeout(read_timeout=None):
    read_timeout = (
        LLM_TIMEOUT_SECONDS if read_timeout is None
        else _positive_float("timeout", read_timeout)
    )
    return (LLM_CONNECT_TIMEOUT_SECONDS, read_timeout)


def _safe_usage(data):
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return {}
    try:
        return deepcopy(usage)
    except Exception:
        # Usage is telemetry, never a reason to discard a valid answer.
        return {}


def _provider_error_code(response):
    """Read only a stable error code; never retain or expose provider text."""
    try:
        data = response.json()
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    error = data.get("error")
    if not isinstance(error, dict):
        return None
    code = error.get("code")
    return code if isinstance(code, str) else None


def get_last_response_metadata():
    """Return a copy of metadata from the latest call in this context."""
    metadata = _last_response_metadata.get()
    return deepcopy(metadata) if metadata is not None else None


def configured_model_items():
    """Return the server-side model allowlist without contacting a provider."""
    return [
        {"id": model, "label": model, "owned_by": "configured"}
        for model in LLM_ALLOWED_MODELS
    ]


def is_model_allowed(model):
    return str(model or "").strip() in LLM_ALLOWED_MODELS


def call_llm(
    prompt,
    model=None,
    temperature=0.0,
    max_tokens=1500,
    timeout=None,
):
    """Call one OpenAI-compatible chat completion and return answer text.

    ``timeout`` remains the per-call read timeout used by existing callers.
    When omitted, ``ATNP_LLM_TIMEOUT_SECONDS`` is used. Connection timeout and
    client-side concurrency are configured independently through environment
    variables. This function deliberately performs exactly one HTTP request.
    """
    check_cancelled()
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt cannot be empty")

    model_name = str(model or LLM_MODEL).strip()
    if not is_model_allowed(model_name):
        raise ValueError(f"Model '{model_name}' is not in the configured allowlist")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")

    estimated_input_tokens = conservative_input_token_estimate(prompt)
    if estimated_input_tokens > LLM_MAX_PRICED_INPUT_TOKENS:
        raise ModelInputLimitError(
            "The request exceeds the configured priced input tier"
        )

    request_timeout = _request_timeout(timeout)
    metadata = {
        "model": model_name,
        "usage": {},
        "finish_reason": None,
        "provider_request_id": None,
    }
    _last_response_metadata.set(metadata)

    acquired = _model_slots.acquire(timeout=LLM_CONCURRENCY_WAIT_SECONDS)
    if not acquired:
        raise requests.Timeout(
            "Timed out waiting for an available model request slot"
        )

    manager = None
    reservation = None
    request_invoked = False
    budget_finalized = False
    usage = None
    try:
        check_cancelled()
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if LLM_ENABLE_THINKING is not None:
            payload["enable_thinking"] = LLM_ENABLE_THINKING
        manager = _get_budget_manager()
        reservation = _reserve_budget(
            manager,
            model=model_name,
            prompt=prompt,
            max_output_tokens=max_tokens,
        )

        # A cancellation observed here is known to precede the HTTP call, so
        # the reservation can safely be released by the exception handler.
        check_cancelled()
        with model_span(
            model=model_name,
            max_output_tokens=max_tokens,
            http_timeout_seconds=request_timeout[1],
            prompt_tokens=None,
            completion_tokens=None,
            total_tokens=None,
            usage={},
            finish_reason=None,
            http_status=None,
            provider_request_id=None,
        ) as metrics:
            # One request only: no urllib/requests retry adapter is installed.
            # Redirects are disabled because replaying a POST could create a
            # second billable completion at the provider.
            request_invoked = True
            response = requests.post(
                _endpoint(LLM_CHAT_PATH),
                headers=_headers(),
                json=payload,
                timeout=request_timeout,
                allow_redirects=False,
            )
            check_cancelled()

            http_status = getattr(response, "status_code", None)
            metrics["http_status"] = (
                http_status if type(http_status) is int else None
            )
            if type(http_status) is int and 300 <= http_status < 400:
                raise ModelResponseError(
                    "Model provider redirects are disabled for billable requests"
                )
            if (
                type(http_status) is int
                and 400 <= http_status < 500
                and _provider_error_code(response) == "sensitive_words_detected"
            ):
                raise ProviderPolicyError(
                    "The provider rejected the request under its content policy"
                )
            response.raise_for_status()

            try:
                data = response.json()
            except (TypeError, ValueError) as exc:
                raise ModelResponseError(
                    "Model provider returned invalid JSON"
                ) from exc
            if not isinstance(data, dict):
                raise ModelResponseError(
                    "Model provider returned a non-object JSON response"
                )

            usage = _safe_usage(data)
            metrics["usage"] = usage
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = usage.get(key)
                metrics[key] = (
                    value if type(value) is int and value >= 0 else None
                )

            # Settle before interpreting assistant content. If the provider
            # returns valid usage alongside malformed choices, the known
            # token cost is still recorded. Missing/incomplete usage causes
            # BudgetManager to charge the full conservative reservation.
            budget_finalized = True
            _finalize_budget(
                manager,
                reservation,
                usage,
                _usage_outcome(usage),
            )

            try:
                choice = data["choices"][0]
                answer = choice["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise ModelResponseError(
                    "Model provider response is missing assistant content"
                ) from exc
            if not isinstance(answer, str):
                raise ModelResponseError(
                    "Model provider returned non-text assistant content"
                )

            reason = choice.get("finish_reason")
            reason = reason if isinstance(reason, str) else None
            request_id = None
            response_headers = getattr(response, "headers", None)
            if response_headers is not None:
                request_id = (
                    response_headers.get("x-request-id")
                    or response_headers.get("request-id")
                )
                request_id = request_id if isinstance(request_id, str) else None

            metadata = {
                "model": model_name,
                "usage": usage,
                "finish_reason": reason,
                "provider_request_id": request_id,
            }
            _last_response_metadata.set(metadata)
            metrics["finish_reason"] = reason
            metrics["provider_request_id"] = request_id
            return answer
    except BaseException as exc:
        if manager is not None and reservation is not None and not budget_finalized:
            if request_invoked:
                # Once requests.post has been invoked, a timeout, disconnect,
                # cancellation, HTTP error, or malformed response may already
                # have incurred provider cost. Never release in that state.
                _finalize_budget(
                    manager,
                    reservation,
                    usage,
                    f"{type(exc).__name__}_after_send",
                )
            else:
                _release_budget(
                    manager,
                    reservation,
                    f"{type(exc).__name__}_before_send",
                )
        raise
    finally:
        _model_slots.release()


def check_model_server(timeout=10):
    """Query the configurable OpenAI-compatible model-list endpoint once."""
    check_cancelled()
    response = requests.get(
        _endpoint(LLM_MODELS_PATH),
        headers=_headers(),
        timeout=_request_timeout(timeout),
    )
    check_cancelled()
    response.raise_for_status()
    try:
        data = response.json()
    except (TypeError, ValueError) as exc:
        raise ModelResponseError(
            "Model provider returned invalid JSON for the model list"
        ) from exc
    if not isinstance(data, dict):
        raise ModelResponseError(
            "Model provider returned a non-object model list"
        )
    return data


if __name__ == "__main__":
    # Never print the configured API key.
    print("Base URL:", LLM_BASE_URL)
    print("Model:", LLM_MODEL)
    try:
        print(check_model_server())
    except Exception as exc:
        print("Model server check failed:")
        print(type(exc).__name__, str(exc))
