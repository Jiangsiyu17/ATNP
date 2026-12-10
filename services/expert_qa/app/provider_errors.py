"""Stable, provider-neutral errors for non-retryable model rejections."""


MODEL_CONTENT_REJECTED_CODE = "model_content_rejected"
MODEL_INPUT_TOO_LARGE_CODE = "model_input_too_large"
MODEL_CONTENT_REJECTED_MESSAGE = (
    "The model service could not process this request because of its content "
    "policy. Please revise the question and try again."
)
MODEL_INPUT_TOO_LARGE_MESSAGE = (
    "The Expert Q&A request is too large for the configured model pricing "
    "tier. Please shorten the question and try again."
)


class NonRetryableModelError(RuntimeError):
    """A model request must not be retried without user intervention."""


class ProviderPolicyError(NonRetryableModelError):
    """The provider rejected a request under its content policy."""


class ModelInputLimitError(NonRetryableModelError):
    """The conservative input estimate exceeds the priced input tier."""


def public_model_error(exc):
    """Return ``(HTTP status, safe payload)`` without provider response data."""
    if isinstance(exc, ProviderPolicyError):
        return 422, {
            "code": MODEL_CONTENT_REJECTED_CODE,
            "message": MODEL_CONTENT_REJECTED_MESSAGE,
            "retryable": False,
        }
    if isinstance(exc, ModelInputLimitError):
        return 413, {
            "code": MODEL_INPUT_TOO_LARGE_CODE,
            "message": MODEL_INPUT_TOO_LARGE_MESSAGE,
            "retryable": False,
        }
    raise TypeError("Unsupported model error")


def public_model_sse_error(exc, request_id):
    """Build the structured error sent after SSE headers have started."""
    status_code, payload = public_model_error(exc)
    return {
        "request_id": request_id,
        "status_code": status_code,
        "detail": payload["message"],
        **payload,
    }
