"""Stable public error mapping for API-budget failures."""

from app.budget import BudgetExceededError


DAILY_BUDGET_EXHAUSTED_CODE = "daily_api_budget_exhausted"
BUDGET_SERVICE_UNAVAILABLE_CODE = "api_budget_service_unavailable"
DAILY_BUDGET_MESSAGE = (
    "Today's Expert Q&A service quota has been reached. "
    "Please try again tomorrow."
)
BUDGET_SERVICE_UNAVAILABLE_MESSAGE = (
    "The Expert Q&A service is temporarily unavailable. "
    "Please try again later."
)


def public_budget_error(exc):
    """Return ``(HTTP status, safe payload)`` without internal cost details."""
    if isinstance(exc, BudgetExceededError):
        return 429, {
            "code": DAILY_BUDGET_EXHAUSTED_CODE,
            "message": DAILY_BUDGET_MESSAGE,
            "retryable": False,
            "reset_at": exc.next_reset_at.isoformat(),
        }
    return 503, {
        "code": BUDGET_SERVICE_UNAVAILABLE_CODE,
        "message": BUDGET_SERVICE_UNAVAILABLE_MESSAGE,
        "retryable": False,
    }


def public_budget_sse_error(exc, request_id):
    """Build the structured payload sent after SSE headers have started."""
    status_code, payload = public_budget_error(exc)
    return {
        "request_id": request_id,
        "status_code": status_code,
        "detail": payload["message"],
        **payload,
    }
