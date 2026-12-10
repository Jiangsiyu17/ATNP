"""Dependency-light contracts for the Django Expert Q&A CSRF integration."""

from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def _read(relative_path):
    return (REPOSITORY_ROOT / relative_path).read_text(encoding="utf-8")


def test_expert_qa_template_emits_csrf_token_and_refreshes_assets():
    source = _read("web/templates/web/expert_qa.html")

    assert '<form id="qa-form"' in source
    assert "{% csrf_token %}" in source
    assert "atnp-sse-client.js' %}?v=4" in source
    assert "expert-qa.js' %}?v=7" in source


def test_stream_and_cancel_posts_send_template_csrf_token_and_session_credentials():
    source = _read("web/static/js/atnp-sse-client.js")

    assert "#qa-form input[name='csrfmiddlewaretoken']" in source
    assert '"X-CSRFToken": token' in source
    assert source.count('credentials: "same-origin"') == 2
    assert '`${apiBase}/chat/stream`' in source
    assert '/cancel`' in source


def test_authentication_and_csrf_failures_have_distinct_safe_ui_actions():
    source = _read("web/static/js/expert-qa.js")

    assert "error.status === 401" in source
    assert "error.status === 403" in source
    assert "Your DeepMASS session has expired. Please sign in again." in source
    assert "Security verification failed. Please refresh the page and try again." in source
    assert 'setRetryAction("login")' in source
    assert 'setRetryAction("refresh")' in source
    assert "window.location.assign" in source
    assert "window.location.reload()" in source
    assert "daily_api_budget_exhausted" in source
