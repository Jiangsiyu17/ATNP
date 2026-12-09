# ATNP Expert Q&A service

This directory contains only the production FastAPI retrieval service. The
one-shot Expert Q&A page remains in the main Django `web` application.

The service reads, but never builds or modifies, the shared retrieval data:

- `ATNP_KG_DB`: knowledge-graph DuckDB file;
- `ATNP_PASSAGE_INDEX`: local SQLite FTS5 passage index;
- `ATNP_LLM_BASE_URL`: provider-neutral OpenAI-compatible API endpoint.

The model client accepts the standard chat-completions request and keeps the
provider's `usage` metadata for telemetry and later cost accounting. New
deployments use the `ATNP_LLM_*` environment variables. Existing local vLLM
deployments remain compatible through the legacy `VLLM_BASE_URL`,
`VLLM_API_KEY`, and `VLLM_MODEL` fallbacks.

Set `ATNP_LLM_ALLOWED_MODELS` to the comma-separated server-side allowlist.
Providers without a compatible `/v1/models` endpoint should set
`ATNP_LLM_MODEL_DISCOVERY=false` and
`ATNP_LLM_HEALTHCHECK_MODE=configuration`.

## Shared API cost budget

`call_llm()` can enforce one daily CNY budget shared by all users and worker
processes. It uses an atomic SQLite reservation before the billable HTTP POST,
then settles the reservation from OpenAI-compatible `usage` token counts.
Missing or incomplete usage, timeouts, disconnects, cancellation after send,
HTTP errors, redirects, and malformed responses are charged conservatively at
the reserved amount. Cancellation known to occur before `requests.post()` is
invoked releases the reservation. The client performs no automatic retries
and refuses redirects for billable POST requests.

Configure the ledger with:

- `ATNP_API_BUDGET_ENABLED` (`false` by default for backward compatibility);
- `ATNP_API_DAILY_BUDGET_CNY` (default `50`);
- `ATNP_API_BUDGET_TIMEZONE` (default `Asia/Shanghai`);
- `ATNP_API_BUDGET_DB` (production example:
  `/srv/atnp/state/api_budget.sqlite3`);
- both `ATNP_API_INPUT_PRICE_CNY_PER_MILLION_TOKENS` and
  `ATNP_API_OUTPUT_PRICE_CNY_PER_MILLION_TOKENS`, or
  `ATNP_API_MODEL_PRICES_JSON` for per-model prices.

Prices are CNY per million tokens. No provider price is built in. When budget
control is enabled, missing/invalid prices, unavailable IANA timezone data, or
an inaccessible/corrupt ledger block the model request before HTTP is sent.
The service account must have write access to the ledger directory. Keep the
database on persistent local storage and do not place it in Git.

`deploy/start_expert_qa_api.sh` defaults this control to enabled when
`ATNP_LLM_BASE_URL` selects an external OpenAI-compatible backend, and to
disabled for the retained local-vLLM mode. An explicit environment value
always takes precedence. Missing prices therefore fail closed in the external
provider deployment path.

Large databases, model weights, logs, evaluation runs and development reports
must remain outside Git. See `deploy/EXPERT_QA_DEPLOY_ZH.md` for deployment.
