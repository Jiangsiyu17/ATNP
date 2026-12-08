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

Large databases, model weights, logs, evaluation runs and development reports
must remain outside Git. See `deploy/EXPERT_QA_DEPLOY_ZH.md` for deployment.
