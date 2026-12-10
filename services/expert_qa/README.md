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

### AutoDL OpenAI-compatible configuration

AutoDL uses a base URL that already ends in `/api/v1`, so its request paths
must be `/chat/completions` and `/models` rather than the provider-neutral
defaults that include another `/v1`. Keep the API key only in the private
service environment:

```bash
export ATNP_LLM_BASE_URL=https://www.autodl.art/api/v1
export ATNP_LLM_MODEL=Qwen3.5-397B-A17B
export ATNP_LLM_ALLOWED_MODELS=Qwen3.5-397B-A17B
export ATNP_LLM_CHAT_PATH=/chat/completions
export ATNP_LLM_MODELS_PATH=/models
export ATNP_LLM_ENABLE_THINKING=false
export ATNP_LLM_MAX_PRICED_INPUT_TOKENS=128000
export ATNP_API_INPUT_PRICE_CNY_PER_MILLION_TOKENS=1.20
export ATNP_API_OUTPUT_PRICE_CNY_PER_MILLION_TOKENS=7.20
```

`ATNP_LLM_ENABLE_THINKING` is optional. When it is unset, the client omits the
vendor extension entirely for compatibility with other OpenAI-compatible and
local vLLM backends. The input limit uses a tokenizer-independent conservative
UTF-8 byte estimate and rejects requests before budget reservation or HTTP when
the priced 128K tier cannot be guaranteed. Provider content-policy rejections
are never retried and are returned through a stable, safe public error without
the provider response body.

## Evidence reranking modes

`ATNP_RERANK_BACKEND=rules` is the deployment default. It keeps the existing
deterministic scoring, dynamic thresholds, score-gap cutoff, evidence
diversity, and token budget without importing PyTorch or Transformers and
without requiring model weights.

`neural` and `hybrid` use an optional HTTP cross-encoder service. Any service
connection error, timeout, invalid response, score-count mismatch, non-finite
score, or inference failure returns the unchanged rule-ranked candidates. The
debug statistics distinguish `requested_backend`, `effective_backend`, and a
sanitised `fallback_reason`.

Create a separate environment for the optional CPU service. Do not install
these packages in the Expert Q&A API environment:

```bash
python -m venv /srv/atnp/venvs/atnp-reranker-cpu
source /srv/atnp/venvs/atnp-reranker-cpu/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1
python -m pip install -r services/expert_qa/requirements-reranker.txt
```

The model must already exist locally with its pinned manifest; startup never
downloads it. A conservative CPU starting configuration is:

```bash
export ATNP_RERANK_MODEL_PATH=/srv/atnp/models/bge-reranker-v2-m3
export ATNP_RERANK_DEVICE=cpu
export ATNP_RERANK_BATCH_SIZE=2
export ATNP_RERANK_MAX_LENGTH=384
export ATNP_RERANK_MAX_CANDIDATES=40
export ATNP_RERANK_CPU_THREADS=2
export ATNP_RERANK_CONCURRENCY=1
bash deploy/start_expert_qa_reranker.sh
```

These values are resource-conservative initial settings, not claimed optimal.
Run only one reranker server process so model weights are loaded once. GPU
deployments remain available by using an appropriate CUDA PyTorch environment
and explicitly setting `ATNP_RERANK_DEVICE=cuda:0`.

Large databases, model weights, logs, evaluation runs and development reports
must remain outside Git. See `deploy/EXPERT_QA_DEPLOY_ZH.md` for deployment.
