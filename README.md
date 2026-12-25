# Tomato AI Platform

Tomato AI Platform is a multi-tenant, OpenAI-compatible LLM gateway and control
plane. It combines provider routing and fallback, team-level budgets and rate
limits, PII guardrails, a team-isolated semantic cache, an asynchronous trace
pipeline, a prompt registry and evaluation runner, an admin dashboard, and a
reference refund-resolution agent.

The service is built with FastAPI and Python 3.11+, PostgreSQL with `pgvector`,
Redis Streams, and Docker Compose. See [ARCHITECTURE.md](./ARCHITECTURE.md) for
request flows, schemas, and scaling trade-offs.

## Feature status

| Milestone | Scope | Status |
| --- | --- | --- |
| M1 | Groq and Gemini provider adapters; OpenAI-compatible completions, SSE, and tool calls | Implemented & verified |
| M2 | Cost/latency/quality routing, Redis circuit breakers, retries, fallback, and deterministic chaos injection | Implemented & verified |
| M3 | Multi-tenant teams, hashed API keys, RPM limits, budgets, token limits, and team policies | Implemented & verified |
| M4 | Semantic cache using `pgvector`, per-team isolation, similarity threshold, and TTL | Implemented & verified |
| M5 | PII redaction, blocked-topic checks, and JSON response validation/repair | Implemented & verified |
| M6 | Versioned prompt registry, promotion, and asynchronous A/B evaluation | Implemented & verified |
| M7 | Redis Streams trace pipeline, persisted trace queries, and metrics | Implemented & verified |
| M8 | Reference refund-resolution agent with Postgres order lookup/refund tools | Implemented & verified |
| G1 | Docker Compose deployment, FastAPI-served dashboard, and Caddy reverse proxy | Implemented & verified |
| G2 | Live smoke client and concurrent SSE gateway-overhead benchmark | Implemented & verified |

The Admin Dashboard is served by FastAPI at `/` and exercises the trace,
provider, team, prompt/eval, and refund-agent APIs.

## Requirements

- Docker Desktop or Docker Engine with the Compose plugin.
- For running the app directly on the host: Python 3.11 or newer, PostgreSQL
  with the `vector` extension, and Redis.
- At least one provider key for live chat requests. Both `GROQ_API_KEY` and
  `GEMINI_API_KEY` are needed to verify Groq-to-Gemini fallback.

## Quick start

### Docker Compose

```bash
git clone https://github.com/Priyaranjanpadhan/tomato-ai-platform.git
cd tomato-ai-platform
cp .env.example .env
```

Set at least one provider API key in `.env`. To use the evaluation/test-team
endpoints and the dashboard's team form, leave `ENABLE_EVAL_HOOKS=true` or set
it explicitly. Do not use test-team creation as a public production endpoint.

Start the services:

```bash
docker compose up -d --build
docker compose ps
```

The gateway is available at `http://localhost:8000`; Caddy listens on port 80
by default. Check readiness and open the dashboard:

```bash
curl http://localhost:8000/health
open http://localhost:8000/
```

For a domain with DNS pointed at the host, set `DOMAIN_NAME` in `.env` to that
hostname and allow inbound ports 80 and 443; Caddy provisions HTTPS
automatically. For a raw IP, leave `DOMAIN_NAME` blank and use HTTP.

### Run the app from a local Python environment

This option uses Compose only for PostgreSQL and Redis. It expects local
PostgreSQL to have `pgvector` installed and the schema initialized from
`sql/init.sql`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
```

Configure provider keys and local database/Redis URLs in `.env`, then start the
supporting services:

```bash
docker compose up -d postgres redis
```

In separate activated-venv terminals, run the gateway and worker:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
python -m app.worker
```

### Tests

Install development dependencies as shown above, then run:

```bash
pytest -v
```

The current checkout has **56 passing tests**. The tests use fake providers,
Redis, and database helpers; they do not require live LLM API calls.

## Configuration

Application settings are loaded from environment variables and `.env` by
`app/config.py`. The repository's [.env.example](./.env.example) is a template;
copy it to `.env` and replace placeholder API keys. Never commit `.env` or
provider credentials.

| Variable | Example/default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql://tomato:tomato_pass@localhost:5432/tomato_ai` | Async PostgreSQL connection string. Compose overrides the host with the `postgres` service name. |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection string. Compose overrides the host with the `redis` service name. |
| `GEMINI_API_KEY` | Unset in application defaults | Gemini chat provider and Gemini embedding API. Required for Gemini requests. |
| `GROQ_API_KEY` | Unset in application defaults | Groq chat provider. Required for Groq requests. |
| `ENABLE_EVAL_HOOKS` | `false` in application defaults; `true` in `.env.example` | Enables `POST /api/eval/team` and `GET /api/eval/providers`; these routes return 404 when disabled. |
| `GATEWAY_BASE_URL` | `http://localhost:8000` | Base URL the refund agent uses to call this platform's `/v1/chat/completions` endpoint. |
| `DOMAIN_NAME` | Empty in `.env.example`; Caddy defaults to `:80` | Optional DNS hostname for Caddy automatic HTTPS. Leave empty for raw-IP/local HTTP access. |
| `LOAD_TEST_MOCK_PROVIDER` | `false` | Local benchmarking opt-in. Enables the mock upstream only for marked plain SSE load requests. Never enable in production. |
| `TOMATO_BASE_URL` | `http://localhost:8000` | Optional `tests/manual_client.py` base URL environment override; `--base-url` takes precedence. |

Docker Compose also accepts optional `POSTGRES_USER`, `POSTGRES_PASSWORD`, and
`POSTGRES_DB` values for the database container. If unset, Compose uses
`tomato`, `tomato_pass`, and `tomato_ai`. The default database password is for
local development only; provide a secure value for any deployed environment.
The Docker image also sets `PYTHONDONTWRITEBYTECODE=1` and
`PYTHONUNBUFFERED=1`; these are fixed runtime settings in `Dockerfile`, not
application configuration options.

`LOAD_TEST_MOCK_PROVIDER` must be enabled in the gateway's environment and in
the host shell running the manual client. The client does not load `.env`
itself. The mock is selected only when a request also includes
`X-Tomato-Load-Test-Mock: true`; regular requests continue to use real providers.

## API reference

| Method and path | Authentication / gate | Purpose |
| --- | --- | --- |
| `GET /health` | None | Checks PostgreSQL and Redis connectivity; returns `{"status":"ok"}` when healthy. |
| `GET /` | None | Serves `frontend/index.html`, the Admin Dashboard. |
| `POST /v1/chat/completions` | `Authorization: Bearer <team-api-key>` | OpenAI-compatible completion endpoint; supports streaming, tools/tool calls, JSON response formats, and `X-Tomato-Policy`. |
| `POST /api/agent/refund` | `Authorization: Bearer <team-api-key>` | Runs the reference refund agent. Body: `{"customer_message":"..."}`. |
| `POST /api/eval/team` | `ENABLE_EVAL_HOOKS=true` | Creates a team and API key for testing. The raw key is returned by this endpoint. |
| `GET /api/eval/providers` | `ENABLE_EVAL_HOOKS=true` | Returns provider models, pricing, and circuit-breaker state. |
| `GET /api/traces` | None | Lists recent traces. Optional filters: `team_id`, `provider`, `status_code`, `limit` (1–200, default 50), `offset` (default 0). |
| `GET /api/traces/metrics` | None | Returns persisted-trace totals, p50/p95 latency, error/cache/fallback rates, and spend by team. |
| `POST /api/prompts` | None | Creates the next version of a named prompt template. |
| `GET /api/prompts` | None | Lists prompt versions and active status. |
| `POST /api/prompts/{name}/promote/{version}` | None | Promotes the selected prompt version. |
| `POST /api/prompts/{name}/eval` | None | Queues an asynchronous comparison of two prompt versions. |
| `GET /api/prompts/eval/{run_id}` | None | Reads the status and results of a prompt evaluation run. |

The control-plane routes for teams, providers, prompts, and traces do not
implement API-key authentication. Keep them behind a trusted network or
otherwise restrict access in a deployed environment. The evaluation routes
are additionally controlled by `ENABLE_EVAL_HOOKS`.

## Test access and eval hooks

Enable `ENABLE_EVAL_HOOKS=true`, start the stack, and create a test team:

```bash
curl -sS http://localhost:8000/api/eval/team \
  -H 'Content-Type: application/json' \
  -d '{"name":"local-demo","rpm_limit":120}'
```

The response includes `team_id`, `name`, and a newly generated `api_key`. Keep
that key private; it is returned at creation time for use as a bearer token.
Inspect configured providers and their circuit state with:

```bash
curl -sS http://localhost:8000/api/eval/providers
```

For a deterministic Groq failure followed by provider fallback, configure both
provider keys and send a request with Groq prioritized:

```bash
export API_KEY='<api_key returned when creating the test team>'
curl -sS http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H 'Content-Type: application/json' \
  -H 'X-Tomato-Policy: cheapest' \
  -H 'X-Tomato-Chaos: fail-provider=groq' \
  -d '{
    "model": "auto",
    "messages": [{"role":"user","content":"Reply with a short greeting."}]
  }'
```

The gateway injects a retryable Groq failure without sending that attempt to
Groq, then follows its normal fallback path. Gemini must be configured and
available for this example to complete through Gemini. The response identifies
the selected provider and fallback status in `X-Tomato-Provider` and
`X-Tomato-Fallback`.

The Admin Dashboard's **Refund Agent Playground** uses these seeded sample
orders:

| Order | Seeded issue/status |
| --- | --- |
| `ORD-1001` | Delivered; missing raita and spilled gravy |
| `ORD-1002` | Delayed; delivered 65 minutes late and cold |
| `ORD-1003` | Cancelled; restaurant closed after payment |

The agent looks up an order before deciding whether its record supports a
refund. It calls the gateway for reasoning and updates `orders` only through
the `issue_refund` tool.

## Live verification and load testing

The live client creates a test team, then verifies a completion, SSE response,
PII redaction in persisted traces, semantic-cache hit, and Groq chaos fallback.
It then makes 50 concurrent streaming requests. Run against a reachable local
or deployed gateway:

```bash
python tests/manual_client.py --base-url http://localhost:8000
# Or use --base-url https://your-domain.example
```

For live provider smoke checks without the 50-request stage:

```bash
python tests/manual_client.py --skip-load-test \
  --base-url http://localhost:8000
```

Live load testing sends all 50 streams to configured providers and can exceed
provider RPM quotas. For a local gateway-overhead-only benchmark, enable
`LOAD_TEST_MOCK_PROVIDER=true` in the gateway's `.env`, rebuild/restart the
gateway, and set the same variable in the host process:

```bash
docker compose up -d --build gateway worker
LOAD_TEST_MOCK_PROVIDER=true python tests/manual_client.py \
  --base-url http://localhost:8000
```

Only the 50 load-test streams use the local deterministic SSE mock. The
completion, SSE, PII, cache, and chaos-fallback smoke checks still use real
providers, so provider credentials and `ENABLE_EVAL_HOOKS=true` are still
required. The mock is a local benchmark aid, not a provider-capacity test.

### Recorded G2 benchmark

The following figures are from a successful verification run:

| Check | Result |
| --- | --- |
| Live completion (real provider smoke check) | PASS |
| Live SSE stream | PASS (`284.0 ms` client-observed latency) |
| PII redaction in persisted trace | PASS |
| Semantic cache repeated-prompt hit | PASS |
| Groq chaos fallback to Gemini | PASS |
| Local-mock concurrent SSE load | **50/50 succeeded** |
| Client-observed streaming latency | `p50=65.8 ms`, `p95=93.0 ms` |
| Persisted `gateway_overhead_ms` | **`p50=5.0 ms`, `p95=18.0 ms`** |

The mock-stream gateway overhead p95 was below the 50 ms target. These are
results from one local run, not a provider-throughput result or a capacity
guarantee for a different machine or deployment.

## Repository layout

```text
app/
  agent/              Refund agent graph, gateway client, tools, and state
  control/            Team/eval hooks, prompts, and trace APIs
  gateway/            Provider adapters, routing, cache, and guardrails
  config.py           Pydantic settings and provider pricing
  db.py               Async PostgreSQL pool
  main.py             FastAPI app, gateway hot path, and route wiring
  redis_client.py     Async Redis client and stream helper
  schemas.py          OpenAI-compatible request/response models
  worker.py           Trace and prompt-evaluation stream consumer
frontend/
  index.html           Single-page Admin Dashboard
sql/
  init.sql             Extensions, tables, indexes, and sample orders
tests/
  fakes.py             Fake provider, Redis, and database helpers
  manual_client.py     Live smoke and optional load-test client
  test_*.py            Unit and integration tests
Dockerfile
Caddyfile
docker-compose.yml
requirements.txt
requirements-dev.txt
README.md
ARCHITECTURE.md
```

## AI usage log

GitHub Copilot was used for modular implementation following
`.github/copilot-instructions.md`. Architecture and schema design, code review,
and end-to-end test verification were human-led.
