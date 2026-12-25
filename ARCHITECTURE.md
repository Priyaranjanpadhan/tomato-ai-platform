# Architecture

This document describes the implementation in the current repository. The
platform is a single FastAPI application with separately deployable gateway
and worker processes, PostgreSQL/`pgvector`, Redis, and Caddy.

## System architecture

```text
                         Browser / OpenAI-compatible clients
                                      |
                                  Caddy :80/:443
                                      |
                                      v
               +--------------------------------------------+
               | FastAPI gateway + control plane            |
               | app/main.py (2 Uvicorn workers in Compose)  |
               |                                            |
               | POST /v1/chat/completions                  |
               |   auth -> limits -> guardrails -> cache    |
               |   -> routing/fallback -> response          |
               |                                            |
               | /api/eval/*   /api/prompts/*  /api/traces/*|
               | /api/agent/refund -> app/agent/            |
               +-------+--------------------+---------------+
                       |                    |
               async DB reads/writes        | async Redis
                       |                    | RPM + breakers
                       v                    | XADD streams
      +--------------------------------+     v
      | PostgreSQL + pgvector          |  +-------------------------+
      | teams, api_keys, semantic_cache|  | Redis                    |
      | prompts, eval_runs, traces,    |  | `tomato:traces`           |
      | orders                         |  | `tomato:evals`            |
      +---------------+----------------+  +------------+------------+
                      ^                                |
                      | trace inserts and eval results | XREADGROUP,
                      |                                | XAUTOCLAIM, XACK
                      |                                v
                      |                    +-------------------------+
                      +--------------------| Async worker            |
                                           | app/worker.py            |
                                           | trace persistence        |
                                           | prompt A/B evaluation    |
                                           +-------------------------+

     GatewayRouter -- async chat calls --> Groq / Gemini
     Cache embedding -- async request --> Gemini embedding API
     Refund agent -- HTTP to GATEWAY_BASE_URL/v1/chat/completions
                  -- order tools -------> PostgreSQL `orders`
```

The refund agent is a request-path component invoked by
`POST /api/agent/refund`; it is not launched by the background worker. The
worker consumes only trace and prompt-evaluation streams. The agent calls the
platform's own OpenAI-compatible gateway for LLM reasoning and uses its tools
to query/update the `orders` table.

Compose starts PostgreSQL, Redis, the gateway, the worker, and Caddy. The
gateway command runs Uvicorn with two worker processes. Caddy proxies traffic
to `gateway:8000`; with no `DOMAIN_NAME`, it serves HTTP on port 80, and with a
DNS hostname it can manage HTTPS certificates.

## Application packages

| Path | Responsibility |
| --- | --- |
| `app/main.py` | FastAPI lifecycle, `/health`, dashboard delivery, `/v1/chat/completions`, refund route, and hot-path coordination. |
| `app/config.py` | Pydantic settings loaded from environment/`.env`, provider pricing, and local benchmark opt-in. |
| `app/schemas.py` | OpenAI-compatible chat, message, tool-call, response-format, and usage models. |
| `app/db.py` | Async `asyncpg` pool lifecycle. |
| `app/redis_client.py` | Async Redis client and Redis Streams `XADD` helper. |
| `app/gateway/providers.py` | Groq/Gemini adapters, local benchmark mock, normalized provider errors, and catalog. |
| `app/gateway/router.py` | Provider candidate ordering, retry/fallback, chaos injection, and Redis circuit-breaker state. |
| `app/gateway/guardrails.py` | PII redaction, blocked-topic enforcement, and JSON response validation. |
| `app/gateway/cache.py` | Embedding generation, cacheability check, and team-scoped `pgvector` lookup/write. |
| `app/control/teams.py` | API-key authentication, RPM and team-budget checks, team/key creation, usage updates. |
| `app/control/eval_hooks.py` | Feature-flagged test-team creation and provider/circuit status endpoint. |
| `app/control/prompts.py` | Prompt versioning, promotion, eval queueing, and eval-run lookup. |
| `app/control/traces.py` | Trace listing and aggregate metrics APIs. |
| `app/agent/` | Refund-agent state, system prompt/tools, gateway client, database tools, and tool loop. |
| `app/worker.py` | Redis Streams consumer for trace persistence and prompt evaluations. |
| `frontend/index.html` | Vanilla HTML dashboard, styled with Tailwind CDN and charts via Chart.js CDN. |
| `sql/init.sql` | `pgvector`/`pgcrypto` extensions, tables, indexes, and seeded sample orders. |

## API surface

| Method and path | Behavior |
| --- | --- |
| `GET /health` | Probes PostgreSQL and Redis and returns `{"status":"ok"}` if both respond. |
| `GET /` | Serves `frontend/index.html`. |
| `POST /v1/chat/completions` | OpenAI-compatible chat completion endpoint; accepts bearer team keys, optional `X-Tomato-Policy`, and `X-Tomato-Chaos`. Supports `stream`, `tools`/`tool_calls`, and JSON response formats. |
| `POST /api/agent/refund` | Accepts `{"customer_message":"..."}` and requires an `Authorization: Bearer ...` header. The agent passes the same key to the internal gateway. |
| `POST /api/eval/team` | Creates a test team and API key; available only when `ENABLE_EVAL_HOOKS=true`. |
| `GET /api/eval/providers` | Returns catalog models, pricing, and circuit status; also gated by `ENABLE_EVAL_HOOKS`. |
| `GET /api/traces` | Lists traces; supports `team_id`, `provider`, `status_code`, `limit` (1–200, default 50), and `offset` (default 0). |
| `GET /api/traces/metrics` | Returns all-time persisted-trace count, p50/p95 latency, error/cache/fallback rates, and spend grouped by team. |
| `POST /api/prompts` / `GET /api/prompts` | Creates a new prompt version / lists all versions. |
| `POST /api/prompts/{name}/promote/{version}` | Makes that prompt version active for its name. |
| `POST /api/prompts/{name}/eval` | Queues an A/B evaluation and returns a run ID. |
| `GET /api/prompts/eval/{run_id}` | Returns an evaluation's status and result JSON. |

The chat endpoint uses `X-Tomato-Policy` values `auto`, `cheapest`, `fastest`,
or `best_quality`. Successful responses include `X-Tomato-Provider`,
`X-Tomato-Fallback`, and `X-Tomato-Cache` headers. SSE responses use
`text/event-stream` and end with `data: [DONE]`.

`/api/traces/*` and `/api/prompts/*` are not API-key protected in this
implementation. `ENABLE_EVAL_HOOKS` gates only `/api/eval/*`; it does not
authenticate those routes. Restrict control-plane access at the network or
proxy layer when deploying outside a trusted environment.

## Data model

The schema is defined in `sql/init.sql`. It creates the `vector` and `pgcrypto`
extensions. UUID primary keys use `gen_random_uuid()` where applicable.

| Table | Stored data and constraints |
| --- | --- |
| `teams` | Unique team name; INR budget/spend, token limit/usage, default routing policy, cache similarity threshold/TTL, blocked topics, and creation time. |
| `api_keys` | Team-scoped SHA-256 key hash, display prefix, RPM limit, active flag, and creation time. `key_hash` is unique; deleting a team cascades to its keys. |
| `semantic_cache` | Team ID, model/policy plus embedding-backend namespace, redacted prompt, `vector(768)` embedding, JSON response, expiration, and creation time. |
| `traces` | Request/team/provider/model/policy, status and latency, gateway overhead, token/cost values, cache/fallback/PII flags, redacted prompt, optional error, and timestamp. Deleting a team sets trace `team_id` to `NULL`. |
| `prompts` | Named, numbered template versions with active flag and timestamp. `(name, version)` is unique. |
| `eval_runs` | Prompt name, compared versions, queued/running/completed/failed status, JSON results, and timestamp. |
| `orders` | Reference order ID, customer/restaurant, amount, status, issue notes, and creation time. `order_id` is the primary key. Seed data includes `ORD-1001`, `ORD-1002`, and `ORD-1003`. |

Explicit indexes:

- `idx_semantic_cache_team` is a B-tree index on `(team_id, expires_at)`.
- `idx_semantic_cache_embedding` is an HNSW index using
  `vector_cosine_ops` for nearest-neighbor similarity search.
- `idx_traces_team_created` is a B-tree index on `(team_id, created_at DESC)`.
- Primary-key, unique, and foreign-key constraints are also created by the
  table definitions. There are no additional explicit indexes in
  `sql/init.sql`.

`teams.spent_inr` and `teams.used_tokens` are incremented on successful chat
requests and checked against their configured limits. The current code does
not include a scheduled monthly reset job; resetting these counters is an
operational responsibility until such a job is added.

## Hot path and asynchronous path

### Chat request path

`POST /v1/chat/completions` executes these steps:

1. Hash the bearer API key with SHA-256 and load the active key and associated
   team from PostgreSQL.
2. Increment the Redis fixed-window counter
   `rpm:<key-hash>:<minute>` (65-second expiry), enforce the key's RPM limit,
   and check the team's budget/token limits. Exceeding either limit returns
   HTTP 429.
3. Check blocked topics, redact Indian phone numbers, email addresses,
   Aadhaar numbers, and PAN numbers, and serialize a redacted prompt before
   cache lookup, provider invocation, or trace creation.
4. For cacheable requests, generate a 768-dimensional embedding and query
   `semantic_cache` using both `team_id` and the model/policy namespace. With
   `GEMINI_API_KEY` configured, the embedding is requested from
   `gemini-embedding-001`; without it, a deterministic SHA-256-derived vector
   is used for offline operation.
5. On a cache miss, call `GatewayRouter` to order providers, check circuit
   state, retry eligible errors, and fail over. JSON formats are validated;
   invalid JSON can trigger one repair request. Streaming responses are
   emitted as SSE.
6. For successful non-stream requests, write a cache entry when eligible and
   update team spend/token counters in PostgreSQL. Streaming requests update
   usage after the stream completes. These are awaited database operations in
   the request path.
7. Push a trace event to Redis Stream `tomato:traces` using an awaited async
   `XADD`. Non-stream traces are enqueued before the response returns;
   streaming traces are enqueued after the stream's usage is known and before
   the final `[DONE]` event.

The request path does **not** synchronously insert trace rows into PostgreSQL.
The Redis `XADD` is async but awaited so the gateway knows the event was
accepted; it is not fire-and-forget. Cache reads/writes and team usage updates
do access PostgreSQL synchronously from the async request handler.

The current chat route enqueues success traces; provider/request failures are
not consistently written as trace events. Consequently, the metrics API's
`error_rate` is computed over persisted trace rows and should not be treated as
a complete failure-rate measure until failed requests are also instrumented.

### Worker path

`app/worker.py` creates Redis consumer groups named `tomato-workers` for
`tomato:traces` and `tomato:evals`. It reads batches of up to 100 entries,
blocks for up to one second when waiting for work, and attempts to reclaim
pending entries idle for at least 60 seconds.

- **Trace events:** the worker validates fields, redacts PII again, batch
  inserts valid rows into `traces`, and acknowledges processed stream entries
  with `XACK`.
- **Prompt evaluations:** the worker marks a queued run as running, renders
  each prompt version against its test cases, calls configured Groq and Gemini
  providers, calculates match accuracy/latency/cost summaries, stores results
  in `eval_runs`, and acknowledges the event.
- **Shutdown:** SIGINT and SIGTERM stop the consumer loop and close provider,
  Redis, and database clients.

The worker handles trace persistence and prompt evaluations only. The refund
agent runs in the FastAPI request handler and performs its order-tool calls
against PostgreSQL.

## Circuit breaker and chaos testing

Circuit state is shared through Redis keys `cb:fail:<provider>` and
`cb:open:<provider>`. The router permits one retry for retryable provider
errors before moving to the next provider candidate.

```text
closed
  | 3 consecutive provider failures
  v
open (Redis TTL: 30 seconds)
  | cooldown expires; one caller claims a SET NX probe lease
  v
half-open (single probe)
  | success: clear failure/open keys     | failure: reopen for 30 seconds
  +--------------------> closed           +------------------------------> open
```

After cooldown, `SET ... NX` with a 30-second expiry acts as the half-open
probe lease; concurrent requests do not all probe the recovering provider. A
successful probe clears failure and open keys. A failed probe increments the
failure counter and refreshes the open cooldown.

For deterministic fault injection, send
`X-Tomato-Chaos: fail-provider=groq`. When Groq is a candidate, the router
raises a retryable `ProviderError` before making that upstream call, then uses
the same retry/fallback logic as a real retryable error. The fallback provider
must be configured and available. The manual client uses the `cheapest`
policy so Groq is attempted first.

## Semantic cache isolation and safety

`app/gateway/cache.py` considers a request cacheable only when it is not
streaming and has no tools. Streaming is incremental and tool-call responses
may depend on live state or actions, so replaying a semantically similar
cached response could return incomplete or incorrect behavior. A
`response_format` by itself does not currently disable caching.

Every lookup and write includes `team_id`; a matching prompt from another team
cannot produce a cache hit. The lookup also matches the requested model or
policy plus the embedding-backend namespace, filters expired rows, and checks
cosine similarity against the team's `cache_similarity_threshold`. The
default threshold is `0.92`; the team's `cache_ttl_seconds` controls expiry
(default `3600` seconds). The HNSW index accelerates vector similarity search.

The cache stores the redacted prompt and normalized response JSON. PII is
redacted before embedding/cache access and is also redacted before trace
persistence. The team-scoped queries are a required isolation invariant.

## Refund agent

`POST /api/agent/refund` accepts a customer message and requires a bearer team
API key. `app/agent/graph.py` makes up to five tool rounds. Each LLM request is
sent through `GATEWAY_BASE_URL/v1/chat/completions`, never directly to Groq or
Gemini. The model can call:

- `lookup_order(order_id)`: reads the seeded/current row from `orders`.
- `issue_refund(order_id, reason)`: updates an order to `refunded`, but only
  after the agent has successfully looked up that same order in the current
  run. Already-refunded or unsupported/missing orders do not issue another
  refund.

The response contains `resolution`, nullable `order_id`, and
`refund_issued`. The system prompt requires the agent to rely on the database
record and not claim a refund unless the update tool succeeds.

## Local load-test mock

`LOAD_TEST_MOCK_PROVIDER` defaults to `false`. When explicitly enabled, the
gateway registers a deterministic local provider that performs no network
calls. It is selected only for requests with
`X-Tomato-Load-Test-Mock: true`, and only when they are plain streaming
requests without tools or response formats. Mock requests still pass through
team authentication, RPM/budget checks, guardrails, SSE formatting, usage
accounting, and trace enqueueing; their provider cost is zero. The mock is not
part of `PROVIDER_CATALOG` and does not affect normal policy routing.

The manual client adds that header only to the 50-request load stage when its
own `LOAD_TEST_MOCK_PROVIDER=true` environment variable is set. Its earlier
live smoke checks still use real providers. Leave the setting off in
production.

## Trade-offs and 10x scaling plan

The current Compose deployment is intended for local validation and a
single-node EC2 deployment. At roughly 10x traffic, likely pressure points
include:

1. **PostgreSQL write and vector contention.** Authentication/team reads,
   budget updates, cache lookups/writes, order operations, trace inserts, and
   aggregate metrics share one database. HNSW queries and all-time metrics
   compete with transactional work; team spend/token counters also create
   writes to the same team rows.
2. **Redis memory and stream growth.** RPM and circuit keys share a Redis
   instance with trace/eval streams. The worker acknowledges stream entries
   but the current code does not trim/delete acknowledged entries, so stream
   retention and memory limits need an explicit production policy.
3. **Gateway concurrency and upstream quotas.** Compose runs two Uvicorn
   workers on one host. Each process handles asynchronous requests, but CPU,
   memory, connection pools, file descriptors, and provider-side RPM limits
   remain finite; a large simultaneous stream burst can also exhaust upstream
   quotas.
4. **Worker throughput.** Trace batching and prompt evaluations share a
   consumer process. A delayed worker increases trace persistence delay and
   eval queue age.

Suggested measured migration path:

1. Put an AWS Application Load Balancer in front of stateless gateway
   instances; autoscale gateway replicas and size Uvicorn workers based on
   load-test and runtime metrics.
2. Move PostgreSQL to Amazon RDS. Keep transactional writes on the primary,
   use read replicas for safe read-heavy workloads, and move vector search to
   a dedicated vector store only if profiling shows `pgvector` contention.
3. Move Redis to ElastiCache with an appropriate clustered/high-availability
   topology. Plan shared key behavior, stream consumer groups, retention,
   pending-entry recovery, and memory alarms before distributing consumers.
4. Horizontally scale trace/evaluation workers using Redis consumer groups;
   tune batch sizes and worker concurrency separately for trace inserts and
   provider-backed evaluations.
5. Add stream trimming/retention, database pool sizing, provider concurrency
   controls, dashboards/alerts, and representative end-to-end load tests as
   measured bottlenecks require them.

The dedicated vector store, autoscaled tier, and horizontal workers are a
scaling plan, not components currently provisioned by `docker-compose.yml`.
