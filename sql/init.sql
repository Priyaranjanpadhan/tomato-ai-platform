CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Teams & Budgets (M3)
CREATE TABLE IF NOT EXISTS teams (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL UNIQUE,
    monthly_budget_inr NUMERIC(12, 4) NOT NULL DEFAULT 1000.0,
    spent_inr NUMERIC(12, 4) NOT NULL DEFAULT 0.0,
    monthly_token_limit BIGINT NOT NULL DEFAULT 5000000,
    used_tokens BIGINT NOT NULL DEFAULT 0,
    default_policy TEXT NOT NULL DEFAULT 'auto', -- cheapest | fastest | best_quality | auto
    cache_similarity_threshold FLOAT NOT NULL DEFAULT 0.92,
    cache_ttl_seconds INT NOT NULL DEFAULT 3600,
    blocked_topics TEXT[] NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. API Keys (M3)
CREATE TABLE IF NOT EXISTS api_keys (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    team_id UUID NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    key_hash TEXT NOT NULL UNIQUE,
    key_prefix TEXT NOT NULL,
    rpm_limit INT NOT NULL DEFAULT 60,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. Team-Isolated Semantic Cache (M4)
CREATE TABLE IF NOT EXISTS semantic_cache (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    team_id UUID NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    model_or_policy TEXT NOT NULL,
    prompt_text TEXT NOT NULL,
    embedding vector(768) NOT NULL,
    response_json JSONB NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_semantic_cache_team
    ON semantic_cache (team_id, expires_at);

CREATE INDEX IF NOT EXISTS idx_semantic_cache_embedding
    ON semantic_cache USING hnsw (embedding vector_cosine_ops);

-- 4. Async Traces (M7)
CREATE TABLE IF NOT EXISTS traces (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    request_id TEXT NOT NULL,
    team_id UUID REFERENCES teams(id) ON DELETE SET NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    policy TEXT NOT NULL,
    status_code INT NOT NULL,
    latency_ms INT NOT NULL,
    gateway_overhead_ms INT NOT NULL DEFAULT 0,
    prompt_tokens INT NOT NULL DEFAULT 0,
    completion_tokens INT NOT NULL DEFAULT 0,
    cost_inr NUMERIC(12, 6) NOT NULL DEFAULT 0.0,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
    pii_redacted BOOLEAN NOT NULL DEFAULT FALSE,
    error_message TEXT,
    redacted_prompt TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_traces_team_created
    ON traces (team_id, created_at DESC);

-- 5. Prompt Registry & Eval Runs (M6)
CREATE TABLE IF NOT EXISTS prompts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    version INT NOT NULL,
    template TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (name, version)
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    prompt_name TEXT NOT NULL,
    version_a INT NOT NULL,
    version_b INT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued', -- queued | running | completed | failed
    results_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 6. Mock Orders for Reference Refund Agent (M8)
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    restaurant_name TEXT NOT NULL,
    amount_inr NUMERIC(10, 2) NOT NULL,
    status TEXT NOT NULL, -- delivered | delayed | cancelled | refunded
    issue_notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO orders (order_id, customer_name, restaurant_name, amount_inr, status, issue_notes) VALUES
('ORD-1001', 'Aarav Sharma', 'Kolkata Royal Biryani', 480.00, 'delivered', 'Missing raita and spilled gravy'),
('ORD-1002', 'Priya Patel', 'Olio Wood Fired Pizza', 799.00, 'delayed', 'Delivered 65 minutes late, cold food'),
('ORD-1003', 'Rohan Verma', 'Chowman Express', 620.00, 'cancelled', 'Restaurant closed after payment')
ON CONFLICT (order_id) DO NOTHING;