# tomato-ai-platform

## Deployment smoke test and load check

Build and start the Compose services with `.env` configured:

```bash
docker compose up --build -d
```

For raw EC2 IP access, leave `DOMAIN_NAME` unset and use HTTP. For a DNS name
pointing to the instance, set `DOMAIN_NAME` in `.env`; Caddy will request and
renew HTTPS certificates automatically. Set `ENABLE_EVAL_HOOKS=true` to allow
the verification script to create its temporary team. At least one provider API
key must be configured, and the worker must be running for trace checks.

Run the live verification and 50-request streaming load check from a machine
that can reach the gateway:

```bash
python tests/manual_client.py --base-url http://EC2_PUBLIC_IP
# Or, when DOMAIN_NAME is configured:
python tests/manual_client.py --base-url https://gateway.example.com
```

Use `--skip-load-test` to run only the live provider smoke checks. For a local
gateway-overhead benchmark that avoids provider rate limits, set
`LOAD_TEST_MOCK_PROVIDER=true` in `.env`, restart the local Compose services,
and run:

```bash
LOAD_TEST_MOCK_PROVIDER=true python tests/manual_client.py \
  --base-url http://localhost:8000
```

The mock is used only for the 50 load-test streams; smoke checks still exercise
the real providers. It is disabled by default and must never be enabled in
production.

The script prints live-check results, client-observed p50/p95 streaming latency,
and p50/p95 `gateway_overhead_ms` from persisted traces. Record the output from
the actual target instance here after running it; no load-test numbers are
checked in because they depend on the EC2 size, network, and provider.