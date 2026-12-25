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

The script prints live-check results, client-observed p50/p95 streaming latency,
and p50/p95 `gateway_overhead_ms` from persisted traces. Record the output from
the actual target instance here after running it; no load-test numbers are
checked in because they depend on the EC2 size, network, and provider.