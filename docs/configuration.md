# Configuration

All settings are managed via `noema/config/settings.py` using Pydantic BaseSettings with environment variable overrides and optional YAML file loading.

## Precedence

`get_settings()` resolves in this order: **environment variables > YAML file > field defaults**.

The YAML file is `$NOEMA_CONFIG` when set, otherwise `settings.yaml` next to the `noema/` package
(i.e. the repository root in a `pip install -e .` checkout). The tables below list **field defaults**;
where the repository ships a value, that file wins until an env var overrides it — notably
`settings.yaml` in this repo sets `llm.provider: ollama`, so a clone asks for Ollama even though the
code default is `fallback`. `NoemaSettings()` built directly ignores both env and YAML by design
(`tests/test_config.py::test_direct_construction_ignores_env`).

Two spellings reach the same field: the namespace prefix of the sub-config (`NOEMA_API_PORT`,
`NOEMA_NS_ENABLED`) and the root prefix with a double-underscore delimiter
(`NOEMA_API__PORT`, `NOEMA_NEUROSYMBOLIC__ENABLED`). They are not interchangeable across
namespaces — a sub-config prefix plus the delimiter (`NOEMA_NS__…`) matches no root field, so it
is ignored in silence. When a variable seems to do nothing, check the spelling against the
sub-config prefixes in `noema/config/settings.py`.

## Environment Variables

Settings are organized into namespaced groups. Each group uses a unique environment prefix.

### Database (`NOEMA_DB_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NOEMA_DB_URL` | `postgresql+asyncpg://noema:noema@localhost:5432/noema` | SQLAlchemy async connection URL |
| `NOEMA_DB_POOL_MIN` | `2` | Minimum connection pool size |
| `NOEMA_DB_POOL_MAX` | `10` | Maximum connection pool size |
| `NOEMA_DB_POOL_TIMEOUT` | `30.0` | Pool timeout in seconds |
| `NOEMA_DB_ECHO` | `false` | SQLAlchemy echo (debug SQL logging) |

### Redis (`NOEMA_REDIS_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NOEMA_REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL |
| `NOEMA_REDIS_POOL_MAX` | `20` | Maximum connection pool size |
| `NOEMA_REDIS_SOCKET_TIMEOUT` | `5.0` | Socket timeout in seconds |

### LLM (`NOEMA_LLM_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NOEMA_LLM_PROVIDER` | `fallback` | Provider: `fallback`, `ollama`, `openai`, `anthropic`. `fallback` answers from templates, so a fresh install runs without keys or a local Ollama |
| `NOEMA_LLM_ROUTER` | `static` | `static` \| `linucb`. `linucb` lets the contextual bandit pick the model arm from verified outcomes; budget exhausted it raises `BudgetExceededError` rather than making an unmodelled call |
| `NOEMA_LLM_ROUTER_CHECKPOINT` | `` | JSON state file for the bandit. Validated on load — a corrupt checkpoint raises instead of resetting learned weights. Empty = fresh priors |
| `NOEMA_LLM_OLLAMA_URL` | `http://localhost:11434` | Ollama server URL |
| `NOEMA_LLM_OLLAMA_MODEL` | `llama3.1` | Default Ollama model |
| `NOEMA_LLM_OPENAI_API_KEY` | `` | OpenAI API key |
| `NOEMA_LLM_ANTHROPIC_API_KEY` | `` | Anthropic API key |
| `NOEMA_LLM_TEMPERATURE` | `0.4` | LLM temperature (0.0–2.0) |
| `NOEMA_LLM_MAX_TOKENS` | `4096` | Max tokens per response |
| `NOEMA_LLM_REQUEST_TIMEOUT` | `120.0` | Request timeout in seconds |
| `NOEMA_LLM_CIRCUIT_BREAKER_THRESHOLD` | `5` | Failures before circuit opens |
| `NOEMA_LLM_CIRCUIT_BREAKER_RECOVERY` | `30.0` | Seconds before retry |
| `NOEMA_LLM_RETRY_MAX` | `3` | Max retry attempts |
| `NOEMA_LLM_RETRY_BASE_DELAY` | `1.0` | Base retry delay in seconds |
| `NOEMA_LLM_RETRY_MAX_DELAY` | `30.0` | Max retry delay in seconds |

### API (`NOEMA_API_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NOEMA_API_HOST` | `0.0.0.0` | Bind address |
| `NOEMA_API_PORT` | `8000` | Listen port |
| `NOEMA_API_API_KEYS` | `[]` | API keys bound to tenants (`[{key, tenant_id}]`); takes precedence over the single `api_key` |
| `NOEMA_API_RELOAD` | `false` | Auto-reload on code changes |
| `NOEMA_API_API_KEY` | `` | Master API key (empty = auth disabled) |
| `NOEMA_API_API_KEY_HEADER` | `X-API-Key` | Header name for API key |
| `NOEMA_API_RATE_LIMIT_ENABLED` | `true` | Enable rate limiting |
| `NOEMA_API_WEBHOOK_SECRET` | `` | HMAC secret for `/webhooks/incident`; empty rejects every incident call (fail-closed) |
| `NOEMA_API_RATE_LIMIT_RPM` | `60` | Requests per 60-second sliding window, per key |
| `NOEMA_API_TRUSTED_PROXIES` | `[]` | IPs/CIDRs allowed to set `X-Forwarded-For`; empty means forwarded headers are ignored |
| `NOEMA_API_CORS_ORIGINS` | `["*"]` | Allowed CORS origins |
| `NOEMA_API_CORS_METHODS` | `["GET","POST","PUT","DELETE"]` | Allowed CORS methods |
| `NOEMA_API_MAX_REQUEST_BODY` | `1048576` | Max request body in bytes (1 MB) |
| `NOEMA_API_REQUEST_TIMEOUT_SECONDS` | `960.0` | Max handler wall time per request; `0` disables the guard |
| `NOEMA_API_REQUEST_TIMEOUT_EXEMPT` | `[]` | Paths exempt from the request-timeout guard (e.g. `["/think/stream"]`) |
| `NOEMA_API_MAX_TITLE_LENGTH` | `200` | Max task title length |
| `NOEMA_API_MAX_DESCRIPTION_LENGTH` | `10000` | Max task description length |
| `NOEMA_API_MAX_TAGS` | `20` | Max number of tags |

### Worker (`NOEMA_WORKER_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NOEMA_WORKER_POOL_SIZE` | `10` | Worker pool size |
| `NOEMA_WORKER_MAX_QUEUE` | `100` | Max queue size |
| `NOEMA_WORKER_HIERARCHY_MAX_DEPTH` | `10` | Max worker hierarchy depth |
| `NOEMA_WORKER_HIERARCHY_MAX_CONCURRENT` | `50` | Max concurrent hierarchy tasks |
| `NOEMA_WORKER_TASK_TIMEOUT` | `300.0` | Task timeout in seconds |
| `NOEMA_WORKER_LEDGER_PATH` | `` | JSONL file for this node's contribution ledger; empty keeps it in memory only |

### Memory (`NOEMA_MEMORY_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NOEMA_MEMORY_DATA_DIR` | `./data` | Data directory for persistence |
| `NOEMA_MEMORY_BACKUP_ENABLED` | `true` | Enable rotating backups |
| `NOEMA_MEMORY_BACKUP_COUNT` | `5` | Number of rotating backups |
| `NOEMA_MEMORY_AUTO_SAVE_INTERVAL` | `30.0` | Seconds between auto-saves |

### Sandbox (`NOEMA_SANDBOX_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NOEMA_SANDBOX_ENABLED` | `true` | Enable sandboxed code execution |
| `NOEMA_SANDBOX_DOCKER_IMAGE` | `noema-sandbox:3.12` | Docker image for sandbox (must include `ruff` + `pytest`; see `deploy/docker/sandbox.Dockerfile`) |
| `NOEMA_SANDBOX_TIMEOUT` | `60.0` | Execution timeout in seconds |
| `NOEMA_SANDBOX_MAX_MEMORY` | `256m` | Max memory per container |
| `NOEMA_SANDBOX_MAX_CPUS` | `0.5` | Max CPU cores |
| `NOEMA_SANDBOX_NETWORK_DISABLED` | `true` | Disable network in sandbox |
| `NOEMA_SANDBOX_READ_ONLY_ROOT` | `true` | Read-only root filesystem |
| `NOEMA_SANDBOX_VERIFY_THINK_ENFORCE` | `false` | Raise `SandboxValidationError` when the static gate rejects generated code |
| `NOEMA_SANDBOX_VERIFY_THINK` | `true` | Static-check every generated Python block before `think()` returns |

### Observability (`NOEMA_OBS_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NOEMA_OBS_LOGGING_LEVEL` | `INFO` | Logging level |
| `NOEMA_OBS_LOGGING_FORMAT` | `json` | Log format: `json` or `console` |
| `NOEMA_OBS_METRICS_ENABLED` | `true` | Enable Prometheus metrics |
| `NOEMA_OBS_METRICS_PORT` | `9090` | Metrics HTTP port |
| `NOEMA_OBS_TRACING_ENABLED` | `false` | Enable OpenTelemetry tracing |
| `NOEMA_OBS_TRACING_ENDPOINT` | `http://localhost:4318` | OTLP HTTP endpoint |
| `NOEMA_OBS_SENTRY_DSN` | `` | Sentry DSN for error tracking |
| `NOEMA_OBS_SENTRY_ENVIRONMENT` | `production` | Sentry environment |
| `NOEMA_OBS_SENTRY_TRACES_SAMPLE_RATE` | `0.1` | Traces sample rate (0.0–1.0) |
| `NOEMA_OBS_SENTRY_PROFILES_SAMPLE_RATE` | `0.05` | Profiles sample rate (0.0–1.0) |

### NeuroSymbolic (`NOEMA_NS_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NOEMA_NS_ENABLED` | `false` | Enable neurosymbolic engine |
| `NOEMA_NS_MAX_REFINEMENT_ATTEMPTS` | `3` | Max verification → refinement cycles |
| `NOEMA_NS_VERIFICATION_TIMEOUT` | `5.0` | Z3 verification timeout |
| `NOEMA_NS_EVOLUTION_ENABLED` | `true` | Enable outcome tracking |
| `NOEMA_NS_FALLBACK_TO_COT` | `true` | Fallback to CoT on NS failure |
| `NOEMA_NS_TRACE_DIR` | `.noema/traces` | Directory for persisted reasoning traces (relative to the project root; `""` disables persistence) |
| `NOEMA_NS_CAUSAL_ENABLED` | `true` | Run counterfactual/causal analysis |
| `NOEMA_NS_CAUSAL_MAX_COUNTERFACTUALS` | `5` | Counterfactuals per solution (1-20) |

### Global (`NOEMA_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NOEMA_CONFIG` | `./settings.yaml` | Path to YAML config file |
| `NOEMA_COT_MAX_STEPS` | `12` | Max Chain-of-Thought steps |
| `NOEMA_THINK_TIMEOUT_SECONDS` | `900.0` | Hard ceiling for one `think()` call; exceeded raises `ThinkTimeoutError` with checkpoints intact |
| `NOEMA_ONTOLOGY_PERSIST_PATH` | `./data/ontology.json` | Ontology store file path |
| `NOEMA_RESULTS_DIR` | `results` | Artifacts root for `POST /experiments` (read straight from the environment, not a settings field) |
| `NOEMA_MCP_PROVIDER` | `fallback` | Provider the MCP server answers with (read straight from the environment) |
| `NOEMA_COT_TEMPERATURE` | `0.4` | CoT LLM temperature |
| `NOEMA_EVOLUTION_ENABLED` | `true` | Enable self-evolution |
| `NOEMA_EVOLUTION_AUTO_APPLY` | `false` | Auto-apply evolution patches |
| `NOEMA_EVOLUTION_TEST_BEFORE_APPLY` | `true` | Run tests before applying patches |
| `NOEMA_KNOWLEDGE_PERSIST_PATH` | `./data/knowledge.json` | Knowledge base file path |
| `NOEMA_FEEDBACK_PERSIST_PATH` | `./data/feedback.json` | Feedback store file path |


### Judge (`NOEMA_JUDGE_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NOEMA_JUDGE_ENFORCE` | `false` | Fail-closed: raise `JudgeError` when a solution misses the judge gate (low score or judge crash) |

### Audit (`NOEMA_AUDIT_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NOEMA_AUDIT_MERKLE_CHAIN_ENABLED` | `true` | Append audit events to the Merkle chain |
| `NOEMA_AUDIT_MERKLE_CHAIN_ID` | `` | Chain identifier; empty derives it from the deployment |

### Autonomy (`NOEMA_AUTONOMY_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NOEMA_AUTONOMY_GITHUB_TOKEN` | `` | Token the incident→PR loop pushes with |
| `NOEMA_AUTONOMY_GITHUB_REPO` | `` | `owner/name` receiving fix PRs |
| `NOEMA_AUTONOMY_GITHUB_BASE_BRANCH` | `main` | Branch fix PRs target |
| `NOEMA_AUTONOMY_AUTO_APPROVE` | `false` | Approve the fix PR once the merge gate passes |
| `NOEMA_AUTONOMY_AUTO_MERGE` | `false` | Merge the fix PR once the gate passes (needs `auto_approve`) |
| `NOEMA_AUTONOMY_LEAN_VERIFIER` | `false` | Require Lean 4 checks on PR specs; missing binary blocks rather than skips |
| `NOEMA_AUTONOMY_LEAN_VERIFIER_REQUIRED_PATHS` | `[]` | Path prefixes (`["crypto/"]`) whose changed `.py` files need a matching `.lean` spec |
| `NOEMA_AUTONOMY_JUDGE_THRESHOLD` | `0.7` | Minimum judge score for the merge gate; `0.0` makes the gate sandbox-only |

### Federation (`NOEMA_FEDERATION_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NOEMA_FEDERATION_PEERS` | `[]` | Peer node addresses (`host:port`) for sub-task delegation |
| `NOEMA_FEDERATION_MAX_RETRIES` | `2` | Attempts per peer call (0-10) |
| `NOEMA_FEDERATION_BASE_DELAY` | `0.05` | Retry backoff base in seconds |
| `NOEMA_FEDERATION_FAILURE_THRESHOLD` | `3` | Failures before the peer circuit opens |
| `NOEMA_FEDERATION_RECOVERY_TIMEOUT` | `30.0` | Seconds before a half-open peer is retried |
| `NOEMA_FEDERATION_REQUEST_TIMEOUT` | `30.0` | Per-attempt gRPC timeout in seconds |

## YAML Configuration

## YAML Configuration

Settings can also be loaded from a YAML file specified via `NOEMA_CONFIG` environment variable.

```yaml
llm:
  provider: openai
  temperature: 0.3
  max_tokens: 8192

api:
  host: 0.0.0.0
  port: 8080
  rate_limit_rpm: 120

neurosymbolic:
  enabled: true
  max_refinement_attempts: 5
```

The configuration is loaded with env var override priority: environment variables > YAML file > defaults.
