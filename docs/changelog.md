# Changelog

## Unreleased
### Features
- **v2 ML/AI bundle merged to `main`** (`bcfe489`, PR #37) — Z3 CEGIS feedback (`unsat_core` /
  counterexample on a rejected candidate), hybrid retrieval over BM25 + dense with RRF fusion,
  bi-temporal validity and failure-indexed memory, opt-in LinUCB model routing
  (`NOEMA_LLM__ROUTER=linucb`) with fail-closed budget and checkpoint validation, and the
  `noema train` CLI for DPO/GRPO exports and out-of-sample judge calibration.
- **Витрина поднята на корень Pages** (PR #40, #41) — 3D-коннектом занял `docs/index.html`,
  бумажный атлас переехал на `docs/atlas.html`, а `docs/noema.html` стал noindex-заглушкой с
  редиректом; кросс-ссылки, `mkdocs.yml` (`exclude_docs`) и `sitemap.xml` приведены в соответствие.
  Витрина показывает 160 модулей и 43 463 строки — `noema/**/*.py` (225 файлов, из них 65
  `__init__.py`) в дереве этой ветки; пересчёт идёт по строкам файла, «код» = без пустых строк и
  строк-комментариев.

### Removed
- **Бумажный атлас снят с публикации.** `docs/atlas.html` удалён из дерева, вместе с ним сняты
  ссылка в шапке `docs/index.html`, запись в `docs/sitemap.xml`, пункт в `README.md` и
  `README.ru.md` и строка в `exclude_docs` (`mkdocs.yml`); заголовок витрины больше не обещает
  атлас. Гвард `tests/test_docs_site.py` берёт опубликованные экраны из `PAGES`, сверяет
  `sitemap.xml` с ним симметрично и проверяет, что ни одна ссылка витрины не ведёт в 404.

### Documentation
- **Документация сверена с работающим приложением, а не с памятью о нём.** Замеры взяты из
  самого дерева и из живого `TestClient`: 52 операции OpenAPI (33 в корне и 19 зеркал под
  `/api/v1`), 21 семейство метрик в `# TYPE`/`# HELP` exposition'а, 199 имён переменных,
  которые действительно читает `noema/config/settings.py`. Расхождения считались в обе
  стороны — и «обещано того, чего нет», и «есть, а в доках молчит»:
  `docs/usage-guide.md` перечислял 23 эндпоинта вместо 33, `docs/configuration.md` — 80
  переменных вместо 107, `deploy/postman/Noema.postman_collection.json` содержал 23 запроса
  при 33 смонтированных операциях, а вендоренный `deploy/postman/noema-openapi.yaml` объявлял
  23 операции и версию `1.1.0`, когда приложение отвечает `1.4.1`.
- **Примеры в доках перестали быть нерабочими.** `curl` для `POST /think` в `README.md`,
  `README.ru.md` и `docs/usage-guide.md` не передавал обязательный `description`, то есть на
  копипасте давал 422; в `docs/usage-guide.md` та же строка содержала литеральный `\n`
  вместо переноса продолжения. Тело `POST /experiments` (`{"name": ..., "runs": 3}`)
  отвергался `noema.experiments.runner.parse_experiment` на `missing 'meta.name'`.
  `docs/api-examples.md` утверждал, что `POST /think/detail` возвращает «то же самое плюс
  поля» и советует передать `{"detail": true}` — поля `detail` в `TaskRequest` нет, а ответ
  это отдельная модель `SolutionDetailResponse` (13 полей, без плоских `stack_summary`,
  `code_blocks_count`, `thought_steps`, `duration_ms`); тот же файл читал
  `r.json()["solution"]["summary"]`, хотя обёртки `solution` в ответе нет. Комментарий
  «same id you passed above» у `DELETE /think/<task_id>` вёл к id, который пример выше не
  передавал: `task_id` берётся из ответа create-запроса.
- **Фантомные имена метрик и переменных вычищены.** `docs/monitoring-setup.md` ссылался на
  `noema_llm_latency_seconds`, `noema_llm_tokens_used_total` и `noema_worker_queue_depth` —
  экспортер таких не печатает; исправлено на `noema_llm_request_duration_seconds`,
  `noema_llm_tokens_total`, `noema_worker_queue_size`. Две формы `NOEMA_NS__ENABLED` и
  `NOEMA_METRICS_PORT` проверены эмпирически: первая не совпадает ни с одним полем корня
  (`ns` есть префикс под-модели, но не её ключ), вторая вообще ничего не читает — молча.
  В `docs/architecture.md` путь `noema/core/noema.py` исправлен на `noema/core/engine.py`,
  в `docs/contributing.md` убрано утверждение, что mypy запускается в `--strict`.
- **Добавлено шесть гвардов на 14 проверок**: `tests/test_api_docs.py` (эндпоинты доков против
  OpenAPI в обе стороны), `tests/test_postman_artifacts.py` (коллекция, вендоренный OpenAPI и
  его версия против приложения), `tests/test_config_env_docs.py` (каждая задокументированная
  переменная действительно читается, и каждое поле `settings.py` задокументировано),
  `tests/test_doc_code_paths.py` (ссылки на файлы и номера строк в markdown существуют),
  `tests/test_metrics_docs.py` (имена серий против exposition'а, плюс инвентарь полон),
  `tests/test_api_examples_schema.py` (тела `curl` против моделей запроса, тела экспериментов
  против `parse_experiment`, поля ответов против схемы). Каждый доказан мутацией: в файл
  вносилась соответствующая ложь, проверка краснела, после отката — зеленеет.
- **Витрина и README пересчитаны по дереву, версия собрана в одном месте.** `noema/_version.py`
  стал единственным источником версии: `pyproject.toml` (1.4.0), `noema/__init__.py` (1.3.0),
  `appVersion` Helm-чарта и `/health` держали четыре разных числа, хотя changelog релизует
  v1.4.1. `/health`, gRPC-`Health`, `noema_info` и OpenAPI теперь отдают одно. `mkdocs.yml`
  указывает на `https://ssrjkk.github.io/noema` вместо чужого `noema.ai` и датируется 2026
  годом по `LICENSE`. Публичные статистики пересчитаны по `noema/**/*.py`: 226 файлов (161
  модуль + 65 `__init__`), 43 668 строк, 36 971 из них код. README больше не обещает
  `/diagnostics` (роутер смонтирован под `/admin`) и не утверждает, что под `/api/v1` есть всё:
  зеркалится только core и experiments. `tests/test_version_consistency.py` и
  `tests/test_docs_truth.py` не дают этим числам снова разъехаться.
- **Якоря оглавления `usage-guide.md` стали общими для двух рендереров.** Заголовок с « — » или «&»
  даёт на GitHub `think--generate-a-solution`, а в сборке mkdocs — `think-generate-a-solution`, так
  что оглавление могло устраивать только один рендерер. В связанных заголовках тире заменено
  двоеточием, `&` — союзом. `tests/test_doc_anchors.py` проверяет каждую внутреннюю ссылку
  документации по обоим правилам сразу.

### Security
- **MD5 объявлен там, где он и есть — не криптографией.** Пять отпечатков содержимого и ключей
  кэша (`api/cache_headers.py`, `ingestion/loader.py` в двух местах, `modules/caching/kernel.py`,
  `modules/config/kernel.py`) передают `usedforsecurity=False`, поэтому bandit больше не требует
  их заглушить: `# nosec B324` в дереве не осталось ни одного (проверено grep'ом по `noema/`).
  Подавление предупреждения прятало вопрос; параметр отвечает на него.

### Fixes
- **Витрина переживает потерю WebGL-контекста.** three.js r128 сам пересобирает GL-подсистемы на
  `webglcontextrestored`, но страница на пропажу контекста не реагировала ничем: чёрный холст
  оставался «живым», а счётчик FPS продолжал считать кадры `requestAnimationFrame`, хотя
  `renderer.render()` выходил по внутреннему `_isContextLost` и не делал ни одного вызова
  отрисовки (замер на живой странице: 0 draw-вызовов за 1,5 с при показаниях «20 FPS»). Цикл
  теперь останавливается, HUD показывает «нет GL», появляется `role="alert"` с кнопкой
  «вернуть сцену», а `aria-label` вьюпорта сообщает о простое.
- **Атлас: подписи отделов больше не исчезают.** Без анимаций (`prefers-reduced-motion`) и при
  недоступности CDN подсвечивался один отдел из шести, то есть пять оставались с `opacity: 0`
  вместе со своими латинскими подписями и выносками. В ветке без анимаций теперь подсвечены все
  отделы, а для отключённого JavaScript тот же результат даёт `<noscript><style>`.
- **Атлас: строка легенды зеркалит отдел.** Прошлое состояние `lit(id, false)` гасило сразу все
  шесть строк легенды, из-за чего при скролле подписанный отдел оставался без индекса
  (44 рассогласования из 65 замеров прокрутки). Легенда больше не хранит своё состояние — она
  читает его у соответствующего отдела.
- **Атлас: «Подсветите отдел — прочтите главу» стало правдой.** Раньше в файле не было ни одного
  обработчика: ни мышь, ни касание, ни Tab не давали реакции (`hover_changed: false`,
  `click_changed: false`, фокусируемых элементов внутри SVG — ноль). Отделы и строки легенды
  получили `tabindex`, `role="button"`, `aria-label`, `<title>` и переход в главу по клику,
  Enter или Space.
- **Заглушка `noema.html` сохраняет `?query` и `#hash`.** `meta refresh` вёл на `index.html` и
  терял якорь: deep-link вида `noema.html#step-3` открывал начало страницы.
- **Состояние переключателей доступно ассистивным технологиям.** `aria-pressed` у переключателей
  и `aria-expanded` + `aria-controls` у панели инспектора вместо одной лишь смены класса;
  доступное имя собирается из видимой подписи, так что WCAG 2.5.3 больше не нарушается на
  кнопках, где `aria-label` («Переключить авто-вращение») не повторял то, что написано на кнопке
  («ОРБИТА»).
- **Иконки и SRI.** `/noema/favicon.ico` и `/noema/apple-touch-icon.png` отдавали 404 — теперь это
  настоящие файлы, подключены и на витрине, и в атласе, и в showcases; атлас получил тот же знак,
  что и продвинутая витрина. Теги `three.min.js` (r128), `gsap` и `ScrollTrigger` (3.13.0) закрыты
  `integrity` вместе с `crossorigin="anonymous"`: без CORS-запроса браузер не может проверить хеш
  и отсекает скрипт целиком — первая версия пина без `crossorigin` роняла коннектом в заглушку
  «Three.js не загрузился» (проверено в headless Chrome на локальной копии). `cdn.tailwindcss.com`
  оставлен без SRI осознанно: у него нет версии в URL, payload меняется, и pinned-хеш сломал бы
  вёрстку при чужом релизе.
- **Кнопка «вернуть сцену» возвращает контекст.** `renderer.forceContextRestore()` в r128 не
  генерирует `webglcontextrestored` (замер: ни одного события за 2.5 с), поэтому ручка
  `WEBGL_lose_context` берётся заранее, пока контекст жив, и восстановление идёт через неё: после
  нажатия — 104 вызова отрисовки за 1.5 с и FPS-счётчик снова считает.
- **Read-after-write in hybrid memory** — the bi-temporal projection converted an epoch float with
  `datetime.fromtimestamp`, which rounds the sub-microsecond tail up. On a coarse clock a fact written
  on the current tick got a `valid_from` one microsecond ahead of the next reading and was filtered out
  as not yet valid, so `search_hybrid` returned nothing for data the store already held. Projection
  timestamps now floor to the microsecond (`epoch_to_utc`), including `superseded_at` and the Postgres
  failure-index `created_at`. `tests/test_ml_upgrades.py::test_fact_written_on_a_coarse_tick_is_retrievable`
  pins the boundary; it fails against the previous code and is deterministic since.
- **Merge gate больше не падает на двоичных файлах.** `_raw_changed_files` читал каждый
  изменённый файл как текст, и `apple-touch-icon.png` в диффе поднял `UnicodeDecodeError`
  (байт `0x89`), который внешний `except` превращал в `gate_error` — блокировался весь PR из-за
  иконки. Оцениваются только файлы из `include_suffixes`, так что бинажник в судейский список не
  попал бы и раньше; обход теперь ловит и `UnicodeDecodeError`. Проверено живым прогоном CLI в
  отдельном git-репозитории с теми же `.png`/`.ico`, что лежат в `docs/`: до правки —
  `BLOCKED gate_error:'utf-8' codec can't decode byte 0x89`, после — `PASSED`
  (`changed_files=1`, `sandbox all_valid=True`). Ровно эти два файла кладёт в дифф новый тест
  `tests/test_merge_gate.py::test_raw_changed_files_skips_binary_and_missing`: без guard'а он красный.
- **Проверки витрины читают разметку в любом регистре.** CodeQL поднял high на самом тесте
  (`tests/test_docs_site.py:28`): регулярка `<script\b[^>]*>` не видела `<SCRIPT>`, то есть
  проверка «у запиненного скрипта есть `crossorigin`» обходилась строчкой в верхнем регистре.
  `_script_tags` и разбор `src=` теперь без учёта регистра, а
  `test_script_tags_match_markup_of_any_case` фиксирует и обратное: `<scripts>` матчиться не должен.

### Documentation
- `usage-guide.md` covered the v2 surfaces for the first time: model routing, `train` commands with
  the exact rollout JSONL schema, hybrid retrieval, failure index and CEGIS feedback.
- README metrics re-measured against the CI run of PR #42: 2 781 tests collected, 2 764 passed and
  17 skipped — the same totals on Python 3.12, 3.13 and 3.14 in the Ubuntu leg. That is 8 more than
  `main` had (2 773): the five head guards in `tests/test_docs_site.py`, two for binary files in a
  diff and one for tag-name case. The figure comes from the CI log, not from a local run.
  The size figures next to them come from the tree itself and are restated above with the counting
  method, because the two drifted by a couple of lines.
  `docs/showcase/` добавлен в `sitemap.xml`; у страницы появились canonical и Open Graph —
  раньше витрина показывалась в картах сайта без собственной записи.
- README feature tables and the ML/AI upgrade plan describe the bundle as shipped instead of planned;
  `README.ru.md` docs list brought to parity with `README.md`.
- README phase status corrected: the note claimed Phases 2–3 were "in active development" and the
  roadmap table still listed them as in progress, while `docs/ROADMAP.md` has all 26 items ticked
  (0 `[~]`, 0 `[ ]`) and v1.2.0 recorded the phases as closed. Both the note and the table now say
  what is true — merged and under test, with the incident → PR loop needing
  `NOEMA_AUTONOMY__GITHUB_*` credentials to point at a real repository. `README.ru.md` moved to the
  same wording.
- Configuration docs now state the real precedence — env > YAML > field defaults — because the
  repository ships a `settings.yaml` selecting `llm.provider: ollama` while `LLMSettings.provider`
  defaults to `fallback`. `configuration.md` listed `ollama` as the default and omitted the
  `fallback` value, `router` and `router_checkpoint` entirely.
- Removed `NOEMA_LLM__MODEL` from both READMEs: no settings field reads it, so it silently did nothing.
  The real knobs are the `--model` flag (`noema/cli/main.py`) and `NOEMA_LLM__OLLAMA_MODEL`.
- Routing remains `static` unless `NOEMA_LLM__ROUTER=linucb` — the v2 surfaces are additive and off
  by default.

## v1.4.1 (2026-11-16)
### Maintenance
- CI-матрица дополнена Python 3.14 — Docker-образ больше не обгоняет тесты.
- README-метрики синхронизированы с реальным прогоном (2 622 теста, версии Python).
- mkdocs: включён strict-режим; исправлены 12 битых якорей в usage-guide.md;
  витрина index.html исключена из сборки (exclude_docs), чтобы не конфликтовать
  с index.md.
- docs: удалён завершённый HEALING_PLAN.md; usage-guide добавлен в навигацию.
- SECURITY.md: канал репорта перенесён на GitHub Private Vulnerability
  Reporting (включён на репо) и email владельца.

## v1.4.0 (2026-09-21)

### Features

- **Expanded test coverage** — added 417 new tests across critical modules: API server endpoints (10 tests), chain-of-thought extras (9 tests), LLM provider extras (14 tests), neurosymbolic symbolic extras (27 tests), neurosymbolic neural (88 tests), API webhooks (100 tests), audit logging (141 tests). Total: **1659 tests** (up from 1242).
- **New modules** — `noema/eval/leaderboard.py` (benchmark leaderboard tracking), `noema/mcp/server.py` (Model Context Protocol server), `noema/api/evals.py` (evaluation endpoints), `noema/cli/eval.py` and `noema/cli/mcp.py` (CLI commands), `noema/observability/otlp.py` (OpenTelemetry HTTP exporter).
- **API documentation** — new `docs/api/` directory with comprehensive reference: billing, neurosymbolic, noema core, observability, resilience, server, types.

### Security

- **Hardened deployment defaults** — removed hardcoded DB credentials from `compose.env`, enforced required environment variables via `${VAR:?error}` pattern in `docker-compose.yml` (fail-closed: deployment fails if secrets are missing, not silently uses defaults).
- **Webhook SSRF protection** — URL validation prevents internal network access.
- **Webhook signature enforcement** — HMAC verification fail-closed when secret is empty.

### Fixes

- **Test assertions** — updated `test_deploy_static.py` to match intentional Dockerfile changes (removed `dev` from prod install) and stricter compose env var patterns.
- **Windows compatibility** — added skip markers for sandbox tests that use local fallback (unsupported on Windows).
- **Mypy strict mode** — added `# type: ignore[unreachable]` markers for defensive code paths in settings, store, codegen, providers, replay, healer, engine.
- **Ruff lint cleanup** — fixed SIM108 (ternary), SIM102 (nested if), SIM114 (duplicate branches), TC003 (typing imports) across rate_limit, leaderboard.

### Quality

- 0 mypy errors, 0 ruff issues; full suite: **1659 passed, 3 skipped** (Windows sandbox tests).
- Coverage increased from 79% to 80% (3624 missed lines → down from 3801).
- All 26 healing plan tasks completed (P0/P1/P2/P3 security, quality, docs).

## v1.3.0 (2026-09-19)

### Features

- **Fallback provider rewritten as a template engine** — `noema/llm/providers.py`
  `FallbackProvider` now classifies the task domain (api, docker, terraform,
  database, auth, pipeline, frontend, security, test) and returns a structured
  JSON solution (architecture, stack, code files with real FastAPI/RBAC/SQL/Docker/
  Terraform/Airflow/React templates) instead of a stub string. The demo pipeline
  (`python demo.py`) now produces well-shaped solutions with zero API keys.
  Domain classification is token-aware: `"ui"` no longer matches inside `"build"`,
  `"api"` inside `"capital"`, and `test_` matches identifiers (`test_api`).
- **Ollama health check with self-healing** — a failed 1s health-check is cached
  for `NOEMA_LLM_CIRCUIT_BREAKER_RECOVERY` seconds and then re-attempted, so a
  long-lived worker recovers when Ollama comes back instead of staying poisoned
  by its first failure. Failures are wrapped in `LLMProviderError` (fail-closed,
  retry policy treats them as non-retryable).
- **`python -m noema` entry point** — `noema/__main__.py` makes the CLI runnable
  as a module, which is the reliable option on Windows where the console script
  sometimes misses `PATH`.
- **Real OTLP/HTTP trace exporter** — `noema/observability/otlp.py` pushes
  traces to any OpenTelemetry Collector (`POST {endpoint}/v1/traces`,
  JSON/protobuf mapping) from a daemon worker thread with its own asyncio loop,
  so it works from sync workers, the CLI and the API server alike. Enable with
  `NOEMA_OBS_TRACING_ENABLED=true`; `TraceSpan` now records epoch-nanosecond
  start/end for correct `startTimeUnixNano`/`endTimeUnixNano`. Transport failure
  logs at debug level and never breaks instrumentation.
- **Webhook management hardening** — new settings `NOEMA_API__WEBHOOK_ADMIN_TOKEN`
  (locks `/webhooks/register|list|unregister` when the master API key is empty)
  and `NOEMA_API__WEBHOOK_ALLOW_UNSIGNED_INCIDENTS` (default `false`, fail-closed).

### Fixes

- **Fallback becomes the default provider** — `NOEMA_LLM_PROVIDER` defaults to
  `fallback` so a fresh install works out of the box; set it to `ollama`/`openai`/
  `anthropic` for real reasoning.

### Quality

- New coverage: `tests/test_main_module.py` (module entry point, UTF-8-safe on
  Windows cp1251 consoles), full `FallbackProvider` suite (classification matrix,
  template contract, determinism, round-trip through the pipeline parser),
  Ollama health-check self-healing (`tests/test_refactor_llm_providers.py`), and
  the OTLP exporter (`tests/test_otlp.py`: payload shape, id/time mapping,
  batch delivery, transport failure survival, tracer→exporter push).
- `noema/py.typed` added so type consumers see annotations.
- Repo hygiene: `.trae/`, `.zed/`, `docs/.opencode/` are gitignored.
- 0 mypy errors, 0 ruff issues; full suite: 1242 passed, 1 skipped.

## v1.2.1 (2026-09-12)

### Features

- **Request timeout guard** — `RequestTimeoutMiddleware` in `noema/api/middleware.py` fails closed with `504 {error: request_timeout}` when a handler exceeds `NOEMA_API_REQUEST_TIMEOUT_SECONDS` (default `960.0`; `0` disables it). Paths in `NOEMA_API_REQUEST_TIMEOUT_EXEMPT` bypass the guard; the response still carries the `X-Request-ID` header.
- **Trace persistence** — reasoning traces are now persisted to `NOEMA_NS_TRACE_DIR` (default `.noema/traces` under the project root, `""` disables). OpenTelemetry/OTLP export stays a reserved hook (`NOEMA_OBS_TRACING_ENDPOINT`, default `http://localhost:4318`).
- **`arq` declared as a dependency** (`arq>=0.28.0`) — the async job worker is now formally part of the project; `noema/workers/arq_worker.py` updated for the arq 0.28 `Worker`/`Monitor` signatures (`max_tries` instead of the removed `max_retries`/`retry_delay`).
- **Docker hygiene** — new `.dockerignore` keeps builds lean.

### Fixes

- **Dependency conflict** — `redis` pin relaxed to `>=5.0.3,<6.0` so the declared `arq` requirement (`redis<6`) resolves in a clean install (pip previously failed with `ResolutionImpossible` in CI).
- **Grid API test flakiness** — `tests/test_grid_api.py` no longer crosses asyncio event-loop boundaries with `fakeredis`; the fixture seeds on the same loop the ASGI app runs on.

### Docs

- New: `docs/api-examples.md`, `docs/monitoring-setup.md`, `docs/performance-tuning.md`, `docs/production-checklist.md`, `docs/troubleshooting.md`.
- Updated: `README.md`, `docs/configuration.md`, `docs/index.md`, `docs/getting-started.md`, `docs/contributing.md`, `mkdocs.yml` (new pages + repo URL).

### Quality

- 0 mypy errors, 0 ruff issues; full suite: 1201 passed, 1 skipped.

## v1.2.0 (2026-08-31)

### Features

- **Global Noema Grid (Phase 3 complete)** — the roadmap's final phase is done:
  - **T3.1 Multi-node worker pool** — worker heartbeats now advertise `metrics_port`; `noema arq workers` lists the live fleet from Redis; stress-tested 100 tasks over 3 nodes with zero double-execution (`tests/test_grid_workers.py`).
  - **T3.2 Federation protocol** — new `noema/federation/` package: `FederationRouter` splits sub-tasks, delegates them round-robin to the next healthy peer over gRPC Think with per-peer circuit breaker + exponential-backoff retries (open circuits fail fast), falls back to the local executor when no peer is healthy, and re-joins results positionally. Config: `NOEMA_FEDERATION__*`; CLI: `noema grid federate` (`tests/test_federation.py`).
  - **T3.3 Token/ledger economy** — `noema/billing/ledger.py` `ContributionLedger`: bounded append-only JSONL entries (node, task, kind, model, tokens, cost, peer, artifact) with `per_node()`/`entries_for()`/`audit()`; the arq worker records every completed think job (`NOEMA_WORKER_LEDGER_PATH`), federated delegations are recorded by the router, `noema arq ledger` audits a node's file (`tests/test_ledger.py`).
  - **T3.4 Grid dashboard** — `noema/observability/grid.py` `GridDashboard` joins Redis heartbeats with each node's Prometheus `/metrics` into a per-node latency/token/error view + cluster totals (graceful degradation without `prometheus_client`; unreachable nodes are reported, never raised). Exposed as `GET /grid` and `noema grid status` (`tests/test_grid_dashboard.py`, `tests/test_grid_api.py`).
- **Per-file cost attribution (T2.5)** — `noema/experiments/runner.py` `attribute_file_costs` distributes each run's measured tokens across generated files weighted by line count; per-file rows sum back exactly to run totals. `results.json` now includes `file_costs`; `runs.csv` stays flat (`tests/test_file_costs.py`).

### Quality

- 0 mypy errors, 0 ruff issues; full suite: 1197 passed, 1 skipped.
- Roadmap Phases 1–3 fully closed (`docs/ROADMAP.md`).

## v1.1.0 (2026-08-21)

### Features

- **Ontological Reinforcement Learning (ORL)** with epistemic validator (`noema/ontology/`); ontological axioms are injected into LLM context for deterministic architecture generation.
- **Pluggable sandbox environments**, ontology graph, chaos test harness.
- **Foundation hardening**: the merge gate never raises; verifier failures are fail-closed; LLM errors, judge gate, tenant hygiene, ORL mutation guards; tenant precedence in `think()`; bound static gate input; kernel error isolation with fail-degraded peripheral stores.

### Performance

- Incremental HNSW adds, shared embedder, vectorized cache scan, lean checkpoint IO.

### Fixes

- Billing: default Anthropic model bumped to `claude-sonnet-4-5` after the 2026-06 EOL; zero suite warnings.
- Sandbox: Docker lint/test repairs, rlimit crash fix, walrus static gate.

## v1.0.1 (2026-08-07)

### Fixes

- **Encoding corruption** — restored Cyrillic text in 21 source files (`kernels/*`, `agents/*`, `knowledge/*`, `core/engine.py`, `pipelines/engine.py`, `scaffolder/*`, `plugins/*`, `feedback/*`, `workers/*`, `noema_knowledge.json`) that had been corrupted by a cp1251 round-trip during the rename, producing mojibake in CLI output, LLM prompts, and generated code.
- **CLI rendering** — fixed `UnicodeEncodeError` on Windows cp1251 consoles for status glyphs (`✓ ✗ ⚠ ●`); glyphs now fall back to ASCII when the output stream cannot encode them, while output is emitted deterministically as UTF-8.
- **`noema health check`** — no longer crashes on encoding; returns correct exit code (1 on issues) and supports `--output json`.
- **`noema discover`** — fixed `asyncio.run()` from a running event loop.

### Quality

- Added `scripts/check_encoding.py` encoding guard (Makefile `encoding-check`, wired into `make ci` and CI).

### Dependencies

- Raised minimum versions: pydantic ≥2.13.4, pydantic-settings ≥2.14.2, aiohttp ≥3.14.3, asyncio-mqtt ≥0.16.2, uvicorn ≥0.52.1, asyncpg ≥0.31.0, mypy ≥2.3.0, rich ≥15.0.0, chromadb ≥1.5.9, hvac ≥2.4.0.
- Bumped GitHub Actions: upload-artifact v4→v7, codecov-action v4→v7, docker/login-action v3→v4, docker/setup-buildx-action v3→v4, azure/setup-helm v3→v5.

### CI

- Fixed `Tests` job failing at startup (pytest exit code 4/2): added `pytest-cov`, `pytest-timeout`, `pytest-benchmark`, `hypothesis`, `httpx` to the `dev` extras.
- `test_default_values` no longer depends on ambient `NOEMA_LLM_PROVIDER` (uses `monkeypatch.delenv`).
- Removed redundant `renovate.json`; Dependabot is the single update bot.

## v1.0.0 (2024-07-30)

Initial release of Noema.

### Features

- **NoemaEngine** — LLM-first orchestration with DAG-based Chain-of-Thought
- **Dynamic Step Planner** — Automatically selects reasoning steps based on task tags and complexity
- **Parallel Execution** — Independent CoT steps execute concurrently
- **Reflexion** — Up to 3 retry attempts with LLM-as-a-Judge feedback
- **Checkpointing** — DAG progress saved for resumable task execution
- **NeuroSymbolic Engine** — Z3 formal verification + LLM hypothesis generation with refinement loop
- **22 Domain Modules** — monitoring, testing, docs, database, queues, caching, auth, graphql, websocket, mobile, i18n, CLI, security, performance, config, events, quality, containers, terraform, data pipeline, ML ops, gateway
- **9 Reasoning Kernels** — analysis, architecture, codegen, optimization, security, frontend, devops, data, ai_ml
- **Sub-Agent System** — specialized agents (Architect, Developer, Security, DevOps, DBA, AI Engineer)
- **Three-Tier Memory** — episodic, semantic, procedural with HNSW vector search
- **Knowledge Store** — persistent knowledge base with embedding-based search
- **Knowledge Graph** — relationship-aware architecture suggestions
- **Resilience** — Circuit breaker, retry with exponential backoff + jitter, graceful degradation (Redis→memory, PostgreSQL→file), task cancellation
- **Multi-Tenant** — contextvar isolation, per-tenant quotas, feature flags, audit logging
- **Billing** — Cost tracking per tenant/task/step, quota enforcement (monthly budget, hourly rate, concurrency)
- **API Server** — FastAPI with SSE streaming, rate limiting, API key auth, CORS, request ID tracking
- **Observability** — Prometheus metrics (HTTP, LLM, workers, memory, modules), Sentry error tracking with structlog, OpenTelemetry tracing
- **Security** — PII redaction, RAG injection sanitizer, sandboxed code execution (Docker)
- **Self-Evolution** — Automated prompt optimization via OPRO pattern, trace analysis, and judge feedback
- **Self-Healing** — Executor with multi-strategy recovery (retry, fallback, skip, escalate)
- **Plugin System** — Pluggable kernels and agents via external packages
- **CLI** — Typer-based command-line interface
- **SSE Streaming** — Real-time step progress via Server-Sent Events
- **Webhook Support** — Event-driven integration with external services
- **Project Scaffolding** — Auto-generate project files from solutions
- **Container Ready** — Multi-stage Dockerfile, Docker Compose with PostgreSQL + Redis
- **Kubernetes** — Kustomize manifests
- **Helm Chart** — Production-grade Helm deployment
- **Terraform** — AWS infrastructure (EKS, RDS, ElastiCache)
- **Monitoring Stack** — Prometheus + Grafana + Loki + Promtail
- **Postman Collection** — API exploration and testing
