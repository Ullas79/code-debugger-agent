# Upgrade Plan — Code Debugger Agent & AI Coding Assistant

**Version:** 1.0
**Date:** 2026-07-12
**Scope:** Full-stack upgrade covering the Python backend (`code-debugger-agent/`), the VS Code extension (`ai-coding-assistant/`), and cross-cutting concerns (CI, docs, security, observability).

This roadmap is organized in four horizons (Quick Wins → Foundation → Scale → Strategic) so each phase delivers value before the next one begins. Every item maps back to one of four goals: **new features, security hardening, performance, and testing/reliability**.

---

## 0. Current State Snapshot

| Area | Today | Gap |
|---|---|---|
| Python runtime | 3.9+ declared, no pin | No pinned versions, no `pyproject.toml` |
| Dependencies | Loose pins in `requirements.txt` (no version caps) | CVEs, drift, supply-chain risk |
| Agent loop | LangChain `create_agent` + ReAct scratchpad prompt (declared in `main.py`) | Mixed old/new API; prompt template is built but never used |
| Code execution | `subprocess.run(["python", file_path], timeout=10)` | Unbounded user-controlled `file_path`; no sandbox; runs in interpreter's process tree |
| File writes | `FileWriterTool` / `PatchTool` / `RenameTool` overwrite workspace files | No path validation; backups piled up in repo (`*.bak.<ts>`) |
| Server | `FastAPI` + `asyncio.to_thread` for sync LLM call | No auth, no rate limit, no streaming, no persistence |
| Frontend | VS Code extension talks to a local FastAPI server | No offline mode, no auth on the local endpoint |
| CI | GitHub Actions workflow exists | No real test suite, no lint, no security scan |
| Tests | Only ad-hoc `manual_test*.py` (with leftover `.bak` files) | No pytest, no fixtures, no coverage |
| Docs | Top-level README, SECURITY, CONTRIBUTING | No API reference, no architecture diagram, no changelog |

> **First cleanup (do today):** delete the leftover `*.bak.*` debug files from `code-debugger-agent/` and add them to `.gitignore` so future runs stop committing them.

---

## 1. Phase 1 — Quick Wins (Week 1–2)

Goal: eliminate footguns, lock down the supply chain, and make the project CI-runnable.

### 1.1 Security hardening (low-hanging)
- [ ] **Pin and audit dependencies.** Move from `requirements.txt` to `requirements.in` + compiled `requirements.txt` via `pip-compile`; add `safety` / `pip-audit` to CI.
- [ ] **Require `.env` only at startup, fail fast** if `OPENROUTER_API_KEY` is missing (instead of `None` reaching `ChatOpenAI`).
- [ ] **Restrict `CodeExecutorTool` to a workspace allowlist.** Reject absolute paths and any path that escapes the configured project root (`Path.resolve()` + `is_relative_to`).
- [ ] **Reduce subprocess timeout** to a configurable env var and **drop `shell=True`** (already implicit, but lock it down with a deny-list of arguments).
- [ ] **Strip API key from logs** (today the LLM is logged via `langchain`'s verbose mode; ensure no key leaks).
- [ ] **Add basic auth / shared token** between the VS Code extension and the local FastAPI server (env var `ASSISTANT_AUTH_TOKEN`), reject requests with `401` if missing.
- [ ] **Bind to `127.0.0.1` by default**, not `0.0.0.0`.

### 1.2 Tooling & developer experience
- [ ] **Add `pyproject.toml`** with build metadata, ruff, mypy, pytest config.
- [ ] **Pre-commit hooks:** `ruff format`, `ruff check`, `mypy`, `detect-secrets`.
- [ ] **`.gitignore` cleanup:** add `*.bak.*`, `__pycache__/`, `.venv/`, `.env`, `.worktrees/`, `out/`, `node_modules/`.
- [ ] **Delete stale `manual_test_*.bak.*` files** committed in the working tree.
- [ ] **VS Code workspace settings** (`.vscode/settings.json`) for Python and TS lint/format on save.

### 1.3 CI baseline
- [ ] **Lint job:** `ruff check`, `mypy`, `eslint` (extension).
- [ ] **Build job:** `pip-compile --upgrade`, `npm ci && npm run compile`.
- [ ] **Security job:** `pip-audit`, `npm audit --audit-level=high`, `gitleaks`.
- [ ] **Smoke test job:** spin up the server, hit `/`, hit `/debug` against a known-good fixture.

**Done when:** `git push` triggers green CI; no `.bak` files can sneak in; `pip-audit` shows zero high/critical CVEs.

---

## 2. Phase 2 — Foundation: Testing & Reliability (Week 3–6)

Goal: replace the ad-hoc `manual_test*.py` scripts with a real test pyramid.

### 2.1 Backend test pyramid
- [ ] **Unit tests for every tool in `agent_tools.py`.** Use `pytest` + `tmp_path` fixtures; mock `subprocess` for `CodeExecutorTool`.
- [ ] **Integration tests for the FastAPI server** using `httpx.AsyncClient` + `TestClient`. Cover happy path, 404 path, 401 path, timeout path.
- [ ] **Agent behaviour tests** with a **fake LLM** (`langchain_core.language_models.fake_chat_models.FakeListChatModel`) — assert which tools the agent calls, in what order, given a known-broken fixture.
- [ ] **Contract tests for `/debug` response shape** (Pydantic model + `model_json_schema` snapshot).
- [ ] **Coverage gate:** `pytest --cov=code_debugger_agent --cov-fail-under=80`.
- [ ] **Mutation testing** with `mutmut` on the tools module (target: ≥ 70 % killed mutants).

### 2.2 Frontend test pyramid
- [ ] **Unit tests** for command palette, webview message router, and HTTP client.
- [ ] **Integration test** that launches the extension in the Extension Host, opens a fixture, and asserts the panel renders the diff.
- [ ] **Type-check:** strict `tsc --noEmit` in CI.

### 2.3 Reliability primitives
- [ ] **Structured logging** (`structlog`) with correlation IDs across HTTP request → agent run → tool calls.
- [ ] **Error model** in FastAPI: a single `ErrorResponse` schema; map `ValidationError`, `HTTPException`, `AgentTimeout`, `SandboxViolation` to the right status codes.
- [ ] **Idempotency** on `/debug`: accept a client-supplied `request_id` and short-circuit duplicate requests (e.g. 60 s in-memory dedup).
- [ ] **Health endpoint** (`/healthz`) that probes the LLM provider with a 1-token ping; `/readyz` for the readiness probe.

**Done when:** CI runs the full pyramid in < 5 min; coverage gate enforced; agent behaviour is regression-tested without hitting a real LLM.

---

## 3. Phase 3 — Performance & New Features (Month 2–3)

Goal: ship user-visible improvements while making the backend faster and more capable.

### 3.1 New features
- [ ] **Multi-file debugging sessions.** A `/debug` request takes a list of `file_path`s plus an optional `entry_point`; the agent can trace imports across the project.
- [ ] **Project context loader.** Build an AST-based project index (functions, classes, top-level symbols) once per session and inject it as compact context into the agent prompt. Cached per directory mtime.
- [ ] **Streaming responses.** Replace `await asyncio.to_thread(agent.invoke, ...)` with `agent.stream(...)`; surface tokens / tool calls to the VS Code webview over **Server-Sent Events** (`text/event-stream`).
- [ ] **Cancellation.** Add `/debug/{request_id}/cancel`; the SSE handler checks the cancellation flag between yields.
- [ ] **Diff preview before write.** The agent must return a proposed patch; the extension shows it in a diff editor and asks for confirmation before `FileWriterTool` actually writes.
- [ ] **Configurable LLM provider.** Support OpenAI, Anthropic, OpenRouter, and a local `Ollama` base URL via a single `provider` config block; no hard-coded `mistral-7b-instruct:free`.
- [ ] **Per-tool permissions.** The extension ships a `tools.allowed` whitelist in settings.json; the server enforces it server-side (defence in depth, not just UI).

### 3.2 Performance
- [ ] **Caching layer:** an in-memory LRU keyed by `(file_hash, prompt_version)` for the "explain this error" path (read-only — never cache writes).
- [ ] **Async tool execution:** convert `CodeExecutorTool._run` to use `asyncio.create_subprocess_exec` so multiple tool calls can run concurrently where the agent allows.
- [ ] **Prompt token budget:** log prompt token count per request; warn if a request would exceed 16 k tokens; support a `truncate` strategy that summarises the middle of large files.
- [ ] **Lazy model init:** the `ChatOpenAI` client is currently created per request inside `create_debugging_agent`; move to a module-level singleton with `lru_cache`.
- [ ] **Connection pooling** for outbound HTTPS to OpenRouter via a shared `httpx.AsyncClient`.

### 3.3 Observability
- [ ] **OpenTelemetry tracing** across HTTP → agent loop → each tool; export OTLP if `OTEL_EXPORTER_OTLP_ENDPOINT` is set.
- [ ] **Prometheus metrics:** `debug_requests_total`, `debug_request_duration_seconds`, `tool_invocations_total{tool,status}`, `llm_tokens_total{direction}`.

**Done when:** the extension streams diffs live; multi-file sessions work; p95 `/debug` latency on a 500-line fixture is < 8 s.

---

## 4. Phase 4 — Strategic / Long-Term (Month 4–6)

Goal: harden the architecture, open the platform, and reduce cost.

### 4.1 Architecture
- [ ] **Sandbox the code executor.** Move `CodeExecutorTool` into an isolated runner:
  - Option A: **Docker** with `--read-only --network=none --pids-limit=64 --memory=256m --cpus=1`.
  - Option B: **Firecracker / gVisor** microVM for stronger isolation.
  - Default to A; B behind a feature flag.
- [ ] **Background job queue.** Move long-running debug requests to a queue (`arq` + Redis, or `taskiq`). `/debug` returns a `job_id`; the client subscribes via SSE. The `/debug` synchronous endpoint becomes a thin wrapper.
- [ ] **Pluggable agent strategy.** Define a `DebugStrategy` protocol (`ReActStrategy`, `PlanAndExecuteStrategy`, `TreeOfThoughtsStrategy`) so we can A/B test approaches without rewriting the server.
- [ ] **Workspace snapshots.** Before any write, the server records a snapshot (zstd-compressed tar) in `.assistant/snapshots/<id>/`; `/undo` reverts to a snapshot.

### 4.2 Platform
- [ ] **Web UI.** A small Next.js / SvelteKit app that talks to the same FastAPI server, for users who don't use VS Code.
- [ ] **Public OpenAPI spec** generated from FastAPI, published as a versioned artifact.
- [ ] **Plugin API for tools.** A documented interface for third parties to ship their own `BaseTool` subclasses and load them via entry points.
- [ ] **Telemetry opt-in.** Anonymous, off-by-default usage data; documented in `SECURITY.md`.

### 4.3 Cost & quality
- [ ] **Cheaper model routing.** Classify requests (simple typo vs. multi-file refactor) and route to small/large models; expose the routing logic in config.
- [ ] **Eval suite.** A `pytest -m eval` directory of ~50 broken Python scripts with known fixes; measure pass@k and diff-quality with deterministic graders.
- [ ] **Documentation site** (VitePress or MkDocs) with API reference, architecture diagram, and per-version changelogs.

**Done when:** code execution is sandboxed; the platform is open enough for third-party tools; the eval suite gates every release.

---

## 5. Cross-Cutting Standards

These are non-negotiable and apply to every phase.

### 5.1 Versioning & releases
- **Semantic versioning** (`MAJOR.MINOR.PATCH`) for both backend and extension.
- **Conventional Commits** for every PR; release-please generates the changelog.
- Every release publishes: Python wheel to GitHub Releases, VSIX to GitHub Releases (and the Marketplace once approved).

### 5.2 Security
- `SECURITY.md` defines a private reporting channel; first response SLA: 3 business days.
- All dependencies scanned in CI on every push.
- Threat model reviewed at the end of each phase (STRIDE-lite, one-page memo).

### 5.3 Documentation
- `docs/architecture.md` with a C4 Container diagram, updated each phase.
- `docs/api.md` auto-generated from the FastAPI OpenAPI schema.
- `CHANGELOG.md` per release.

### 5.4 Testing discipline
- New behavior ⇒ new failing test first (TDD).
- Bug fix ⇒ regression test that reproduces the bug.
- No PR merges if coverage drops.

---

## 6. Milestone Summary

| Milestone | Phase | Exit Criteria |
|---|---|---|
| **M1 — Hardened foundation** | Phase 1 | CI green, deps pinned, no `.bak` files, sandbox-ready tool surface |
| **M2 — Real test pyramid** | Phase 2 | ≥ 80 % coverage, fake-LLM agent tests, mutation score ≥ 70 % |
| **M3 — Streaming + multi-file** | Phase 3 | Live diffs in extension, multi-file sessions, OTel traces, p95 < 8 s |
| **M4 — Sandboxed platform** | Phase 4 | Isolated code execution, plugin API, eval-gated releases |

---

## 7. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| LangChain API churn | High | Medium | Pin versions; isolate behind `DebugStrategy` interface |
| OpenRouter rate limits / cost spikes | Medium | High | Multi-provider router; per-key budget; local model fallback |
| Sandboxing regressions | Medium | Critical | Keep the old `subprocess` path behind a `--insecure-exec` flag for tests; threat-model each change |
| VS Code Marketplace review delays | Low | Low | Distribute via GitHub Releases `.vsix` as the primary channel |
| Eval suite drift | Medium | Medium | Lock eval fixtures to a content hash; alert on changes |

---

## 8. Open Questions (for the team)

1. Do we want to remain MIT-licensed if we add a hosted SaaS tier in Phase 4?
2. Should the VS Code extension ship with a bundled local LLM fallback (e.g. `llama.cpp`) for fully-offline use?
3. Is the project happy to depend on a paid LLM provider in CI for the smoke test, or should we keep CI offline-only?
4. What's the SLA for first-response on community issues / PRs?

---

*End of plan. Next step: review M1 exit criteria with the team, then break Phase 1 into issues and create a tracking project board.*
