# Architecture & Implementation Plan: `prompt-router`

## 1. Overview
`prompt-router` is a local OpenAI-compatible HTTP proxy and intelligent prompt router written in Python. It sits between AI coding assistants or chat UIs (Cursor, Cline, Open WebUI, Continue) and LLM inference backends, dynamically routing requests to either a fast local model (Ollama) or a frontier cloud model (OpenAI / OpenAI-compatible APIs) based on prompt complexity, token budget, code density, explicit prefixes, and local backend availability.

---

## 2. Technology Stack & Dependencies

| Package | Purpose |
|---|---|
| **FastAPI** (`fastapi`) | High-performance async ASGI framework exposing OpenAI-compatible endpoints (`/v1/chat/completions`, `/v1/models`, `/health`) |
| **Uvicorn** (`uvicorn[standard]`) | Production ASGI server for running the local proxy |
| **HTTPX** (`httpx`) | Async HTTP client with connection pooling and zero-buffering SSE (`aiter_raw` / `aiter_bytes`) streaming |
| **Pydantic Settings** (`pydantic-settings`) | Typed configuration loading combining `config.yaml`, `.env`, and environment variables |
| **PyYAML** (`pyyaml`) | YAML parser for `config.yaml` routing rules and backend settings |
| **tiktoken** (`tiktoken`) | Fast BPE tokenizer for accurate prompt token counting and savings estimation |
| **Rich** (`rich`) | Structured, color-coded terminal logging for routing decisions, latency, fallbacks, and token savings |
| **pytest** & **pytest-asyncio** | Unit and async API/streaming test suite (using `httpx.MockTransport` / ASGI test client) |

---

## 3. Project Structure

```text
prompt-router/
├── PLAN.md
├── README.md
├── LICENSE
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── config.yaml
├── .env.example
├── src/
│   └── prompt_router/
│       ├── __init__.py
│       ├── config.py        # YAML + pydantic-settings configuration loader
│       ├── tokens.py        # tiktoken counting, fallback estimator, code block analyzer
│       ├── router.py        # Routing engine (/local, /cloud, "auto", thresholds, keywords)
│       ├── proxy.py         # Async httpx forwarding, SSE streaming, Ollama -> Cloud fallback
│       ├── logger.py        # Rich console output & cumulative session statistics
│       └── app.py           # FastAPI endpoints & uvicorn CLI entrypoint
└── tests/
    ├── test_router.py       # Unit tests for prefixes, keywords, code length, token budget
    └── test_proxy_api.py    # Async tests for /v1/models, /health, SSE streaming & fallback
```

---

## 4. Request Lifecycle & Routing Logic

```text
  Client (Cursor / Cline / Open WebUI / Continue)
        │  POST /v1/chat/completions  (model: "auto" | local | cloud)
        ▼
  FastAPI Gateway (app.py)
        │
        ▼
  Router Engine (router.py + tokens.py)
   1. Check explicit prefix in latest user message:
      - "/local ..." -> Force LOCAL (strip prefix)
      - "/cloud ..." -> Force CLOUD (strip prefix)
   2. Check requested model name:
      - Matches local model explicitly -> LOCAL
      - Matches cloud model explicitly -> CLOUD
      - Matches "auto" (or unknown alias) -> Analyze complexity:
        a) Total prompt tokens > max_local_tokens -> CLOUD
        b) Fenced code block or raw code length > thresholds -> CLOUD
        c) Complex keywords ("архитектура", "рефакторинг", "найди баг",
           "architecture", "refactor", "debug", etc.) -> CLOUD
        d) Otherwise -> LOCAL
        │
        ├──[LOCAL]──► Ollama (http://localhost:11434/v1/chat/completions)
        │                │
        │                └── (ConnectError / Timeout / 5xx before stream starts)
        │                      ▼
        └──[CLOUD / FALLBACK]──► Cloud API (e.g. https://api.openai.com/v1/chat/completions)
                                   │
                                   ▼
                        Stream SSE chunks / JSON back to client
                                   │
                                   ▼
                        Rich Console Stats (Target, Reason, Latency, Token Savings)
```

---

## 5. Key Safety & Reliability Guarantees
1. **Seamless Fallback**: Connection errors, timeouts, or 5xx responses from Ollama prior to streaming trigger an automatic retry on the cloud backend without propagating errors to the user.
2. **Prefix Stripping**: `/local` and `/cloud` directives are cleanly stripped from the forwarded message content (supporting both string and OpenAI multimodal list `content` payloads).
3. **True Async SSE Streaming**: Uses `httpx.AsyncClient.stream()` with raw byte forwarding so clients print tokens word-by-word without buffering lag.
4. **Secret Isolation**: Cloud API keys live strictly in `.env` / environment variables and are never logged or exposed via `/health`.
