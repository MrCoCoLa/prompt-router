# prompt-router

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-OpenAI%20Compatible-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A fast, local OpenAI-compatible proxy server and intelligent prompt router written in Python. `prompt-router` sits between your AI clients (**Cursor**, **Cline**, **Open WebUI**, **Continue**) and your LLM backends—automatically sending lightweight tasks to a local **Ollama** instance and escalating complex coding, architectural, or long-context prompts to a frontier **Cloud API**, with seamless automatic fallback and real-time Rich terminal analytics.

---

## Architecture

```text
  +----------------------------------------------------------+
  |     AI Clients (Cursor / Cline / Open WebUI / Continue)  |
  |          POST /v1/chat/completions  (model: "auto")      |
  +----------------------------+-----------------------------+
                               |
                               v
  +----------------------------------------------------------+
  |                 prompt-router (FastAPI)                  |
  |                                                          |
  |  1. Prefix Override:  /local  or  /cloud  (stripped)     |
  |  2. Token Analyzer:   tiktoken count & code density      |
  |  3. Complexity Check: EN/RU keywords ("architecture",    |
  |     "refactor", "архитектура", "найди баг", etc.)        |
  |  4. Async SSE Proxy:  zero-buffering streaming via httpx |
  +--------------+----------------------------+--------------+
                 |                            |
        [Simple / /local]            [Complex / /cloud]
                 |                            |
                 v                            v
  +-----------------------------+  +-------------------------+
  |  Local Backend (Ollama)     |  |  Cloud Backend          |
  |  http://localhost:11434/v1  |  |  OpenAI / OpenRouter /  |
  |  e.g. qwen2.5-coder:7b      |  |  Anthropic-compatible   |
  +--------------+--------------+  +------------+------------+
                 |                              ^
                 +-- (Offline / Timeout / 5xx) -+
                        Seamless Fallback
```

---

## Features

- **Drop-in OpenAI API Proxy**: Exposes `/v1/chat/completions`, `/v1/models`, and `/health`.
- **Smart Complexity Routing (`auto`)**:
  - Counts prompt tokens via `tiktoken` (`cl100k_base`) and routes prompts exceeding `max_local_tokens` to the cloud.
  - Detects large fenced or pasted code snippets (`max_code_lines`, `max_code_chars`).
  - Matches English and Russian complexity keywords in user messages (without false-positives from IDE system prompts).
- **Manual Overrides**:
  - Prefix your prompt with `/local` or `/cloud` (the prefix is stripped automatically before forwarding).
  - Or explicitly choose the local or cloud model name from `/v1/models`.
- **Seamless Automatic Fallback**: If local Ollama is stopped, unreachable, or returns a 5xx/404 before streaming starts, requests are automatically retried on the cloud backend with zero client error.
- **True SSE Streaming (`stream: true`)**: Streams upstream Server-Sent Events chunks immediately via `httpx`.
- **Rich Console Observability**: Displays target (`LOCAL` / `CLOUD` / `FALLBACK -> CLOUD`), routing reason, latency (`ms`), token usage, and estimated USD/tokens saved per request and per session.

---

## Local Setup & Installation

### 1. Prerequisites
- Python **3.10+** (tested on Python 3.12)
- [Ollama](https://ollama.com/) running locally (e.g. `ollama pull qwen2.5-coder:7b`)
- A cloud API key (OpenAI, OpenRouter, or any OpenAI-compatible provider)

### 2. Create Virtual Environment & Install

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 3. Configure Environment & Rules

Copy `.env.example` to `.env` and insert your cloud API key:

```bash
cp .env.example .env
```

Example `.env`:
```ini
PROMPT_ROUTER_CONFIG=config.yaml
CLOUD_API_KEY=sk-your-actual-key-here
```

Example `config.yaml`:
```yaml
server:
  host: "127.0.0.1"
  port: 8080
  log_level: "info"

local:
  base_url: "http://localhost:11434/v1"
  model: "qwen2.5-coder:7b"
  api_key: "ollama"
  timeout_seconds: 20.0

cloud:
  base_url: "https://api.openai.com/v1"
  model: "gpt-4o"
  timeout_seconds: 90.0
  estimated_cost_per_1m_input_tokens: 2.50
  estimated_cost_per_1m_output_tokens: 10.00

routing:
  auto_model_names:
    - "auto"
    - "prompt-router/auto"
    - "router-auto"
  route_unknown_models_as_auto: true
  max_local_tokens: 3000
  max_code_lines: 60
  max_code_chars: 2500
  fallback_to_cloud: true
  complex_keywords:
    - "архитектур"
    - "рефакторинг"
    - "найди баг"
    - "architecture"
    - "refactor"
    - "debug"
```

### 4. Start the Proxy Server

```bash
prompt-router
```
Or directly via module / Uvicorn:
```bash
python -m prompt_router.app --host 127.0.0.1 --port 8080
```

Verify health & models:
```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
```

---

## Connecting AI Clients

### Cursor
1. Open **Cursor Settings → Models**.
2. Scroll to **OpenAI API Key** and enter any placeholder string (e.g. `prompt-router`) if required by the UI.
3. Enable **Override OpenAI Base URL** and set:
   ```text
   http://127.0.0.1:8080/v1
   ```
4. Add a custom model named `auto` (and optionally `qwen2.5-coder:7b` / `gpt-4o`) and select `auto`.

### Cline (VS Code)
1. Open Cline settings (**API Provider**).
2. Select **OpenAI Compatible**.
3. Set:
   - **Base URL**: `http://127.0.0.1:8080/v1`
   - **API Key**: `prompt-router` (your real cloud key stays safely in `.env`)
   - **Model ID**: `auto`

### Open WebUI
If Open WebUI runs natively on the same machine:
1. Go to **Admin Panel → Settings → Connections → OpenAI API**.
2. Add connection URL: `http://127.0.0.1:8080/v1` (or `http://host.docker.internal:8080/v1` when running Open WebUI inside Docker; also run `prompt-router --host 0.0.0.0`).
3. Refresh models and choose `auto`.

### Continue (`~/.continue/config.json`)
```json
{
  "models": [
    {
      "title": "Prompt Router (Auto)",
      "provider": "openai",
      "model": "auto",
      "apiBase": "http://127.0.0.1:8080/v1",
      "apiKey": "prompt-router"
    }
  ]
}
```

---

## Prompt Prefix Directives

Override the automatic router at any time directly inside your chat prompt:
- `/local <prompt>` — Force routing to your local Ollama model (falls back to cloud only if Ollama is unreachable and `fallback_to_cloud: true`).
- `/cloud <prompt>` — Force routing to your cloud model even for short prompts.

---

## Running Tests

```bash
pytest -v
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
