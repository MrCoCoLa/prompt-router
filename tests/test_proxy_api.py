"""Async integration tests for FastAPI endpoints, SSE streaming, and fallback."""

from __future__ import annotations

import json
from io import StringIO

import httpx
from pydantic import SecretStr
from rich.console import Console

from prompt_router.app import create_app
from prompt_router.config import AppSettings
from prompt_router.logger import RouterLogger


def _test_settings() -> AppSettings:
    s = AppSettings()
    s.local.base_url = "http://local-ollama.test/v1"
    s.local.model = "qwen2.5-coder:7b"
    s.cloud.base_url = "https://cloud-api.test/v1"
    s.cloud.model = "gpt-4o"
    s.cloud.api_key = SecretStr("sk-cloud-secret")
    s.routing.max_local_tokens = 200
    s.routing.fallback_to_cloud = True
    return s


def _silent_logger(settings: AppSettings) -> RouterLogger:
    return RouterLogger(settings, console=Console(file=StringIO(), force_terminal=False))


async def test_models_and_health_endpoints():
    settings = _test_settings()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url == httpx.URL("http://local-ollama.test/v1/models"):
            return httpx.Response(200, json={"object": "list", "data": []})
        return httpx.Response(404)

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(settings=settings, http_client=mock_client, logger=_silent_logger(settings))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://router.test",
    ) as client:
        models_resp = await client.get("/v1/models")
        assert models_resp.status_code == 200
        ids = [m["id"] for m in models_resp.json()["data"]]
        assert ids == ["auto", "qwen2.5-coder:7b", "gpt-4o"]

        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        hdata = health_resp.json()
        assert hdata["status"] == "ok"
        assert hdata["local_backend"]["reachable"] is True
        assert hdata["cloud_backend"]["api_key_configured"] is True
        assert "sk-cloud-secret" not in json.dumps(hdata)

    await mock_client.aclose()


async def test_chat_completions_local_and_cloud_routing_json():
    settings = _test_settings()
    recorded: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        recorded.append((str(request.url), body))
        if str(request.url).startswith("http://local-ollama.test"):
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "local ok"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                },
            )
        assert request.headers.get("Authorization") == "Bearer sk-cloud-secret"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-cloud",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "cloud ok"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
            },
        )

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    logger = _silent_logger(settings)
    app = create_app(settings=settings, http_client=mock_client, logger=logger)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://router.test",
    ) as client:
        # 1. Simple query -> LOCAL
        r1 = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Say hi"}]},
        )
        assert r1.status_code == 200
        assert r1.headers["X-Prompt-Router-Target"] == "LOCAL"
        assert r1.headers["X-Prompt-Router-Fallback"] == "false"
        assert r1.json()["choices"][0]["message"]["content"] == "local ok"
        assert recorded[0][1]["model"] == "qwen2.5-coder:7b"

        # 2. /cloud prefix -> CLOUD and strips /cloud
        r2 = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "/cloud Say hi"}]},
        )
        assert r2.status_code == 200
        assert r2.headers["X-Prompt-Router-Target"] == "CLOUD"
        assert recorded[1][1]["model"] == "gpt-4o"
        assert recorded[1][1]["messages"][0]["content"] == "Say hi"

    stats = logger.get_stats()
    assert stats["local_requests"] == 1
    assert stats["cloud_requests"] == 1
    assert stats["tokens_saved_locally"] == 20
    await mock_client.aclose()


async def test_seamless_fallback_when_ollama_is_down_json():
    settings = _test_settings()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith("http://local-ollama.test"):
            raise httpx.ConnectError("Connection refused", request=request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-fallback",
                "object": "chat.completion",
                "model": "gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "cloud rescued"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    logger = _silent_logger(settings)
    app = create_app(settings=settings, http_client=mock_client, logger=logger)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://router.test",
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Hello"}]},
        )
        assert resp.status_code == 200
        assert resp.headers["X-Prompt-Router-Target"] == "CLOUD"
        assert resp.headers["X-Prompt-Router-Fallback"] == "true"
        assert resp.json()["choices"][0]["message"]["content"] == "cloud rescued"

    assert logger.get_stats()["fallback_count"] == 1
    await mock_client.aclose()


async def test_sse_streaming_and_streaming_fallback():
    settings = _test_settings()
    ollama_online = True

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith("http://local-ollama.test"):
            if not ollama_online:
                raise httpx.ConnectError("Ollama stopped", request=request)
            sse_chunks = (
                b'data: {"id":"1","choices":[{"delta":{"content":"Hello "}}]}\n\n'
                b'data: {"id":"1","choices":[{"delta":{"content":"world"}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                content=sse_chunks,
                headers={"Content-Type": "text/event-stream"},
            )

        cloud_sse = (
            b'data: {"id":"2","choices":[{"delta":{"content":"Cloud "}}]}\n\n'
            b'data: {"id":"2","choices":[{"delta":{"content":"stream"}}]}\n\n'
            b"data: [DONE]\n\n"
        )
        return httpx.Response(
            200,
            content=cloud_sse,
            headers={"Content-Type": "text/event-stream"},
        )

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    logger = _silent_logger(settings)
    app = create_app(settings=settings, http_client=mock_client, logger=logger)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://router.test",
    ) as client:
        # 1. Streaming from local Ollama
        r1 = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert r1.status_code == 200
        assert r1.headers["X-Prompt-Router-Target"] == "LOCAL"
        assert "Hello " in r1.text and "[DONE]" in r1.text

        # 2. Ollama goes down -> seamless SSE streaming fallback to Cloud
        ollama_online = False
        r2 = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert r2.status_code == 200
        assert r2.headers["X-Prompt-Router-Target"] == "CLOUD"
        assert r2.headers["X-Prompt-Router-Fallback"] == "true"
        assert "Cloud " in r2.text and "stream" in r2.text and "[DONE]" in r2.text

    stats = logger.get_stats()
    assert stats["local_requests"] == 1
    assert stats["cloud_requests"] == 1
    assert stats["fallback_count"] == 1
    await mock_client.aclose()
