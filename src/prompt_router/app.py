"""FastAPI application exposing OpenAI-compatible endpoints and CLI entrypoint."""

from __future__ import annotations

import argparse
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from prompt_router import __version__
from prompt_router.config import AppSettings, load_settings
from prompt_router.logger import RouterLogger
from prompt_router.proxy import ProxyService
from prompt_router.router import route_request


def create_app(
    settings: AppSettings | None = None,
    http_client: httpx.AsyncClient | None = None,
    logger: RouterLogger | None = None,
) -> FastAPI:
    """Create the FastAPI proxy server application."""
    resolved_settings = settings or load_settings()
    resolved_logger = logger or RouterLogger(resolved_settings)
    owns_client = http_client is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = http_client or httpx.AsyncClient()
        app.state.settings = resolved_settings
        app.state.logger = resolved_logger
        app.state.http_client = client
        app.state.proxy = ProxyService(resolved_settings, client, resolved_logger)
        try:
            yield
        finally:
            if owns_client:
                await client.aclose()

    app = FastAPI(
        title="prompt-router",
        version=__version__,
        description="Local OpenAI-compatible proxy and intelligent prompt router",
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.logger = resolved_logger
    if http_client is not None:
        app.state.http_client = http_client
        app.state.proxy = ProxyService(resolved_settings, http_client, resolved_logger)

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        cfg: AppSettings = request.app.state.settings
        client: httpx.AsyncClient = request.app.state.http_client
        log: RouterLogger = request.app.state.logger

        local_reachable = False
        try:
            probe = await client.get(f"{cfg.local.base_url}/models", timeout=1.5)
            local_reachable = probe.status_code < 500
        except httpx.RequestError:
            local_reachable = False

        return {
            "status": "ok",
            "version": __version__,
            "local_backend": {
                "base_url": cfg.local.base_url,
                "model": cfg.local.model,
                "reachable": local_reachable,
            },
            "cloud_backend": {
                "base_url": cfg.cloud.base_url,
                "model": cfg.cloud.model,
                "api_key_configured": bool(cfg.cloud.api_key.get_secret_value().strip()),
            },
            "routing": {
                "max_local_tokens": cfg.routing.max_local_tokens,
                "max_code_lines": cfg.routing.max_code_lines,
                "max_code_chars": cfg.routing.max_code_chars,
                "fallback_to_cloud": cfg.routing.fallback_to_cloud,
            },
            "stats": log.get_stats(),
        }

    @app.get("/v1/models")
    async def list_models(request: Request) -> dict[str, Any]:
        cfg: AppSettings = request.app.state.settings
        created = int(time.time())

        candidates: list[tuple[str, str]] = [
            ("auto", "prompt-router"),
            (cfg.local.model, "local-ollama"),
            (cfg.cloud.model, "cloud-api"),
        ]
        seen: set[str] = set()
        data: list[dict[str, Any]] = []
        for model_id, owner in candidates:
            if not model_id or model_id in seen:
                continue
            seen.add(model_id)
            data.append(
                {
                    "id": model_id,
                    "object": "model",
                    "created": created,
                    "owned_by": owner,
                }
            )

        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        cfg: AppSettings = request.app.state.settings
        proxy: ProxyService = request.app.state.proxy

        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        if not isinstance(payload, dict):
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "Request body must be a JSON object", "type": "invalid_request_error"}},
            )

        messages = payload.get("messages")
        if not isinstance(messages, list) or len(messages) == 0:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "Field 'messages' must be a non-empty list",
                        "type": "invalid_request_error",
                    }
                },
            )

        decision = route_request(payload.get("model"), messages, cfg)
        return await proxy.forward_chat_completion(payload, decision)

    return app


def main() -> None:
    """CLI entrypoint for launching prompt-router with uvicorn."""
    parser = argparse.ArgumentParser(description="Run the prompt-router OpenAI-compatible proxy server.")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--host", default=None, help="Bind host override")
    parser.add_argument("--port", type=int, default=None, help="Bind port override")
    args = parser.parse_args()

    settings = load_settings(config_path=args.config)
    if args.host:
        settings.server.host = args.host
    if args.port is not None:
        settings.server.port = args.port

    logger = RouterLogger(settings)
    logger.print_startup_banner()

    app = create_app(settings=settings, logger=logger)
    uvicorn.run(
        app,
        host=settings.server.host,
        port=settings.server.port,
        log_level=settings.server.log_level,
    )


if __name__ == "__main__":
    main()
