"""Async HTTPX proxy forwarding, SSE streaming, and seamless Ollama->Cloud fallback."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi.responses import JSONResponse, Response, StreamingResponse

from prompt_router.config import AppSettings
from prompt_router.logger import RouterLogger
from prompt_router.router import RouteDecision, TargetBackend
from prompt_router.tokens import count_text_tokens


class BackendUnavailableError(Exception):
    """Raised when an upstream backend cannot be reached or fails before streaming."""


@dataclass(frozen=True)
class UpstreamTarget:
    """Resolved HTTP destination and credentials for a backend."""

    backend: TargetBackend
    base_url: str
    model: str
    api_key: str
    timeout_seconds: float


def _build_target(backend: TargetBackend, settings: AppSettings) -> UpstreamTarget:
    if backend == TargetBackend.LOCAL:
        return UpstreamTarget(
            backend=TargetBackend.LOCAL,
            base_url=settings.local.base_url,
            model=settings.local.model,
            api_key=settings.local.api_key or "ollama",
            timeout_seconds=settings.local.timeout_seconds,
        )
    return UpstreamTarget(
        backend=TargetBackend.CLOUD,
        base_url=settings.cloud.base_url,
        model=settings.cloud.model,
        api_key=settings.cloud.api_key.get_secret_value().strip(),
        timeout_seconds=settings.cloud.timeout_seconds,
    )


def _prepare_payload(
    original_payload: dict[str, Any],
    decision: RouteDecision,
    target_model: str,
) -> dict[str, Any]:
    payload = dict(original_payload)
    payload["messages"] = decision.sanitized_messages
    payload["model"] = target_model
    return payload


def _build_headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _is_fallback_status(status_code: int) -> bool:
    """Treat server/gateway errors or missing local endpoint/model as fallback-eligible."""
    return status_code >= 500 or status_code == 404


def _extract_usage_tokens(data: dict[str, Any], prompt_fallback: int) -> tuple[int, int]:
    usage = data.get("usage")
    if isinstance(usage, dict):
        pt = int(usage.get("prompt_tokens") or prompt_fallback)
        ct = int(usage.get("completion_tokens") or 0)
        if ct > 0:
            return pt, ct

    # Fallback: estimate completion text tokens via tiktoken.
    completion_text = ""
    choices = data.get("choices")
    if isinstance(choices, list):
        for ch in choices:
            if isinstance(ch, dict):
                msg = ch.get("message")
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    completion_text += msg["content"]
    return prompt_fallback, count_text_tokens(completion_text)


def _extract_delta_text_from_sse_line(line: str) -> tuple[str, tuple[int, int] | None]:
    """Best-effort extraction of delta text or usage from an SSE `data: ...` line."""
    if not line.startswith("data:"):
        return "", None
    raw = line[5:].strip()
    if not raw or raw == "[DONE]":
        return "", None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return "", None

    usage_tuple: tuple[int, int] | None = None
    usage = obj.get("usage")
    if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        usage_tuple = (pt, ct)

    delta_text = ""
    choices = obj.get("choices")
    if isinstance(choices, list):
        for ch in choices:
            if isinstance(ch, dict):
                delta = ch.get("delta")
                if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                    delta_text += delta["content"]
    return delta_text, usage_tuple


class ProxyService:
    """Forwards OpenAI chat completion requests with streaming and local->cloud fallback."""

    def __init__(
        self,
        settings: AppSettings,
        client: httpx.AsyncClient,
        logger: RouterLogger,
    ) -> None:
        self.settings = settings
        self.client = client
        self.logger = logger

    def _router_headers(
        self,
        *,
        target: TargetBackend,
        model_name: str,
        reason: str,
        fallback_used: bool,
    ) -> dict[str, str]:
        return {
            "X-Prompt-Router-Target": target.value,
            "X-Prompt-Router-Model": model_name,
            "X-Prompt-Router-Reason": reason,
            "X-Prompt-Router-Fallback": "true" if fallback_used else "false",
        }

    async def forward_chat_completion(
        self,
        payload: dict[str, Any],
        decision: RouteDecision,
    ) -> Response:
        """Forward a /v1/chat/completions payload (streaming or JSON) with fallback."""
        is_stream = bool(payload.get("stream", False))
        start = time.perf_counter()

        primary = _build_target(decision.target, self.settings)
        if is_stream:
            return await self._handle_streaming(payload, decision, primary, start)
        return await self._handle_non_streaming(payload, decision, primary, start)

    async def _handle_non_streaming(
        self,
        payload: dict[str, Any],
        decision: RouteDecision,
        primary: UpstreamTarget,
        start: float,
    ) -> Response:
        active_target = primary
        reason = decision.reason
        fallback_used = False

        resp, err_msg = await self._post_once(payload, decision, primary)
        if err_msg is not None:
            if primary.backend == TargetBackend.LOCAL and self.settings.routing.fallback_to_cloud:
                cloud_target = _build_target(TargetBackend.CLOUD, self.settings)
                if not cloud_target.api_key:
                    latency_ms = (time.perf_counter() - start) * 1000.0
                    self.logger.record_and_log(
                        target=TargetBackend.CLOUD,
                        model_name=cloud_target.model,
                        reason=f"fallback blocked ({err_msg})",
                        latency_ms=latency_ms,
                        prompt_tokens=decision.analysis.total_tokens,
                        completion_tokens=0,
                        fallback_used=True,
                        stream=False,
                        error="CLOUD_API_KEY missing",
                    )
                    return JSONResponse(
                        status_code=503,
                        content={
                            "error": {
                                "message": (
                                    f"Local Ollama backend failed ({err_msg}) and cloud fallback "
                                    "cannot proceed because CLOUD_API_KEY is not configured."
                                ),
                                "type": "proxy_error",
                            }
                        },
                    )
                fallback_used = True
                active_target = cloud_target
                reason = f"local Ollama unavailable ({err_msg}) -> fallback to cloud"
                resp, cloud_err = await self._post_once(payload, decision, cloud_target)
                if cloud_err is not None:
                    latency_ms = (time.perf_counter() - start) * 1000.0
                    self.logger.record_and_log(
                        target=TargetBackend.CLOUD,
                        model_name=cloud_target.model,
                        reason=reason,
                        latency_ms=latency_ms,
                        prompt_tokens=decision.analysis.total_tokens,
                        completion_tokens=0,
                        fallback_used=True,
                        stream=False,
                        error=cloud_err,
                    )
                    return JSONResponse(
                        status_code=502,
                        content={"error": {"message": cloud_err, "type": "upstream_error"}},
                    )
            else:
                latency_ms = (time.perf_counter() - start) * 1000.0
                self.logger.record_and_log(
                    target=active_target.backend,
                    model_name=active_target.model,
                    reason=reason,
                    latency_ms=latency_ms,
                    prompt_tokens=decision.analysis.total_tokens,
                    completion_tokens=0,
                    fallback_used=False,
                    stream=False,
                    error=err_msg,
                )
                return JSONResponse(
                    status_code=502,
                    content={"error": {"message": err_msg, "type": "upstream_error"}},
                )

        assert resp is not None
        latency_ms = (time.perf_counter() - start) * 1000.0
        extra_headers = self._router_headers(
            target=active_target.backend,
            model_name=active_target.model,
            reason=reason,
            fallback_used=fallback_used,
        )

        try:
            body_json = resp.json()
            prompt_tok, compl_tok = _extract_usage_tokens(body_json, decision.analysis.total_tokens)
            self.logger.record_and_log(
                target=active_target.backend,
                model_name=active_target.model,
                reason=reason,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tok,
                completion_tokens=compl_tok,
                fallback_used=fallback_used,
                stream=False,
            )
            return JSONResponse(
                status_code=resp.status_code,
                content=body_json,
                headers=extra_headers,
            )
        except Exception:
            self.logger.record_and_log(
                target=active_target.backend,
                model_name=active_target.model,
                reason=reason,
                latency_ms=latency_ms,
                prompt_tokens=decision.analysis.total_tokens,
                completion_tokens=0,
                fallback_used=fallback_used,
                stream=False,
            )
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
                headers=extra_headers,
            )

    async def _post_once(
        self,
        payload: dict[str, Any],
        decision: RouteDecision,
        target: UpstreamTarget,
    ) -> tuple[httpx.Response | None, str | None]:
        if target.backend == TargetBackend.CLOUD and not target.api_key:
            return None, "CLOUD_API_KEY is not configured"

        url = f"{target.base_url}/chat/completions"
        req_payload = _prepare_payload(payload, decision, target.model)
        headers = _build_headers(target.api_key)

        try:
            resp = await self.client.post(
                url,
                json=req_payload,
                headers=headers,
                timeout=target.timeout_seconds,
            )
        except httpx.RequestError as exc:
            return None, f"{type(exc).__name__}: {exc}"

        if _is_fallback_status(resp.status_code) and target.backend == TargetBackend.LOCAL:
            return None, f"HTTP {resp.status_code}"

        return resp, None

    async def _open_stream(
        self,
        payload: dict[str, Any],
        decision: RouteDecision,
        target: UpstreamTarget,
    ) -> tuple[httpx.Response | None, str | None]:
        if target.backend == TargetBackend.CLOUD and not target.api_key:
            return None, "CLOUD_API_KEY is not configured"

        url = f"{target.base_url}/chat/completions"
        req_payload = _prepare_payload(payload, decision, target.model)
        headers = _build_headers(target.api_key)

        req = self.client.build_request(
            "POST",
            url,
            json=req_payload,
            headers=headers,
            timeout=target.timeout_seconds,
        )
        try:
            resp = await self.client.send(req, stream=True)
        except httpx.RequestError as exc:
            return None, f"{type(exc).__name__}: {exc}"

        if _is_fallback_status(resp.status_code) and target.backend == TargetBackend.LOCAL:
            await resp.aclose()
            return None, f"HTTP {resp.status_code}"

        return resp, None

    async def _handle_streaming(
        self,
        payload: dict[str, Any],
        decision: RouteDecision,
        primary: UpstreamTarget,
        start: float,
    ) -> Response:
        active_target = primary
        reason = decision.reason
        fallback_used = False

        resp, err_msg = await self._open_stream(payload, decision, primary)
        if err_msg is not None:
            if primary.backend == TargetBackend.LOCAL and self.settings.routing.fallback_to_cloud:
                cloud_target = _build_target(TargetBackend.CLOUD, self.settings)
                fallback_used = True
                active_target = cloud_target
                reason = f"local Ollama unavailable ({err_msg}) -> fallback to cloud"
                resp, cloud_err = await self._open_stream(payload, decision, cloud_target)
                if cloud_err is not None:
                    latency_ms = (time.perf_counter() - start) * 1000.0
                    self.logger.record_and_log(
                        target=TargetBackend.CLOUD,
                        model_name=cloud_target.model,
                        reason=reason,
                        latency_ms=latency_ms,
                        prompt_tokens=decision.analysis.total_tokens,
                        completion_tokens=0,
                        fallback_used=True,
                        stream=True,
                        error=cloud_err,
                    )
                    status = 503 if "CLOUD_API_KEY" in cloud_err else 502
                    return JSONResponse(
                        status_code=status,
                        content={"error": {"message": cloud_err, "type": "upstream_error"}},
                    )
            else:
                latency_ms = (time.perf_counter() - start) * 1000.0
                self.logger.record_and_log(
                    target=active_target.backend,
                    model_name=active_target.model,
                    reason=reason,
                    latency_ms=latency_ms,
                    prompt_tokens=decision.analysis.total_tokens,
                    completion_tokens=0,
                    fallback_used=False,
                    stream=True,
                    error=err_msg,
                )
                status = 503 if "CLOUD_API_KEY" in err_msg else 502
                return JSONResponse(
                    status_code=status,
                    content={"error": {"message": err_msg, "type": "upstream_error"}},
                )

        assert resp is not None

        # Non-2xx error from active backend (e.g., 401 invalid cloud key): relay body cleanly.
        if resp.status_code >= 400:
            raw_err = await resp.aread()
            await resp.aclose()
            latency_ms = (time.perf_counter() - start) * 1000.0
            self.logger.record_and_log(
                target=active_target.backend,
                model_name=active_target.model,
                reason=reason,
                latency_ms=latency_ms,
                prompt_tokens=decision.analysis.total_tokens,
                completion_tokens=0,
                fallback_used=fallback_used,
                stream=True,
                error=f"HTTP {resp.status_code}",
            )
            return Response(
                content=raw_err,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
                headers=self._router_headers(
                    target=active_target.backend,
                    model_name=active_target.model,
                    reason=reason,
                    fallback_used=fallback_used,
                ),
            )

        headers = self._router_headers(
            target=active_target.backend,
            model_name=active_target.model,
            reason=reason,
            fallback_used=fallback_used,
        )
        headers["Cache-Control"] = "no-cache"
        headers["X-Accel-Buffering"] = "no"

        async def sse_generator() -> AsyncIterator[bytes]:
            collected_text: list[str] = []
            reported_usage: tuple[int, int] | None = None
            stream_err: str | None = None
            buffer = ""

            try:
                async for chunk in resp.aiter_bytes():
                    if not chunk:
                        continue
                    yield chunk
                    buffer += chunk.decode("utf-8", errors="ignore")
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        delta_txt, usage_t = _extract_delta_text_from_sse_line(line.strip())
                        if delta_txt:
                            collected_text.append(delta_txt)
                        if usage_t is not None:
                            reported_usage = usage_t
            except httpx.RequestError as exc:
                stream_err = f"{type(exc).__name__}: {exc}"
            finally:
                await resp.aclose()
                if buffer.strip():
                    delta_txt, usage_t = _extract_delta_text_from_sse_line(buffer.strip())
                    if delta_txt:
                        collected_text.append(delta_txt)
                    if usage_t is not None:
                        reported_usage = usage_t

                latency_ms = (time.perf_counter() - start) * 1000.0
                if reported_usage is not None:
                    p_tok = reported_usage[0] or decision.analysis.total_tokens
                    c_tok = reported_usage[1]
                else:
                    p_tok = decision.analysis.total_tokens
                    c_tok = count_text_tokens("".join(collected_text))

                self.logger.record_and_log(
                    target=active_target.backend,
                    model_name=active_target.model,
                    reason=reason,
                    latency_ms=latency_ms,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    fallback_used=fallback_used,
                    stream=True,
                    error=stream_err,
                )

        return StreamingResponse(
            sse_generator(),
            status_code=resp.status_code,
            media_type="text/event-stream",
            headers=headers,
        )
