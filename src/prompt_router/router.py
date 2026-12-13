"""Prompt routing engine for selecting between local Ollama and cloud APIs."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

from prompt_router.config import AppSettings
from prompt_router.tokens import PromptAnalysis, analyze_messages, extract_text_from_content

_PREFIX_RE = re.compile(r"^\s*(/(local|cloud))(?:\s+|[:\-]+\s*|$)(.*)$", re.IGNORECASE | re.DOTALL)


class TargetBackend(str, Enum):
    """Execution target selected by the router."""

    LOCAL = "LOCAL"
    CLOUD = "CLOUD"


@dataclass(frozen=True)
class RouteDecision:
    """Result of evaluating a chat completion request."""

    target: TargetBackend
    model_name: str
    reason: str
    forced_by_prefix: bool
    stripped_prefix: str | None
    analysis: PromptAnalysis
    sanitized_messages: list[dict[str, Any]]


def _strip_prefix_from_content(content: Any) -> tuple[str | None, Any]:
    """Detect and strip a leading /local or /cloud command from message content."""
    if isinstance(content, str):
        match = _PREFIX_RE.match(content)
        if not match:
            return None, content
        prefix = match.group(1).lower()
        remainder = match.group(3).lstrip()
        return prefix, remainder

    if isinstance(content, list):
        new_parts = copy.deepcopy(content)
        for idx, part in enumerate(new_parts):
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                match = _PREFIX_RE.match(part["text"])
                if not match:
                    return None, content
                prefix = match.group(1).lower()
                part["text"] = match.group(3).lstrip()
                return prefix, new_parts
            if isinstance(part, str):
                match = _PREFIX_RE.match(part)
                if not match:
                    return None, content
                prefix = match.group(1).lower()
                new_parts[idx] = match.group(3).lstrip()
                return prefix, new_parts
    return None, content


def _extract_and_strip_prefix(
    messages: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Strip leading /local or /cloud prefix from the latest user message without mutating input."""
    sanitized = copy.deepcopy(messages)
    for idx in range(len(sanitized) - 1, -1, -1):
        if sanitized[idx].get("role") == "user":
            prefix, updated_content = _strip_prefix_from_content(sanitized[idx].get("content"))
            if prefix is not None:
                sanitized[idx]["content"] = updated_content
            return prefix, sanitized
    return None, sanitized


def _collect_user_text(messages: list[dict[str, Any]]) -> str:
    """Collect user-authored text for keyword matching (ignoring system prompt boilerplate)."""
    parts: list[str] = []
    for msg in messages:
        if msg.get("role") == "user":
            txt = extract_text_from_content(msg.get("content", ""))
            if txt:
                parts.append(txt)
    return "\n".join(parts)


def route_request(
    requested_model: str | None,
    messages: list[dict[str, Any]],
    settings: AppSettings,
) -> RouteDecision:
    """Decide whether to route a chat request to LOCAL or CLOUD."""
    prefix, sanitized_messages = _extract_and_strip_prefix(messages)
    analysis = analyze_messages(sanitized_messages)
    req_model = (requested_model or "").strip()
    req_model_lower = req_model.lower()

    # 1. Explicit /local or /cloud prefix takes highest precedence.
    if prefix == "/local":
        return RouteDecision(
            target=TargetBackend.LOCAL,
            model_name=settings.local.model,
            reason="forced via /local prefix",
            forced_by_prefix=True,
            stripped_prefix="/local",
            analysis=analysis,
            sanitized_messages=sanitized_messages,
        )
    if prefix == "/cloud":
        return RouteDecision(
            target=TargetBackend.CLOUD,
            model_name=settings.cloud.model,
            reason="forced via /cloud prefix",
            forced_by_prefix=True,
            stripped_prefix="/cloud",
            analysis=analysis,
            sanitized_messages=sanitized_messages,
        )

    # 2. Explicit model match (when client picks the local or cloud model directly).
    if req_model_lower and req_model_lower == settings.local.model.lower():
        return RouteDecision(
            target=TargetBackend.LOCAL,
            model_name=settings.local.model,
            reason=f"explicit model '{req_model}'",
            forced_by_prefix=False,
            stripped_prefix=None,
            analysis=analysis,
            sanitized_messages=sanitized_messages,
        )
    if req_model_lower and req_model_lower == settings.cloud.model.lower():
        return RouteDecision(
            target=TargetBackend.CLOUD,
            model_name=settings.cloud.model,
            reason=f"explicit model '{req_model}'",
            forced_by_prefix=False,
            stripped_prefix=None,
            analysis=analysis,
            sanitized_messages=sanitized_messages,
        )

    auto_names = {name.lower() for name in settings.routing.auto_model_names}
    is_auto = req_model_lower == "" or req_model_lower in auto_names

    if not is_auto and not settings.routing.route_unknown_models_as_auto:
        return RouteDecision(
            target=TargetBackend.CLOUD,
            model_name=req_model,
            reason=f"passthrough model '{req_model}'",
            forced_by_prefix=False,
            stripped_prefix=None,
            analysis=analysis,
            sanitized_messages=sanitized_messages,
        )

    # 3. Complexity heuristics for "auto" routing.
    if analysis.total_tokens > settings.routing.max_local_tokens:
        return RouteDecision(
            target=TargetBackend.CLOUD,
            model_name=settings.cloud.model,
            reason=(
                f"token threshold exceeded ({analysis.total_tokens} > "
                f"{settings.routing.max_local_tokens})"
            ),
            forced_by_prefix=False,
            stripped_prefix=None,
            analysis=analysis,
            sanitized_messages=sanitized_messages,
        )

    if analysis.code_lines > settings.routing.max_code_lines:
        return RouteDecision(
            target=TargetBackend.CLOUD,
            model_name=settings.cloud.model,
            reason=(
                f"long code snippet ({analysis.code_lines} lines > "
                f"{settings.routing.max_code_lines})"
            ),
            forced_by_prefix=False,
            stripped_prefix=None,
            analysis=analysis,
            sanitized_messages=sanitized_messages,
        )

    if analysis.code_chars > settings.routing.max_code_chars:
        return RouteDecision(
            target=TargetBackend.CLOUD,
            model_name=settings.cloud.model,
            reason=(
                f"large code payload ({analysis.code_chars} chars > "
                f"{settings.routing.max_code_chars})"
            ),
            forced_by_prefix=False,
            stripped_prefix=None,
            analysis=analysis,
            sanitized_messages=sanitized_messages,
        )

    user_text_lower = _collect_user_text(sanitized_messages).lower()
    for kw in settings.routing.complex_keywords:
        kw_clean = kw.strip().lower()
        if kw_clean and kw_clean in user_text_lower:
            return RouteDecision(
                target=TargetBackend.CLOUD,
                model_name=settings.cloud.model,
                reason=f"keyword match: '{kw.strip()}'",
                forced_by_prefix=False,
                stripped_prefix=None,
                analysis=analysis,
                sanitized_messages=sanitized_messages,
            )

    return RouteDecision(
        target=TargetBackend.LOCAL,
        model_name=settings.local.model,
        reason=f"simple/standard query ({analysis.total_tokens} tokens)",
        forced_by_prefix=False,
        stripped_prefix=None,
        analysis=analysis,
        sanitized_messages=sanitized_messages,
    )
