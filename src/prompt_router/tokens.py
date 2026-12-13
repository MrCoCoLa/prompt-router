"""Token counting and code/prompt structural analysis using tiktoken."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import tiktoken

_FENCED_CODE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_CODE_LINE_HINT_RE = re.compile(
    r"^\s*(?:def |async def |class |import |from |export |const |let |var |function |"
    r"func |type |struct |impl |fn |pub |return\b|if\b|elif\b|else\b|for\b|while\b|"
    r"try\b|except\b|catch\b|switch\b|case\b|SELECT\b|CREATE\b|INSERT\b|UPDATE\b)"
    r"|[;{}]\s*$|=>|::",
    re.MULTILINE,
)


@lru_cache(maxsize=4)
def _get_encoding(name: str = "cl100k_base") -> tiktoken.Encoding | None:
    try:
        return tiktoken.get_encoding(name)
    except Exception:
        return None


def count_text_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count BPE tokens for a string via tiktoken with a deterministic offline fallback."""
    if not text:
        return 0
    enc = _get_encoding(encoding_name)
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    # Offline fallback if BPE assets are unavailable in an air-gapped environment.
    return max(1, (len(text) + 3) // 4)


def extract_text_from_content(content: Any) -> str:
    """Extract plain text from string or OpenAI multimodal array content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                txt = part.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


@dataclass(frozen=True)
class PromptAnalysis:
    """Extracted features from an incoming OpenAI messages payload."""

    total_tokens: int
    total_chars: int
    message_count: int
    latest_user_text: str
    code_block_count: int
    code_lines: int
    code_chars: int


def _analyze_code_in_text(text: str) -> tuple[int, int, int]:
    """Return (code_block_count, code_lines, code_chars) for fenced or dense code."""
    blocks = _FENCED_CODE_RE.findall(text)
    if blocks:
        lines = sum(len(b.strip("\n").splitlines()) for b in blocks if b.strip())
        chars = sum(len(b) for b in blocks)
        return len(blocks), lines, chars

    # Detect unfenced pasted code blocks via line-level syntax density.
    raw_lines = text.splitlines()
    if len(raw_lines) >= 15:
        hint_matches = len(_CODE_LINE_HINT_RE.findall(text))
        if hint_matches >= max(5, len(raw_lines) // 4):
            return 1, len(raw_lines), len(text)

    return 0, 0, 0


def analyze_messages(
    messages: list[dict[str, Any]],
    encoding_name: str = "cl100k_base",
) -> PromptAnalysis:
    """Tokenize and analyze an OpenAI chat messages array."""
    total_tokens = 0
    total_chars = 0
    latest_user_text = ""
    all_texts: list[str] = []

    for msg in messages:
        role = str(msg.get("role", ""))
        text = extract_text_from_content(msg.get("content", ""))
        total_chars += len(text)
        # ChatML per-message framing overhead (~4 tokens) + role + content tokens.
        total_tokens += 4 + count_text_tokens(role, encoding_name) + count_text_tokens(text, encoding_name)
        if text:
            all_texts.append(text)
        if role == "user":
            latest_user_text = text

    combined = "\n".join(all_texts)
    block_count, code_lines, code_chars = _analyze_code_in_text(combined)

    return PromptAnalysis(
        total_tokens=total_tokens,
        total_chars=total_chars,
        message_count=len(messages),
        latest_user_text=latest_user_text,
        code_block_count=block_count,
        code_lines=code_lines,
        code_chars=code_chars,
    )
