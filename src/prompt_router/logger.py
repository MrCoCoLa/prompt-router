"""Rich console logger and cumulative session token-savings tracker."""

from __future__ import annotations

import threading
from dataclasses import dataclass

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from prompt_router.config import AppSettings
from prompt_router.router import TargetBackend


@dataclass
class RouterStats:
    """Cumulative request & token savings statistics."""

    total_requests: int = 0
    local_requests: int = 0
    cloud_requests: int = 0
    fallback_count: int = 0
    local_prompt_tokens: int = 0
    local_completion_tokens: int = 0
    cloud_prompt_tokens: int = 0
    cloud_completion_tokens: int = 0
    estimated_usd_saved: float = 0.0

    def snapshot(self) -> dict[str, int | float]:
        local_tokens_saved = self.local_prompt_tokens + self.local_completion_tokens
        local_pct = (
            round((self.local_requests / self.total_requests) * 100.0, 1)
            if self.total_requests > 0
            else 0.0
        )
        return {
            "total_requests": self.total_requests,
            "local_requests": self.local_requests,
            "cloud_requests": self.cloud_requests,
            "fallback_count": self.fallback_count,
            "local_share_percent": local_pct,
            "local_prompt_tokens": self.local_prompt_tokens,
            "local_completion_tokens": self.local_completion_tokens,
            "tokens_saved_locally": local_tokens_saved,
            "cloud_prompt_tokens": self.cloud_prompt_tokens,
            "cloud_completion_tokens": self.cloud_completion_tokens,
            "estimated_usd_saved": round(self.estimated_usd_saved, 6),
        }


class RouterLogger:
    """Thread-safe Rich console logger for routing events and savings."""

    def __init__(self, settings: AppSettings, console: Console | None = None) -> None:
        self.settings = settings
        self.console = console or Console()
        self._lock = threading.Lock()
        self.stats = RouterStats()

    def print_startup_banner(self) -> None:
        """Display startup configuration summary in a Rich panel."""
        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold cyan")
        table.add_column()
        table.add_row(
            "OpenAI Base URL",
            f"http://{self.settings.server.host}:{self.settings.server.port}/v1",
        )
        table.add_row(
            "Local Backend",
            f"{self.settings.local.model} @ {self.settings.local.base_url}",
        )
        cloud_key_ok = bool(self.settings.cloud.api_key.get_secret_value().strip())
        key_status = "[green]configured[/green]" if cloud_key_ok else "[yellow]missing (set CLOUD_API_KEY in .env)[/yellow]"
        table.add_row(
            "Cloud Backend",
            f"{self.settings.cloud.model} @ {self.settings.cloud.base_url} ({key_status})",
        )
        table.add_row(
            "Thresholds",
            (
                f"max_local_tokens={self.settings.routing.max_local_tokens}, "
                f"max_code_lines={self.settings.routing.max_code_lines}, "
                f"fallback={'on' if self.settings.routing.fallback_to_cloud else 'off'}"
            ),
        )
        table.add_row("Virtual Model", ", ".join(self.settings.routing.auto_model_names))

        self.console.print(
            Panel(
                table,
                title="[bold magenta]prompt-router[/bold magenta] ready",
                border_style="bright_blue",
            )
        )

    def record_and_log(
        self,
        *,
        target: TargetBackend,
        model_name: str,
        reason: str,
        latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        fallback_used: bool = False,
        stream: bool = False,
        error: str | None = None,
    ) -> None:
        """Update cumulative stats and emit a formatted Rich log line."""
        req_usd_saved = 0.0
        with self._lock:
            self.stats.total_requests += 1
            if fallback_used:
                self.stats.fallback_count += 1

            if target == TargetBackend.LOCAL and error is None:
                self.stats.local_requests += 1
                self.stats.local_prompt_tokens += prompt_tokens
                self.stats.local_completion_tokens += completion_tokens
                req_usd_saved = (
                    (prompt_tokens / 1_000_000.0)
                    * self.settings.cloud.estimated_cost_per_1m_input_tokens
                    + (completion_tokens / 1_000_000.0)
                    * self.settings.cloud.estimated_cost_per_1m_output_tokens
                )
                self.stats.estimated_usd_saved += req_usd_saved
            else:
                self.stats.cloud_requests += 1
                self.stats.cloud_prompt_tokens += prompt_tokens
                self.stats.cloud_completion_tokens += completion_tokens

            snap = self.stats.snapshot()

        badge = Text()
        if error:
            badge.append(" ERROR ", style="bold white on red")
        elif fallback_used:
            badge.append(" FALLBACK -> CLOUD ", style="bold black on yellow")
        elif target == TargetBackend.LOCAL:
            badge.append(" LOCAL ", style="bold black on green")
        else:
            badge.append(" CLOUD ", style="bold white on blue")

        mode_tag = "SSE" if stream else "JSON"
        line = Text()
        line.append_text(badge)
        line.append(f" [{mode_tag}] ", style="dim")
        line.append(model_name, style="bold white")
        line.append(f" | {reason}", style="cyan")
        line.append(f" | {latency_ms:.0f}ms", style="magenta")
        line.append(
            f" | tok={prompt_tokens}+{completion_tokens}",
            style="white",
        )
        if target == TargetBackend.LOCAL and error is None:
            saved_req = prompt_tokens + completion_tokens
            line.append(
                f" | saved ~{saved_req} tok (${req_usd_saved:.4f})",
                style="bold green",
            )
        line.append(
            f" | total saved: {snap['tokens_saved_locally']} tok (${snap['estimated_usd_saved']:.4f}, "
            f"local {snap['local_share_percent']}%)",
            style="dim",
        )
        if error:
            line.append(f" | err={error}", style="bold red")

        self.console.print(line)

    def get_stats(self) -> dict[str, int | float]:
        """Return a thread-safe snapshot of cumulative statistics."""
        with self._lock:
            return self.stats.snapshot()
