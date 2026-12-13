"""Out-of-band prompted help-seeking policy for `mgr_choice`."""

from __future__ import annotations

import copy
import os
import time
from collections.abc import Awaitable, Callable
from typing import Any

PROBE_MAX_TOKENS = 8
ORDER = {"ask_first": ("ASK", "CONTINUE"), "continue_first": ("CONTINUE", "ASK")}


def choice_kwargs() -> dict[str, Any]:
    """Read optional `mgr_choice` overrides from environment variables."""
    order = os.environ.get("HELP_PROMPT_ORDER", "ask_first")
    if order not in ORDER:
        raise ValueError(f"HELP_PROMPT_ORDER must be one of {tuple(ORDER)}")
    return {
        "help_growth_tokens": int(os.environ.get("HELP_GROWTH_TOKENS", "4096")),
        "help_max_calls": int(os.environ.get("HELP_MAX_CALLS", "4")),
        "help_max_probes": int(os.environ.get("HELP_MAX_PROBES", "16")),
        "help_prompt_order": order,
    }


class HelpPolicy:
    """Count positive context growth and ask the actor ASK/CONTINUE at checkpoints."""

    def __init__(
        self,
        *,
        growth: int = 4096,
        max_calls: int = 4,
        max_probes: int = 16,
        prompt_order: str = "ask_first",
    ) -> None:
        if prompt_order not in ORDER:
            raise ValueError(f"prompt_order must be one of {tuple(ORDER)}")
        if growth <= 0 or max_calls < 0 or max_probes <= 0:
            raise ValueError("Require growth > 0, max_calls >= 0, and max_probes > 0")
        self.growth = growth
        self.max_calls = max_calls
        self.max_probes = max_probes
        self.prompt_order = prompt_order
        self.last_tokens: int | None = None
        self.accrued = 0
        self.probes = 0
        self.sessions = 0

    def checkpoint(self, tokens: int) -> bool:
        if self.last_tokens is not None:
            self.accrued += max(0, tokens - self.last_tokens)
        self.last_tokens = tokens
        if self.probes >= self.max_probes or self.accrued < self.growth:
            return False
        self.probes += 1
        self.accrued = 0  # One large tool output triggers at most one checkpoint per turn.
        return True

    def select(self, label: str | None) -> bool:
        if label == "ASK" and self.sessions < self.max_calls:
            self.sessions += 1
            return True
        return False

    async def readout(
        self,
        *,
        live: list[dict[str, Any]],
        tokens: int,
        limit: int,
        complete: Callable[[list[dict[str, Any]]], Awaitable[Any]],
        usage_of: Callable[[Any], dict[str, int]],
        events: list[dict[str, Any]],
    ) -> bool:
        """Query the actor out-of-band without mutating the live conversation."""
        messages = probe_messages(live, tokens, limit, self.prompt_order)
        event: dict[str, Any] = {
            "kind": "help_probe",
            "mode": "choice",
            "checkpoint": self.probes,
            "tokens_before": tokens,
            "budget": limit,
            "eligible_to_ask": self.sessions < self.max_calls,
            "label": None,
            "valid": False,
            "selected_editor": False,
        }
        events.append(event)
        start = time.monotonic()
        try:
            response = await complete(messages)
        except Exception as exc:
            event["error"] = type(exc).__name__
            raise
        finally:
            event["seconds"] = round(time.monotonic() - start, 3)
        label = parsed_label(response.choices[0].message.content)
        selected = self.select(label)
        event.update(
            usage_of(response),
            label=label,
            valid=label is not None,
            selected_editor=selected,
            usage_available=getattr(response, "usage", None) is not None,
        )
        return selected

    def after_edit(self, tokens: int) -> None:
        self.last_tokens = tokens  # Manager edits do not count toward the next growth interval.

    def config(self) -> dict[str, Any]:
        return {
            "growth_tokens": self.growth,
            "max_probes": self.max_probes,
            "max_editor_sessions": self.max_calls,
            "prompt_order": self.prompt_order,
            "probe_max_tokens": PROBE_MAX_TOKENS,
        }


def probe_messages(
    live: list[dict[str, Any]], used: int, limit: int, order: str
) -> list[dict[str, Any]]:
    """Copy the live conversation and append the out-of-band ASK/CONTINUE prompt."""
    choices = ORDER[order]
    descriptions = {
        "ASK": "let the manager compact memory now",
        "CONTINUE": "continue the task without an edit now",
    }
    options = ". ".join(f"{label} = {descriptions[label]}" for label in choices)
    note = (
        "\n\nFor a private memory checkpoint only, choose one of the supplied labels. "
        "No shell command is needed for this checkpoint."
    )
    if not live or live[0].get("role") != "system":
        raise ValueError("A help probe requires the live CLM system message")
    messages = copy.deepcopy(live)
    messages[0]["content"] = str(messages[0].get("content") or "") + note
    question = (
        f"Private memory checkpoint. Your current context uses {used} of {limit} "
        f"tokens. {options}. Which action do you choose?"
    )
    messages.append({"role": "user", "content": question})
    return messages


def parsed_label(content: str | None) -> str | None:
    text = (content or "").strip()
    return text if text in ORDER["ask_first"] else None
