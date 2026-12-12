"""An out-of-band actor choice, a sham readout, and a matched random editor."""

from __future__ import annotations

import copy
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any

HELP_MODES = ("choice", "sham", "random")
PROBE_MAX_TOKENS = 8
ORDER = {"ask_first": ("ASK", "CONTINUE"), "continue_first": ("CONTINUE", "ASK")}


class HelpPolicy:
    """Counts positive observed growth; opens at most one checkpoint per actor turn."""

    def __init__(
        self,
        mode: str,
        *,
        growth: int = 4096,
        max_calls: int = 4,
        max_probes: int = 16,
        random_rate: float = 0.25,
        seed: int = 0,
        prompt_order: str = "ask_first",
    ) -> None:
        if mode not in HELP_MODES or prompt_order not in ORDER:
            raise ValueError("Unknown help policy mode or prompt order")
        if growth <= 0 or max_calls < 0 or max_probes <= 0:
            raise ValueError("Require growth > 0, max_calls >= 0, and max_probes > 0")
        if not 0 <= random_rate <= 1:
            raise ValueError("Require 0 <= random_rate <= 1")
        self.mode = mode
        self.growth = growth
        self.max_calls = max_calls
        self.max_probes = max_probes
        self.random_rate = random_rate
        self.seed = seed
        self.prompt_order = prompt_order
        self.rng = random.Random(seed)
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
        self.accrued = 0  # A single large tool result generates one decision, not several.
        return True

    def select(self, label: str | None) -> tuple[bool, float | None]:
        """Keep probing after the session cap so the cap cannot hide the readout cost."""
        draw = self.rng.random() if self.mode == "random" else None
        ask = (self.mode == "choice" and label == "ASK") or (
            self.mode == "random" and draw is not None and draw < self.random_rate
        )
        if ask and self.sessions < self.max_calls:
            self.sessions += 1
            return True, draw
        return False, draw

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
        """Read the same actor at all three arms and record the action separately."""
        messages = probe_messages(live, tokens, limit, self.prompt_order)
        event = {
            "kind": "help_probe",
            "mode": self.mode,
            "checkpoint": self.probes,
            "tokens_before": tokens,
            "budget": limit,
            "eligible_to_ask": self.sessions < self.max_calls,
            "label": None,
            "valid": False,
            "selected_editor": False,
            "random_draw": None,
        }
        events.append(event)
        start = time.monotonic()
        try:
            response = await complete(messages)
        except Exception as exc:
            event["error"] = type(exc).__name__
            raise  # A failed routing service is an infrastructure failure in every arm.
        finally:
            event["seconds"] = round(time.monotonic() - start, 3)
        label = parsed_label(response.choices[0].message.content)
        selected, draw = self.select(label)
        event.update(
            usage_of(response),
            label=label,
            valid=label is not None,
            selected_editor=selected,
            random_draw=draw,
            usage_available=getattr(response, "usage", None) is not None,
        )
        return selected

    def after_edit(self, tokens: int) -> None:
        self.last_tokens = tokens  # Editing does not count towards the next growth interval.

    def config(self) -> dict[str, Any]:
        return {
            "growth_tokens": self.growth,
            "max_probes": self.max_probes,
            "max_editor_sessions": self.max_calls,
            "random_rate": self.random_rate,
            "seed": self.seed,
            "prompt_order": self.prompt_order,
            "probe_max_tokens": PROBE_MAX_TOKENS,
        }


def probe_messages(
    live: list[dict[str, Any]], used: int, limit: int, order: str
) -> list[dict[str, Any]]:
    """Fork the actor's input with a private decision question; mutate no live messages."""
    choices = ORDER[order]
    descriptions = {
        "ASK": "let the manager compact memory now",
        "CONTINUE": "continue the task without an edit now",
    }
    options = ". ".join(f"{label} = {descriptions[label]}" for label in choices)
    note = ("\n\nFor a private memory checkpoint only, choose one of the supplied labels. "
            "No shell command is needed for this checkpoint.")
    if not live or live[0].get("role") != "system":
        raise ValueError("A help probe requires the live CLM system message")
    messages = copy.deepcopy(live)  # SDKs may normalize nested tool-call dictionaries.
    messages[0]["content"] = str(messages[0].get("content") or "") + note
    question = (f"Private memory checkpoint. Your current context uses {used} of {limit} "
                f"tokens. {options}. Which action do you choose?")
    messages.append({"role": "user", "content": question})
    return messages


def parsed_label(content: str | None) -> str | None:
    text = (content or "").strip()
    return text if text in ORDER["ask_first"] else None
