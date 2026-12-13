"""Append-only chat agent implementing ContextBench's runner protocol on vLLM."""

import time
from dataclasses import dataclass, field

import openai
from contextbench.tokens import count_tokens


class ServerRejected(RuntimeError):
    """The server refused a request (e.g. prompt longer than served max_len)."""


@dataclass
class Sampling:
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 2048
    thinking: bool = False

    def request_kwargs(self, max_tokens: int | None = None) -> dict:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": max_tokens or self.max_tokens,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": self.thinking}},
        }


@dataclass
class ChatAgent:
    """One model, one live message list."""

    client: openai.OpenAI
    model: str
    sampling: Sampling = field(default_factory=Sampling)
    role: str = "actor"
    messages: list[dict] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)
    turn: int = 0
    wall: int | None = None

    def reset(self, system: str, instruction: str) -> None:
        self.messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": instruction},
        ]
        self.calls = []
        self.turn = 0

    def on_user_turn(self, text: str) -> str:
        self.turn += 1
        self.before_turn()
        self.messages.append({"role": "user", "content": text})
        if self.wall is not None and count_tokens(self.messages)[0] > self.wall:
            return ""
        reply = self.complete(self.messages, role=self.role)
        self.messages.append({"role": "assistant", "content": reply})
        return reply

    def context(self) -> list[dict]:
        return self.messages

    def before_turn(self) -> None:
        """Hook called before appending the next user turn."""

    def complete(
        self, messages: list[dict], *, role: str, client=None, model=None, max_tokens=None
    ) -> str:
        client, model = client or self.client, model or self.model
        start = time.monotonic()
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, **self.sampling.request_kwargs(max_tokens)
            )
        except openai.BadRequestError as error:
            raise ServerRejected(str(error)) from error
        choice = response.choices[0]
        usage = response.usage
        details = getattr(usage, "completion_tokens_details", None)
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None)
        self.calls.append(
            {
                "turn": self.turn,
                "role": role,
                "model": model,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "prompt_tokens_o200k": count_tokens(messages)[0],
                "cached_prompt_tokens": cached,
                "reasoning_tokens": getattr(details, "reasoning_tokens", None),
                "finish_reason": choice.finish_reason,
                "latency_s": round(time.monotonic() - start, 3),
            }
        )
        return choice.message.content or ""


class NoManagementAgent(ChatAgent):
    """Condition `none`: append everything and never edit context."""
