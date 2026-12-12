"""Actor-selected or peer-selected extractive edits at the existing fixed trigger.

`ctxspan` is a standalone command handled inside the native bash tool dispatch.
No model-supplied path or command is executed by the span helper. Each episode
starts with a fresh archive, populated exclusively from the current editable mirror.
"""

from __future__ import annotations

import shlex
from types import SimpleNamespace
from typing import Any

from .clm_whenhow import (
    FixedTriggerStream, GatedContextEnv, ManagedStream, _insert_before_marker,
    _replace_management,
)
from .span_store import SpanPlan, SpanStore


READ_HELP = (
    "You may read already archived evidence from any turn using the bash tool with a "
    "standalone command: `ctxspan FIND 'literal text'` searches archived lines; "
    "`ctxspan READ A1` returns the original archived text. Their outputs re-enter your "
    "live context as ordinary tool results, subject to normal limits."
)
EDIT_HELP = (
    "During compaction, use one standalone ctxspan command per bash call. "
    "`ctxspan LIST` lists current editable turn IDs, roles and line counts; "
    "`ctxspan LIST 2` previews turn 2 with line numbers. "
    "`ctxspan ARCHIVE 2:3-8,11 4:*` moves selected original lines out of live memory. "
    "`ctxspan KEEP 2:1-3,8` keeps the specified lines of turn 2 and archives its other "
    "lines. Unnamed turns stay unchanged. IDs are 1-based; * selects all lines. "
    "Archived ranges leave an A-number placeholder. `ctxspan RESTORE A1` replaces the "
    "placeholder with the original. Recheck turn/line numbers after an edit. "
    "The protected instruction is outside this index. " + READ_HELP
)
MANAGER_PROMPT = (
    "Maintain the working memory of the agent whose task and current context are below. "
    "Keep evidence it will need and free space. Use the bash tool solely for the "
    "standalone ctxspan memory operations. When finished, reply DONE without a tool call. "
    + EDIT_HELP
)


def _result(text: str, ok: bool = True):
    return SimpleNamespace(stdout=text if ok else "", stderr="" if ok else text,
                           return_code=0 if ok else 2)


class SpanContextEnv(GatedContextEnv):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.store = SpanStore()
        self.peer_window = False
        self.operations: list[dict] = []
        self._pending: tuple[str, SpanPlan, dict] | None = None

    def _event(self, action: str):
        phase = "peer-window" if self.peer_window else ("actor-window" if self.open else "closed")
        event = {"action": action, "phase": phase, "applied": False}
        self.operations.append(event)
        return event

    async def execute(self, command: str, environment):
        self._pending = None
        tokens = command.strip().split(None, 1)
        if not tokens or tokens[0] != "ctxspan":
            if self.peer_window:
                self._event("nonspan")["error"] = "manager accepts ctxspan commands only"
                return _result("Use one standalone ctxspan command.", False)
            return await super().execute(command, environment)
        event = self._event("invalid")
        try:
            words = shlex.split(command)
            if len(words) < 2:
                raise ValueError("expected ctxspan action and arguments")
            action, args = words[1].upper(), words[2:]
            event["action"] = action
            text = await self.read_mirror(environment)
            if text is None:
                raise OSError("live mirror unavailable")
            if action in {"LIST", "READ", "FIND"}:
                output = self.store.read_only(action, args, text)
                event["output_chars"] = len(output)
                return _result(output)
            if action not in {"KEEP", "ARCHIVE", "RESTORE"}:
                raise ValueError("use LIST, READ, FIND, KEEP, ARCHIVE or RESTORE")
            if not self.peer_window and not self.open:
                self.n_blocked += 1
                raise ValueError("compaction window closed")
            plan = self.store.plan(action, args, text)
            event.update(selectors=args, archived=list(plan.added), restored=list(plan.restored))
            if text == plan.text:
                return _result("No lines changed.")
            self.host_mirror.write_text(plan.text, encoding="utf-8")
            await environment.upload_file(str(self.host_mirror), self.paths.ctx_file)
            self._pending = (text, plan, event)
            ids = ", ".join([*plan.added, *plan.restored])
            return _result(f"Proposed {action}: {ids}. See the native edit gate result.")
        except (OSError, ValueError) as exc:
            event["error"] = str(exc)
            return _result(str(exc), False)

    def _finish(self, apply, messages, rendered, read_back, before, limit, edit_rec):
        pending, self._pending = self._pending, None
        if pending is None or pending[0] != rendered or pending[1].text != read_back:
            self.n_blocked += 1
            self._event("direct_write")["error"] = "direct mirror write blocked"
            edit_rec.update(edit="blocked", before=before, after=before)
            return "\n[LIVE_CTX_MAIN.txt: edit blocked. Use standalone ctxspan operations.]", False
        _, plan, event = pending
        note, changed = apply(messages, rendered, read_back, before, limit, edit_rec)
        event.update(applied=changed, native_gate_note=note.strip()[:200])
        if changed:
            self.store.commit(plan)
        return note, changed

    def _apply_edit(self, *args):
        return self._finish(super()._apply_edit, *args)

    def apply_edit_unchecked(self, *args):
        return self._finish(super().apply_edit_unchecked, *args)


class _SpanMixin:
    context_env_class = SpanContextEnv

    def summary(self):
        ops = self._ctx.operations
        # The native summary is serialized to both whenhow.json and the CB run record.
        # Keep per-action telemetry without mutating the parent timing-event list.
        return {**super().summary(), "span_operations": ops, "n_span_operations": len(ops),
                "n_span_edits_applied": sum(bool(op["applied"]) for op in ops),
                "n_span_errors": sum(bool(op.get("error")) for op in ops)}


class SpanFixedMixin(_SpanMixin):
    def system_prompt(self, system: str) -> str:
        policy = (
            "The harness decides when you compact. It opens a window at "
            f"{self.trigger_tokens} tokens lasting this turn and the next. Outside the "
            "window, continue the task normally. Direct writes to the live context file "
            "are blocked. " + EDIT_HELP + "\n\n"
        )
        return _replace_management(system, policy, self.finish_policy.prompt_fragment())

    async def before_iteration(self, environment):
        n = len(self.events)
        await super().before_iteration(environment)
        if len(self.events) > n and self.events[-1]["kind"] == "harness_trigger":
            self._live[-1]["content"] = (
                f"[HARNESS] Your context is about {self.events[-1]['tokens_before']} tokens "
                f"(limit {self._budget.strict_target}). Compact now with ctxspan. "
                "The edit window is open for this turn and the next."
            )


class SpanManagedMixin(_SpanMixin):
    def system_prompt(self, system):
        return _insert_before_marker(super().system_prompt(system), READ_HELP + "\n\n",
                                     self.finish_policy.prompt_fragment())

    async def manage(self, environment, *, watch: bool, reason: str):
        self._ctx.peer_window = True
        try:
            return await super().manage(environment, watch=watch, reason=reason)
        finally:
            self._ctx.peer_window = False

    async def _manager_completion(self, messages):
        # This is the private peer session; the parent counts its sent tokens after inference.
        messages[0] = {"role": "system", "content": MANAGER_PROMPT}
        return await super()._manager_completion(messages)


class SpanFixedStream(SpanFixedMixin, FixedTriggerStream):
    """ContextBench fixed actor edit using the exact span executor."""


class SpanManagedStream(SpanManagedMixin, ManagedStream):
    """ContextBench fixed manager edit using the exact span executor."""
