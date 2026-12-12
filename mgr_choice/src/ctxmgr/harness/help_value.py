"""One preassigned context-management opportunity per episode; no access to the grader."""

import hashlib
import json
import math
import os
from pathlib import Path


FEATURES = ("fill", "latest_growth", "actor_turns_log", "repeat_tool_fraction")
VERSION = 1


def assigned_fraction(instance_id):
    """Use independent assignment keys for fill, job ordering, and train/dev splits."""
    digest = hashlib.sha256(f"help-fill-v1|{instance_id}".encode()).digest()
    return (0.45, 0.60, 0.75)[int.from_bytes(digest[:8], "big") % 3]


def decision_features(tokens, previous, budget, messages):
    commands = []
    turns = 0
    for message in messages:
        if message.get("role") != "assistant":
            continue
        turns += 1
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict) and isinstance(call.get("function"), dict):
                commands.append(json.dumps(call["function"], sort_keys=True))
    recent = commands[-8:]
    return [
        tokens / budget,
        (tokens - previous) / budget,
        math.log1p(turns) / 4,
        (len(recent) - len(set(recent))) / max(1, len(recent)),
    ]


def predict(weights, features):
    if len(weights) != len(features) + 1:
        raise ValueError("policy feature dimension mismatch")
    return weights[0] + sum(w * x for w, x in zip(weights[1:], features))


def policy_digest(model):
    semantic = json.dumps(model, sort_keys=True, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":"))
    return hashlib.sha256(semantic.encode()).hexdigest()


def validate_model(model):
    if model.get("version") != VERSION or model.get("features") != list(FEATURES):
        raise ValueError("unrecognized help-value policy version or features")
    weights = model.get("utility_difference_weights", [])
    if len(weights) != len(FEATURES) + 1 or not all(math.isfinite(x) for x in weights):
        raise ValueError("invalid help-value utility coefficients")


class ValuePolicy:
    def __init__(self, mode, fraction, model=None):
        if mode not in ("fork_ask", "fork_wait", "learned"):
            raise ValueError(f"unknown help-value mode {mode}")
        if not 0 < fraction < 1:
            raise ValueError("CTXMGR_HELP_FRACTION must be strictly between zero and one")
        if mode == "learned":
            validate_model(model or {})
        self.mode = mode
        self.fraction = fraction
        self.model = model
        self.previous = 0
        self.decided = False

    @classmethod
    def from_env(cls, mode):
        model = None
        if mode == "learned":
            path = os.environ.get("CTXMGR_HELP_POLICY_PATH")
            if not path:
                raise ValueError("mgr_learned requires CTXMGR_HELP_POLICY_PATH")
            model = json.loads(Path(path).read_text())
            group = os.environ.get("CTXMGR_HELP_GROUP")
            if not group:
                raise ValueError("mgr_learned requires CTXMGR_HELP_GROUP to verify holdout")
            if group in set(model["train_groups"]) | set(model["dev_groups"]):
                raise ValueError(f"online group {group} was used to fit or select this policy")
        return cls(mode, float(os.environ.get("CTXMGR_HELP_FRACTION", "0.60")), model)

    def observe(self, *, tokens, budget, messages):
        if not math.isfinite(tokens) or tokens < 0 or budget <= 0:
            raise ValueError("invalid native context tokens or strict target")
        if self.decided:
            return None
        previous, self.previous = self.previous, tokens
        if tokens < math.ceil(budget * self.fraction):
            return None
        features = decision_features(tokens, previous, budget, messages)
        if self.mode == "learned":
            ask = predict(self.model["utility_difference_weights"], features) > 0
        else:
            ask = self.mode == "fork_ask"
        serialized = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        self.decided = True
        return {
            "kind": "help_value_decision",
            "mode": self.mode,
            "policy_sha256": policy_digest(self.model) if self.mode == "learned" else None,
            "action": "ASK" if ask else "WAIT",
            "threshold_fraction": self.fraction,
            "features": dict(zip(FEATURES, features)),
            "context_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
            "tokens_before": tokens,
            "budget": budget,
        }
