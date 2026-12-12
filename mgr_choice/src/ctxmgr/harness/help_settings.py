"""Shared, benchmark-independent configuration for the actor help experiments."""

import hashlib
import os

# These modes use the same actor-side decision opportunities and editor implementation.
PROBE_MODES = {"mgr_choice": "choice", "mgr_sham": "sham", "mgr_random": "random"}
VALUE_MODES = {"mgr_fork_ask": "fork_ask", "mgr_fork_wait": "fork_wait", "mgr_learned": "learned"}
NEW_POLICY_MODES = {**PROBE_MODES, **VALUE_MODES}


def probe_kwargs(condition: str, episode_id: str) -> dict:
    """Use the same seeded random stream for a given instance across treatment arms."""
    if condition not in PROBE_MODES:
        return {}
    salt = os.environ.get("HELP_SEED", "0")
    digest = hashlib.sha256(f"{salt}/{episode_id}".encode()).digest()
    return {
        "help_growth_tokens": int(os.environ.get("HELP_GROWTH_TOKENS", "4096")),
        "help_max_calls": int(os.environ.get("HELP_MAX_CALLS", "4")),
        "help_max_probes": int(os.environ.get("HELP_MAX_PROBES", "16")),
        "help_random_rate": float(os.environ.get("HELP_RANDOM_RATE", "0.25")),
        "help_prompt_order": os.environ.get("HELP_PROMPT_ORDER", "ask_first"),
        "help_seed": int.from_bytes(digest[:8], "big"),
    }


def job_suffix() -> str:
    """Disambiguate repeated invocations within one Slurm worker allocation."""
    tag = os.environ.get("HELP_JOB_TAG")
    if tag and not all(c.isalnum() or c in "-_." for c in tag):
        raise ValueError("HELP_JOB_TAG must be a simple filename component")
    return f"-{tag}" if tag else ""


def configure_value_checkpoint(condition: str, episode_id: str, group: str) -> None:
    """Called only inside a single-episode process; arms share the assigned checkpoint."""
    if condition not in VALUE_MODES:
        return
    os.environ["CTXMGR_HELP_GROUP"] = group
    if "CTXMGR_HELP_FRACTION" not in os.environ:
        from .help_value import assigned_fraction

        os.environ["CTXMGR_HELP_FRACTION"] = str(assigned_fraction(episode_id))
