"""The guards. Each proposed tool call passes them in order:

    kill switch -> allow-list -> loop detector -> money needs a human

The first guard that objects decides the outcome.
"""
from dataclasses import dataclass
import json

ALLOW, BLOCK, HALT, NEEDS_HUMAN = "allow", "block", "halt", "needs_human"


@dataclass(frozen=True)
class Decision:
    verdict: str   # allow | block | halt | needs_human
    guard: str     # which guard decided
    reason: str


def call_key(name, args):
    """Two calls are identical when the tool and its arguments match exactly."""
    return name + "|" + json.dumps(args, sort_keys=True, default=str)


def check_call(name, args, policy, kill_switch, recent_keys):
    """recent_keys: keys of the agent's previous tool calls, oldest first."""
    if kill_switch.tripped:
        return Decision(HALT, "kill_switch", kill_switch.reason or "Kill switch activated")

    if name not in policy.allowed_tools:
        return Decision(BLOCK, "allow_list", f"'{name}' is not on the allow-list")

    key = call_key(name, args)
    run = 1
    for k in reversed(recent_keys):
        if k != key:
            break
        run += 1
    if run >= policy.loop_limit:
        return Decision(HALT, "loop_detector", f"'{name}' called {run} times in a row with the same arguments")

    if name in policy.money_tools:
        return Decision(NEEDS_HUMAN, "money_approval", f"'{name}' moves money and needs a human to approve it")

    return Decision(ALLOW, "all", "Passed every guard")
