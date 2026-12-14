"""What the agent is allowed to do, and the switch that stops it."""
from dataclasses import dataclass, field
import threading


@dataclass(frozen=True)
class Policy:
    allowed_tools: frozenset            # tools the agent may call at all
    money_tools: frozenset = frozenset()  # tools that move money: always need a human
    loop_limit: int = 3                 # this many identical calls in a row = loop
    protected: tuple = ()               # ((tool, resource, scope), ...): tools that reach another system

    def __post_init__(self):
        if self.loop_limit < 2:
            raise ValueError("loop_limit must be at least 2")
        if not set(self.money_tools) <= set(self.allowed_tools):
            raise ValueError("every money tool must also be on the allow-list")
        if not {t for t, _, _ in self.protected} <= set(self.allowed_tools):
            raise ValueError("every protected tool must also be on the allow-list")

    @classmethod
    def of(cls, allowed, money=(), loop_limit=3, protected=None):
        """protected: {"read_tickets": ("https://support.example.com", "tickets:read"), ...}

        A protected tool only runs with an access token for that resource and scope,
        fetched for this agent through a Workload Authorization Grant.
        """
        prot = tuple(sorted((t, r, s) for t, (r, s) in (protected or {}).items()))
        return cls(frozenset(allowed), frozenset(money), loop_limit, prot)

    def resource_for(self, tool):
        """(resource, scope) if the tool reaches another system, else None."""
        return next(((r, s) for t, r, s in self.protected if t == tool), None)


@dataclass
class KillSwitch:
    """One control that halts the agent. Safe to flip from another thread.

    Give it a `parent` to make a per-agent switch: it trips on its own, or when
    the parent (for example a company-wide switch) trips.
    """
    _event: threading.Event = field(default_factory=threading.Event)
    reason: str = ""
    parent: "KillSwitch" = None

    def trip(self, reason="Kill switch activated"):
        self.reason = reason
        self._event.set()

    def reset(self):
        self.reason = ""
        self._event.clear()

    @property
    def tripped(self):
        return self._event.is_set() or bool(self.parent and self.parent.tripped)

    @property
    def why(self):
        if self._event.is_set():
            return self.reason or "Kill switch activated"
        if self.parent and self.parent.tripped:
            return self.parent.why
        return ""
