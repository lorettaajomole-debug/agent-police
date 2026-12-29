"""What the agent is allowed to do, and the switch that stops it."""
from dataclasses import dataclass, field
import threading


@dataclass(frozen=True)
class Policy:
    allowed_tools: frozenset            # tools the agent may call at all
    money_tools: frozenset = frozenset()  # tools that move money: always need a human
    loop_limit: int = 3                 # this many identical calls in a row = loop
    max_calls: int = 25                 # tool calls allowed per user request

    def __post_init__(self):
        if self.loop_limit < 2:
            raise ValueError("loop_limit must be at least 2")
        if self.max_calls < 1:
            raise ValueError("max_calls must be at least 1")
        if not set(self.money_tools) <= set(self.allowed_tools):
            raise ValueError("every money tool must also be on the allow-list")

    @classmethod
    def of(cls, allowed, money=(), loop_limit=3, max_calls=25):
        return cls(frozenset(allowed), frozenset(money), loop_limit, max_calls)


@dataclass
class KillSwitch:
    """One control that halts the agent. Safe to flip from another thread."""
    _event: threading.Event = field(default_factory=threading.Event)
    reason: str = ""

    def trip(self, reason="Kill switch activated"):
        self.reason = reason
        self._event.set()

    def reset(self):
        self.reason = ""
        self._event.clear()

    @property
    def tripped(self):
        return self._event.is_set()
