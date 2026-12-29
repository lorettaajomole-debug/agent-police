"""Regression tests for bugs found before the first release."""
import asyncio

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

from agent_police import KillSwitch, Policy, build_policed_agent, check_call
from agent_police.scripted import ScriptedModel, calls

RAN = []
CFG = {"configurable": {"thread_id": "t"}}


@tool
def pay(amount: float) -> str:
    """Pay."""
    RAN.append(("pay", amount))
    return "paid"


@tool
def search(q: str) -> str:
    """Search."""
    if q == "boom":
        raise RuntimeError("API down")
    if q == "crash":
        raise KeyboardInterrupt  # stands in for the process dying: not an ordinary tool error
    RAN.append(("search", q))
    return "found"


@tool
async def async_search(q: str) -> str:
    """Search, async only."""
    RAN.append(("async_search", q))
    return "found"


@tool
def ask(q: str) -> str:
    """A tool that pauses the graph itself."""
    answer = interrupt(q)
    RAN.append(("ask", answer))
    return answer


TOOLS = [pay, search, async_search, ask]


@pytest.fixture(autouse=True)
def clear():
    RAN.clear()


def make(script, **policy):
    pol = Policy.of([t.name for t in TOOLS], money=["pay"], **policy)
    return build_policed_agent(ScriptedModel(script=script), TOOLS, pol, KillSwitch(), InMemorySaver())


def start(app):
    return app.invoke({"messages": [("user", "go")]}, CFG)


def unanswered(result):
    asked = {c["id"] for m in result["messages"] if isinstance(m, AIMessage) for c in m.tool_calls}
    return asked - {m.tool_call_id for m in result["messages"] if isinstance(m, ToolMessage)}


# 1. a payment is never repeated because something after it failed

def test_tool_error_is_reported_and_logged_without_repeating_the_payment():
    app = make([calls(("pay", {"amount": 5}), ("search", {"q": "boom"})), "Search failed."])
    start(app)
    r = app.invoke(Command(resume={"approved": True}), CFG)
    assert RAN == [("pay", 5.0)]
    assert r["messages"][-1].content == "Search failed."
    assert (r["audit"][-1]["verdict"], r["audit"][-1]["reason"]) == ("error", "RuntimeError: API down")
    assert not unanswered(r)


def test_retry_after_a_crash_does_not_repeat_a_finished_payment():
    app = make([calls(("pay", {"amount": 5}), ("search", {"q": "crash"}))])
    start(app)
    with pytest.raises(KeyboardInterrupt):
        app.invoke(Command(resume={"approved": True}), CFG)
    with pytest.raises(KeyboardInterrupt):
        app.invoke(None, CFG)  # retry from the last checkpoint
    assert RAN == [("pay", 5.0)]


def test_a_tool_can_still_pause_the_graph_itself():
    app = make([calls(("ask", {"q": "Which one?"})), "Thanks."])
    assert start(app)["__interrupt__"][0].value == "Which one?"
    app.invoke(Command(resume="blue"), CFG)
    assert RAN == [("ask", "blue")]


# 2. only a real True approves

@pytest.mark.parametrize("answer", [{"approved": "no"}, {"approved": "false"}, {"approved": "yes"}, {"approved": 1}, {"by": "Oyin"}, "yes", True])
def test_anything_but_true_is_a_denial(answer):
    app = make([calls(("pay", {"amount": 5})), "OK."])
    start(app)
    r = app.invoke(Command(resume=answer), CFG)
    assert RAN == []
    assert r["audit"][-1]["verdict"] == "block"


# 3. a halt partway through a batch leaves a valid history and an honest log

def test_halt_mid_batch_answers_every_call_and_logs_none_as_allowed():
    same = ("search", {"q": "same"})
    app = make([calls(("search", {"q": "first"}), same, same, same, ("search", {"q": "last"}))])
    r = start(app)
    assert RAN == []
    assert not unanswered(r)
    assert [a["verdict"] for a in r["audit"]] == ["halt"] * 5


# 4. a limit on total calls

def test_alternating_calls_hit_the_call_limit():
    app = make([calls(("search", {"q": "ab"[i % 2]})) for i in range(12)], max_calls=6)
    r = start(app)
    assert len(RAN) == 6
    assert "limit of 6" in r["halted"]
    assert not unanswered(r)


def test_default_limit_is_reached_before_langgraphs_own_step_limit():
    app = make([calls(("search", {"q": str(i)})) for i in range(40)])
    assert "limit of 25" in start(app)["halted"]
    assert len(RAN) == 25


def test_blocked_calls_count_towards_the_limit():
    d = check_call("nope", {}, Policy.of(["search"], max_calls=2), KillSwitch(), [], calls_so_far=2)
    assert (d.verdict, d.guard) == ("halt", "call_limit")


def test_a_new_request_gets_a_fresh_limit():
    app = make([calls(("search", {"q": "a"})), "One.", calls(("search", {"q": "b"})), "Two."], max_calls=1)
    start(app)
    assert start(app)["messages"][-1].content == "Two."


def test_policy_rejects_a_zero_call_limit():
    with pytest.raises(ValueError):
        Policy.of(["search"], max_calls=0)


# 5. async-only and missing tools

def test_async_only_tool_runs_with_ainvoke():
    app = make([calls(("async_search", {"q": "x"})), "Done."])
    r = asyncio.run(app.ainvoke({"messages": [("user", "go")]}, CFG))
    assert RAN == [("async_search", "x")]
    assert r["messages"][-1].content == "Done."


def test_async_tool_errors_are_handled_too():
    app = make([calls(("search", {"q": "boom"})), "Failed."])
    r = asyncio.run(app.ainvoke({"messages": [("user", "go")]}, CFG))
    assert r["audit"][-1]["verdict"] == "error"


def test_async_only_tool_under_invoke_explains_itself():
    r = start(make([calls(("async_search", {"q": "x"})), "Done."]))
    assert "ainvoke()" in r["audit"][-1]["reason"]


def test_allow_listed_tool_that_was_never_supplied_fails_at_build_time():
    with pytest.raises(ValueError, match="ghost"):
        build_policed_agent(ScriptedModel(script=[]), TOOLS, Policy.of(["ghost"]), KillSwitch())
