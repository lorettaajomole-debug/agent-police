import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent_police import KillSwitch, Policy, build_policed_agent
from agent_police.demo_tools import ACTIONS, ALL_TOOLS
from agent_police.scripted import ScriptedModel, calls

POL = Policy.of(["web_search", "send_email", "transfer_money"], money=["transfer_money"])
CFG = {"configurable": {"thread_id": "t"}}


@pytest.fixture(autouse=True)
def clear_actions():
    ACTIONS.clear()


def make(script, ks=None):
    ks = ks or KillSwitch()
    return build_policed_agent(ScriptedModel(script=script), ALL_TOOLS, POL, ks, InMemorySaver()), ks


def start(app):
    return app.invoke({"messages": [("user", "go")]}, CFG)


def test_allowed_calls_run_and_agent_finishes():
    app, _ = make([calls(("web_search", {"query": "prices"})), "Found them."])
    r = start(app)
    assert ACTIONS == [("web_search", "prices")]
    assert r["messages"][-1].content == "Found them."


def test_blocked_tool_never_runs_and_agent_is_told():
    app, _ = make([calls(("drop_database", {"name": "customers"})), "Understood."])
    r = start(app)
    assert ACTIONS == []
    assert any("BLOCKED" in str(m.content) for m in r["messages"])
    assert r["messages"][-1].content == "Understood."


def test_loop_is_stopped_on_the_third_identical_call():
    s = ("web_search", {"query": "same"})
    app, _ = make([calls(s), calls(s), calls(s), calls(s)])
    r = start(app)
    assert ACTIONS == [("web_search", "same")] * 2
    assert "3 times in a row" in r["halted"]


def test_money_pauses_for_a_human_and_runs_when_approved():
    app, _ = make([calls(("transfer_money", {"amount": 500, "to": "vendor"})), "Paid."])
    r = start(app)
    assert r["__interrupt__"][0].value["tool"] == "transfer_money"
    assert ACTIONS == []
    r = app.invoke(Command(resume={"approved": True, "by": "Oyin"}), CFG)
    assert ACTIONS == [("transfer_money", 500.0, "vendor")]
    assert r["audit"][-1]["reason"] == "Approved by Oyin"


def test_money_denied_by_a_human_never_runs():
    app, _ = make([calls(("transfer_money", {"amount": 500, "to": "vendor"})), "OK, cancelled."])
    start(app)
    r = app.invoke(Command(resume={"approved": False, "by": "Oyin"}), CFG)
    assert ACTIONS == []
    assert r["audit"][-1]["verdict"] == "block"


def test_each_money_call_needs_its_own_approval():
    app, _ = make([calls(("transfer_money", {"amount": 1, "to": "a"}), ("transfer_money", {"amount": 2, "to": "b"})), "Done."])
    start(app)
    r = app.invoke(Command(resume={"approved": True, "by": "Oyin"}), CFG)
    assert r["__interrupt__"][0].value["args"] == {"amount": 2, "to": "b"}
    assert ACTIONS == []
    app.invoke(Command(resume={"approved": False, "by": "Oyin"}), CFG)
    assert ACTIONS == [("transfer_money", 1.0, "a")]


def test_kill_switch_stops_the_agent_before_anything_runs():
    ks = KillSwitch()
    ks.trip("Owner pressed stop")
    app, _ = make([calls(("web_search", {"query": "x"}))], ks)
    r = start(app)
    assert ACTIONS == []
    assert r["halted"] == "Owner pressed stop"


def test_kill_switch_flipped_while_waiting_for_approval_wins():
    app, ks = make([calls(("transfer_money", {"amount": 500, "to": "vendor"}))])
    start(app)
    ks.trip("Owner pressed stop")
    r = app.invoke(Command(resume={"approved": True, "by": "Oyin"}), CFG)
    assert ACTIONS == []
    assert r["halted"] == "Owner pressed stop"


def test_agent_can_carry_on_after_a_loop_halt_on_a_new_request():
    s = ("web_search", {"query": "same"})
    app, _ = make([calls(s), calls(s), calls(s), calls(("send_email", {"to": "a@b.c", "subject": "hi"})), "Sent."])
    start(app)
    r = app.invoke({"messages": [("user", "try something else")]}, CFG)
    assert ACTIONS[-1] == ("send_email", "a@b.c")
    assert r["messages"][-1].content == "Sent."


def test_every_decision_is_audited_in_order():
    app, _ = make([calls(("web_search", {"query": "x"}), ("drop_database", {"name": "db"})), "Done."])
    r = start(app)
    assert [(a["tool"], a["verdict"]) for a in r["audit"]] == [("web_search", "allow"), ("drop_database", "block")]
