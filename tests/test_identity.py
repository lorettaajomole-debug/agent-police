"""Agent Police with per-agent identity and WAG, end to end through the graph."""
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent_police import (AgentRoster, AuthorizationServer, KillSwitch, Policy, TokenBroker,
                          WorkloadIdentityProvider, build_policed_agent)
from agent_police.demo_tools import ACTIONS, SALES, SUPPORT, protected_tools
from agent_police.scripted import ScriptedModel, calls

PROTECTED = {"read_tickets": (SUPPORT, "tickets:read"), "read_sales_report": (SALES, "reports:read")}
TICKETS = ("read_tickets", {"customer": "Ada"})
REPORT = ("read_sales_report", {"quarter": "Q3"})


@pytest.fixture
def world():
    ACTIONS.clear()
    wip = WorkloadIdentityProvider("https://agents.acme.example")
    asrv = AuthorizationServer("https://login.acme.example")
    asrv.register_platform(wip.issuer, wip.jwks())
    broker = TokenBroker(wip, asrv.token, audience=asrv.issuer)
    roster = AgentRoster(wip, broker, on_suspend=[lambda who, why: asrv.block_agent(who.issuer, who.agent_id, why)])
    pol = Policy.of(list(PROTECTED), protected=PROTECTED)
    support = roster.enlist("support-bot", pol)
    sales = roster.enlist("sales-bot", pol)
    asrv.allow(wip.issuer, support.agent_id, SUPPORT, "tickets:read")
    asrv.allow(wip.issuer, sales.agent_id, SALES, "reports:read")
    tools = protected_tools(asrv)

    def make(who, script, policy=None):
        return build_policed_agent(ScriptedModel(script=script), tools, policy or roster.policy(who.agent_id),
                                   roster.kill_switch(who.agent_id), InMemorySaver(), identity=who, broker=broker)

    return dict(wip=wip, asrv=asrv, roster=roster, support=support, sales=sales, make=make, broker=broker)


def go(app, thread="t"):
    return app.invoke({"messages": [("user", "go")]}, {"configurable": {"thread_id": thread}})


def test_protected_tool_runs_with_the_agents_own_token(world):
    r = go(world["make"](world["support"], [calls(TICKETS), "Done."]))
    assert ACTIONS == [("read_tickets", "Ada", world["support"].agent_id)]
    assert r["messages"][-1].content == "Done."


def test_every_audit_entry_names_the_agent(world):
    r = go(world["make"](world["support"], [calls(TICKETS), "Done."]))
    assert {a["agent"] for a in r["audit"]} == {world["support"].agent_id}


def test_company_system_refuses_the_wrong_agent_and_tool_never_runs(world):
    r = go(world["make"](world["sales"], [calls(TICKETS), "Understood."]))
    assert ACTIONS == []
    assert (r["audit"][0]["guard"], r["audit"][0]["verdict"]) == ("wag", "block")
    assert r["messages"][-1].content == "Understood."     # blocked, not crashed


def test_token_is_never_shown_to_the_model(world):
    r = go(world["make"](world["support"], [calls(TICKETS), "Done."]))
    tokens = {t.token for t in world["broker"]._cache.values()}
    assert tokens and not any(t in str(m.content) for m in r["messages"] for t in tokens)


def test_suspending_one_agent_leaves_the_others_working(world):
    sales, support, roster, asrv = world["sales"], world["support"], world["roster"], world["asrv"]
    go(world["make"](sales, [calls(REPORT), "ok"]), "a")
    old = next(t for t in asrv._tokens.values() if t.agent_id == sales.agent_id)

    roster.suspend(sales.agent_id, "Tried to read tickets")

    r = go(world["make"](sales, [calls(REPORT)]), "b")
    assert r["halted"] == "Tried to read tickets"
    assert old.token not in asrv._tokens                   # tokens it already had are revoked too
    r = go(world["make"](support, [calls(TICKETS), "Done."]), "c")
    assert r["messages"][-1].content == "Done."
    assert ACTIONS[-1][2] == support.agent_id


def test_suspended_agent_cannot_get_access_even_if_its_graph_ignores_the_switch(world):
    sales = world["sales"]
    world["roster"].suspend(sales.agent_id, "compromised")
    app = build_policed_agent(ScriptedModel(script=[calls(REPORT), "ok"]), protected_tools(world["asrv"]),
                              world["roster"].policy(sales.agent_id), KillSwitch(), InMemorySaver(),
                              identity=sales, broker=world["broker"])   # a fresh, untripped switch
    r = go(app)
    assert ACTIONS == []
    assert "disabled" in r["audit"][0]["reason"]


def test_stop_all_halts_every_agent(world):
    world["roster"].stop_all("Incident")
    for who in (world["support"], world["sales"]):
        assert go(world["make"](who, [calls(TICKETS)]))["halted"] == "Incident"
    assert ACTIONS == []


def test_refused_access_is_decided_before_bothering_a_human(world):
    pol = Policy.of(list(PROTECTED), money=["read_tickets"], protected=PROTECTED)
    r = go(world["make"](world["sales"], [calls(TICKETS), "ok"], pol))
    assert "__interrupt__" not in r
    assert r["audit"][0]["guard"] == "wag"


def test_access_pulled_while_waiting_for_approval_blocks_the_call(world):
    pol = Policy.of(list(PROTECTED), money=["read_tickets"], protected=PROTECTED)
    support = world["support"]
    app = world["make"](support, [calls(TICKETS), "ok"], pol)
    r = go(app)
    assert r["__interrupt__"][0].value["nickname"] == "support-bot"
    world["asrv"].block_agent(support.issuer, support.agent_id, "policy change")
    world["broker"].forget(support.agent_id)
    r = app.invoke(Command(resume={"approved": True, "by": "Oyin"}), {"configurable": {"thread_id": "t"}})
    assert ACTIONS == []
    assert r["audit"][-1]["guard"] == "wag"


def test_protected_tools_need_an_identity():
    pol = Policy.of(list(PROTECTED), protected=PROTECTED)
    with pytest.raises(ValueError):
        build_policed_agent(ScriptedModel(script=[]), [], pol, KillSwitch())


def test_protected_tool_must_be_on_the_allow_list():
    with pytest.raises(ValueError):
        Policy.of(["read_tickets"], protected=PROTECTED)
