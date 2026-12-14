"""Two agents, two identities. The example from the WAG explainer, run offline.

    python examples/wag_demo.py

- The support agent may read support tickets. The sales agent may read sales reports.
- Agent Police on our side, and the company's own authorization server on the other,
  each know which agent is asking.
- When the sales agent reaches for tickets, the company system says no.
- Then we suspend only the sales agent. The support agent carries on.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.memory import InMemorySaver

from agent_police import (AgentRoster, AuthorizationServer, Policy, TokenBroker,
                          WorkloadIdentityProvider, build_policed_agent)
from agent_police.demo_tools import SALES, SUPPORT, protected_tools
from agent_police.scripted import ScriptedModel, calls

# The platform that runs the agents, and the company system they need.
platform = WorkloadIdentityProvider("https://agents.acme.example")
company = AuthorizationServer("https://login.acme.example")

# One-time setup by the company's admin: trust this platform's signing keys.
company.register_platform(platform.issuer, platform.jwks())

broker = TokenBroker(platform, company.token, audience=company.issuer)
roster = AgentRoster(platform, broker, on_suspend=[
    lambda who, why: company.block_agent(who.issuer, who.agent_id, why)])  # also revoke tokens already out

tools = protected_tools(company)
PROTECTED = {"read_tickets": (SUPPORT, "tickets:read"), "read_sales_report": (SALES, "reports:read")}
both = ["read_tickets", "read_sales_report"]

support = roster.enlist("support-bot", Policy.of(both, protected=PROTECTED))
sales = roster.enlist("sales-bot", Policy.of(both, protected=PROTECTED))

# The company's own rules, per agent identity. Agent Police never sets these.
company.allow(platform.issuer, support.agent_id, SUPPORT, "tickets:read")
company.allow(platform.issuer, sales.agent_id, SALES, "reports:read")


def run(who, script, thread):
    app = build_policed_agent(ScriptedModel(script=script), tools, roster.policy(who.agent_id),
                              roster.kill_switch(who.agent_id), InMemorySaver(), identity=who, broker=broker)
    result = app.invoke({"messages": [("user", "go")]}, {"configurable": {"thread_id": thread}})
    for a in result["audit"]:
        tag = {"allow": "ALLOWED", "block": "BLOCKED", "halt": "STOPPED"}[a["verdict"]]
        print(f"  {tag:8} {who.nickname:12} {a['tool'] or '-':18} ({a['guard']}: {a['reason']})")


tickets = ("read_tickets", {"customer": "Ada"})
report = ("read_sales_report", {"quarter": "Q3"})

print("1. Each agent does its own job, then the sales agent reaches for support tickets")
run(support, [calls(tickets), "Done."], "s1")
run(sales, [calls(report), calls(tickets), "OK."], "b1")

print("\n2. Security suspends ONLY the sales agent")
roster.suspend(sales.agent_id, "Tried to read customer tickets")
run(sales, [calls(report)], "b2")
run(support, [calls(tickets), "Done."], "s2")

print("\nCompany authorization server log (it sees each agent separately)")
for e in company.log:
    name = next((i.nickname for i in roster.identities() if i.agent_id == e["agent"]), "?")
    print(f"  {'TOKEN' if e['ok'] else 'REFUSED':8} {name:12} {e['resource']}  {e.get('granted') or e.get('error')}")
