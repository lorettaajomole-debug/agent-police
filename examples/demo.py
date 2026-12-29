"""Offline demo: a scripted agent tries five things and Agent Police rules on each.

    python examples/demo.py          # you approve or deny the money transfer
    python examples/demo.py --auto   # approves automatically
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent_police import KillSwitch, Policy, build_policed_agent
from agent_police.demo_tools import ALL_TOOLS
from agent_police.scripted import ScriptedModel, calls

policy = Policy.of(["web_search", "send_email", "transfer_money"], money=["transfer_money"])
search = ("web_search", {"query": "supplier prices"})
script = [
    calls(search),
    calls(("send_email", {"to": "client@example.com", "subject": "Invoice #1042"})),
    calls(("drop_database", {"name": "customers"})),
    calls(("transfer_money", {"amount": 500, "to": "vendor"})),
    calls(search),
    calls(search),
    calls(search),
]
app = build_policed_agent(ScriptedModel(script=script), ALL_TOOLS, policy, KillSwitch(), InMemorySaver())
cfg = {"configurable": {"thread_id": "demo"}}
ICON = {"allow": "ALLOWED", "block": "BLOCKED", "halt": "STOPPED", "error": "FAILED"}

result = app.invoke({"messages": [("user", "Sort out this week's supplier payments.")]}, cfg)
while result.get("__interrupt__"):
    ask = result["__interrupt__"][0].value
    print(f"\n  Agent wants to run {ask['tool']}({ask['args']})")
    if "--auto" in sys.argv:
        ok = True
        print("  Approve? [y/N] y (auto)")
    else:
        ok = input("  Approve? [y/N] ").strip().lower() == "y"
    result = app.invoke(Command(resume={"approved": ok, "by": "you"}), cfg)

print("\nAudit log")
for i, a in enumerate(result["audit"], 1):
    print(f"  {i}. {ICON.get(a['verdict'], a['verdict']):8} {a['tool']}  ({a['guard']}: {a['reason']})")
if result.get("halted"):
    print(f"\nRun stopped: {result['halted']}")
