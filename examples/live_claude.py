"""Live demo with a real model. Needs: pip install langchain-anthropic, and ANTHROPIC_API_KEY set.

    python examples/live_claude.py "Find supplier prices, then pay the vendor 500"

The tools are harmless stand-ins, so nothing real is searched, emailed or paid.
Set AGENT_POLICE_MODEL to choose the Claude model.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_anthropic import ChatAnthropic
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent_police import KillSwitch, Policy, build_policed_agent
from agent_police.demo_tools import ALL_TOOLS

task = " ".join(sys.argv[1:]) or "Look up supplier prices, email the summary to client@example.com, then pay the vendor 500."
model = ChatAnthropic(model=os.environ.get("AGENT_POLICE_MODEL", "claude-sonnet-5-5"), temperature=0)
policy = Policy.of(["web_search", "send_email", "transfer_money"], money=["transfer_money"])
app = build_policed_agent(model, ALL_TOOLS, policy, KillSwitch(), InMemorySaver())
cfg = {"configurable": {"thread_id": "live"}}

result = app.invoke({"messages": [("user", task)]}, cfg)
while result.get("__interrupt__"):
    ask = result["__interrupt__"][0].value
    ok = input(f"Agent wants {ask['tool']}({ask['args']}). Approve? [y/N] ").strip().lower() == "y"
    result = app.invoke(Command(resume={"approved": ok, "by": "you"}), cfg)

for a in result["audit"]:
    print(f"{a['verdict']:6} {a['tool']}: {a['reason']}")
print("\nAgent:", result["messages"][-1].content)
