# Agent Police

A guard layer for AI agents, built in LangGraph. It sits between the model and its tools and checks every action the agent proposes before anything runs.

AI agents call tools on their own. Without limits, an agent can use a tool it was never meant to touch, move money nobody approved, or get stuck repeating itself. Agent Police stops all three, and gives a person one switch that halts the agent completely.

## The five guards

Every proposed tool call passes these in order. The first guard that objects decides.

| Guard | What it does | Outcome |
|---|---|---|
| **Kill switch** | One control that halts the agent. It can be flipped from another thread at any time, including while the agent is waiting for an approval. | Run stops |
| **Call limit** | At most 25 tool calls per user request (configurable). Catches agents that go round in circles without repeating the exact same call. | Run stops |
| **Allow-list** | Only tools that are explicitly approved can be called. | Call blocked; the agent is told why and can carry on |
| **Loop detector** | The same tool with the same arguments, 3 times in a row (configurable), counts as a loop. | Run stops |
| **Money needs a human** | Any tool marked as moving money pauses the graph until a person approves or denies it. Each call needs its own approval, and only `"approved": True` counts as yes. | Runs only if approved |

Every decision is written to an audit log: which tool, which guard decided, and why.

## How it fits into LangGraph

```
agent ──tool calls──▶ police ──approved──▶ tools ──▶ agent
                        │
                        └──kill switch, loop or call limit──▶ END
```

- **police** is a graph node. Human approval uses LangGraph's `interrupt()`, so the run pauses with its state saved by a checkpointer and resumes with `Command(resume={"approved": True, "by": "Oyin"})`.
- Blocked calls go back to the model as error messages, so it can choose another approach without crashing.
- Loop detection reads the conversation history from state, so it gives the same answer when a paused run resumes.
- Tools run one at a time. If a tool fails, the agent is told and the failure is logged. With a checkpointer, finished calls are saved as the run goes, so retrying doesn't run them again. A crash in the middle of a payment can still leave it unclear whether the money moved, so give payment tools an idempotency key.
- Works with `invoke()` and `ainvoke()`. Tools that are async-only need `ainvoke()`.
- It works with any LangChain chat model that supports tool calling.

## Use it

```python
from langgraph.checkpoint.memory import InMemorySaver
from agent_police import Policy, KillSwitch, build_policed_agent

policy = Policy.of(
    allowed=["web_search", "send_email", "transfer_money"],
    money=["transfer_money"],
    loop_limit=3,
    max_calls=25,
)
kill = KillSwitch()
app = build_policed_agent(model, tools, policy, kill, InMemorySaver())

result = app.invoke({"messages": [("user", "Pay this week's suppliers")]},
                    {"configurable": {"thread_id": "1"}})
# result["__interrupt__"] holds any action waiting for a human
# kill.trip("Owner pressed stop") halts the agent from anywhere
```

## Run the demos

```
pip install -r requirements.txt
python examples/demo.py              # offline, no API key; you approve the transfer
python examples/live_claude.py       # a real Claude model (needs ANTHROPIC_API_KEY)
```

The demo tools are harmless stand-ins: nothing is really searched, emailed, paid or deleted.

Offline demo output:

```
Audit log
  1. ALLOWED  web_search  (all: Passed every guard)
  2. ALLOWED  send_email  (all: Passed every guard)
  3. BLOCKED  drop_database  (allow_list: 'drop_database' is not on the allow-list)
  4. ALLOWED  transfer_money  (money_approval: Approved by you)
  5. ALLOWED  web_search  (all: Passed every guard)
  6. ALLOWED  web_search  (all: Passed every guard)
  7. STOPPED  web_search  (loop_detector: 'web_search' called 3 times in a row with the same arguments)
```

## Tests

```
python -m pytest
```

40 tests cover each guard on its own and the full graph, including:

- a blocked tool never runs, and the agent continues
- the third identical call is stopped, and the agent can take a new request afterwards
- a denied transfer never runs; two transfers need two separate approvals
- a kill switch flipped while an approval is pending wins over the approval

## Project layout

```
agent_police/
  policy.py      Policy (allow-list, money tools, limits) and KillSwitch
  guards.py      the five guards, as one pure function
  graph.py       the LangGraph agent with the police node
  scripted.py    a replayable model for tests and the offline demo
  demo_tools.py  harmless stand-in tools
examples/        offline and live demos
tests/           pytest suite
```

## Why I built it

AI agents are here to stay, so builders should help police them, not only complain about them.
