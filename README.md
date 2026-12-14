# Agent Police

A guard layer for AI agents, built in LangGraph. It sits between the model and its tools and checks every action the agent proposes before anything runs.

AI agents call tools on their own. Without limits, an agent can use a tool it was never meant to touch, move money nobody approved, or get stuck repeating the same call. Agent Police stops all three, and gives a person one switch that halts the agent completely.

## The four guards

Every proposed tool call passes these in order. The first guard that objects decides.

| Guard | What it does | Outcome |
|---|---|---|
| **Kill switch** | One control that halts the agent. It can be flipped from another thread at any time, including while the agent is waiting for an approval. | Run stops |
| **Allow-list** | Only tools that are explicitly approved can be called. | Call blocked; the agent is told why and can carry on |
| **Loop detector** | The same tool with the same arguments, 3 times in a row (configurable), counts as a loop. | Run stops |
| **Money needs a human** | Any tool marked as moving money pauses the graph until a person approves or denies it. Each call needs its own approval. | Runs only if approved |

Every decision is written to an audit log: which agent, which tool, which guard decided, and why.

## Every agent has its own identity (WAG)

When five agents share one API key, the systems they call can't tell them apart. You can't see which agent did what, and you can't block one without changing the key for all of them.

Agent Police now gives every agent its own identity, using the **Workload Authorization Grant** ([draft-carleton-workload-authz-grant](https://datatracker.ietf.org/doc/draft-carleton-workload-authz-grant/), an IETF Internet-Draft built on OAuth, not a final standard yet):

1. The company's login server is told **once** to trust our platform's signing keys.
2. Each agent gets its own ID that is never reused.
3. Before a tool touches another system, Agent Police asks the platform for a short-lived signed pass (a JWT) naming **this agent**, and swaps it for an access token at the company's login server.
4. The login server checks the pass and applies **its own** rules for that agent. The support agent might get tickets, the sales agent sales reports.
5. The token goes to the tool. The model never sees it.

Agent Police keeps the rules inside the agent. WAG lets the other system decide for itself. Both now know exactly which agent is asking.

### Stopping one agent, not all of them

```python
roster.suspend(sales.agent_id, "Read data it shouldn't")
```

This trips that agent's own kill switch, stops the platform signing passes for it, drops its cached tokens, and (through a hook) asks the company's server to revoke the tokens it already gave out. Every other agent keeps working. `roster.stop_all(...)` still stops everyone.

### The guards, in order

kill switch → allow-list → loop detector → **access check (WAG)** → money needs a human

The access check runs before the human step, so nobody is asked to approve something the other system would refuse anyway. It runs again just before the tool, in case access changed while the human was deciding.

## How it fits into LangGraph

```
agent ──tool calls──▶ police ──approved──▶ tools ──▶ agent
                        │
                        └──kill switch or loop──▶ END
```

- **police** is a graph node. Human approval uses LangGraph's `interrupt()`, so the run pauses with its state saved by a checkpointer and resumes with `Command(resume={"approved": True, "by": "Oyin"})`.
- Blocked calls go back to the model as error messages, so it can choose another approach without crashing.
- Loop detection reads the conversation history from state, so it gives the same answer when a paused run resumes.
- It works with any LangChain chat model that supports tool calling.

## Use it

```python
from langgraph.checkpoint.memory import InMemorySaver
from agent_police import Policy, KillSwitch, build_policed_agent

policy = Policy.of(
    allowed=["web_search", "send_email", "transfer_money"],
    money=["transfer_money"],
    loop_limit=3,
)
kill = KillSwitch()
app = build_policed_agent(model, tools, policy, kill, InMemorySaver())

result = app.invoke({"messages": [("user", "Pay this week's suppliers")]},
                    {"configurable": {"thread_id": "1"}})
# result["__interrupt__"] holds any action waiting for a human
# kill.trip("Owner pressed stop") halts the agent from anywhere
```

With identities and WAG:

```python
from agent_police import AgentRoster, AuthorizationServer, TokenBroker, WorkloadIdentityProvider

platform = WorkloadIdentityProvider("https://agents.acme.example")
company = AuthorizationServer("https://login.acme.example")   # stand-in for Okta, Ping, Auth0...
company.register_platform(platform.issuer, platform.jwks())    # one-time trust

broker = TokenBroker(platform, company.token, audience=company.issuer)
roster = AgentRoster(platform, broker, on_suspend=[
    lambda who, why: company.block_agent(who.issuer, who.agent_id, why)])

policy = Policy.of(["read_tickets"], protected={"read_tickets": ("https://support.example.com", "tickets:read")})
support = roster.enlist("support-bot", policy)
company.allow(platform.issuer, support.agent_id, "https://support.example.com", "tickets:read")

app = build_policed_agent(model, tools, policy, roster.kill_switch(support.agent_id),
                          InMemorySaver(), identity=support, broker=broker)
```

A protected tool reads its token from `config["configurable"]["access_token"]`.

## Run the demos

```
pip install -r requirements.txt
python examples/demo.py              # offline, no API key; you approve the transfer
python examples/wag_demo.py          # two agents, two identities; one is suspended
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

## Limits

- WAG is a draft. Names and rules may change before it becomes a standard.
- `AuthorizationServer` here is a small reference for demos and tests. In production the company's own login server does this job; `TokenBroker` only needs a function that posts to its token endpoint.
- Grants are bearer passes, as in the draft. Keep their lifetime short (60 seconds by default).
- The draft doesn't say how to revoke tokens already issued. Here that's an `on_suspend` hook you point at the company's server.

## Tests

```
python -m pytest
```

43 tests cover each guard on its own, the WAG checks, and the full graph, including:

- a blocked tool never runs, and the agent continues
- the third identical call is stopped, and the agent can take a new request afterwards
- a denied transfer never runs; two transfers need two separate approvals
- a kill switch flipped while an approval is pending wins over the approval
- the company's server refuses an agent that isn't allowed, and the tool never runs
- grants that are forged, expired, for the wrong server, of the wrong type or reused are refused
- the same agent ID from a different platform is treated as a different agent
- suspending one agent revokes its tokens and leaves the others working
- a suspended agent can't get access even if its own kill switch is bypassed

## Project layout

```
agent_police/
  policy.py      Policy (allow-list, money tools, loop limit, protected tools) and KillSwitch
  identity.py    AgentIdentity and AgentRoster: one ID, policy and kill switch per agent
  wag.py         Workload Authorization Grant: platform signer, reference login server, token broker
  guards.py      the four guards, as one pure function
  graph.py       the LangGraph agent with the police node
  scripted.py    a replayable model for tests and the offline demo
  demo_tools.py  harmless stand-in tools
examples/        offline and live demos
tests/           pytest suite
```

## Why I built it

AI agents are here to stay, so builders should help police them, not only complain about them.
