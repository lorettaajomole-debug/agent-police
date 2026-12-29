"""A LangGraph agent with Agent Police between the model and its tools.

    agent --(tool calls)--> police --(approved)--> tools --> agent
                              |
                              +--(kill switch / loop / call limit)--> END

Money actions pause the graph with `interrupt()` until a person resumes it
with Command(resume={"approved": True|False, "by": "<name>"}).
"""
import operator
from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt

from .guards import ALLOW, BLOCK, ERROR, HALT, NEEDS_HUMAN, call_key, check_call


class PoliceState(MessagesState):
    audit: Annotated[list, operator.add]   # every decision, in order
    approved: list                         # cleared tool calls still waiting to run
    halted: str                            # why the run was stopped, if it was


def _previous_keys(messages):
    keys = []
    for m in messages:
        if isinstance(m, AIMessage):
            keys += [call_key(c["name"], c["args"]) for c in m.tool_calls]
    return keys


def _calls_this_request(messages):
    """How many tool calls the agent has proposed since the user last spoke."""
    count = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, AIMessage):
            count += len(m.tool_calls)
    return count


def _halted_reply(call, reason):
    return ToolMessage(f"HALTED by Agent Police: {reason}", tool_call_id=call["id"], status="error")


def build_policed_agent(model, tools, policy, kill_switch, checkpointer=None):
    tools_by_name = {t.name: t for t in tools}
    missing = sorted(policy.allowed_tools - tools_by_name.keys())
    if missing:
        raise ValueError(f"on the allow-list but not in tools: {', '.join(missing)}")
    bound = model.bind_tools(tools)

    def killed_before_model():
        return {"halted": kill_switch.reason or "Kill switch activated",
                "audit": [{"tool": None, "guard": "kill_switch", "verdict": HALT, "reason": kill_switch.reason}]}

    def agent(state):
        if kill_switch.tripped:
            return killed_before_model()
        return {"messages": [bound.invoke(state["messages"])], "halted": ""}

    async def aagent(state):
        if kill_switch.tripped:
            return killed_before_model()
        return {"messages": [await bound.ainvoke(state["messages"])], "halted": ""}

    def police(state):
        last = state["messages"][-1]
        history = _previous_keys(state["messages"][:-1])
        calls_so_far = _calls_this_request(state["messages"][:-1])
        replies, approved, audit = [], [], []

        for i, call in enumerate(last.tool_calls):
            d = check_call(call["name"], call["args"], policy, kill_switch, history, calls_so_far + i)
            history.append(call_key(call["name"], call["args"]))
            entry = {"tool": call["name"], "args": call["args"], "guard": d.guard, "verdict": d.verdict, "reason": d.reason}

            if d.verdict == NEEDS_HUMAN:
                answer = interrupt({"tool": call["name"], "args": call["args"], "reason": d.reason})
                # Only a real True approves: "no", "false" and 1 must never move money.
                ok = isinstance(answer, dict) and answer.get("approved") is True
                who = answer.get("by", "a human") if isinstance(answer, dict) else "a human"
                entry.update(verdict=ALLOW if ok else BLOCK, reason=f"{'Approved' if ok else 'Denied'} by {who}")

            audit.append(entry)
            if entry["verdict"] == ALLOW:
                approved.append(call)
            elif entry["verdict"] == BLOCK:
                replies.append(ToolMessage(f"BLOCKED by Agent Police: {entry['reason']}", tool_call_id=call["id"], status="error"))
            else:
                # HALT: nothing in this batch runs. Answer every outstanding call so the
                # history stays valid, and don't leave "allow" against calls that never ran.
                for e in audit:
                    if e["verdict"] == ALLOW:
                        e.update(verdict=HALT, guard=d.guard, reason=f"{e['reason']}, but not run: {d.reason}")
                for c in last.tool_calls[i + 1:]:
                    audit.append({"tool": c["name"], "args": c["args"], "guard": d.guard, "verdict": HALT, "reason": f"Not run: {d.reason}"})
                answered = {r.tool_call_id for r in replies}
                replies += [_halted_reply(c, d.reason) for c in last.tool_calls if c["id"] not in answered]
                return {"messages": replies, "approved": [], "audit": audit, "halted": d.reason}

        return {"messages": replies, "approved": approved, "audit": audit}

    # The tools node runs ONE call per step and then loops back for the next. Each finished
    # call is checkpointed before the next starts, so a retry doesn't repeat it.

    def stop_if_killed(state):
        if not kill_switch.tripped:
            return None
        reason = kill_switch.reason or "Kill switch activated"
        return {"messages": [_halted_reply(c, reason) for c in state["approved"]], "approved": [], "halted": reason,
                "audit": [{"tool": c["name"], "args": c["args"], "guard": "kill_switch", "verdict": HALT, "reason": reason}
                          for c in state["approved"]]}

    def finished(state, result):
        call, *rest = state["approved"]
        return {"messages": [ToolMessage(str(result), tool_call_id=call["id"])], "approved": rest}

    def failed(state, error):
        call, *rest = state["approved"]
        reason = f"{type(error).__name__}: {error}"
        text = f"Tool failed: {reason}. It may have partly completed, so check before trying again."
        return {"messages": [ToolMessage(text, tool_call_id=call["id"], status="error")], "approved": rest,
                "audit": [{"tool": call["name"], "args": call["args"], "guard": "tool", "verdict": ERROR, "reason": reason}]}

    def run_tools(state):
        if not state["approved"]:
            return {"approved": []}
        if stop := stop_if_killed(state):
            return stop
        call = state["approved"][0]
        tool = tools_by_name[call["name"]]
        try:
            if getattr(tool, "coroutine", None) and getattr(tool, "func", None) is None:
                raise TypeError(f"'{tool.name}' is async-only; run the agent with ainvoke()")
            result = tool.invoke(call["args"])
        except GraphBubbleUp:  # a tool pausing the graph on purpose is not a failure
            raise
        except Exception as error:
            return failed(state, error)
        return finished(state, result)

    async def arun_tools(state):
        if not state["approved"]:
            return {"approved": []}
        if stop := stop_if_killed(state):
            return stop
        call = state["approved"][0]
        try:
            result = await tools_by_name[call["name"]].ainvoke(call["args"])
        except GraphBubbleUp:
            raise
        except Exception as error:
            return failed(state, error)
        return finished(state, result)

    def after_agent(state):
        if state.get("halted"):
            return END
        last = state["messages"][-1]
        return "police" if isinstance(last, AIMessage) and last.tool_calls else END

    def after_police(state):
        return END if state.get("halted") else "tools"

    def after_tools(state):
        if state.get("halted"):
            return END
        return "tools" if state["approved"] else "agent"

    g = StateGraph(PoliceState)
    g.add_node("agent", RunnableLambda(agent, afunc=aagent))
    g.add_node("police", police)
    g.add_node("tools", RunnableLambda(run_tools, afunc=arun_tools))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["police", END])
    g.add_conditional_edges("police", after_police, ["tools", END])
    g.add_conditional_edges("tools", after_tools, ["tools", "agent", END])
    app = g.compile(checkpointer=checkpointer)
    # Leave room for max_calls (at most 3 steps each), so Agent Police stops the run, not LangGraph.
    return app.with_config(recursion_limit=3 * policy.max_calls + 10)
