"""A LangGraph agent with Agent Police between the model and its tools.

    agent --(tool calls)--> police --(approved)--> tools --> agent
                              |
                              +--(kill switch / loop)--> END

Money actions pause the graph with `interrupt()` until a person resumes it
with Command(resume={"approved": True|False, "by": "<name>"}).
"""
import operator
from typing import Annotated

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt

from .guards import ALLOW, BLOCK, HALT, NEEDS_HUMAN, call_key, check_call


class PoliceState(MessagesState):
    audit: Annotated[list, operator.add]   # every decision, in order
    approved: list                         # tool calls cleared for the tools node
    halted: str                            # why the run was stopped, if it was


def _previous_keys(messages):
    keys = []
    for m in messages:
        if isinstance(m, AIMessage):
            keys += [call_key(c["name"], c["args"]) for c in m.tool_calls]
    return keys


def build_policed_agent(model, tools, policy, kill_switch, checkpointer=None):
    tools_by_name = {t.name: t for t in tools}
    bound = model.bind_tools(tools)

    def agent(state):
        if kill_switch.tripped:
            return {"halted": kill_switch.reason or "Kill switch activated",
                    "audit": [{"tool": None, "guard": "kill_switch", "verdict": HALT, "reason": kill_switch.reason}]}
        return {"messages": [bound.invoke(state["messages"])], "halted": ""}

    def police(state):
        last = state["messages"][-1]
        history = _previous_keys(state["messages"][:-1])
        replies, approved, audit = [], [], []

        for call in last.tool_calls:
            d = check_call(call["name"], call["args"], policy, kill_switch, history)
            history.append(call_key(call["name"], call["args"]))
            entry = {"tool": call["name"], "args": call["args"], "guard": d.guard, "verdict": d.verdict, "reason": d.reason}

            if d.verdict == NEEDS_HUMAN:
                answer = interrupt({"tool": call["name"], "args": call["args"], "reason": d.reason})
                ok = bool(isinstance(answer, dict) and answer.get("approved"))
                who = answer.get("by", "a human") if isinstance(answer, dict) else "a human"
                entry.update(verdict=ALLOW if ok else BLOCK, reason=f"{'Approved' if ok else 'Denied'} by {who}")

            audit.append(entry)
            if entry["verdict"] == ALLOW:
                approved.append(call)
            elif entry["verdict"] == BLOCK:
                replies.append(ToolMessage(f"BLOCKED by Agent Police: {entry['reason']}", tool_call_id=call["id"], status="error"))
            else:  # HALT: stop the whole run, answer every outstanding call so the history stays valid
                done = {r.tool_call_id for r in replies} | {c["id"] for c in approved}
                replies += [ToolMessage(f"HALTED by Agent Police: {d.reason}", tool_call_id=c["id"], status="error")
                            for c in last.tool_calls if c["id"] not in done]
                return {"messages": replies, "approved": [], "audit": audit, "halted": d.reason}

        return {"messages": replies, "approved": approved, "audit": audit}

    def run_tools(state):
        out, audit = [], []
        for call in state["approved"]:
            if kill_switch.tripped:  # flipped while waiting: nothing more runs
                out.append(ToolMessage(f"HALTED by Agent Police: {kill_switch.reason}", tool_call_id=call["id"], status="error"))
                audit.append({"tool": call["name"], "args": call["args"], "guard": "kill_switch", "verdict": HALT, "reason": kill_switch.reason})
                continue
            result = tools_by_name[call["name"]].invoke(call["args"])
            out.append(ToolMessage(str(result), tool_call_id=call["id"]))
        update = {"messages": out, "approved": [], "audit": audit}
        if kill_switch.tripped:
            update["halted"] = kill_switch.reason or "Kill switch activated"
        return update

    def after_agent(state):
        if state.get("halted"):
            return END
        last = state["messages"][-1]
        return "police" if isinstance(last, AIMessage) and last.tool_calls else END

    def after_police(state):
        return END if state.get("halted") else "tools"

    def after_tools(state):
        return END if state.get("halted") else "agent"

    g = StateGraph(PoliceState)
    g.add_node("agent", agent)
    g.add_node("police", police)
    g.add_node("tools", run_tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["police", END])
    g.add_conditional_edges("police", after_police, ["tools", END])
    g.add_conditional_edges("tools", after_tools, ["agent", END])
    return g.compile(checkpointer=checkpointer)
