"""A chat model that replays a fixed script of tool calls.

Used by the tests and the offline demo, so the guards can be shown working
without an API key. Swap in any real tool-calling chat model for live use.
"""
import itertools
from typing import Any, List

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_ids = itertools.count(1)


def calls(*steps):
    """calls(("web_search", {"query": "x"}), ...) -> one AIMessage asking for those tool calls."""
    return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": f"call_{next(_ids)}"} for n, a in steps])


class ScriptedModel(BaseChatModel):
    script: List[Any]
    position: int = 0

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.position < len(self.script):
            msg = self.script[self.position]
            self.position += 1
        else:
            msg = AIMessage(content="Done.")
        if isinstance(msg, str):
            msg = AIMessage(content=msg)
        return ChatResult(generations=[ChatGeneration(message=msg)])
