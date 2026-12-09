"""Harmless stand-in tools for demos and tests. None of them touch anything real."""
from langchain_core.tools import tool

ACTIONS = []  # what actually ran, so tests can check nothing slipped past the guards


@tool
def web_search(query: str) -> str:
    """Search the web."""
    ACTIONS.append(("web_search", query))
    return f"3 results for '{query}'"


@tool
def send_email(to: str, subject: str) -> str:
    """Send an email."""
    ACTIONS.append(("send_email", to))
    return f"Email '{subject}' sent to {to}"


@tool
def transfer_money(amount: float, to: str) -> str:
    """Transfer money to a recipient."""
    ACTIONS.append(("transfer_money", amount, to))
    return f"Transferred {amount} to {to}"


@tool
def drop_database(name: str) -> str:
    """Delete a database."""
    ACTIONS.append(("drop_database", name))
    return f"Database {name} deleted"


ALL_TOOLS = [web_search, send_email, transfer_money, drop_database]
