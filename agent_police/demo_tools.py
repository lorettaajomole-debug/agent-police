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


# ---- tools that reach another company system, each needing the agent's own access token

SUPPORT = "https://support.example.com"
SALES = "https://sales.example.com"


def protected_tools(auth_server):
    """Stand-in tools whose 'company systems' check the token with `auth_server`."""
    from langchain_core.runnables import RunnableConfig

    def _token(config, resource, scope):
        token = (config or {}).get("configurable", {}).get("access_token")
        return auth_server.introspect(token, resource, scope)

    @tool
    def read_tickets(customer: str, config: RunnableConfig) -> str:
        """Read a customer's support tickets."""
        t = _token(config, SUPPORT, "tickets:read")
        ACTIONS.append(("read_tickets", customer, t.agent_id))
        return f"2 open tickets for {customer}"

    @tool
    def read_sales_report(quarter: str, config: RunnableConfig) -> str:
        """Read the sales report for a quarter."""
        t = _token(config, SALES, "reports:read")
        ACTIONS.append(("read_sales_report", quarter, t.agent_id))
        return f"{quarter} revenue up 12%"

    return [read_tickets, read_sales_report]
