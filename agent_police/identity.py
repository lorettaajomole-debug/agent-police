"""Every agent gets its own identity, its own rules and its own kill switch.

    roster = AgentRoster(provider, broker)
    support = roster.enlist("support-bot", support_policy)
    sales = roster.enlist("sales-bot", sales_policy)

    roster.suspend(sales.agent_id, "Read data it shouldn't")   # only sales stops
    roster.stop_all("Incident")                                # everyone stops
"""
from dataclasses import dataclass

from .policy import KillSwitch


@dataclass(frozen=True)
class AgentIdentity:
    agent_id: str          # opaque, never reused; this is the `sub` in its grants
    nickname: str = ""     # for people to read; never used to decide access
    issuer: str = ""       # the platform that vouches for it


@dataclass
class _Member:
    identity: AgentIdentity
    policy: object
    kill_switch: KillSwitch


class AgentRoster:
    """Keeps track of every agent on the platform.

    provider:  the WorkloadIdentityProvider that gives out IDs and signs grants
    broker:    the TokenBroker that caches each agent's access tokens (optional)
    on_suspend: extra steps to run when an agent is suspended, e.g. asking the
                company's authorization server to revoke tokens it already issued:
                lambda identity, reason: auth_server.block_agent(identity.issuer, identity.agent_id, reason)
    """

    def __init__(self, provider, broker=None, on_suspend=()):
        self.provider = provider
        self.broker = broker
        self.on_suspend = list(on_suspend)
        self.everyone = KillSwitch()
        self._members = {}

    def enlist(self, nickname, policy):
        agent_id = self.provider.create_agent(nickname)
        identity = AgentIdentity(agent_id, nickname, self.provider.issuer)
        self._members[agent_id] = _Member(identity, policy, KillSwitch(parent=self.everyone))
        return identity

    def policy(self, agent_id):
        return self._members[agent_id].policy

    def kill_switch(self, agent_id):
        return self._members[agent_id].kill_switch

    def identities(self):
        return [m.identity for m in self._members.values()]

    def suspend(self, agent_id, reason="Suspended"):
        """Stop ONE agent everywhere, without touching the others.

        1. its kill switch trips, so its graph stops at the next step
        2. the platform stops signing grants for it, so it can't get new tokens
        3. its cached tokens are dropped
        4. on_suspend hooks run (for revoking tokens the other side already issued)
        """
        m = self._members[agent_id]
        m.kill_switch.trip(reason)
        self.provider.disable(agent_id, reason)
        if self.broker:
            self.broker.forget(agent_id)
        for hook in self.on_suspend:
            hook(m.identity, reason)

    def reinstate(self, agent_id):
        self._members[agent_id].kill_switch.reset()
        self.provider.enable(agent_id)

    def stop_all(self, reason="Kill switch activated"):
        self.everyone.trip(reason)
