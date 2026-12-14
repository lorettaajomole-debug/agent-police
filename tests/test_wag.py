"""The WAG pieces on their own: the platform's signer, the company's checks, the token cache."""
import jwt
import pytest

from agent_police import AccessDenied, AuthorizationServer, TokenBroker, WorkloadIdentityProvider
from agent_police.wag import JWT_BEARER, WAG_TYP

RS = "https://support.example.com"


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def setup():
    clock = Clock()
    wip = WorkloadIdentityProvider("https://agents.acme.example", grant_lifetime=60, clock=clock)
    asrv = AuthorizationServer("https://login.acme.example", token_lifetime=300, clock=clock)
    asrv.register_platform(wip.issuer, wip.jwks())
    agent = wip.create_agent("support-bot")
    asrv.allow(wip.issuer, agent, RS, "tickets:read tickets:write")
    return wip, asrv, agent, clock


def grant(wip, asrv, agent, scope=None):
    return wip.issue_grant(agent, asrv.issuer, scope)


def test_grant_names_one_agent_with_required_claims(setup):
    wip, asrv, agent, _ = setup
    g = grant(wip, asrv, agent)
    assert jwt.get_unverified_header(g)["typ"] == WAG_TYP
    c = jwt.decode(g, options={"verify_signature": False})
    assert {"iss", "sub", "aud", "exp", "iat", "jti"} <= set(c)
    assert (c["sub"], c["aud"], c["nickname"]) == (agent, asrv.issuer, "support-bot")
    assert c["exp"] - c["iat"] == 60


def test_each_agent_gets_its_own_id(setup):
    wip, *_ = setup
    assert wip.create_agent("a") != wip.create_agent("a")


def test_valid_grant_gets_a_token_limited_to_the_rules(setup):
    wip, asrv, agent, clock = setup
    tok = asrv.token(JWT_BEARER, grant(wip, asrv, agent), resource=RS, scope="tickets:read")
    assert tok.agent_id == agent and tok.scopes == {"tickets:read"} and tok.resource == RS
    assert tok.expires_at <= clock.now + 60 + 60   # never far beyond the grant
    assert asrv.introspect(tok.token, RS, "tickets:read").agent_id == agent


def test_server_rules_decide_not_the_agent(setup):
    wip, asrv, agent, _ = setup
    tok = asrv.token(JWT_BEARER, grant(wip, asrv, agent), resource=RS, scope="tickets:read tickets:delete")
    assert tok.scopes == {"tickets:read"}           # asked for more, got only what's allowed
    with pytest.raises(AccessDenied, match="invalid_scope"):
        asrv.token(JWT_BEARER, grant(wip, asrv, agent), resource="https://sales.example.com")


def test_untrusted_platform_is_refused(setup):
    _, asrv, _, clock = setup
    stranger = WorkloadIdentityProvider("https://evil.example", clock=clock)
    a = stranger.create_agent()
    with pytest.raises(AccessDenied, match="not a trusted platform"):
        asrv.token(JWT_BEARER, stranger.issue_grant(a, asrv.issuer), resource=RS)


def test_forged_signature_is_refused(setup):
    wip, asrv, agent, clock = setup
    impostor = WorkloadIdentityProvider(wip.issuer, clock=clock)   # same name, different key
    impostor._kid = wip._kid
    a = impostor.create_agent()
    with pytest.raises(AccessDenied, match="invalid_grant"):
        asrv.token(JWT_BEARER, impostor.issue_grant(a, asrv.issuer), resource=RS)


def test_wrong_type_wrong_audience_and_expired_are_refused(setup):
    wip, asrv, agent, clock = setup
    plain = jwt.encode({"iss": wip.issuer, "sub": agent, "aud": asrv.issuer, "iat": 0, "exp": 9e12, "jti": "x"},
                       wip._key, algorithm="ES256", headers={"kid": wip._kid})
    with pytest.raises(AccessDenied, match="typ"):
        asrv.token(JWT_BEARER, plain, resource=RS)
    with pytest.raises(AccessDenied, match="invalid_grant"):
        asrv.token(JWT_BEARER, wip.issue_grant(agent, "https://other-server.example"), resource=RS)
    old = grant(wip, asrv, agent)
    clock.now += 120
    with pytest.raises(AccessDenied, match="expired"):
        asrv.token(JWT_BEARER, old, resource=RS)


def test_a_grant_can_only_be_used_once(setup):
    wip, asrv, agent, _ = setup
    g = grant(wip, asrv, agent)
    asrv.token(JWT_BEARER, g, resource=RS)
    with pytest.raises(AccessDenied, match="already used"):
        asrv.token(JWT_BEARER, g, resource=RS)


def test_same_agent_id_from_another_platform_is_a_different_agent(setup):
    wip, asrv, agent, clock = setup
    other = WorkloadIdentityProvider("https://other-platform.example", clock=clock)
    asrv.register_platform(other.issuer, other.jwks())
    other._agents[agent] = ""                       # same sub, different issuer
    with pytest.raises(AccessDenied, match="invalid_scope"):
        asrv.token(JWT_BEARER, other.issue_grant(agent, asrv.issuer), resource=RS)


def test_disabled_agent_gets_no_new_grants_others_unaffected(setup):
    wip, asrv, agent, _ = setup
    other = wip.create_agent("sales-bot")
    wip.disable(agent, "compromised")
    with pytest.raises(AccessDenied, match="agent_disabled"):
        grant(wip, asrv, agent)
    assert grant(wip, asrv, other)


def test_blocking_an_agent_revokes_its_tokens_only(setup):
    wip, asrv, agent, _ = setup
    other = wip.create_agent("b")
    asrv.allow(wip.issuer, other, RS, "tickets:read")
    mine = asrv.token(JWT_BEARER, grant(wip, asrv, agent), resource=RS)
    theirs = asrv.token(JWT_BEARER, grant(wip, asrv, other), resource=RS)
    asrv.block_agent(wip.issuer, agent, "compromised")
    with pytest.raises(AccessDenied, match="invalid_token"):
        asrv.introspect(mine.token, RS, "tickets:read")
    with pytest.raises(AccessDenied, match="blocked"):
        asrv.token(JWT_BEARER, grant(wip, asrv, agent), resource=RS)
    assert asrv.introspect(theirs.token, RS, "tickets:read")


def test_broker_caches_until_near_expiry(setup):
    wip, asrv, agent, clock = setup
    b = TokenBroker(wip, asrv.token, audience=asrv.issuer)
    t1 = b.get(agent, RS, "tickets:read")
    assert b.get(agent, RS, "tickets:read") is t1
    clock.now = t1.expires_at - 5
    assert b.get(agent, RS, "tickets:read") is not t1
    b.forget(agent)
    assert not b._cache
