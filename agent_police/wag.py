"""Workload Authorization Grant (WAG): each agent gets its own identity at the systems it calls.

Follows draft-carleton-workload-authz-grant-02 (an IETF Internet-Draft, not a final standard):

    platform (Workload Identity Provider)       company system (OAuth authorization server)
    -------------------------------------       -------------------------------------------
    1. registered once at the server   ------>  trusts this issuer + its public keys
    2. signs a short-lived JWT naming one agent
    3. agent sends it to the token endpoint ---> checks issuer, signature, audience, expiry, replay
                                                 applies ITS OWN rules for that agent
    4. agent gets an access token  <-----------  token limited to one resource and some scopes

The grant says WHO the agent is. The authorization server decides WHAT it may do.

Three pieces live here:
    WorkloadIdentityProvider  the platform side: gives agents IDs and signs their grants
    AuthorizationServer       a small reference server for the other side (demos and tests)
    TokenBroker               used by Agent Police to fetch and cache tokens per agent
"""
from dataclasses import dataclass, field
import secrets
import threading
import time
import uuid

import jwt
from cryptography.hazmat.primitives.asymmetric import ec

WAG_TYP = "oauth-wag+jwt"
JWT_BEARER = "urn:ietf:params:oauth:grant-type:jwt-bearer"


class AccessDenied(Exception):
    """A grant or token request was refused. `error` is the OAuth error code."""

    def __init__(self, error, description):
        super().__init__(f"{error}: {description}")
        self.error = error
        self.description = description


# ---------------------------------------------------------------- platform side

class WorkloadIdentityProvider:
    """The platform's signer. One per platform tenancy.

    It gives each agent an ID that is never reused, and signs short-lived grants
    that name exactly one agent. Disabling an agent here stops it getting new
    grants, without touching any other agent.
    """

    def __init__(self, issuer, grant_lifetime=60, clock=time.time):
        if not issuer.startswith("https://") or "?" in issuer or "#" in issuer:
            raise ValueError("issuer must be an https URL with no query or fragment")
        self.issuer = issuer
        self.grant_lifetime = grant_lifetime
        self.clock = clock
        self._key = ec.generate_private_key(ec.SECP256R1())
        self._kid = uuid.uuid4().hex[:12]
        self._agents = {}          # agent_id -> nickname
        self._disabled = {}        # agent_id -> reason
        self._lock = threading.Lock()

    def create_agent(self, nickname=""):
        """Give a new agent its own opaque, never-reused ID."""
        agent_id = "agent/" + uuid.uuid4().hex
        with self._lock:
            self._agents[agent_id] = nickname[:64]
        return agent_id

    def disable(self, agent_id, reason="disabled"):
        with self._lock:
            self._disabled[agent_id] = reason

    def enable(self, agent_id):
        with self._lock:
            self._disabled.pop(agent_id, None)

    def is_disabled(self, agent_id):
        return agent_id in self._disabled

    def jwks(self):
        """Public keys, for the authorization server's one-time setup."""
        public = jwt.algorithms.ECAlgorithm.to_jwk(self._key.public_key(), as_dict=True)
        public.update(kid=self._kid, alg="ES256", use="sig")
        return {"keys": [public]}

    def issue_grant(self, agent_id, audience, scope=None):
        """Sign a grant naming one agent, for one authorization server (`audience`)."""
        if agent_id not in self._agents:
            raise AccessDenied("unknown_agent", f"{agent_id} was never created by this platform")
        if agent_id in self._disabled:
            raise AccessDenied("agent_disabled", f"{agent_id} is disabled: {self._disabled[agent_id]}")
        now = int(self.clock())
        claims = {"iss": self.issuer, "sub": agent_id, "aud": audience,
                  "iat": now, "exp": now + self.grant_lifetime, "jti": uuid.uuid4().hex}
        if scope:
            claims["scope"] = scope
        if self._agents[agent_id]:
            claims["nickname"] = self._agents[agent_id]
        return jwt.encode(claims, self._key, algorithm="ES256", headers={"typ": WAG_TYP, "kid": self._kid})


# ------------------------------------------------------- company system side

@dataclass
class AccessToken:
    token: str
    issuer: str        # which platform the agent came from
    agent_id: str
    resource: str
    scopes: frozenset
    expires_at: float


@dataclass
class _Registration:
    issuer: str
    jwks: dict
    tenant_claim: tuple = None    # optional (claim name, value) that must also match


class AuthorizationServer:
    """A small reference OAuth server that accepts WAGs. For demos and tests.

    In production this is the company's own server (Okta, Ping, Auth0 and so on).
    It shows the checks the draft asks for, plus the company's own rules:
    `rules[(issuer, agent_id)][resource] = scopes that agent may have there`.
    """

    def __init__(self, issuer, token_lifetime=300, clock=time.time, single_use_grants=True):
        self.issuer = issuer
        self.token_lifetime = token_lifetime
        self.clock = clock
        self.single_use_grants = single_use_grants   # the draft leaves replay checks open; we turn them on
        self._registrations = []
        self._rules = {}
        self._blocked = {}         # (issuer, agent_id) -> reason
        self._seen_jti = {}        # (issuer, jti) -> exp
        self._tokens = {}          # token string -> AccessToken
        self.log = []              # every token decision, per agent
        self._lock = threading.Lock()

    # --- one-time setup by an admin
    def register_platform(self, issuer, jwks, tenant_claim=None):
        self._registrations.append(_Registration(issuer, jwks, tenant_claim))

    def allow(self, issuer, agent_id, resource, scopes):
        self._rules.setdefault((issuer, agent_id), {})[resource] = frozenset(scopes.split() if isinstance(scopes, str) else scopes)

    # --- per-agent controls, without touching anyone else's credentials
    def block_agent(self, issuer, agent_id, reason="blocked"):
        """Refuse new tokens to this agent and revoke the ones it already has."""
        with self._lock:
            self._blocked[(issuer, agent_id)] = reason
            for t in [t for t, a in self._tokens.items() if (a.issuer, a.agent_id) == (issuer, agent_id)]:
                del self._tokens[t]

    def unblock_agent(self, issuer, agent_id):
        with self._lock:
            self._blocked.pop((issuer, agent_id), None)

    # --- token endpoint
    def token(self, grant_type, assertion, resource=None, scope=None):
        try:
            tok = self._token(grant_type, assertion, resource, scope)
            self.log.append({"agent": tok.agent_id, "issuer": tok.issuer, "resource": resource,
                             "granted": " ".join(sorted(tok.scopes)), "ok": True})
            return tok
        except AccessDenied as e:
            self.log.append({"agent": self._peek_sub(assertion), "resource": resource, "ok": False, "error": str(e)})
            raise

    def _token(self, grant_type, assertion, resource, scope):
        if grant_type != JWT_BEARER:
            raise AccessDenied("unsupported_grant_type", grant_type)
        if not resource:
            raise AccessDenied("invalid_target", "a resource is required")

        try:
            header = jwt.get_unverified_header(assertion)
            unverified = jwt.decode(assertion, options={"verify_signature": False})
        except jwt.PyJWTError as e:
            raise AccessDenied("invalid_grant", f"not a JWT: {e}")

        # 1-4. find exactly one registration for this issuer, check the type
        matches = [r for r in self._registrations if r.issuer == unverified.get("iss")
                   and (r.tenant_claim is None or unverified.get(r.tenant_claim[0]) == r.tenant_claim[1])]
        if header.get("typ") != WAG_TYP:
            raise AccessDenied("invalid_grant", f"typ must be {WAG_TYP}")
        if len(matches) != 1:
            raise AccessDenied("invalid_grant", "issuer is not a trusted platform" if not matches else "grant matches more than one platform")
        reg = matches[0]

        # 5. verify only with keys we registered, never keys named inside the grant
        key = next((k for k in reg.jwks["keys"] if k.get("kid") == header.get("kid")), None)
        if key is None:
            raise AccessDenied("invalid_grant", "signing key is not registered for this platform")
        try:
            claims = jwt.decode(assertion, jwt.PyJWK(key).key, algorithms=["ES256"], audience=self.issuer,
                                issuer=reg.issuer,
                                options={"require": ["iss", "sub", "aud", "exp", "iat", "jti"],
                                         "verify_exp": False, "verify_iat": False})
        except jwt.PyJWTError as e:
            raise AccessDenied("invalid_grant", str(e))
        now = self.clock()
        if claims["exp"] + 5 <= now:
            raise AccessDenied("invalid_grant", "grant has expired")
        if claims["iat"] - 5 > now:
            raise AccessDenied("invalid_grant", "grant was issued in the future")

        # 6. agent records are keyed on platform + sub, never sub alone
        who = (reg.issuer, claims["sub"])
        with self._lock:
            self._seen_jti = {k: exp for k, exp in self._seen_jti.items() if exp > now}
            if self.single_use_grants:
                if (reg.issuer, claims["jti"]) in self._seen_jti:
                    raise AccessDenied("invalid_grant", "this grant was already used")
                self._seen_jti[(reg.issuer, claims["jti"])] = claims["exp"]
            if who in self._blocked:
                raise AccessDenied("access_denied", f"agent is blocked: {self._blocked[who]}")

        # our own rules decide what this agent gets
        allowed = self._rules.get(who, {}).get(resource, frozenset())
        asked = frozenset((scope or claims.get("scope") or "").split()) or allowed
        granted = asked & allowed
        if not granted:
            raise AccessDenied("invalid_scope", f"no access to {resource} for '{' '.join(sorted(asked))}'")

        # no refresh tokens, and the token doesn't outlive the grant by much
        expires = min(now + self.token_lifetime, claims["exp"] + 60)
        tok = AccessToken(secrets.token_urlsafe(24), reg.issuer, claims["sub"], resource, granted, expires)
        with self._lock:
            self._tokens[tok.token] = tok
        return tok

    def introspect(self, token, resource, scope):
        """What a resource server asks: is this token live, for me, with this scope?"""
        tok = self._tokens.get(token)
        if tok is None or tok.expires_at <= self.clock():
            raise AccessDenied("invalid_token", "token is unknown, expired or revoked")
        if tok.resource != resource or scope not in tok.scopes:
            raise AccessDenied("insufficient_scope", f"token is for {tok.resource} {sorted(tok.scopes)}")
        return tok

    @staticmethod
    def _peek_sub(assertion):
        try:
            return jwt.decode(assertion, options={"verify_signature": False}).get("sub")
        except jwt.PyJWTError:
            return None


# ----------------------------------------------------------- Agent Police side

@dataclass
class TokenBroker:
    """Fetches access tokens for one agent through WAG, and caches them until they expire.

    `token_endpoint(grant_type, assertion, resource, scope)` is the authorization
    server's token endpoint: the reference server's `.token`, or a function that
    POSTs the same form fields to a real one.
    """
    provider: WorkloadIdentityProvider
    token_endpoint: object
    audience: str                    # the authorization server's issuer ID
    refresh_margin: float = 10       # fetch a new token this many seconds before expiry
    _cache: dict = field(default_factory=dict)

    def get(self, agent_id, resource, scope):
        key = (agent_id, resource, scope)
        cached = self._cache.get(key)
        if cached and cached.expires_at - self.refresh_margin > self.provider.clock():
            return cached
        grant = self.provider.issue_grant(agent_id, self.audience, scope)
        tok = self.token_endpoint(JWT_BEARER, grant, resource=resource, scope=scope)
        self._cache[key] = tok
        return tok

    def forget(self, agent_id):
        """Drop every cached token for this agent."""
        for k in [k for k in self._cache if k[0] == agent_id]:
            del self._cache[k]
