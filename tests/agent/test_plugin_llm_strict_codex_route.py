"""Offline PluginLlm -> host dispatcher -> Codex Responses adapter -> real SDK/httpx/httpcore -> fake TCP.

One qualified subscription route only: ``openai-codex`` / ``gpt-6.2-astra`` / reasoning effort
``high``. The credential is a synthetic OAuth JWT in a temp profile's auth.json; no provider,
real credential, pool, refresh or off-machine socket is touched. HTTP clients are built by the
real constructors; only httpcore's TCP connect is replaced by an in-memory HTTP/1.1 peer, and
any real socket connect off loopback fails the test.
"""

import asyncio
import base64
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpcore
import httpx
import openai
import pytest

from agent import auxiliary_client as ac
from agent.process_bootstrap import close_shared_transports
from tests.waiting import async_wait_until
from agent.plugin_llm import PluginLlm, PluginLlmTrustError, _TrustPolicy
import hermes_yaml as yaml


PROVIDER, MODEL, EFFORT = "openai-codex", "gpt-6.2-astra", "high"
CODEX_RESPONSES_URL = "https://chatgpt.com/backend-api/codex/responses"
MESSAGES = [{"role": "system", "content": "synthetic writer system"},
            {"role": "user", "content": "synthetic writer input"}]
REPLY = "synthetic codex reply"


def _jwt(exp_offset=3600, account="acct-synthetic-writer"):
    def part(obj):
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()
    payload = {"exp": int(time.time()) + exp_offset, "https://api.openai.com/auth": {"chatgpt_account_id": account}}
    return f"{part({'alg': 'none'})}.{part(payload)}.synthetic-signature"


# Records reads of the fixture's auth.json (the actual read, whichever primitive performs it).
_WATCHED_AUTH: dict = {}


def _audit(event, args):
    if event == "open" and _WATCHED_AUTH and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        sink = _WATCHED_AUTH.get(path)
        if sink is not None:
            sink.append("auth_read" if args[1] in (None, "r", "rb") else f"auth_open:{args[1]}")


sys.addaudithook(_audit)


def write_auth(rig, data):
    """Fixture setup write, not observed as product activity."""
    paused = dict(_WATCHED_AUTH)
    _WATCHED_AUTH.clear()
    try:
        rig.auth_file.write_bytes(data)
    finally:
        _WATCHED_AUTH.update(paused)
    rig.auth_bytes = data


def snapshot(directory):
    """Every path under ``directory`` with its bytes (None for directories); not an auth read."""
    paused = dict(_WATCHED_AUTH)
    _WATCHED_AUTH.clear()
    try:
        return {p.relative_to(directory).as_posix(): (p.read_bytes() if p.is_file() else None)
                for p in sorted(directory.rglob("*"))}
    finally:
        _WATCHED_AUTH.update(paused)


class _FakePeer:
    """In-memory HTTP/1.1 peer behind httpcore's real connection/TLS-wrapper/h11 stack."""

    def __init__(self, state):
        self.state = state

    def response(self, request):
        state = self.state
        state.requests.append(request)
        if request.url.host in {"api.deepseek.com", "api.nvidia.com"}:
            body = json.loads(request.content)
            return 200, "application/json", json.dumps({
                "id": "fallback", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "synthetic fallback output"}}]}).encode()
        if state.gate is not None:
            state.gate_reached.set()
            state.gate.wait(30)
        if state.status == "timeout":
            return "timeout"
        if state.status == "malformed":
            return 200, "text/event-stream", b"data: {not-json\n\ndata: [DONE]\n\n"
        if state.status == "bare400":
            return 400, "application/json", b'{"detail": "Bad Request"}'
        if state.status != 200:
            return state.status, "application/json", b'{"error": {"message": "synthetic quota/auth failure"}}'
        events = "".join(f"data: {json.dumps(event)}\n\n" for event in _completed(json.loads(request.content)["model"]))
        return 200, "text/event-stream", (events + "data: [DONE]\n\n").encode()


class _FakeTcp(httpcore.NetworkStream):
    def __init__(self, peer, host, port):
        self.peer, self.host, self.port = peer, host, port
        self.inbox = self.outbox = b""
        self.server_name = None
        self.timed_out = False

    def write(self, buffer, timeout=None):
        self.inbox += buffer
        head, sep, rest = self.inbox.partition(b"\r\n\r\n")
        if not sep:
            return
        lines = head.split(b"\r\n")
        method, target, _ = lines[0].split(b" ", 2)
        headers = httpx.Headers([tuple(part.strip() for part in line.split(b":", 1)) for line in lines[1:]])
        length = int(headers.get("content-length", "0"))
        if len(rest) < length:
            return
        body, self.inbox = rest[:length], rest[length:]
        wire_body = body
        if headers.get("content-encoding") == "zstd":
            from compression import zstd
            body = zstd.decompress(body)
        scheme = "https" if self.server_name else "http"
        request = SimpleNamespace(method=method.decode(), url=httpx.URL(f"{scheme}://{self.host}{target.decode()}"),
                                  headers=headers, content=body, wire_body=wire_body, tls=self.server_name)
        answer = self.peer.response(request)
        if answer == "timeout":
            self.timed_out = True
            return
        status, content_type, payload = answer
        self.outbox += (f"HTTP/1.1 {status} Synthetic\r\nContent-Type: {content_type}\r\n"
                        f"Content-Length: {len(payload)}\r\n\r\n").encode() + payload

    def read(self, max_bytes, timeout=None):
        if self.timed_out:
            raise httpcore.ReadTimeout("synthetic timeout")
        chunk, self.outbox = self.outbox[:max_bytes], self.outbox[max_bytes:]
        return chunk

    def close(self):
        pass

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        self.server_name = server_hostname
        return self

    def get_extra_info(self, info):
        return None


class _AsyncFakeTcp(httpcore.AsyncNetworkStream):
    def __init__(self, tcp):
        self.tcp = tcp

    async def write(self, buffer, timeout=None):
        self.tcp.write(buffer, timeout)

    async def read(self, max_bytes, timeout=None):
        return self.tcp.read(max_bytes, timeout)

    async def aclose(self):
        pass

    async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        self.tcp.start_tls(ssl_context, server_hostname)
        return self

    def get_extra_info(self, info):
        return None


def _completed(model):
    item = {"type": "message", "id": "msg_synthetic", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": REPLY, "annotations": []}]}
    response = {"id": "resp_synthetic", "object": "response", "created_at": 0, "status": "completed",
                "model": model, "output": [item]}
    return [{"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.completed", "response": response}]


@pytest.fixture
def rig(tmp_path, monkeypatch):
    from agent import credential_pool
    from hermes_cli import auth, auth_codex

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_CODEX_BASE_URL", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config = {
        # The main route and fallback chain are deliberately usable: strict must never select them.
        "model": {"provider": "deepseek", "default": "synthetic-backup"},
        "fallback_providers": [{"provider": "deepseek", "model": "synthetic-backup"}],
        "plugins": {"entries": {"writer": {"llm": {
            "allow_provider_override": True, "allowed_providers": [PROVIDER, "deepseek"],
            "allow_model_override": True, "allowed_models": [MODEL, "synthetic-writer"],
        }}}},
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    token = _jwt()
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps({"version": auth.AUTH_STORE_VERSION, "providers": {PROVIDER: {
        "tokens": {"access_token": token, "refresh_token": "synthetic-refresh"},
        "last_refresh": "2026-11-25T00:00:00Z"}}}), encoding="utf-8")
    state = SimpleNamespace(home=tmp_path, config=config, token=token, auth_file=auth_file,
                            auth_bytes=auth_file.read_bytes(), requests=[], selections=[], activities=[],
                            clients=[], network=[], connects=[], status=200, llm=None, mutate=None,
                            gate=None, gate_reached=threading.Event())

    def record(name, value=None, delegate=None):
        def spy(*args, **kwargs):
            state.activities.append(name)
            return delegate(*args, **kwargs) if delegate else value
        return spy

    def forbid(name):
        def spy(*args, **kwargs):
            state.activities.append(name)
            raise AssertionError(f"forbidden boundary: {name}")
        return spy

    resolve = ac.resolve_provider_client

    def select(provider, *args, **kwargs):
        state.selections.append(provider)
        return resolve(provider, *args, **kwargs)

    monkeypatch.setattr(ac, "resolve_provider_client", select)
    monkeypatch.setattr(ac, "_get_cached_client", record("cache_lookup", delegate=ac._get_cached_client))
    monkeypatch.setattr(ac, "_read_codex_singleton_token", record("singleton_reader", delegate=ac._read_codex_singleton_token))
    monkeypatch.setattr(auth, "_load_auth_store", record("auth_store_loader", delegate=auth._load_auth_store))
    monkeypatch.setattr(auth, "_load_global_auth_store", forbid("global_auth_read"))
    for target, name in ((ac, "_load_pool_with_credentials"), (ac, "load_pool"), (credential_pool, "load_pool")):
        monkeypatch.setattr(target, name, record("pool"))
    for target, name in ((ac, "_refresh_provider_credentials"), (ac, "_recover_provider_pool"),
                         (ac, "_refresh_codex_credentials")):
        monkeypatch.setattr(target, name, record("refresh", False))
    monkeypatch.setattr(auth, "resolve_codex_runtime_credentials", forbid("codex_runtime_refresh"))
    monkeypatch.setattr(auth_codex, "refresh_codex_oauth_pure", forbid("codex_oauth_refresh"))
    monkeypatch.setattr(auth, "_save_auth_store", forbid("auth_write"))
    for name in ("_try_configured_fallback_for_unavailable_client", "_try_configured_fallback_chain",
                 "_try_main_fallback_chain"):
        monkeypatch.setattr(ac, name, record("fallback:" + name, delegate=getattr(ac, name)))

    def deepseek_creds(provider, **kwargs):
        state.activities.append("registry_credentials")
        return {"api_key": "synthetic-deepseek-key", "base_url": "https://api.deepseek.com/v1"}

    monkeypatch.setattr(auth, "resolve_api_key_provider_credentials", deepseek_creds)

    from httpcore._backends.anyio import AnyIOBackend
    from httpcore._backends.sync import SyncBackend
    from agent.process_bootstrap import _HappyEyeballsSyncBackend

    peer = _FakePeer(state)

    def tcp(host, port):
        state.connects.append((host, port))
        if host not in {"chatgpt.com", "api.deepseek.com", "api.nvidia.com"}:
            state.network.append((host, port))
            raise AssertionError("unexpected host")
        return _FakeTcp(peer, host, port)

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        return tcp(host, port)

    async def aconnect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        return _AsyncFakeTcp(tcp(host, port))

    for backend in (SyncBackend, _HappyEyeballsSyncBackend):
        monkeypatch.setattr(backend, "connect_tcp", connect_tcp)
    monkeypatch.setattr(AnyIOBackend, "connect_tcp", aconnect_tcp)
    init = openai.OpenAI.__init__

    def record_sdk(client, *args, **kwargs):
        init(client, *args, **kwargs)
        state.clients.append(client)
        if state.mutate is not None:
            state.mutate(client)

    monkeypatch.setattr(openai.OpenAI, "__init__", record_sdk)
    # Process-shared keepalive pools would otherwise reuse a previous test's fake connection.
    close_shared_transports()
    _WATCHED_AUTH.clear()
    _WATCHED_AUTH[os.path.normcase(os.path.abspath(auth_file))] = state.activities

    connect, connect_ex = socket.socket.connect, socket.socket.connect_ex

    def guarded(original):
        def attempt(sock, address):
            if isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1"}:
                return original(sock, address)
            state.network.append(address)
            raise AssertionError("network forbidden")
        return attempt

    monkeypatch.setattr(socket.socket, "connect", guarded(connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guarded(connect_ex))
    monkeypatch.setattr(ac, "_TRANSIENT_RETRY_BACKOFF_BASE", 0)
    monkeypatch.setattr(ac, "_client_cache", {})
    ac._reset_aux_unhealthy_cache()
    # Real imports come from this checkout, not an interpreter's installed copy.
    assert Path(ac.__file__).resolve().parents[1] == Path(__file__).resolve().parents[2]
    state.llm = PluginLlm(plugin_id="writer")
    yield state
    ac._reset_aux_unhealthy_cache()
    close_shared_transports()
    _WATCHED_AUTH.clear()
    if state.gate is not None:
        state.gate.set()
    assert state.network == []
    assert (state.auth_file.read_bytes() if state.auth_file.exists() else None) == state.auth_bytes


def invoke(rig, async_mode=False, *, provider=PROVIDER, model=MODEL, **kwargs):
    call = rig.llm.acomplete if async_mode else rig.llm.complete
    value = call(MESSAGES, provider=provider, model=model, timeout=5, max_tokens=512, **kwargs)
    return asyncio.run(value) if async_mode else value


def strict(rig, async_mode=False, **kwargs):
    return invoke(rig, async_mode, strict_route=True, **{"reasoning_effort": EFFORT, **kwargs})


def save_config(rig):
    (rig.home / "config.yaml").write_text(yaml.safe_dump(rig.config), encoding="utf-8")


def recovery_activity(rig):
    return [a for a in rig.activities if a not in {"cache_lookup", "auth_read"}]


@pytest.mark.parametrize("async_mode", [False, True])
def test_strict_codex_sends_exact_model_and_high_effort_once(rig, async_mode):
    failure = result = None
    try:
        result = strict(rig, async_mode)
    except Exception as exc:  # recorded so a refusal shows as "never reached the wire"
        failure = exc
    assert len(rig.requests) == 1, (repr(failure), rig.activities)
    request = rig.requests[0]
    body = json.loads(request.content)
    assert (request.method, str(request.url)) == ("POST", CODEX_RESPONSES_URL)
    assert request.headers["authorization"] == f"Bearer {rig.token}"
    assert request.headers["originator"] == "hermes-agent"
    assert request.headers["chatgpt-account-id"] == "acct-synthetic-writer"
    assert body["model"] == MODEL
    assert body["reasoning"] == {"effort": EFFORT, "summary": "auto"}
    assert (body["stream"], body["store"], body["include"]) == (True, False, ["reasoning.encrypted_content"])
    # Existing GPT-6.2 shaping: the system prompt rides as the leading developer input item.
    assert "instructions" not in body
    assert body["input"][0]["role"] == "developer" and "synthetic writer system" in json.dumps(body["input"][0])
    assert "synthetic writer input" in json.dumps(body["input"][1:])
    assert not {"tools", "service_tier", "temperature", "max_output_tokens", "prompt_cache_retention"} & set(body)
    assert result is not None, repr(failure)
    assert (result.text, result.provider, result.model) == (REPLY, PROVIDER, MODEL)
    # Request-scoped: one active-profile auth read, no resolver/pool/refresh/fallback, nothing cached.
    assert rig.selections == []
    assert rig.activities == ["cache_lookup", "auth_read"]
    assert ac._client_cache == {}
    assert len(rig.clients) == 1 and rig.clients[0]._client.is_closed


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("effort", [None, "low", "medium", "xhigh", "max", "ultra", "minimal", "none", "HIGH", " high", ""])
def test_strict_codex_refuses_missing_or_other_effort_before_credentials(rig, async_mode, effort):
    with pytest.raises(ValueError, match="strict_route"):
        strict(rig, async_mode, reasoning_effort=effort)
    assert rig.requests == rig.selections == rig.activities == []


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(("provider", "model", "extra"), [
    (PROVIDER, "gpt-6.2-sol", {}), (PROVIDER, "gpt-6-astra", {}), (PROVIDER, "gpt-6.2-astra-900k", {}),
    (PROVIDER, "openai/gpt-6.2-astra", {}), ("codex", MODEL, {}), ("openai", MODEL, {}),
    ("deepseek", "synthetic-writer", {}),  # DeepSeek's strict route takes no reasoning override
    (PROVIDER, MODEL, {"task": "title_generation"}),
])
def test_strict_codex_refuses_other_routes_before_credentials(rig, async_mode, provider, model, extra):
    rig.llm = PluginLlm(plugin_id="writer", policy_loader=lambda _: _TrustPolicy(
        plugin_id="writer", allow_provider_override=True, allow_model_override=True, allow_task_override=True))
    with pytest.raises(ValueError, match="strict_route"):
        strict(rig, async_mode, provider=provider, model=model, **extra)
    assert rig.requests == rig.selections == rig.activities == []


@pytest.mark.parametrize("async_mode", [False, True])
def test_reasoning_effort_is_not_a_default_route_option(rig, async_mode):
    with pytest.raises(ValueError, match="strict_route"):
        invoke(rig, async_mode, reasoning_effort=EFFORT)
    assert rig.requests == rig.selections == rig.activities == []


@pytest.mark.parametrize("async_mode", [False, True])
def test_strict_codex_does_not_bypass_trust(rig, async_mode):
    rig.config["plugins"]["entries"]["writer"]["llm"]["allowed_models"] = ["synthetic-writer"]
    save_config(rig)
    with pytest.raises(PluginLlmTrustError):
        strict(rig, async_mode)
    assert rig.requests == rig.selections == rig.activities == []


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("status", ["timeout", 429, 401, 403, 500, "malformed"])
def test_strict_codex_failure_never_refreshes_rotates_or_falls_back(rig, async_mode, status):
    rig.status = status
    with pytest.raises(Exception) as caught:
        strict(rig, async_mode)
    assert "strict_route" not in str(caught.value)  # the provider failure, not an admission refusal
    assert [str(r.url) for r in rig.requests] == [CODEX_RESPONSES_URL]
    assert json.loads(rig.requests[0].content)["reasoning"]["effort"] == EFFORT
    assert rig.selections == []
    assert rig.activities == ["cache_lookup", "auth_read"]
    assert len(rig.clients) == 1 and rig.clients[0]._client.is_closed


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("credential", ["absent", "expired", "not-jwt", "two-part-jwt", "inf-exp", "blank", "pool-only"])
def test_strict_codex_unusable_credential_fails_closed(rig, monkeypatch, async_mode, credential):
    if credential in {"absent", "pool-only"}:
        rig.auth_file.unlink()
        rig.auth_bytes = None
        if credential == "pool-only":
            # A usable pool exists; the strict route must neither read nor select it.
            entry = type("Entry", (), {"access_token": _jwt(), "runtime_api_key": _jwt(), "base_url": None})()
            pool = type("Pool", (), {"select": lambda self, **kw: entry, "has_credentials": lambda self: True})()
            monkeypatch.setattr(ac, "_load_pool_with_credentials", lambda *a, **k: rig.activities.append("pool") or pool)
    else:
        if credential == "two-part-jwt":
            token = _jwt().rsplit(".", 1)[0]
        elif credential == "inf-exp":
            header = base64.urlsafe_b64encode(b'{"alg":"none"}').rstrip(b"=").decode()
            payload = base64.urlsafe_b64encode(b'{"exp": Infinity}').rstrip(b"=").decode()
            token = f"{header}.{payload}.synthetic-signature"
        else:
            token = {"expired": _jwt(exp_offset=-60), "not-jwt": "synthetic-opaque-token", "blank": "  "}[credential]
        write_auth(rig, json.dumps({"version": 1, "providers": {PROVIDER: {
            "tokens": {"access_token": token, "refresh_token": "synthetic-refresh"}}}}).encode())
    with pytest.raises(RuntimeError, match="strict_route primary client unavailable"):
        strict(rig, async_mode)
    assert rig.requests == rig.selections == rig.clients == []
    assert recovery_activity(rig) == []


@pytest.mark.parametrize("async_mode", [False, True])
def test_strict_codex_refuses_endpoint_override_before_credentials(rig, monkeypatch, async_mode):
    monkeypatch.setenv("HERMES_CODEX_BASE_URL", "http://127.0.0.1:9/backend-api/codex")
    with pytest.raises(ValueError, match="strict_route"):
        strict(rig, async_mode)
    assert rig.requests == rig.selections == rig.clients == []
    assert "auth_read" not in rig.activities


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("change", ["custom-shadow", "model-headers"])
def test_strict_codex_refuses_configured_route_changes_at_admission(rig, async_mode, change):
    if change == "custom-shadow":
        rig.config["providers"] = {PROVIDER: {"base_url": "https://proxy.invalid/backend-api/codex",
                                              "api_key": "synthetic-proxy-key"}}
    else:
        rig.config["model"]["default_headers"] = {"Authorization": "Bearer synthetic-override"}
    save_config(rig)
    with pytest.raises(ValueError, match="strict_route"):
        strict(rig, async_mode)
    assert rig.requests == rig.selections == rig.activities == []


@pytest.mark.parametrize("async_mode", [False, True])
def test_strict_codex_config_drift_refused_before_credential_read(rig, monkeypatch, async_mode):
    cached, forced = ac._get_cached_client, []

    def interleave(*args, **kwargs):
        rig.config["providers"] = {PROVIDER: {"base_url": "https://proxy.invalid/backend-api/codex"}}
        save_config(rig)
        forced.append("drift")
        return cached(*args, **kwargs)

    monkeypatch.setattr(ac, "_get_cached_client", interleave)
    with pytest.raises(ValueError) as caught:
        strict(rig, async_mode)
    assert forced == ["drift"]
    assert str(caught.value) == "strict_route configuration changed before credential resolution"
    assert rig.requests == rig.selections == rig.clients == []
    assert rig.activities == ["cache_lookup"]


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("drift", ["downgrade", "missing", "unsupported", "model", "extra-field"])
def test_strict_codex_final_wire_drift_is_refused_before_send(rig, monkeypatch, async_mode, drift):
    from agent import codex_responses_adapter
    from agent.transports import codex

    if drift == "model":
        monkeypatch.setattr(codex_responses_adapter, "_wire_model_identity", lambda model: "gpt-6.2-sol")
    else:
        sanitize = codex._sanitize_astra_request_kwargs

        def shaped(kwargs, model, base_url):
            sanitize(kwargs, model, base_url)
            if drift == "downgrade":
                kwargs["reasoning"]["effort"] = "medium"
            elif drift == "missing":
                kwargs.pop("reasoning")
            elif drift == "unsupported":
                kwargs["reasoning"]["effort"] = "ultra"
            else:
                kwargs["service_tier"] = "priority"

        monkeypatch.setattr(codex, "_sanitize_astra_request_kwargs", shaped)
    with pytest.raises(ValueError, match="strict_route"):
        strict(rig, async_mode)
    assert rig.requests == rig.selections == []
    assert len(rig.clients) == 1 and rig.clients[0]._client.is_closed


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("mutation", ["relay-model", "relay-effort", "relay-repeat", "sdk-retries", "redirects"])
def test_strict_codex_rejects_relay_substitution_resend_and_sdk_recovery(rig, monkeypatch, async_mode, mutation):
    from agent import relay_llm

    if mutation in {"sdk-retries", "redirects"}:
        def altered(client):
            if mutation == "sdk-retries":
                client.max_retries = 2
            else:
                client._client.follow_redirects = True

        rig.mutate = altered
    else:
        def rewrite(request):
            if mutation == "relay-model":
                return {**request, "model": "gpt-6.2-sol"}
            return {**request, "extra_body": {"reasoning": {"enabled": True, "effort": "medium"}}}

        def relay(request, callback, **kwargs):
            if mutation == "relay-repeat":
                callback(request)
                return callback(request)
            return callback(rewrite(request))

        async def arelay(request, callback, **kwargs):
            if mutation == "relay-repeat":
                await callback(request)
                return await callback(request)
            return await callback(rewrite(request))

        monkeypatch.setattr(relay_llm, "execute_current", relay)
        monkeypatch.setattr(relay_llm, "execute_current_async", arelay)
    with pytest.raises(ValueError, match="strict_route"):
        strict(rig, async_mode)
    assert len(rig.requests) == (1 if mutation == "relay-repeat" else 0)
    assert rig.selections == []
    assert recovery_activity(rig) == []
    assert len(rig.clients) == 1 and rig.clients[0]._client.is_closed


@pytest.mark.parametrize("async_mode", [False, True])
def test_default_codex_route_keeps_ordinary_resolution(rig, async_mode):
    # Positive control: without strict_route the ordinary resolver, pool probe and singleton
    # reader still run and no reasoning field is added on the caller's behalf.
    result = invoke(rig, async_mode)
    assert result.text == REPLY
    assert rig.selections == [PROVIDER]
    assert "pool" in rig.activities and "singleton_reader" in rig.activities
    assert [str(r.url) for r in rig.requests] == [CODEX_RESPONSES_URL]
    assert "reasoning" not in json.loads(rig.requests[0].content)


# --- Real default HTTP construction (no builder replacement) -----------------------------------


@pytest.mark.parametrize("async_mode", [False, True])
def test_strict_codex_owns_plain_transport_under_real_constructors(rig, async_mode):
    """The strict client is the real SDK over its own plain httpx client: one TLS connection to
    chatgpt.com:443, an uncompressed JSON body, one reply, then closed."""
    result = strict(rig, async_mode)
    assert (result.text, result.provider, result.model) == (REPLY, PROVIDER, MODEL)
    assert rig.connects == [("chatgpt.com", 443)]
    (request,) = rig.requests
    assert request.tls == "chatgpt.com"
    assert "content-encoding" not in request.headers and request.wire_body == request.content
    assert json.loads(request.content)["reasoning"] == {"effort": EFFORT, "summary": "auto"}
    (client,) = rig.clients
    assert type(client._client) is httpx.Client and not any(client._client.event_hooks.values())
    assert client._client.is_closed


@pytest.mark.parametrize("async_mode", [False, True])
def test_strict_codex_bare_400_is_sent_exactly_once(rig, async_mode):
    rig.status = "bare400"
    with pytest.raises(Exception) as caught:
        strict(rig, async_mode)
    assert "strict_route" not in str(caught.value)
    assert [str(r.url) for r in rig.requests] == [CODEX_RESPONSES_URL]
    assert "content-encoding" not in rig.requests[0].headers
    assert rig.selections == [] and recovery_activity(rig) == []
    assert len(rig.clients) == 1 and rig.clients[0]._client.is_closed


@pytest.mark.parametrize("async_mode", [False, True])
def test_strict_codex_ignores_ambient_proxy_environment(rig, monkeypatch, async_mode):
    for name in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, "http://proxy.invalid:3128")
    assert strict(rig, async_mode).text == REPLY
    assert rig.connects == [("chatgpt.com", 443)]


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("tls_env", ["SSL_CERT_FILE", "SSL_CERT_DIR"])
def test_strict_codex_ignores_ambient_tls_environment(rig, monkeypatch, async_mode, tls_env):
    import ssl

    for name in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
        monkeypatch.delenv(name, raising=False)

    contexts = []
    start_tls = _FakeTcp.start_tls

    def observe_tls(self, ssl_context, server_hostname=None, timeout=None):
        roots = frozenset(ssl_context.get_ca_certs(binary_form=True))
        contexts.append((type(ssl_context), ssl_context.verify_mode, ssl_context.check_hostname, roots))
        return start_tls(self, ssl_context, server_hostname, timeout)

    monkeypatch.setattr(_FakeTcp, "start_tls", observe_tls)
    assert strict(rig, async_mode).text == REPLY
    (baseline,) = contexts
    assert baseline[0].__module__ == "ssl" and baseline[1:3] == (ssl.CERT_REQUIRED, True) and baseline[3]
    assert len(rig.requests) == 1

    override = rig.home / "synthetic-ca-override"
    if tls_env == "SSL_CERT_DIR":
        override.mkdir()
    monkeypatch.setenv(tls_env, str(override))

    assert strict(rig, async_mode).text == REPLY
    assert len(contexts) == 2
    assert contexts[1] == baseline, "ambient TLS override changed the transport trust settings"
    assert rig.connects == [("chatgpt.com", 443)] * 2
    assert [str(request.url) for request in rig.requests] == [CODEX_RESPONSES_URL] * 2
    body = json.loads(rig.requests[1].content)
    assert body["model"] == MODEL and body["reasoning"]["effort"] == EFFORT
    assert len(rig.clients) == 2 and all(client._client.is_closed for client in rig.clients)
    assert rig.selections == [] and recovery_activity(rig) == []


@pytest.mark.parametrize("async_mode", [False, True])
def test_strict_codex_omits_temperature_and_max_tokens_from_wire(rig, async_mode):
    result = strict(rig, async_mode, temperature=0.3)
    assert (result.text, result.provider, result.model) == (REPLY, PROVIDER, MODEL)
    assert len(rig.requests) == 1
    body = json.loads(rig.requests[0].content)
    assert body["model"] == MODEL and body["reasoning"] == {"effort": EFFORT, "summary": "auto"}
    assert not {"temperature", "max_tokens", "max_output_tokens"} & set(body)
    assert len(rig.clients) == 1 and rig.clients[0]._client.is_closed


@pytest.mark.parametrize("async_mode", [False, True])
def test_default_codex_route_keeps_compression_and_its_bare_400_replay(rig, async_mode):
    """Control: ordinary Codex construction is unchanged (zstd body, one plain-JSON resend)."""
    rig.status = "bare400"
    try:
        invoke(rig, async_mode)
    except Exception:  # the ordinary ladder may also fall back; only the Codex sends matter here
        pass
    codex = [r for r in rig.requests if r.url.host == "chatgpt.com"]
    assert [r.headers.get("content-encoding") for r in codex[:2]] == ["zstd", None]
    assert codex[0].content == codex[1].content


# --- Side-effect-free credential read ----------------------------------------------------------

SECRET_MARKER = "synthetic-secret-marker-7f3a"


def warm_home(rig):
    """Let first-use profile seeding (SOUL.md, caches) happen through a call refused before any
    credential work, so the snapshot isolates what the credential path itself does."""
    with pytest.raises(ValueError, match="strict_route"):
        strict(rig, reasoning_effort="medium")
    assert rig.activities == [] and rig.requests == []


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("content", [
    b'{"providers": {"openai-codex": {"tokens": {"access_token": "' + SECRET_MARKER.encode() + b'"',
    b"\xff\xfe\x00" + SECRET_MARKER.encode() + b"\x80\x81",
    b'["' + SECRET_MARKER.encode() + b'"]',
    b"\xef\xbb\xbf{" + SECRET_MARKER.encode(),
])
def test_strict_codex_unreadable_auth_never_mutates_auth_directory(rig, caplog, async_mode, content):
    write_auth(rig, content)
    warm_home(rig)
    before = snapshot(rig.home)
    caplog.set_level("DEBUG")
    with pytest.raises(RuntimeError, match="strict_route primary client unavailable") as caught:
        strict(rig, async_mode)
    assert snapshot(rig.home) == before
    assert "auth_read" in rig.activities  # the fixture file was actually opened for reading
    assert [a for a in rig.activities if a.startswith("auth_open")] == []
    assert recovery_activity(rig) == []
    assert SECRET_MARKER not in str(caught.value) and SECRET_MARKER not in caplog.text
    assert rig.requests == rig.clients == []


@pytest.mark.parametrize("async_mode", [False, True])
def test_strict_codex_valid_read_leaves_auth_directory_unchanged(rig, async_mode):
    warm_home(rig)
    before = snapshot(rig.home)
    assert strict(rig, async_mode).text == REPLY
    assert snapshot(rig.home) == before


# --- Request-client ownership on every exit ----------------------------------------------------


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("refusal", ["hook", "env-trust", "replay-class", "tls-verify", "request-extra"])
def test_strict_codex_closes_allocated_client_on_early_refusal(rig, monkeypatch, async_mode, refusal):
    if refusal == "hook":
        rig.mutate = lambda client: client._client.event_hooks["request"].append(lambda request: None)
    elif refusal == "env-trust":
        rig.mutate = lambda client: setattr(client._client, "_trust_env", True)
    elif refusal == "replay-class":
        from agent.codex_headers import codex_zstd_replay_client_cls

        def swap(client):
            client._client.__class__ = codex_zstd_replay_client_cls(False)

        rig.mutate = swap
    elif refusal == "tls-verify":
        rig.mutate = lambda client: setattr(client._client._transport._pool._ssl_context, "check_hostname", False)
    else:
        build = ac._build_call_kwargs

        def extra(*args, **kwargs):
            return {**build(*args, **kwargs), "service_tier": "priority"}

        monkeypatch.setattr(ac, "_build_call_kwargs", extra)
    with pytest.raises(ValueError, match="strict_route"):
        strict(rig, async_mode)
    assert rig.requests == [] and rig.connects == []
    assert len(rig.clients) == 1 and rig.clients[0]._client.is_closed


def test_strict_codex_async_cancel_closes_client_after_single_send(rig):
    rig.gate = threading.Event()

    async def scenario():
        task = asyncio.ensure_future(rig.llm.acomplete(
            MESSAGES, provider=PROVIDER, model=MODEL, timeout=30, strict_route=True, reasoning_effort=EFFORT))
        await async_wait_until(lambda: rig.gate_reached.is_set() or task.done(), what="strict send started")
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        closed = rig.clients[0]._client.is_closed
        rig.gate.set()
        return closed

    assert asyncio.run(scenario()) is True
    assert len(rig.requests) == 1 and rig.selections == [] and recovery_activity(rig) == []
