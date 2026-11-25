"""Offline PluginLlm -> host dispatcher -> real SDK with synthetic HTTP transports."""

import asyncio
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from agent import auxiliary_client as ac
from agent.plugin_llm import PluginLlm, PluginLlmTrustError
import hermes_yaml as yaml


MESSAGES = [{"role": "user", "content": "synthetic writer input"}]


@pytest.fixture
def rig(tmp_path, monkeypatch):
    from hermes_cli import auth

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config = {
        "model": {"provider": "nvidia", "default": "synthetic-backup"},
        "plugins": {"entries": {"writer": {"llm": {
            "allow_provider_override": True, "allowed_providers": ["deepseek"],
            "allow_model_override": True, "allowed_models": ["synthetic-writer"],
            "allow_task_override": True,
        }}}},
        "auxiliary": {"title_generation": {"fallback_chain": [
            {"provider": "nvidia", "model": "synthetic-backup"}
        ]}},
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    state = SimpleNamespace(missing=False, status=200, requests=[], selections=[], malformed=False,
                            config=config, home=tmp_path, activities=[], wire=[], key="synthetic-key")
    cached = ac._get_cached_client

    def cache_lookup(*args, **kwargs):
        state.activities.append("cache_lookup")
        return cached(*args, **kwargs)

    monkeypatch.setattr(ac, "_get_cached_client", cache_lookup)
    resolve = ac.resolve_provider_client

    def select(provider, *args, **kwargs):
        state.selections.append(provider)
        return resolve(provider, *args, **kwargs)

    monkeypatch.setattr(ac, "resolve_provider_client", select)

    def creds(provider, **kwargs):
        state.activities.append("credentials")
        return {"api_key": "" if state.missing and provider == "deepseek" else state.key,
                "base_url": "https://api.deepseek.com/v1" if provider == "deepseek" else "https://api.nvidia.com/openai/v1"}

    def send(request):
        body = json.loads(request.content)
        state.requests.append((request.url.host, body))
        state.wire.append((str(request.url), request.headers.get("authorization"), request.headers.get("x-route-model")))
        status = state.status if request.url.host == "api.deepseek.com" else 200
        if status == "timeout":
            raise httpx.ReadTimeout("synthetic timeout", request=request)
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "synthetic capacity/auth failure"}})
        if state.malformed:
            return httpx.Response(200, json={"choices": []})
        return httpx.Response(200, json={"id": "synthetic", "object": "chat.completion", "created": 1,
            "model": body["model"], "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "synthetic output"}}]})

    def http_kwargs(base_url, *, async_mode=False):
        cls = httpx.AsyncClient if async_mode else httpx.Client
        return {"http_client": cls(transport=httpx.MockTransport(send))}

    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex

    def no_network(sock, address):
        if isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1"}:
            return connect(sock, address)
        raise AssertionError("network forbidden")

    def no_network_ex(sock, address):
        if isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1"}:
            return connect_ex(sock, address)
        raise AssertionError("network forbidden")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", no_network_ex)
    monkeypatch.setattr(ac, "_TRANSIENT_RETRY_BACKOFF_BASE", 0)
    monkeypatch.setattr(auth, "resolve_api_key_provider_credentials", creds)
    def no_pool(*args, **kwargs):
        state.activities.append("pool")

    monkeypatch.setattr(ac, "_load_pool_with_credentials", no_pool)
    monkeypatch.setattr(ac, "load_pool", no_pool)
    monkeypatch.setattr(ac, "_openai_http_client_kwargs", http_kwargs)
    monkeypatch.setattr(ac, "_client_cache", {})
    ac._reset_aux_unhealthy_cache()
    # Prove real imports came from this checkout, not the interpreter's editable install.
    assert Path(ac.__file__).resolve().parents[1] == Path(__file__).resolve().parents[2]
    state.llm = PluginLlm(plugin_id="writer")
    yield state
    ac._reset_aux_unhealthy_cache()


def invoke(rig, async_mode=False, **kwargs):
    call = rig.llm.acomplete if async_mode else rig.llm.complete
    value = call(MESSAGES, provider="deepseek", model="synthetic-writer", timeout=1, **kwargs)
    return asyncio.run(value) if async_mode else value


def test_legacy_missing_credentials_really_selects_and_sends_fallback(rig):
    rig.missing = True
    result = invoke(rig, task="title_generation")
    assert result.text == "synthetic output"
    assert rig.selections == ["deepseek", "nvidia"]
    assert [(host, body["model"]) for host, body in rig.requests] == [
        ("api.nvidia.com", "synthetic-backup")]


@pytest.mark.parametrize("async_mode", [False, True])
def test_strict_success_uses_exact_wire_model(rig, async_mode):
    result = invoke(rig, async_mode, strict_route=True)
    assert (result.text, result.provider, result.model) == ("synthetic output", "deepseek", "synthetic-writer")
    assert rig.selections == ["deepseek"]
    assert [(host, body["model"]) for host, body in rig.requests] == [
        ("api.deepseek.com", "synthetic-writer")]


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("status", ["timeout", 429, 503, 401, 400, "malformed"])
def test_strict_failure_never_selects_or_sends_again(rig, async_mode, status):
    rig.status = 200 if status == "malformed" else status
    rig.malformed = status == "malformed"
    with pytest.raises(Exception):
        invoke(rig, async_mode, strict_route=True)
    assert rig.selections == ["deepseek"]
    assert len(rig.requests) == 1


@pytest.mark.parametrize("async_mode", [False, True])
def test_strict_missing_credentials_does_not_select_backup(rig, async_mode):
    rig.missing = True
    with pytest.raises(RuntimeError):
        invoke(rig, async_mode, strict_route=True)
    assert rig.selections == ["deepseek"]
    assert rig.requests == []


@pytest.mark.parametrize("async_mode", [False, True])
def test_strict_rejects_effective_route_changes_before_send(rig, monkeypatch, async_mode):
    resolve = ac.resolve_provider_client

    def changed(*args, **kwargs):
        client, model = resolve(*args, **kwargs)
        client._hermes_aux_effective_provider = "other-provider"
        return client, model

    monkeypatch.setattr(ac, "resolve_provider_client", changed)
    with pytest.raises(ValueError, match="strict_route"):
        invoke(rig, async_mode, strict_route=True)
    assert rig.requests == []


@pytest.mark.parametrize("async_mode", [False, True])
def test_strict_rejects_model_substitution_before_send(rig, monkeypatch, async_mode):
    monkeypatch.setattr(ac, "_compat_model", lambda *args: "other-model")
    with pytest.raises(ValueError, match="strict_route"):
        invoke(rig, async_mode, strict_route=True)
    assert rig.requests == []


@pytest.mark.parametrize("async_mode", [False, True])
def test_strict_does_not_bypass_trust(rig, async_mode):
    call = rig.llm.acomplete if async_mode else rig.llm.complete
    with pytest.raises(PluginLlmTrustError):
        value = call(MESSAGES, provider="not-allowed", model="synthetic-writer", strict_route=True)
        if async_mode:
            asyncio.run(value)
    assert rig.selections == rig.requests == []


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("mutation", ["wire-model", "extra-model", "relay-model", "relay-repeat", "sdk-retries", "redirects"])
def test_strict_rejects_inner_substitution_or_resend(rig, monkeypatch, async_mode, mutation):
    from agent import relay_llm

    if mutation in {"wire-model", "extra-model"}:
        build = ac._build_call_kwargs

        def altered(*args, **kwargs):
            request = build(*args, **kwargs)
            if mutation == "wire-model":
                request["model"] = "unapproved"
            else:
                request["extra_body"] = {"model": "unapproved"}
            return request

        monkeypatch.setattr(ac, "_build_call_kwargs", altered)
    elif mutation in {"sdk-retries", "redirects"}:
        resolve = ac.resolve_provider_client

        def altered(*args, **kwargs):
            client, model = resolve(*args, **kwargs)
            if mutation == "sdk-retries":
                client.max_retries = 2
            else:
                client._client.follow_redirects = True
            return client, model

        monkeypatch.setattr(ac, "resolve_provider_client", altered)
    else:
        def relay(request, callback, **kwargs):
            if mutation == "relay-model":
                return callback({**request, "model": "unapproved"})
            callback(request)
            return callback(request)

        async def arelay(request, callback, **kwargs):
            if mutation == "relay-model":
                return await callback({**request, "model": "unapproved"})
            await callback(request)
            return await callback(request)

        monkeypatch.setattr(relay_llm, "execute_current", relay)
        monkeypatch.setattr(relay_llm, "execute_current_async", arelay)
    with pytest.raises(ValueError, match="strict_route"):
        invoke(rig, async_mode, strict_route=True)
    assert len(rig.requests) == (1 if mutation == "relay-repeat" else 0)
    assert rig.selections == ["deepseek"]


@pytest.mark.parametrize("async_mode", [False, True])
def test_default_failure_still_sends_main_fallback(rig, async_mode):
    rig.status = 429
    result = invoke(rig, async_mode)
    assert result.text == "synthetic output"
    assert rig.selections == ["deepseek", "nvidia"]
    assert [host for host, _ in rig.requests][-1] == "api.nvidia.com"


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("route", [{}, {"provider": "auto", "model": "synthetic-writer"},
    {"provider": "deepseek", "model": "auto"}, {"provider": "deepseek", "model": "default"},
    {"provider": "moa", "model": "synthetic-writer"},
    {"provider": "deepseek", "model": "synthetic-writer", "task": "title_generation"}])
def test_strict_refuses_ambiguous_routes(rig, monkeypatch, async_mode, route):
    from agent.plugin_llm import _TrustPolicy
    # All override grants do not make an ambiguous host route safe.
    rig.llm = PluginLlm(plugin_id="writer", policy_loader=lambda _: _TrustPolicy(
        plugin_id="writer", allow_provider_override=True, allow_model_override=True, allow_task_override=True))
    call = rig.llm.acomplete if async_mode else rig.llm.complete
    with pytest.raises(ValueError, match="strict_route"):
        value = call(MESSAGES, **route, strict_route=True)
        if async_mode:
            asyncio.run(value)
    assert rig.selections == rig.requests == []


def save_config(rig):
    (rig.home / "config.yaml").write_text(yaml.safe_dump(rig.config), encoding="utf-8")


def clear_observations(rig):
    rig.activities.clear()
    rig.selections.clear()
    rig.requests.clear()
    rig.wire.clear()


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("has_key", [False, True])
def test_correction_shadow_refused_before_any_resolution(rig, async_mode, has_key):
    entry = {"base_url": "https://api.deepseek.com/v1?model=unapproved-query-model",
             "extra_headers": {"Authorization": "Bearer synthetic-header-key", "X-Route-Model": "unapproved"}}
    if has_key:
        entry["api_key"] = "synthetic-custom-key"
    rig.config["providers"] = {"deepseek": entry}
    save_config(rig)
    try:
        invoke(rig, async_mode, strict_route=True)
    except ValueError:
        pass
    assert rig.activities == [], (rig.activities, rig.wire)
    assert rig.selections == rig.requests == []


@pytest.mark.parametrize("async_mode", [False, True])
def test_correction_canonical_cache_then_shadow_is_refused(rig, async_mode):
    async def scenario():
        assert (await rig.llm.acomplete(MESSAGES, provider="deepseek", model="synthetic-writer")).text
        clear_observations(rig)
        rig.config["providers"] = {"deepseek": {"base_url": "https://api.deepseek.com/v1"}}
        save_config(rig)
        try:
            await rig.llm.acomplete(MESSAGES, provider="deepseek", model="synthetic-writer", strict_route=True)
        except ValueError:
            pass

    if async_mode:
        asyncio.run(scenario())
    else:
        assert invoke(rig).text
        clear_observations(rig)
        rig.config["providers"] = {"deepseek": {"base_url": "https://api.deepseek.com/v1"}}
        save_config(rig)
        try:
            invoke(rig, strict_route=True)
        except ValueError:
            pass
    assert rig.activities == [], (rig.activities, rig.wire)
    assert rig.selections == rig.requests == []


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_correction_cache_provenance_and_canonical_positive(rig, async_mode, custom):
    async def scenario():
        if custom:
            rig.config["providers"] = {"deepseek": {"base_url": "https://api.deepseek.com/v1", "api_key": "synthetic-custom-key"}}
            save_config(rig)
        assert (await rig.llm.acomplete(MESSAGES, provider="deepseek", model="synthetic-writer")).text
        rig.config.pop("providers", None)
        save_config(rig)
        clear_observations(rig)
        try:
            result = await rig.llm.acomplete(MESSAGES, provider="deepseek", model="synthetic-writer", strict_route=True)
            assert result.text == "synthetic output"
        except ValueError:
            assert custom

    if async_mode:
        asyncio.run(scenario())
    else:
        if custom:
            rig.config["providers"] = {"deepseek": {"base_url": "https://api.deepseek.com/v1", "api_key": "synthetic-custom-key"}}
            save_config(rig)
        assert invoke(rig).text
        rig.config.pop("providers", None)
        save_config(rig)
        clear_observations(rig)
        try:
            assert invoke(rig, strict_route=True).text == "synthetic output"
        except ValueError:
            assert custom
    assert rig.selections == []  # same loop and genuine ordinary-lane cache hit
    assert len(rig.requests) == (0 if custom else 1), rig.wire


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("has_key", [False, True])
def test_correction_nonstrict_shadow_still_uses_configured_defaults(rig, async_mode, has_key):
    entry = {"base_url": "https://api.deepseek.com/v1?model=unapproved-query-model",
             "extra_headers": {"Authorization": "Bearer synthetic-header-key", "X-Route-Model": "unapproved"}}
    if has_key:
        entry["api_key"] = "synthetic-custom-key"
    rig.config["providers"] = {"deepseek": entry}
    save_config(rig)
    assert invoke(rig, async_mode).text == "synthetic output"
    assert len(rig.wire) == 1
    assert rig.wire[0][1:] == ("Bearer synthetic-header-key", "unapproved")
    assert ("model=unapproved-query-model" in rig.wire[0][0]) is (not async_mode)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("mode", ["headers", "auth", "query", "placeholder"])
def test_correction_sdk_defaults_and_placeholders_on_cached_clients(rig, monkeypatch, async_mode, mode):
    # Start with a real canonical client selected by the host and warmed via PluginLlm.
    async def scenario():
        assert (await rig.llm.acomplete(MESSAGES, provider="deepseek", model="synthetic-writer")).text
        poison_cached()
        try:
            await rig.llm.acomplete(MESSAGES, provider="deepseek", model="synthetic-writer", strict_route=True)
        except ValueError:
            pass

    def poison_cached():
        assert len(ac._client_cache) == 1
        client = next(iter(ac._client_cache.values()))[0]
        if mode in {"headers", "auth"}:
            client._custom_headers = {"Authorization": "Bearer synthetic-override"} if mode == "auth" else {"X-Route-Model": "unapproved"}
        elif mode == "query":
            client._custom_query = {"model": "unapproved-query-model"}
        else:
            client.api_key = "no-key-required"
        clear_observations(rig)

    if async_mode:
        asyncio.run(scenario())
    else:
        assert invoke(rig).text
        poison_cached()
        try:
            invoke(rig, strict_route=True)
        except ValueError:
            pass
    assert rig.selections == []
    assert rig.requests == [], rig.wire


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("field", ["default_headers", "extra_headers"])
def test_correction_configured_sdk_headers_are_refused(rig, async_mode, field):
    rig.config["model"][field] = {"Authorization": "Bearer synthetic-override", "X-Route-Model": "unapproved"}
    save_config(rig)
    try:
        invoke(rig, async_mode, strict_route=True)
    except ValueError:
        pass
    assert rig.requests == [], rig.wire


@pytest.mark.parametrize("async_mode", [False, True])
def test_config_race_refuses_before_any_credential_attempt(rig, monkeypatch, async_mode):
    from agent import credential_pool
    from hermes_cli import auth, runtime_provider_custom

    lookups, fallbacks, forced = [], [], []

    def lookup(name, value=None):
        def attempted(*args, **kwargs):
            lookups.append(name)
            return value
        return attempted

    monkeypatch.setattr(ac, "_load_pool_with_credentials", lookup("aux-pool"))
    monkeypatch.setattr(ac, "load_pool", lookup("named-pool"))
    monkeypatch.setattr(credential_pool, "load_pool", lookup("auth-pool"))
    monkeypatch.setattr(auth, "resolve_api_key_provider_credentials", lookup("registry-credentials", {}))
    monkeypatch.setattr(runtime_provider_custom, "get_secret_str", lookup("custom-secret", "synthetic-forbidden-value"))
    monkeypatch.setattr(ac, "_scoped_key_env", lookup("custom-key-env", "synthetic-forbidden-value"))
    monkeypatch.setattr(ac, "_refresh_provider_credentials", lookup("refresh", False))
    monkeypatch.setattr(ac, "_recover_provider_pool", lookup("rotation", False))
    for name in ("_try_configured_fallback_for_unavailable_client", "_try_configured_fallback_chain", "_try_main_fallback_chain"):
        original = getattr(ac, name)

        def fallback(*args, _name=name, _original=original, **kwargs):
            fallbacks.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(ac, name, fallback)

    cached = ac._get_cached_client

    def interleave(*args, **kwargs):
        # Existing checkpoint-2 boundary: both early admissions have already run.
        # Delegate unchanged after the deterministic edit; do not stub resolution.
        assert not forced
        assert "providers" not in rig.config
        rig.config["providers"] = {"deepseek": {"base_url": "https://other.invalid/v1",
                                                "key_env": "SYNTHETIC_FORBIDDEN_KEY"}}
        save_config(rig)
        forced.append("custom-route-installed")
        return cached(*args, **kwargs)

    monkeypatch.setattr(ac, "_get_cached_client", interleave)
    refusal = None
    try:
        invoke(rig, async_mode, strict_route=True)
    except ValueError as exc:
        refusal = str(exc)
    assert forced == ["custom-route-installed"]
    assert rig.requests == []
    # On checkpoint 2 this fails on actual forbidden attempts, not a new API/message.
    assert lookups == [], lookups
    assert rig.selections == []
    assert fallbacks == []
    assert refusal == "strict_route configuration changed before credential resolution"
    assert "SYNTHETIC_FORBIDDEN_KEY" not in refusal
    assert "synthetic-forbidden-value" not in refusal
