"""Message hygiene at the resolved auxiliary client boundary."""

from __future__ import annotations

from typing import Any, Optional
import base64
from copy import deepcopy
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import math
import re
import ssl
import threading
import time

import httpcore
import httpx
from openai import AsyncOpenAI, OpenAI

from agent.transports.chat_completions import ChatCompletionsTransport
from hermes_cli.config import cfg_get, load_config_readonly
from hermes_cli.runtime_provider import frozen_runtime_config
from hermes_cli.runtime_provider_custom import named_custom_provider_config_path


_REGISTRY_DEEPSEEK = object()


def mark_registry_text_client(result, provider):
    """Record construction provenance, not just the client label/endpoint.

    Only the direct registry builder calls this, after async reconstruction; a
    named-custom or profile-supplied SDK client must never acquire this marker.
    """
    client, _ = result
    if provider == "deepseek" and type(client) in (OpenAI, AsyncOpenAI):
        client._hermes_strict_text_origin = _REGISTRY_DEEPSEEK
    return result


@dataclass(frozen=True)
class StrictTextRoute:
    """A deliberately narrow, audited direct Chat Completions route.

    Wrappers (Responses, OAuth, aggregators, named/custom and virtual providers) are
    not qualified: their inner model/auth recovery must not weaken this contract.
    """

    provider: str
    model: str
    _config: dict = field(repr=False, compare=False)
    # Request-scoped resources, owned from allocation until :meth:`release` (any exit path).
    _owned: list = field(default_factory=list, repr=False, compare=False)

    @classmethod
    def parse(cls, provider, model, task):
        if task is not None or provider != "deepseek":
            raise ValueError("strict_route requires no task and the direct deepseek provider")
        if (not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", model)
                or model.lower() in {"auto", "default", "latest"}):
            raise ValueError("strict_route requires an explicit concrete model id")
        return cls(provider, model, _admitted_config(provider))

    def select_client(self, cached_lookup, async_mode):
        """Inside :meth:`resolution_scope`: the ordinary cached registry client (provenance-checked later)."""
        return cached_lookup()

    def own(self, resource):
        self._owned.append(resource)
        return resource

    def release(self):
        """Close what this request allocated (newest first); cached clients are never owned."""
        while self._owned:
            self._owned.pop().close()

    @contextmanager
    def resolution_scope(self):
        """Refuse observed drift, then bind custom routing and pool seeding to admission.

        The existing frozen runtime scope makes the resolver's own config reads use
        this decision, not a later file reload. It is not a lock on external edits
        or a snapshot of the auth store/environment/provider extension code.
        """
        if load_config_readonly() != self._config:
            raise ValueError("strict_route configuration changed before credential resolution")
        with frozen_runtime_config(self._config):
            yield

    def check_client(self, client, model, provider):
        if client is None:
            raise RuntimeError("strict_route primary client unavailable; fallback disabled")
        if (provider != self.provider or model != self.model
                or type(client) not in (OpenAI, AsyncOpenAI)
                or getattr(client, "_hermes_strict_text_origin", None) is not _REGISTRY_DEEPSEEK
                or str(client.base_url).rstrip("/") not in {"https://api.deepseek.com", "https://api.deepseek.com/v1"}
                or client.max_retries != 0 or not isinstance(client.api_key, str)
                or getattr(client, "_api_key_provider", None)
                or client._client.follow_redirects or client._client.auth is not None
                or any(client._client.event_hooks.values())):
            raise ValueError("strict_route resolved an unsupported or changed client/provider/model")
        self.check_sdk_defaults(client)

    def check_sdk_defaults(self, client):
        # SDK automatic headers are expected; caller-configured defaults are not.
        # Check again at the final callback, including ordinary-lane cached clients.
        if (client.default_query or client._custom_headers
                or client.api_key.strip().lower() in {"", "none", "null", "auto", "default",
                    "no-key-required", "dummy-lm-api-key", "dummy-actual-local-api-key"}):
            raise ValueError("strict_route refuses SDK defaults or placeholder credentials")

    def check_request(self, kwargs):
        if kwargs.get("model") != self.model or kwargs.get("extra_body") or kwargs.get("extra_headers"):
            raise ValueError("strict_route refuses changed model or opaque wire overrides")

    def once(self, client, kwargs):
        """Guard AFTER Relay rewrites; a pipeline may neither reroute nor re-invoke.

        Call the exact SDK directly: progress helpers can negotiate streaming and
        retry credit limits internally. SDK retries must already be disabled.
        """
        baseline = deepcopy(kwargs)
        lock, used = threading.Lock(), False

        def create(request):
            nonlocal used
            with lock:
                if used:
                    raise ValueError("strict_route provider callback already used")
                used = True
            self.check_client(client, self.model, getattr(client, "_hermes_aux_effective_provider", self.provider))
            self.check_request(request)
            if request != baseline:
                raise ValueError("strict_route refuses Relay request substitution")
            return client.chat.completions.create(**request)

        return create


def _admitted_config(provider):
    """Credential-free admission: the existing effective lookup owns precedence, enabled flags and
    aliases. Runs before cache key/pool/client work; the copy binds later resolution."""
    config = load_config_readonly()
    if named_custom_provider_config_path(provider, config) is not None:
        raise ValueError(f"strict_route refuses a named-custom shadow of {provider}")
    if any(cfg_get(config, "model", field) for field in ("default_headers", "extra_headers")):
        raise ValueError("strict_route refuses configured SDK header overrides")
    return deepcopy(config)


# The one qualified subscription route. Exact values: no aliases, clamping or picker suffixes.
_CODEX_ROUTE = ("openai-codex", "gpt-6.2-astra")
_CODEX_REASONING = {"enabled": True, "effort": "high"}
_CODEX_WIRE_REASONING = {"effort": "high", "summary": "auto"}
_CODEX_REQUEST_KEYS = frozenset({"model", "messages", "timeout", "extra_body", "temperature"})
_CODEX_WIRE_KEYS = frozenset({"model", "instructions", "input", "store", "timeout", "reasoning",
                              "include", "prompt_cache_key", "stream"})
_CODEX_IDENTITY_HEADERS = frozenset({"user-agent", "originator", "chatgpt-account-id",
                                     "x-openai-internal-codex-residency"})
_PLACEHOLDER_KEYS = frozenset({"", "none", "null", "auto", "default", "no-key-required",
                               "dummy-lm-api-key", "dummy-actual-local-api-key"})


def _profile_codex_access_token():
    """This profile's auth.json Codex OAuth access token while its JWT ``exp`` is in the future.

    A plain byte read of the active profile's store: no lock, migration, corrupt-file backup,
    credential pool, global-root fallback, refresh or write. Unreadable, undecodable or
    malformed content is simply no credential (the caller refuses without fallback).
    """
    from hermes_cli.auth import _auth_file_path, _provider_state_in

    try:
        store = json.loads(_auth_file_path().read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError):  # UnicodeDecodeError and JSONDecodeError are ValueErrors
        return None
    state = _provider_state_in(store if isinstance(store, dict) else {}, _CODEX_ROUTE[0]) or {}
    tokens = state.get("tokens")
    token = tokens.get("access_token") if isinstance(tokens, dict) else None
    if not isinstance(token, str) or token.strip() != token or token.lower() in _PLACEHOLDER_KEYS:
        return None
    parts = token.split(".")
    if len(parts) != 3:
        return None
    try:
        payload = parts[1]
        exp = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))["exp"]
    except (KeyError, TypeError, ValueError):
        return None
    return token if (isinstance(exp, (int, float)) and not isinstance(exp, bool)
                     and math.isfinite(exp) and exp > time.time()) else None


def _strict_codex_ssl_context():
    """Un-injected stdlib SSLContext pinned to certifi's CA bundle.

    Avoids truststore's Linux OpenSSL backend re-reading SSL_CERT_FILE/SSL_CERT_DIR
    during wrap_socket(), and prevents ambient OS/env TLS overrides across platforms.
    """
    from agent.ssl_verify import _stdlib_ssl_context_class, certifi_bundle_path

    bundle = certifi_bundle_path()
    if not bundle:
        raise RuntimeError("strict_route primary client unavailable; fallback disabled")
    ctx = _stdlib_ssl_context_class()(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_verify_locations(cafile=bundle)
    return ctx


@dataclass(frozen=True)
class StrictCodexRoute(StrictTextRoute):
    """ChatGPT-subscription Codex Responses, ``gpt-6.2-astra``, reasoning effort ``high`` only.

    The client is built for this request from the profile's own OAuth token at the official
    endpoint and closed afterwards: no client cache, credential pool/rotation, refresh,
    endpoint override or singleton/global fallback. The existing Codex adapter shapes the
    request; :meth:`check_wire` refuses its final SDK kwargs unless model and effort are exact.
    """

    @classmethod
    def parse(cls, provider, model, task, reasoning_config=None):
        if task is not None or (provider, model) != _CODEX_ROUTE:
            raise ValueError("strict_route supports only openai-codex gpt-6.2-astra with no task")
        if reasoning_config != _CODEX_REASONING:
            raise ValueError("strict_route openai-codex requires reasoning effort high")
        return cls(provider, model, _admitted_config(provider))

    def select_client(self, cached_lookup, async_mode):
        from agent import auxiliary_client as ac
        from agent.codex_headers import CODEX_AUX_BASE_URL, codex_cloudflare_headers

        if ac._codex_base_url_override():
            raise ValueError("strict_route refuses a Codex base URL override")
        token = _profile_codex_access_token()
        if token is None:
            return None, None
        # Own transport, not the keepalive builder: its Codex zstd hook/replay client resends a
        # bare 400 once as plain JSON, and it honours env proxies and ambient TLS env. Both
        # Client and HTTPTransport set trust_env=False, and verify uses an un-injected stdlib
        # SSLContext pinned to certifi so truststore cannot re-read SSL_CERT_FILE/SSL_CERT_DIR
        # on Linux. The SDK (sync even for async callers: the Codex adapter runs it in a worker
        # thread) gets no retries.
        http = self.own(httpx.Client(
            transport=httpx.HTTPTransport(verify=_strict_codex_ssl_context(), retries=0, trust_env=False),
            trust_env=False, follow_redirects=False,
            timeout=httpx.Timeout(connect=15.0, read=None, write=15.0, pool=10.0)))
        real = self.own(OpenAI(
            api_key=token, base_url=CODEX_AUX_BASE_URL, http_client=http, max_retries=0,
            default_headers=codex_cloudflare_headers(token, base_url=CODEX_AUX_BASE_URL)))
        client = ac.CodexAuxiliaryClient(real, self.model, wire_check=self.check_wire)
        if async_mode:
            client = ac.AsyncCodexAuxiliaryClient(client)
        client._hermes_strict_codex_origin = self
        return client, self.model

    def check_client(self, client, model, provider):
        from agent import auxiliary_client as ac
        from agent.codex_headers import CODEX_AUX_BASE_URL

        if client is None:
            raise RuntimeError("strict_route primary client unavailable; fallback disabled")
        real = getattr(client, "_real_client", None)
        adapter = getattr(getattr(client, "chat", None), "completions", None)
        adapter = getattr(adapter, "_sync", adapter)
        if ((provider, model) != (self.provider, self.model)
                or type(client) not in (ac.CodexAuxiliaryClient, ac.AsyncCodexAuxiliaryClient)
                or getattr(client, "_hermes_strict_codex_origin", None) is not self
                or type(real) is not OpenAI or type(adapter) is not ac._CodexCompletionsAdapter
                or adapter._client is not real or adapter._wire_check != self.check_wire
                or not any(owned is real for owned in self._owned)
                or not _strict_http_client(real._client, self._owned)
                or str(real.base_url).rstrip("/") != CODEX_AUX_BASE_URL
                or real.max_retries != 0 or real._client.follow_redirects or real._client.auth is not None
                or any(real._client.event_hooks.values()) or real.default_query
                or {str(name).lower() for name in real._custom_headers} - _CODEX_IDENTITY_HEADERS
                or not isinstance(real.api_key, str) or real.api_key.strip().lower() in _PLACEHOLDER_KEYS
                or getattr(real, "_api_key_provider", None)):
            raise ValueError("strict_route resolved an unsupported or changed client/provider/model")

    def check_request(self, kwargs):
        if (set(kwargs) - _CODEX_REQUEST_KEYS or kwargs.get("model") != self.model
                or kwargs.get("extra_body") != {"reasoning": _CODEX_REASONING}):
            raise ValueError("strict_route refuses changed model, reasoning effort or opaque overrides")

    def check_wire(self, request):
        """The adapter's final Responses kwargs, immediately before the one SDK send."""
        if (set(request) - _CODEX_WIRE_KEYS or request.get("model") != self.model
                or request.get("reasoning") != _CODEX_WIRE_REASONING
                or request.get("stream") is not True or request.get("store") is not False
                or request.get("include") != ["reasoning.encrypted_content"]):
            raise ValueError("strict_route refuses a changed Codex wire model or reasoning effort")


def _strict_http_client(http, owned):
    """This request's own plain client: no replay subclass, env trust, mounts, proxy or retries."""
    from agent.ssl_verify import _stdlib_ssl_context_class

    transport = getattr(http, "_transport", None)
    pool = getattr(transport, "_pool", None)
    ssl_ctx = getattr(pool, "_ssl_context", None)
    return (type(http) is httpx.Client and any(o is http for o in owned) and http._trust_env is False
            and not http._mounts and type(transport) is httpx.HTTPTransport
            and type(pool) is httpcore.ConnectionPool and pool._retries == 0
            and type(ssl_ctx) is _stdlib_ssl_context_class()
            and ssl_ctx.verify_mode == ssl.CERT_REQUIRED and ssl_ctx.check_hostname is True)


_STRICT_ROUTES = {"openai-codex": StrictCodexRoute}


def parse_strict_route(provider, model, task, reasoning_config):
    """Admit one qualified strict route; reasoning overrides exist only where qualified."""
    route = _STRICT_ROUTES.get(provider)
    if route is not None:
        return route.parse(provider, model, task, reasoning_config)
    if reasoning_config is not None:
        raise ValueError("strict_route does not support reasoning overrides on this route")
    return StrictTextRoute.parse(provider, model, task)


def _plan_aux_call(
    task: Optional[str], *, async_mode: bool, provider: Optional[str], model: Optional[str],
    base_url: Optional[str], api_key: Optional[str], main_runtime: Optional[dict[str, Any]],
    messages: list, temperature: Optional[float], max_tokens: Optional[int], tools: Optional[list],
    timeout: Optional[float], extra_body: Optional[dict], reasoning_config: Optional[dict],
    extra_headers: Optional[dict[str, str]], api_mode: Optional[str],
    route_info: Optional[dict[str, str]], strict_route: bool = False,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Shared head of both call impls: prepare the request and bundle the kwargs the recovery
    drivers pass to ``_retry_same_provider_*`` / ``_call_fallback_candidate_*``. One immutable
    runtime snapshot for keying/resolution/retries/fallbacks, so a concurrent /model switch
    can't mix key and client from different runtimes."""
    from agent import auxiliary_client as ac  # lazy: the dispatcher imports this wire helper

    main_runtime = ac._normalize_main_runtime(main_runtime)
    route = parse_strict_route(provider, model, task, reasoning_config) if strict_route else None
    try:
        req = ac._prepare_aux_request(
            task, provider=provider, model=model, base_url=base_url, api_key=api_key,
            main_runtime=main_runtime, messages=messages, temperature=temperature,
            max_tokens=max_tokens, tools=tools, timeout=timeout, extra_body=extra_body,
            reasoning_config=reasoning_config, extra_headers=extra_headers,
            api_mode=api_mode, route_info=route_info, async_mode=async_mode, strict_route=route,
        )
    except BaseException:
        # Refused after allocation (client/request checks): the caller never received ownership.
        if route is not None:
            route.release()
        raise
    candidate_kwargs = dict(
        task=task, messages=messages, temperature=temperature, max_tokens=max_tokens,
        tools=tools, effective_timeout=req.effective_timeout,
        effective_extra_body=req.effective_extra_body, reasoning_config=reasoning_config,
    )
    retry_kwargs = dict(
        candidate_kwargs, resolved_base_url=req.resolved_base_url,
        resolved_api_key=req.resolved_api_key, resolved_api_mode=req.resolved_api_mode,
        main_runtime=main_runtime, final_model=req.final_model, extra_headers=extra_headers,
    )
    return req, retry_kwargs, candidate_kwargs


def prepare_chat_messages(client, kwargs: dict) -> dict:
    """Sanitize actual Chat Completions SDK requests, not native adapter replay.

    Auxiliary and MoA callers can retain a prepared request before the virtual
    transport sanitizes its copy. The resolved SDK client identifies the wire;
    native Messages/Responses adapters must retain their reasoning sidecars.
    """
    if not isinstance(client, (OpenAI, AsyncOpenAI)) or "messages" not in kwargs:
        return kwargs
    from agent.reasoning_carriers import shape_wire_carriers

    base_url = str(getattr(client, "base_url", "") or "")
    messages = ChatCompletionsTransport().convert_messages(
        shape_wire_carriers(kwargs["messages"], model=kwargs.get("model"), base_url=base_url),
        model=kwargs.get("model"), base_url=base_url,
    )
    return {**kwargs, "messages": messages}


def relay_chat_metadata(metadata: dict) -> dict:
    """Relay metadata for an auxiliary attempt.

    Relay intercepts ``client.chat.completions.create``, so it decodes a chat-completions
    request even when the adapter speaks Responses or Messages to its provider.
    """
    return {**metadata, "api_mode": "chat_completions"}
