"""Message hygiene at the resolved auxiliary client boundary."""

from __future__ import annotations

from typing import Any, Optional
from copy import deepcopy
from contextlib import contextmanager
from dataclasses import dataclass, field
import re
import threading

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

    @classmethod
    def parse(cls, provider, model, task):
        if task is not None or provider != "deepseek":
            raise ValueError("strict_route requires no task and the direct deepseek provider")
        if (not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", model)
                or model.lower() in {"auto", "default", "latest"}):
            raise ValueError("strict_route requires an explicit concrete model id")
        # The existing effective lookup owns precedence, enabled flags and aliases.
        # Run before cache key/pool/client work, with credential resolution disabled.
        config = load_config_readonly()
        if named_custom_provider_config_path(provider, config) is not None:
            raise ValueError("strict_route refuses a named-custom shadow of deepseek")
        if any(cfg_get(config, "model", field) for field in ("default_headers", "extra_headers")):
            raise ValueError("strict_route refuses configured SDK header overrides")
        return cls(provider, model, deepcopy(config))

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
    req = ac._prepare_aux_request(
        task, provider=provider, model=model, base_url=base_url, api_key=api_key,
        main_runtime=main_runtime, messages=messages, temperature=temperature,
        max_tokens=max_tokens, tools=tools, timeout=timeout, extra_body=extra_body,
        reasoning_config=reasoning_config, extra_headers=extra_headers,
        api_mode=api_mode, route_info=route_info, async_mode=async_mode, strict_route=strict_route,
    )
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
