"""LLM provider abstraction.

A declarative capability table rather than model-name conditionals — the same shape
as CCXT's ``has`` and Freqtrade's ``_ft_has``. Three domains, one answer: adding a
provider quirk means editing a table, not editing dispatch logic.

The default provider is ``NullLLMProvider``, which returns a neutral, degraded
response. That is not a placeholder: it is the posture the whole design assumes.
Every strategy must work with no AI at all (ADR-010), so "no provider configured"
must be an ordinary operating mode rather than an error.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

__all__ = [
    "LLMProvider",
    "LLMResponse",
    "ModelCapabilities",
    "NullLLMProvider",
    "ScriptedLLMProvider",
    "get_capabilities",
]


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    """What a model accepts at the API level.

    One table is the single place that knows which model rejects which parameter.
    Client code consults it instead of hardcoding model-name ``if`` ladders.
    """

    supports_tool_choice: bool = True
    supports_json_mode: bool = True
    supports_json_schema: bool = True
    preferred_structured_method: str = "json_schema"
    max_context_tokens: int = 128_000
    max_output_tokens: int = 8_192
    cost_per_input_token: Decimal = Decimal(0)
    cost_per_output_token: Decimal = Decimal(0)


_CAPABILITIES: dict[str, ModelCapabilities] = {
    "null": ModelCapabilities(
        supports_tool_choice=False,
        supports_json_mode=False,
        supports_json_schema=False,
        preferred_structured_method="none",
    ),
    "scripted": ModelCapabilities(preferred_structured_method="json_schema"),
}


def get_capabilities(provider: str) -> ModelCapabilities:
    """Capabilities for a provider, defaulting conservatively.

    An unknown provider gets the *restrictive* default: assuming a capability the
    model lacks fails at request time in production, whereas assuming it lacks one
    it has merely costs a fallback path.
    """
    return _CAPABILITIES.get(
        provider.lower(),
        ModelCapabilities(
            supports_tool_choice=False,
            supports_json_mode=False,
            supports_json_schema=False,
            preferred_structured_method="none",
        ),
    )


def register_capabilities(provider: str, capabilities: ModelCapabilities) -> None:
    _CAPABILITIES[provider.lower()] = capabilities


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """A structured response.

    ``degraded`` is the important field: it distinguishes "the model said neutral"
    from "the model failed and we substituted neutral". Collapsing the two would
    make an outage indistinguishable from an opinion.
    """

    content: dict[str, Any]
    raw_text: str = ""
    model_key: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    degraded: bool = False
    error: str = ""

    @property
    def cost(self) -> Decimal:
        capabilities = get_capabilities(self.model_key.split(":")[0] if self.model_key else "")
        return (
            Decimal(self.input_tokens) * capabilities.cost_per_input_token
            + Decimal(self.output_tokens) * capabilities.cost_per_output_token
        )


class LLMProvider(ABC):
    """Port for a structured-output language model."""

    @property
    @abstractmethod
    def model_key(self) -> str:
        """``provider:model``. Recorded on every output for provenance."""

    @property
    def capabilities(self) -> ModelCapabilities:
        return get_capabilities(self.model_key.split(":")[0])

    @abstractmethod
    def complete(
        self, *, system: str, user: str, schema: dict[str, Any], timeout_ns: int
    ) -> LLMResponse:
        """Return a structured response, or a degraded one.

        Implementations **must not raise** for model failures. A timeout, a
        malformed response, or a schema violation returns
        ``degraded=True`` with a neutral payload, so an AI failure degrades the
        system rather than taking it down.
        """


class NullLLMProvider(LLMProvider):
    """No model. The default, and a legitimate production configuration."""

    @property
    def model_key(self) -> str:
        return "null:none"

    def complete(
        self, *, system: str, user: str, schema: dict[str, Any], timeout_ns: int
    ) -> LLMResponse:
        return LLMResponse(
            content={}, model_key=self.model_key, degraded=True, error="no provider configured"
        )


@dataclass
class ScriptedLLMProvider(LLMProvider):
    """A deterministic provider driven by a script of responses.

    Used for tests and offline research. Determinism is the point: an LLM-shaped
    component that cannot be replayed cannot be tested, and the containment
    properties are exactly what must be tested.
    """

    responses: list[dict[str, Any]] = field(default_factory=list)
    name: str = "scripted:v1"
    fail_after: int | None = None
    calls: int = 0

    @property
    def model_key(self) -> str:
        return self.name

    def complete(
        self, *, system: str, user: str, schema: dict[str, Any], timeout_ns: int
    ) -> LLMResponse:
        self.calls += 1
        # Simulated provider failure. The contract is that it degrades, never raises.
        if self.fail_after is not None and self.calls > self.fail_after:
            return LLMResponse(
                content={},
                model_key=self.model_key,
                degraded=True,
                error="simulated provider failure",
            )
        if not self.responses:
            return LLMResponse(
                content={}, model_key=self.model_key, degraded=True, error="no scripted response"
            )
        payload = self.responses[(self.calls - 1) % len(self.responses)]
        return LLMResponse(
            content=dict(payload),
            raw_text=json.dumps(payload),
            model_key=self.model_key,
            input_tokens=len(system) // 4 + len(user) // 4,
            output_tokens=len(json.dumps(payload)) // 4,
        )
