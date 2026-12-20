"""Composition Root (`AgentAssembler`) for assembling Sterlet Agent runtimes.

This is the single assembly factory that wires decoupled plugins ("body modules")
— model provider, unified tool registry, context provider, and guardrails — into
either the low-latency `fast` LangGraph runtime or the `deep` DeepAgent runtime.
"""

from __future__ import annotations

from typing import Any

from agent.contracts import (
    AgentBuildSpec,
    ContextProvider,
    Guardrail,
    ModelProvider,
    ToolRegistry,
)
from agent.plugins import (
    CatalogContextProvider,
    OpenAICompatModelProvider,
    default_guardrails,
)


class AgentAssembler:
    """Single Composition Root assembling pluggable modules into a LangGraph agent."""

    def __init__(
        self,
        *,
        model_provider: ModelProvider | None = None,
        context_provider: ContextProvider | None = None,
        guardrails: list[Guardrail] | None = None,
    ):
        self.model_provider = model_provider or OpenAICompatModelProvider()
        self.context_provider = context_provider or CatalogContextProvider()
        self.guardrails = list(guardrails) if guardrails is not None else default_guardrails()

    def _resolve_model(self, spec: AgentBuildSpec) -> tuple[Any, str]:
        model = spec.model
        if model is None:
            model = self.model_provider.resolve(
                temperature=spec.temperature,
                max_tokens=spec.max_tokens,
            )
        model_name = getattr(model, "model_name", None)
        if not isinstance(model_name, str) or not model_name:
            model_name = type(model).__name__
        return model, model_name

    def _resolve_registry(self, spec: AgentBuildSpec) -> ToolRegistry:
        if spec.registry is not None:
            return spec.registry
        if spec.tool_list is not None:
            return ToolRegistry(spec.tool_list)
        from tools.tools_select import tools

        return ToolRegistry(tools)

    def assemble(self, spec: AgentBuildSpec):
        """Build the configured LangGraph runtime (`fast` or `deep`)."""
        model, model_name = self._resolve_model(spec)
        registry = self._resolve_registry(spec)
        if spec.mode == "deep":
            from agent.deep_graph import build_deep_agent_graph

            return build_deep_agent_graph(
                spec=spec,
                model=model,
                model_name=model_name,
                registry=registry,
                context_provider=self.context_provider,
                guardrails=self.guardrails,
            )
        if spec.mode != "fast":
            raise ValueError(f"不支持的 Agent 模式: {spec.mode}")
        from agent.graph import build_fast_agent_graph

        return build_fast_agent_graph(
            spec=spec,
            model=model,
            model_name=model_name,
            registry=registry,
            context_provider=self.context_provider,
            guardrails=self.guardrails,
        )


DEFAULT_ASSEMBLER = AgentAssembler()
