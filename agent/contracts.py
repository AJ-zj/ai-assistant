"""Plugin contracts and build specifications for the Sterlet Agent microkernel.

Every capability ("body module") implements one of these minimal protocols or
registers a self-describing ToolSpec into a ToolRegistry. The Composition Root
(`agent.assembler.AgentAssembler`) wires the selected plugins into a LangGraph
runtime without embedding provider, retrieval, or verification details inside
the graph router itself.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

AgentMode = Literal["fast", "deep"]
RiskLevel = Literal["low", "read", "medium", "high"]
ApprovalPolicy = Literal["auto", "ask", "deny"]

# Legacy fallback mapping for tools constructed in older callers or tests
# that do not attach metadata directly onto the StructuredTool object.
DEFAULT_BUILTIN_RISKS: dict[str, str] = {
    "get_time": "low",
    "knowledge_search": "low",
    "web_search": "low",
    "web_fetch": "low",
    "scratchpad_list": "low",
    "scratchpad_read": "low",
    "scratchpad_write": "low",
    "code_interpreter": "high",
}


class ModelProvider(Protocol):
    """Port for constructing or supplying a chat model runnable."""

    def resolve(
        self,
        *,
        temperature: float = 0.5,
        max_tokens: int = 1024,
    ) -> Any:
        ...


@dataclass(frozen=True)
class ToolSpec:
    """Self-describing tool registration entry combining tool and safety policy."""

    tool: BaseTool
    risk: str = "medium"
    approval_policy: str = "auto"
    read_only: bool = False
    approval_identity: str | None = None

    @property
    def name(self) -> str:
        return self.tool.name

    def to_policy_dict(self) -> dict[str, Any]:
        return {
            "risk": self.risk,
            "approval_policy": self.approval_policy,
            "approval_identity": self.approval_identity,
        }

    @classmethod
    def from_tool(cls, tool: BaseTool) -> ToolSpec:
        """Build a ToolSpec from tool.metadata, falling back to DEFAULT_BUILTIN_RISKS."""
        metadata = getattr(tool, "metadata", None) or {}
        risk = metadata.get("risk") or DEFAULT_BUILTIN_RISKS.get(tool.name, "medium")
        approval_policy = metadata.get("approval_policy", "auto")
        if "read_only" in metadata:
            read_only = bool(metadata["read_only"])
        else:
            read_only = risk in {"low", "read"} and approval_policy == "auto"
        return cls(
            tool=tool,
            risk=risk,
            approval_policy=approval_policy,
            read_only=read_only,
            approval_identity=metadata.get("approval_identity"),
        )


class ToolRegistry:
    """Unified registry for built-in, scratchpad, and MCP tool plugins."""

    def __init__(self, tools: Iterable[BaseTool | ToolSpec] = ()):
        self._specs: dict[str, ToolSpec] = {}
        for item in tools:
            self.register(item)

    def register(self, item: BaseTool | ToolSpec) -> ToolSpec:
        spec = item if isinstance(item, ToolSpec) else ToolSpec.from_tool(item)
        self._specs[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def tools(self) -> list[BaseTool]:
        return [spec.tool for spec in self._specs.values()]

    def policies(self) -> dict[str, dict[str, Any]]:
        return {spec.name: spec.to_policy_dict() for spec in self._specs.values()}

    def read_only_names(self) -> set[str]:
        return {
            spec.name for spec in self._specs.values()
            if spec.read_only or spec.risk in {"low", "read"}
        }

    def filtered(self, *, exclude: Iterable[str] = ()) -> ToolRegistry:
        excluded = set(exclude)
        return ToolRegistry(spec for spec in self._specs.values() if spec.name not in excluded)

    def read_only_only(self) -> ToolRegistry:
        return ToolRegistry(
            spec for spec in self._specs.values()
            if (spec.read_only or spec.risk in {"low", "read"}) and spec.approval_policy == "auto"
        )

    def with_extra(self, extras: Iterable[BaseTool | ToolSpec]) -> ToolRegistry:
        merged = ToolRegistry(self._specs.values())
        for item in extras:
            merged.register(item)
        return merged


@dataclass
class TurnContext:
    """Prepared per-step prompt/context bundle returned by a ContextProvider."""

    messages: list
    compaction: dict[str, Any]
    visible_kbs: list[dict[str, Any]] | None
    general_only: bool
    scope: list[str]
    turn_user_text: str
    turn_kb_messages: list
    turn_kb_citations: bool
    missing_entities: list[str]
    included_memory_ids: set[str]
    evidence_text: str = ""


class ContextProvider(Protocol):
    """Port for assembling scoped knowledge catalog, memories, and compacted messages."""

    async def prepare(
        self,
        state: dict[str, Any],
        config: RunnableConfig,
        *,
        base_instructions: str,
        workspace_memory_path: str | Path | None,
        keep_recent_messages: int,
        extra_reminders: Iterable[str] = (),
    ) -> TurnContext:
        ...


@dataclass(frozen=True)
class GuardrailVerdict:
    """Outcome of checking a draft answer against grounding or entity rules."""

    name: str
    passed: bool
    correction_prompt: str = ""
    issues: tuple[str, ...] = ()


class Guardrail(Protocol):
    """Port for post-draft verification plugins shared by fast and deep modes."""

    name: str

    def check(
        self,
        *,
        answer_text: str,
        valid_indices: set[str],
        executed_tools: set[str],
        has_kb_docs: bool,
        missing_entities: list[str],
        turn_kb_citations: bool,
        telemetry: dict[str, Any],
        evidence_text: str = "",
    ) -> GuardrailVerdict:
        ...


@dataclass(frozen=True)
class AgentBuildSpec:
    """Configuration consumed by the single Composition Root (`AgentAssembler`)."""

    mode: AgentMode = "fast"
    model: Any = None
    tool_list: list[BaseTool] | None = None
    registry: ToolRegistry | None = None
    system_prompt: str = ""
    temperature: float = 0.5
    max_tokens: int = 1024
    recursion_limit: int = 12
    checkpointer: Any = None
    workspace_memory_path: str | Path | None = None
    keep_recent_messages: int = 4
    scratchpad_root: str | Path | None = None
    verifier_enabled: bool = True
    max_verify_attempts: int = 1
    max_plan_tasks: int = 4
    metadata: dict[str, Any] = field(default_factory=dict)
