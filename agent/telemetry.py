"""Record agent spans locally and pass them to a configured OpenTelemetry provider."""

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from datetime import UTC, datetime
from secrets import randbits
from threading import Lock
from time import perf_counter_ns

from opentelemetry import trace

from auth.security import owner_id


TRACER = trace.get_tracer("sterlet.agent")
TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens")
_ACTIVE_SPAN: ContextVar["_RecordedSpan | None"] = ContextVar("sterlet_span", default=None)


def merge_usage(previous: dict | None, current: dict) -> dict:
    if previous is None:
        return current.copy()
    return {
        **{key: previous[key] + current[key] for key in TOKEN_FIELDS},
        "source": "provider" if previous["source"] == current["source"] == "provider" else "estimated",
    }


class TraceRecorder:
    """Keep a bounded history of completed traces, shared across requests."""

    def __init__(self, capacity: int = 50):
        self._traces: deque[dict] = deque(maxlen=capacity)
        self._lock = Lock()

    def _append(self, entry: dict) -> None:
        with self._lock:
            self._traces.append(entry)

    def recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            owner = owner_id()
            own = (item for item in reversed(self._traces) if item["owner_id"] == owner)
            ordered = sorted(own, key=lambda item: item["started_at"], reverse=True)
            return deepcopy(ordered[:max(0, limit)])

    def __len__(self) -> int:
        with self._lock:
            owner = owner_id()
            return sum(item["owner_id"] == owner for item in self._traces)


TRACE_RECORDER = TraceRecorder()


def _start_otel_span(name: str) -> trace.Span:
    parent = trace.get_current_span().get_span_context()
    otel_span = TRACER.start_span(name, record_exception=False, set_status_on_exception=False)
    context = otel_span.get_span_context()
    if context.is_valid and context.span_id != parent.span_id:
        return otel_span

    # The API-only tracer returns the parent span or an invalid span. Assign IDs
    # locally so the same current-span context works with or without an exporter.
    return trace.NonRecordingSpan(trace.SpanContext(
        trace_id=parent.trace_id or randbits(128) or 1,
        span_id=randbits(64) or 1,
        is_remote=False,
        trace_flags=parent.trace_flags,
        trace_state=parent.trace_state,
    ))


class _RecordedSpan:
    def __init__(self, name: str, turn=None, parent_id: str | None = None):
        self.turn = turn
        self.started = perf_counter_ns()
        self.otel_span = _start_otel_span(name)
        context = self.otel_span.get_span_context()
        self.trace_id = trace.format_trace_id(context.trace_id)
        self.entry = {
            "span_id": trace.format_span_id(context.span_id),
            "parent_span_id": parent_id,
            "name": name,
            "started_at": datetime.now(UTC).isoformat(),
            "status": "ok",
            "attributes": {},
        }

    def set_attribute(self, key: str, value: str | int | float | bool) -> None:
        self.entry["attributes"][key] = value
        self.otel_span.set_attribute(key, value)

    def set_status(self, status: str) -> None:
        self.entry["status"] = status

    @contextmanager
    def activate(self):
        token = _ACTIVE_SPAN.set(self)
        try:
            with trace.use_span(self.otel_span, record_exception=False, set_status_on_exception=False):
                yield self
        finally:
            _ACTIVE_SPAN.reset(token)

    def end(self) -> None:
        status = self.entry["status"]
        duration_ms = round((perf_counter_ns() - self.started) / 1_000_000, 3)
        self.entry["duration_ms"] = duration_ms
        self.otel_span.set_attribute("duration_ms", duration_ms)
        self.otel_span.set_attribute("status", status)
        code = trace.StatusCode.OK if status in {"ok", "completed", "approval_required"} else trace.StatusCode.ERROR
        self.otel_span.set_status(trace.Status(code))
        self.otel_span.end()


class TurnTrace:
    """Collect the spans of a single request until its result is known."""

    def __init__(self, session_id: str, recorder: TraceRecorder):
        self._root = _RecordedSpan("sterlet.turn", turn=self)
        self._session_id = session_id
        self._owner_id = owner_id()
        self._recorder = recorder
        self._children: list[_RecordedSpan] = []
        self._lock = Lock()
        self._finished = False

    @property
    def trace_id(self) -> str:
        return self._root.trace_id

    def activate(self):
        return self._root.activate()

    def _record_child(self, child: _RecordedSpan) -> None:
        with self._lock:
            if not self._finished:
                self._children.append(child)

    def finish(self, status: str) -> None:
        with self._lock:
            if self._finished:
                return
            self._finished = True
            children = sorted(self._children, key=lambda child: child.started)
        self._root.set_status(status)
        self._root.end()
        root = self._root.entry
        usage = None
        tools = []
        for child in children:
            name, attributes = child.entry["name"], child.entry["attributes"]
            if name in {"sterlet.llm", "sterlet.deep.synthesizer"} and "usage_source" in attributes:
                usage = merge_usage(usage, {
                    **{key: attributes[key] for key in TOKEN_FIELDS},
                    "source": attributes["usage_source"],
                })
            elif name.startswith("sterlet.tool.") and "tool" in attributes:
                tools.append(attributes["tool"])
        self._recorder._append({
            "trace_id": self.trace_id,
            "owner_id": self._owner_id,
            "session_id": self._session_id,
            "started_at": root["started_at"],
            "duration_ms": root["duration_ms"],
            "status": status,
            "tools_used": list(dict.fromkeys(tools)),
            "usage": usage,
            "spans": [root, *(child.entry for child in children)],
        })


def start_turn(session_id: str) -> TurnTrace:
    return TurnTrace(session_id, TRACE_RECORDER)


def current_trace_id() -> str | None:
    current = _ACTIVE_SPAN.get()
    return current.turn.trace_id if current is not None and current.turn is not None else None


@contextmanager
def span(name: str, **attributes):
    """Track work using operational metadata such as counts and tool names."""
    parent = _ACTIVE_SPAN.get()
    turn = parent.turn if parent is not None else None
    child = _RecordedSpan(name, turn, parent.entry["span_id"] if parent is not None else None)
    try:
        for key, value in attributes.items():
            child.set_attribute(key, value)
        with child.activate():
            yield child
    except BaseException:
        child.set_status("error")
        raise
    finally:
        child.end()
        if turn is not None:
            turn._record_child(child)
