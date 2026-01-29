"""
Metrics Collection for Agent Operations.

Provides counters, gauges, and histograms for tracking
agent performance, resource usage, and operational metrics.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Callable

import structlog

from src.config import get_settings

logger = structlog.get_logger(__name__)


@dataclass
class MetricPoint:
    """A single metric data point."""
    value: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    labels: dict[str, str] = field(default_factory=dict)


class Counter:
    """
    Monotonically increasing counter metric.
    
    Useful for counting events like requests, errors, etc.
    """
    
    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description
        self._values: dict[tuple[tuple[str, str], ...], float] = defaultdict(float)
        self._lock = Lock()
    
    def inc(self, value: float = 1.0, **labels: str) -> None:
        """Increment the counter."""
        if value < 0:
            raise ValueError("Counter can only be incremented")
        
        key = tuple(sorted(labels.items()))
        with self._lock:
            self._values[key] += value
    
    def get(self, **labels: str) -> float:
        """Get current counter value."""
        key = tuple(sorted(labels.items()))
        with self._lock:
            return self._values[key]
    
    def collect(self) -> list[MetricPoint]:
        """Collect all counter values."""
        with self._lock:
            return [
                MetricPoint(
                    value=value,
                    labels=dict(key),
                )
                for key, value in self._values.items()
            ]


class Gauge:
    """
    Gauge metric that can go up or down.
    
    Useful for current values like active connections, queue size, etc.
    """
    
    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description
        self._values: dict[tuple[tuple[str, str], ...], float] = {}
        self._lock = Lock()
    
    def set(self, value: float, **labels: str) -> None:
        """Set gauge value."""
        key = tuple(sorted(labels.items()))
        with self._lock:
            self._values[key] = value
    
    def inc(self, value: float = 1.0, **labels: str) -> None:
        """Increment gauge."""
        key = tuple(sorted(labels.items()))
        with self._lock:
            self._values[key] = self._values.get(key, 0) + value
    
    def dec(self, value: float = 1.0, **labels: str) -> None:
        """Decrement gauge."""
        key = tuple(sorted(labels.items()))
        with self._lock:
            self._values[key] = self._values.get(key, 0) - value
    
    def get(self, **labels: str) -> float:
        """Get current gauge value."""
        key = tuple(sorted(labels.items()))
        with self._lock:
            return self._values.get(key, 0)
    
    def collect(self) -> list[MetricPoint]:
        """Collect all gauge values."""
        with self._lock:
            return [
                MetricPoint(
                    value=value,
                    labels=dict(key),
                )
                for key, value in self._values.items()
            ]


class Histogram:
    """
    Histogram metric for measuring distributions.
    
    Useful for latencies, sizes, etc.
    """
    
    DEFAULT_BUCKETS = (
        0.005, 0.01, 0.025, 0.05, 0.075,
        0.1, 0.25, 0.5, 0.75,
        1.0, 2.5, 5.0, 7.5, 10.0,
        float("inf"),
    )
    
    def __init__(
        self,
        name: str,
        description: str = "",
        buckets: tuple[float, ...] | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.buckets = buckets or self.DEFAULT_BUCKETS
        self._data: dict[tuple[tuple[str, str], ...], list[float]] = defaultdict(list)
        self._lock = Lock()
    
    def observe(self, value: float, **labels: str) -> None:
        """Record an observation."""
        key = tuple(sorted(labels.items()))
        with self._lock:
            self._data[key].append(value)
    
    def time(self, **labels: str) -> "HistogramTimer":
        """Create a timer context manager."""
        return HistogramTimer(self, labels)
    
    def get_stats(self, **labels: str) -> dict[str, float]:
        """Get statistical summary."""
        key = tuple(sorted(labels.items()))
        with self._lock:
            values = self._data.get(key, [])
            if not values:
                return {"count": 0}
            
            sorted_vals = sorted(values)
            return {
                "count": len(values),
                "sum": sum(values),
                "min": min(values),
                "max": max(values),
                "avg": sum(values) / len(values),
                "p50": sorted_vals[len(values) // 2],
                "p95": sorted_vals[int(len(values) * 0.95)] if len(values) >= 20 else sorted_vals[-1],
                "p99": sorted_vals[int(len(values) * 0.99)] if len(values) >= 100 else sorted_vals[-1],
            }
    
    def collect(self) -> list[dict[str, Any]]:
        """Collect histogram data."""
        with self._lock:
            return [
                {
                    "labels": dict(key),
                    "buckets": self._compute_buckets(values),
                    "count": len(values),
                    "sum": sum(values) if values else 0,
                }
                for key, values in self._data.items()
            ]
    
    def _compute_buckets(self, values: list[float]) -> dict[float, int]:
        """Compute bucket counts."""
        buckets: dict[float, int] = {b: 0 for b in self.buckets}
        for v in values:
            for b in self.buckets:
                if v <= b:
                    buckets[b] += 1
                    break
        return buckets


class HistogramTimer:
    """Context manager for timing histogram observations."""
    
    def __init__(self, histogram: Histogram, labels: dict[str, str]) -> None:
        self.histogram = histogram
        self.labels = labels
        self._start: float | None = None
    
    def __enter__(self) -> "HistogramTimer":
        self._start = time.perf_counter()
        return self
    
    def __exit__(self, *args: Any) -> None:
        if self._start is not None:
            duration = time.perf_counter() - self._start
            self.histogram.observe(duration, **self.labels)


class MetricsCollector:
    """
    Central collector for all application metrics.
    
    Provides pre-defined metrics for agent operations and
    methods to access and export metric data.
    """
    
    def __init__(self) -> None:
        self.settings = get_settings()
        
        # Agent metrics
        self.agent_runs = Counter(
            "agent_runs_total",
            "Total number of agent runs"
        )
        self.agent_steps = Counter(
            "agent_steps_total",
            "Total number of agent steps"
        )
        self.agent_errors = Counter(
            "agent_errors_total",
            "Total number of agent errors"
        )
        self.active_agents = Gauge(
            "active_agents",
            "Number of currently active agents"
        )
        self.agent_run_duration = Histogram(
            "agent_run_duration_seconds",
            "Agent run duration in seconds"
        )
        
        # Tool metrics
        self.tool_calls = Counter(
            "tool_calls_total",
            "Total number of tool calls"
        )
        self.tool_errors = Counter(
            "tool_errors_total",
            "Total number of tool errors"
        )
        self.tool_duration = Histogram(
            "tool_duration_seconds",
            "Tool execution duration in seconds"
        )
        
        # LLM metrics
        self.llm_calls = Counter(
            "llm_calls_total",
            "Total number of LLM calls"
        )
        self.llm_tokens_input = Counter(
            "llm_tokens_input_total",
            "Total input tokens"
        )
        self.llm_tokens_output = Counter(
            "llm_tokens_output_total",
            "Total output tokens"
        )
        self.llm_duration = Histogram(
            "llm_duration_seconds",
            "LLM call duration in seconds"
        )
        self.llm_cost = Counter(
            "llm_cost_usd_total",
            "Total LLM cost in USD"
        )
        
        # HITL metrics
        self.approvals_requested = Counter(
            "approvals_requested_total",
            "Total approval requests"
        )
        self.approvals_granted = Counter(
            "approvals_granted_total",
            "Total approvals granted"
        )
        self.approval_wait_time = Histogram(
            "approval_wait_time_seconds",
            "Time waiting for approval"
        )
        
        # Security metrics
        self.threats_detected = Counter(
            "threats_detected_total",
            "Total threats detected"
        )
        self.sandbox_executions = Counter(
            "sandbox_executions_total",
            "Total sandboxed executions"
        )
        self.sandbox_failures = Counter(
            "sandbox_failures_total",
            "Total sandbox execution failures"
        )
    
    def record_agent_run(
        self,
        agent_name: str,
        success: bool,
        duration_seconds: float,
        steps: int,
    ) -> None:
        """Record an agent run."""
        self.agent_runs.inc(agent=agent_name, status="success" if success else "error")
        self.agent_steps.inc(steps, agent=agent_name)
        self.agent_run_duration.observe(duration_seconds, agent=agent_name)
        
        if not success:
            self.agent_errors.inc(agent=agent_name)
    
    def record_tool_call(
        self,
        tool_name: str,
        success: bool,
        duration_seconds: float,
    ) -> None:
        """Record a tool call."""
        self.tool_calls.inc(tool=tool_name, status="success" if success else "error")
        self.tool_duration.observe(duration_seconds, tool=tool_name)
        
        if not success:
            self.tool_errors.inc(tool=tool_name)
    
    def record_llm_call(
        self,
        model: str,
        provider: str,
        input_tokens: int,
        output_tokens: int,
        duration_seconds: float,
        cost_usd: float = 0.0,
    ) -> None:
        """Record an LLM call."""
        labels = {"model": model, "provider": provider}
        
        self.llm_calls.inc(**labels)
        self.llm_tokens_input.inc(input_tokens, **labels)
        self.llm_tokens_output.inc(output_tokens, **labels)
        self.llm_duration.observe(duration_seconds, **labels)
        
        if cost_usd > 0:
            self.llm_cost.inc(cost_usd, **labels)
    
    def record_threat(self, threat_type: str, threat_level: str) -> None:
        """Record a detected threat."""
        self.threats_detected.inc(type=threat_type, level=threat_level)
    
    def get_summary(self) -> dict[str, Any]:
        """Get a summary of all metrics."""
        return {
            "agents": {
                "runs": self.agent_runs.collect(),
                "active": self.active_agents.collect(),
                "run_duration": self.agent_run_duration.get_stats(),
            },
            "tools": {
                "calls": self.tool_calls.collect(),
                "duration": self.tool_duration.get_stats(),
            },
            "llm": {
                "calls": self.llm_calls.collect(),
                "tokens_input": sum(p.value for p in self.llm_tokens_input.collect()),
                "tokens_output": sum(p.value for p in self.llm_tokens_output.collect()),
                "cost_usd": sum(p.value for p in self.llm_cost.collect()),
                "duration": self.llm_duration.get_stats(),
            },
            "security": {
                "threats": self.threats_detected.collect(),
                "sandbox_executions": sum(p.value for p in self.sandbox_executions.collect()),
            },
        }


# Global metrics collector instance
_metrics: MetricsCollector | None = None


def get_metrics() -> MetricsCollector:
    """Get the global metrics collector."""
    global _metrics
    if _metrics is None:
        _metrics = MetricsCollector()
    return _metrics
