"""
Distributed Tracing for Agent Operations.

Provides OpenTelemetry-based tracing for agent steps, tool executions,
and LLM calls with automatic context propagation.
"""

from __future__ import annotations

import functools
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from typing import Any, Callable, TypeVar

import structlog

from src.config import get_settings

logger = structlog.get_logger(__name__)
F = TypeVar("F", bound=Callable[..., Any])


class TracingManager:
    """
    Central manager for OpenTelemetry tracing.
    
    Initializes the tracing provider and provides utilities
    for creating spans and propagating context.
    """
    
    def __init__(self) -> None:
        self.settings = get_settings()
        self._tracer: Any = None
        self._provider: Any = None
        self._initialized = False
    
    def initialize(self) -> None:
        """Initialize the OpenTelemetry tracer."""
        if self._initialized:
            return
        
        try:
            from opentelemetry import trace
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            from opentelemetry.sdk.resources import Resource
            
            # Create resource with service info
            resource = Resource.create({
                "service.name": self.settings.otlp_service_name,
                "service.version": "0.1.0",
                "deployment.environment": self.settings.environment.value,
            })
            
            # Create tracer provider
            self._provider = TracerProvider(resource=resource)
            
            # Add OTLP exporter if configured
            if self.settings.otlp_endpoint:
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
                
                exporter = OTLPSpanExporter(endpoint=self.settings.otlp_endpoint)
                processor = BatchSpanProcessor(exporter)
                self._provider.add_span_processor(processor)
            
            # Register provider
            trace.set_tracer_provider(self._provider)
            
            # Get tracer
            self._tracer = trace.get_tracer(
                "agentic-system",
                "0.1.0"
            )
            
            self._initialized = True
            logger.info(
                "Tracing initialized",
                endpoint=self.settings.otlp_endpoint
            )
            
        except ImportError:
            logger.warning("OpenTelemetry not available, tracing disabled")
            self._tracer = NoOpTracer()
            self._initialized = True
    
    def get_tracer(self) -> Any:
        """Get the configured tracer."""
        if not self._initialized:
            self.initialize()
        return self._tracer
    
    def shutdown(self) -> None:
        """Shutdown the tracer provider."""
        if self._provider:
            self._provider.shutdown()
        self._initialized = False


class NoOpTracer:
    """No-operation tracer for when OpenTelemetry is not available."""
    
    @contextmanager
    def start_as_current_span(
        self,
        name: str,
        **kwargs: Any,
    ):
        """No-op span context manager."""
        yield NoOpSpan()
    
    def start_span(self, name: str, **kwargs: Any):
        """No-op span creation."""
        return NoOpSpan()


class NoOpSpan:
    """No-operation span."""
    
    def set_attribute(self, key: str, value: Any) -> None:
        """No-op set attribute."""
        pass
    
    def set_status(self, status: Any) -> None:
        """No-op set status."""
        pass
    
    def record_exception(self, exception: Exception) -> None:
        """No-op record exception."""
        pass
    
    def add_event(self, name: str, **kwargs: Any) -> None:
        """No-op add event."""
        pass
    
    def end(self) -> None:
        """No-op end span."""
        pass
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        pass


# Global tracing manager instance
_tracing_manager: TracingManager | None = None


def get_tracing_manager() -> TracingManager:
    """Get the global tracing manager."""
    global _tracing_manager
    if _tracing_manager is None:
        _tracing_manager = TracingManager()
    return _tracing_manager


@contextmanager
def span(
    name: str,
    attributes: dict[str, Any] | None = None,
    record_exception: bool = True,
):
    """
    Create a tracing span context manager.
    
    Args:
        name: Name of the span.
        attributes: Optional attributes to set on the span.
        record_exception: Whether to record exceptions.
    """
    tracer = get_tracing_manager().get_tracer()
    
    with tracer.start_as_current_span(name) as current_span:
        if attributes:
            for key, value in attributes.items():
                current_span.set_attribute(key, value)
        
        try:
            yield current_span
        except Exception as e:
            if record_exception:
                current_span.record_exception(e)
            raise


@asynccontextmanager
async def async_span(
    name: str,
    attributes: dict[str, Any] | None = None,
    record_exception: bool = True,
):
    """
    Create an async tracing span context manager.
    
    Args:
        name: Name of the span.
        attributes: Optional attributes to set on the span.
        record_exception: Whether to record exceptions.
    """
    tracer = get_tracing_manager().get_tracer()
    
    with tracer.start_as_current_span(name) as current_span:
        if attributes:
            for key, value in attributes.items():
                current_span.set_attribute(key, value)
        
        try:
            yield current_span
        except Exception as e:
            if record_exception:
                current_span.record_exception(e)
            raise


def trace_agent_step(step_name: str | None = None):
    """
    Decorator to trace agent steps.
    
    Args:
        step_name: Optional custom name for the span.
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            name = step_name or func.__name__
            async with async_span(name, {"agent.step": name}):
                return await func(*args, **kwargs)
        
        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            name = step_name or func.__name__
            with span(name, {"agent.step": name}):
                return func(*args, **kwargs)
        
        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper  # type: ignore
        return sync_wrapper  # type: ignore
    
    return decorator


def trace_tool_call(tool_name: str):
    """
    Decorator to trace tool calls.
    
    Args:
        tool_name: Name of the tool being called.
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            async with async_span(
                f"tool.{tool_name}",
                {
                    "tool.name": tool_name,
                    "tool.args": str(kwargs)[:1000],
                }
            ):
                return await func(*args, **kwargs)
        
        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            with span(
                f"tool.{tool_name}",
                {
                    "tool.name": tool_name,
                    "tool.args": str(kwargs)[:1000],
                }
            ):
                return func(*args, **kwargs)
        
        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper  # type: ignore
        return sync_wrapper  # type: ignore
    
    return decorator


def trace_llm_call(
    model: str,
    provider: str,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
):
    """
    Create a span for LLM calls with token tracking.
    
    Args:
        model: Model name.
        provider: Provider name.
        input_tokens: Number of input tokens.
        output_tokens: Number of output tokens.
    """
    attributes = {
        "llm.model": model,
        "llm.provider": provider,
        "gen_ai.request.model": model,
    }
    
    if input_tokens is not None:
        attributes["llm.input_tokens"] = input_tokens
        attributes["gen_ai.usage.input_tokens"] = input_tokens
    
    if output_tokens is not None:
        attributes["llm.output_tokens"] = output_tokens
        attributes["gen_ai.usage.output_tokens"] = output_tokens
    
    return span(f"llm.{provider}.{model}", attributes)
