"""
Structured Logging Configuration.

Provides structured logging with JSON output, correlation IDs,
and automatic context propagation for distributed tracing.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from typing import Any

import structlog

from src.config import get_settings


def setup_logging(
    level: str | None = None,
    json_output: bool | None = None,
    add_console: bool = True,
) -> None:
    """
    Configure structured logging for the application.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR).
        json_output: Whether to output JSON format.
        add_console: Whether to add console handler.
    """
    settings = get_settings()
    
    log_level = level or settings.log_level.value
    use_json = json_output if json_output is not None else settings.is_production
    
    # Configure standard library logging
    logging.basicConfig(
        format="%(message)s",
        level=getattr(logging, log_level),
        stream=sys.stdout,
        force=True,
    )
    
    # Configure structlog processors
    shared_processors: list[Any] = [
        # Add log level
        structlog.stdlib.add_log_level,
        # Add logger name
        structlog.stdlib.add_logger_name,
        # Add timestamp
        structlog.processors.TimeStamper(fmt="iso"),
        # Add caller info in debug mode
        structlog.processors.CallsiteParameterAdder(
            [
                structlog.processors.CallsiteParameter.FILENAME,
                structlog.processors.CallsiteParameter.LINENO,
                structlog.processors.CallsiteParameter.FUNC_NAME,
            ]
        ) if settings.debug else structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        # Process stack info
        structlog.processors.StackInfoRenderer(),
        # Format exceptions
        structlog.processors.format_exc_info,
        # Unwrap event dict
        structlog.processors.UnicodeDecoder(),
    ]
    
    if use_json:
        # JSON output for production
        processors = shared_processors + [
            structlog.processors.JSONRenderer()
        ]
    else:
        # Pretty console output for development
        processors = shared_processors + [
            structlog.dev.ConsoleRenderer(
                colors=True,
                exception_formatter=structlog.dev.plain_traceback,
            )
        ]
    
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """
    Get a structured logger.
    
    Args:
        name: Logger name (defaults to calling module).
        
    Returns:
        Configured structlog logger.
    """
    return structlog.get_logger(name)


class ContextLogger:
    """
    Logger with automatic context management.
    
    Supports adding context that persists across log calls
    within the same scope.
    """
    
    def __init__(self, name: str | None = None) -> None:
        self._logger = get_logger(name)
        self._context: dict[str, Any] = {}
    
    def bind(self, **kwargs: Any) -> "ContextLogger":
        """Bind context variables."""
        self._context.update(kwargs)
        return self
    
    def unbind(self, *keys: str) -> "ContextLogger":
        """Unbind context variables."""
        for key in keys:
            self._context.pop(key, None)
        return self
    
    def clear_context(self) -> "ContextLogger":
        """Clear all bound context."""
        self._context.clear()
        return self
    
    def _log(self, level: str, event: str, **kwargs: Any) -> None:
        """Log with context."""
        merged = {**self._context, **kwargs}
        getattr(self._logger, level)(event, **merged)
    
    def debug(self, event: str, **kwargs: Any) -> None:
        """Log debug message."""
        self._log("debug", event, **kwargs)
    
    def info(self, event: str, **kwargs: Any) -> None:
        """Log info message."""
        self._log("info", event, **kwargs)
    
    def warning(self, event: str, **kwargs: Any) -> None:
        """Log warning message."""
        self._log("warning", event, **kwargs)
    
    def error(self, event: str, **kwargs: Any) -> None:
        """Log error message."""
        self._log("error", event, **kwargs)
    
    def critical(self, event: str, **kwargs: Any) -> None:
        """Log critical message."""
        self._log("critical", event, **kwargs)
    
    def exception(self, event: str, **kwargs: Any) -> None:
        """Log exception with traceback."""
        self._log("exception", event, exc_info=True, **kwargs)


class AgentLogger(ContextLogger):
    """
    Specialized logger for agent operations.
    
    Provides convenience methods for common agent logging patterns.
    """
    
    def __init__(self, agent_name: str, agent_id: str) -> None:
        super().__init__("agent")
        self.bind(agent_name=agent_name, agent_id=agent_id)
    
    def step_start(self, step: str, **kwargs: Any) -> None:
        """Log start of agent step."""
        self.info(f"Step started: {step}", step=step, **kwargs)
    
    def step_complete(self, step: str, duration_ms: float, **kwargs: Any) -> None:
        """Log completion of agent step."""
        self.info(
            f"Step completed: {step}",
            step=step,
            duration_ms=duration_ms,
            **kwargs
        )
    
    def tool_call(
        self,
        tool_name: str,
        success: bool,
        duration_ms: float,
        **kwargs: Any
    ) -> None:
        """Log tool call result."""
        level = "info" if success else "warning"
        self._log(
            level,
            f"Tool call: {tool_name}",
            tool=tool_name,
            success=success,
            duration_ms=duration_ms,
            **kwargs
        )
    
    def llm_call(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        duration_ms: float,
        **kwargs: Any
    ) -> None:
        """Log LLM call."""
        self.info(
            f"LLM call: {model}",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            duration_ms=duration_ms,
            **kwargs
        )
    
    def approval_requested(self, action: str, **kwargs: Any) -> None:
        """Log approval request."""
        self.warning(
            f"Approval requested: {action}",
            action=action,
            requires_approval=True,
            **kwargs
        )
    
    def approval_received(self, action: str, approved: bool, **kwargs: Any) -> None:
        """Log approval decision."""
        self.info(
            f"Approval {'granted' if approved else 'denied'}: {action}",
            action=action,
            approved=approved,
            **kwargs
        )


class AuditLogger:
    """
    Audit logger for security-sensitive operations.
    
    All logs are written to a separate audit log with
    additional security context.
    """
    
    def __init__(self) -> None:
        self._logger = get_logger("audit")
    
    def log(
        self,
        action: str,
        actor: str,
        resource: str,
        success: bool,
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Log an audit event.
        
        Args:
            action: Action performed.
            actor: Who/what performed the action.
            resource: Resource acted upon.
            success: Whether action succeeded.
            details: Additional details.
        """
        self._logger.info(
            f"AUDIT: {action}",
            audit=True,
            action=action,
            actor=actor,
            resource=resource,
            success=success,
            details=details or {},
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
    
    def tool_execution(
        self,
        tool_name: str,
        agent_id: str,
        arguments: dict[str, Any],
        result: Any,
        success: bool,
    ) -> None:
        """Log tool execution for audit."""
        self.log(
            action=f"tool_execute:{tool_name}",
            actor=f"agent:{agent_id}",
            resource=tool_name,
            success=success,
            details={
                "arguments": str(arguments)[:1000],
                "result_type": type(result).__name__,
            }
        )
    
    def file_access(
        self,
        path: str,
        operation: str,
        agent_id: str,
        success: bool,
    ) -> None:
        """Log file access for audit."""
        self.log(
            action=f"file_{operation}",
            actor=f"agent:{agent_id}",
            resource=path,
            success=success,
        )
    
    def approval_event(
        self,
        action: str,
        approver: str,
        approved: bool,
        agent_id: str,
    ) -> None:
        """Log approval event for audit."""
        self.log(
            action="approval",
            actor=approver,
            resource=f"agent:{agent_id}:action:{action}",
            success=approved,
            details={"approved": approved},
        )
