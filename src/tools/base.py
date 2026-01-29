"""
Base Tool Interface.

Provides abstract base classes and utilities for implementing
agent tools with consistent interfaces and validation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ToolCategory(str, Enum):
    """Tool categorization for organization and permissions."""
    FILE_SYSTEM = "file_system"
    NETWORK = "network"
    DATABASE = "database"
    BROWSER = "browser"
    CODE_EXECUTION = "code_execution"
    COMMUNICATION = "communication"
    KNOWLEDGE = "knowledge"
    HARDWARE = "hardware"
    SYSTEM = "system"


@dataclass
class ToolParameter:
    """Definition of a tool parameter."""
    name: str
    param_type: str  # "string", "integer", "boolean", "array", "object"
    description: str
    required: bool = True
    default: Any = None
    enum: list[str] | None = None
    
    def to_json_schema(self) -> dict[str, Any]:
        """Convert to JSON Schema format."""
        schema: dict[str, Any] = {
            "type": self.param_type,
            "description": self.description,
        }
        
        if self.default is not None:
            schema["default"] = self.default
        
        if self.enum:
            schema["enum"] = self.enum
        
        return schema


@dataclass
class ToolResult:
    """Result of a tool execution."""
    tool_call_id: str
    success: bool
    output: Any
    error: str | None = None
    execution_time_ms: float = 0.0
    requires_approval: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def success_result(
        cls,
        tool_call_id: str,
        output: Any,
        **metadata: Any
    ) -> "ToolResult":
        """Create a successful result."""
        return cls(
            tool_call_id=tool_call_id,
            success=True,
            output=output,
            metadata=metadata
        )
    
    @classmethod
    def error_result(
        cls,
        tool_call_id: str,
        error: str,
        **metadata: Any
    ) -> "ToolResult":
        """Create an error result."""
        return cls(
            tool_call_id=tool_call_id,
            success=False,
            output=None,
            error=error,
            metadata=metadata
        )


class BaseTool(ABC):
    """
    Abstract base class for all agent tools.
    
    Subclasses must implement the execute method and define
    the tool's name, description, and parameters.
    """
    
    # Tool identity
    name: str
    description: str
    category: ToolCategory
    
    # Permissions
    requires_approval: bool = False
    allowed_in_sandbox: bool = True
    
    # Rate limiting
    max_calls_per_minute: int = 60
    
    def __init__(self) -> None:
        self._parameters: list[ToolParameter] = []
        self._call_count = 0
        self._last_reset = datetime.now(timezone.utc)
    
    def add_parameter(self, param: ToolParameter) -> None:
        """Register a parameter for this tool."""
        self._parameters.append(param)
    
    def get_schema(self) -> dict[str, Any]:
        """Return the JSON schema for tool parameters."""
        properties = {}
        required = []
        
        for param in self._parameters:
            properties[param.name] = param.to_json_schema()
            if param.required:
                required.append(param.name)
        
        return {
            "type": "object",
            "properties": properties,
            "required": required,
        }
    
    def get_definition(self) -> dict[str, Any]:
        """Get the full tool definition for LLM function calling."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.get_schema(),
        }
    
    def validate_arguments(self, arguments: dict[str, Any]) -> tuple[bool, str | None]:
        """
        Validate arguments against the tool schema.
        
        Returns:
            Tuple of (is_valid, error_message).
        """
        for param in self._parameters:
            if param.required and param.name not in arguments:
                return False, f"Missing required parameter: {param.name}"
        
        return True, None
    
    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """
        Execute the tool with given arguments.
        
        Args:
            **kwargs: Tool arguments.
            
        Returns:
            ToolResult with execution output.
        """
        pass
    
    async def __call__(self, tool_call_id: str, **kwargs: Any) -> ToolResult:
        """
        Callable interface for tool execution with validation.
        
        Args:
            tool_call_id: Unique ID for this tool call.
            **kwargs: Tool arguments.
            
        Returns:
            ToolResult with execution output.
        """
        # Validate arguments
        is_valid, error = self.validate_arguments(kwargs)
        if not is_valid:
            return ToolResult.error_result(tool_call_id, error or "Invalid arguments")
        
        # Check rate limits
        now = datetime.now(timezone.utc)
        if (now - self._last_reset).total_seconds() >= 60:
            self._call_count = 0
            self._last_reset = now
        
        if self._call_count >= self.max_calls_per_minute:
            return ToolResult.error_result(
                tool_call_id,
                f"Rate limit exceeded: max {self.max_calls_per_minute} calls/minute"
            )
        
        self._call_count += 1
        
        # Execute
        start_time = datetime.now(timezone.utc)
        try:
            result = await self.execute(**kwargs)
            result.tool_call_id = tool_call_id
            result.execution_time_ms = (
                datetime.now(timezone.utc) - start_time
            ).total_seconds() * 1000
            return result
        except Exception as e:
            return ToolResult.error_result(
                tool_call_id,
                str(e),
                exception_type=type(e).__name__
            )


class ToolRegistry:
    """
    Registry for managing available tools.
    
    Provides tool lookup, schema generation, and category filtering.
    """
    
    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
    
    def register(self, tool: BaseTool) -> None:
        """Register a tool."""
        self._tools[tool.name] = tool
    
    def unregister(self, name: str) -> bool:
        """Unregister a tool by name."""
        if name in self._tools:
            del self._tools[name]
            return True
        return False
    
    def get(self, name: str) -> BaseTool | None:
        """Get a tool by name."""
        return self._tools.get(name)
    
    def list_tools(self) -> list[str]:
        """List all registered tool names."""
        return list(self._tools.keys())
    
    def list_by_category(self, category: ToolCategory) -> list[BaseTool]:
        """List tools in a specific category."""
        return [t for t in self._tools.values() if t.category == category]
    
    def get_all_schemas(self) -> list[dict[str, Any]]:
        """Get schemas for all registered tools."""
        return [tool.get_definition() for tool in self._tools.values()]
    
    def requires_approval(self, name: str) -> bool:
        """Check if a tool requires human approval."""
        tool = self._tools.get(name)
        return tool.requires_approval if tool else True  # Default to requiring approval
