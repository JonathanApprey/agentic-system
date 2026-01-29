"""
Core Agent Framework.

Provides the BaseAgent class implementing the Observe -> Think -> Act -> Reflect
loop with state management, context window handling, and tool execution.
"""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, TypeVar, Generic

import structlog
from pydantic import BaseModel, Field

from src.config import get_settings

logger = structlog.get_logger(__name__)
T = TypeVar("T")


class AgentState(str, Enum):
    """Agent execution states."""
    IDLE = "idle"
    OBSERVING = "observing"
    THINKING = "thinking"
    ACTING = "acting"
    REFLECTING = "reflecting"
    WAITING_APPROVAL = "waiting_approval"
    ERROR = "error"
    COMPLETED = "completed"


class MessageRole(str, Enum):
    """Conversation message roles."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class Message:
    """A single message in the conversation history."""
    role: MessageRole
    content: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    tool_call_id: str | None = None
    tool_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCall:
    """Represents a tool invocation request."""
    id: str
    name: str
    arguments: dict[str, Any]
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class ToolResult:
    """Result of a tool execution."""
    tool_call_id: str
    success: bool
    output: Any
    error: str | None = None
    execution_time_ms: float = 0.0
    requires_approval: bool = False


class AgentContext(BaseModel):
    """
    Agent execution context containing conversation history and state.
    
    Manages the context window and provides methods for history management
    with automatic token counting and truncation.
    """
    
    agent_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    state: AgentState = Field(default=AgentState.IDLE)
    messages: list[dict[str, Any]] = Field(default_factory=list)
    pending_tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    completed_tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    
    # Context window management
    max_context_tokens: int = Field(default=128000)
    current_token_count: int = Field(default=0)
    
    # Metadata
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)
    
    def add_message(self, role: MessageRole, content: str, **kwargs: Any) -> None:
        """Add a message to the conversation history."""
        message = {
            "role": role.value,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **kwargs
        }
        self.messages.append(message)
        self.updated_at = datetime.now(timezone.utc)
        self._update_token_count()
    
    def add_tool_call(self, tool_call: ToolCall) -> None:
        """Register a pending tool call."""
        self.pending_tool_calls.append({
            "id": tool_call.id,
            "name": tool_call.name,
            "arguments": tool_call.arguments,
            "timestamp": tool_call.timestamp.isoformat()
        })
    
    def complete_tool_call(self, result: ToolResult) -> None:
        """Mark a tool call as completed with its result."""
        # Find and remove from pending
        for i, tc in enumerate(self.pending_tool_calls):
            if tc["id"] == result.tool_call_id:
                completed = self.pending_tool_calls.pop(i)
                completed["result"] = {
                    "success": result.success,
                    "output": result.output,
                    "error": result.error,
                    "execution_time_ms": result.execution_time_ms
                }
                self.completed_tool_calls.append(completed)
                break
        
        # Add tool result message
        self.add_message(
            MessageRole.TOOL,
            str(result.output) if result.success else f"Error: {result.error}",
            tool_call_id=result.tool_call_id
        )
    
    def get_messages_for_model(self) -> list[dict[str, Any]]:
        """Get messages formatted for LLM API calls."""
        return [
            {"role": m["role"], "content": m["content"]}
            for m in self.messages
        ]
    
    def truncate_history(self, keep_recent: int = 10) -> None:
        """Truncate old messages to fit context window."""
        if len(self.messages) > keep_recent:
            # Keep system message and recent messages
            system_msgs = [m for m in self.messages if m["role"] == "system"]
            recent_msgs = self.messages[-keep_recent:]
            self.messages = system_msgs + recent_msgs
            self._update_token_count()
    
    def _update_token_count(self) -> None:
        """Update the current token count (simplified estimation)."""
        # Rough estimation: ~4 chars per token
        total_chars = sum(len(m.get("content", "")) for m in self.messages)
        self.current_token_count = total_chars // 4


class Tool(ABC):
    """Abstract base class for agent tools."""
    
    name: str
    description: str
    requires_approval: bool = False
    
    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool with given arguments."""
        pass
    
    @abstractmethod
    def get_schema(self) -> dict[str, Any]:
        """Return the JSON schema for tool parameters."""
        pass


class ToolRegistry:
    """Registry for managing available tools."""
    
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
    
    def register(self, tool: Tool) -> None:
        """Register a tool."""
        self._tools[tool.name] = tool
        logger.info("Tool registered", tool_name=tool.name)
    
    def get(self, name: str) -> Tool | None:
        """Get a tool by name."""
        return self._tools.get(name)
    
    def list_tools(self) -> list[str]:
        """List all registered tool names."""
        return list(self._tools.keys())
    
    def get_schemas(self) -> list[dict[str, Any]]:
        """Get schemas for all registered tools."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.get_schema()
            }
            for tool in self._tools.values()
        ]
    
    def requires_approval(self, name: str) -> bool:
        """Check if a tool requires human approval."""
        tool = self._tools.get(name)
        if tool:
            return tool.requires_approval
        
        # Also check against configured HITL actions
        settings = get_settings()
        return name in settings.hitl_required_actions


class BaseAgent(ABC):
    """
    Base agent implementing the core Observe -> Think -> Act -> Reflect loop.
    
    Subclasses should implement the abstract methods to define specific
    agent behaviors and model integrations.
    """
    
    def __init__(
        self,
        name: str,
        system_prompt: str,
        tool_registry: ToolRegistry | None = None,
        max_iterations: int = 50,
    ) -> None:
        self.name = name
        self.system_prompt = system_prompt
        self.tool_registry = tool_registry or ToolRegistry()
        self.max_iterations = max_iterations
        self.context = AgentContext()
        self._approval_callback: Callable[[ToolCall], asyncio.Future[bool]] | None = None
        
        # Initialize with system prompt
        self.context.add_message(MessageRole.SYSTEM, system_prompt)
        
        logger.info(
            "Agent initialized",
            agent_name=name,
            agent_id=self.context.agent_id
        )
    
    def set_approval_callback(
        self,
        callback: Callable[[ToolCall], asyncio.Future[bool]]
    ) -> None:
        """Set the callback for human-in-the-loop approvals."""
        self._approval_callback = callback
    
    async def run(self, user_input: str) -> str:
        """
        Execute the agent loop for a given user input.
        
        Args:
            user_input: The user's request or query.
            
        Returns:
            The agent's final response.
        """
        self.context.add_message(MessageRole.USER, user_input)
        self.context.state = AgentState.OBSERVING
        
        iteration = 0
        final_response = ""
        
        while iteration < self.max_iterations:
            iteration += 1
            logger.info(
                "Agent iteration",
                iteration=iteration,
                state=self.context.state.value
            )
            
            try:
                # OBSERVE: Gather context and current state
                observations = await self._observe()
                
                # THINK: Plan next actions
                self.context.state = AgentState.THINKING
                plan = await self._think(observations)
                
                if plan.get("complete", False):
                    final_response = plan.get("response", "")
                    self.context.state = AgentState.COMPLETED
                    break
                
                # ACT: Execute planned actions
                self.context.state = AgentState.ACTING
                results = await self._act(plan)
                
                # REFLECT: Evaluate results and update state
                self.context.state = AgentState.REFLECTING
                should_continue = await self._reflect(results)
                
                if not should_continue:
                    final_response = results.get("final_response", "")
                    self.context.state = AgentState.COMPLETED
                    break
                    
            except Exception as e:
                logger.error("Agent error", error=str(e), iteration=iteration)
                self.context.state = AgentState.ERROR
                final_response = f"An error occurred: {str(e)}"
                break
        
        # Add final response to history
        if final_response:
            self.context.add_message(MessageRole.ASSISTANT, final_response)
        
        return final_response
    
    async def run_step(self) -> dict[str, Any]:
        """
        Execute a single step of the agent loop.
        
        Useful for streaming or step-by-step execution.
        
        Returns:
            Step result containing state and any outputs.
        """
        try:
            observations = await self._observe()
            plan = await self._think(observations)
            
            if plan.get("complete", False):
                return {
                    "state": AgentState.COMPLETED,
                    "response": plan.get("response", ""),
                    "complete": True
                }
            
            results = await self._act(plan)
            should_continue = await self._reflect(results)
            
            return {
                "state": self.context.state,
                "results": results,
                "complete": not should_continue
            }
            
        except Exception as e:
            logger.error("Step error", error=str(e))
            return {
                "state": AgentState.ERROR,
                "error": str(e),
                "complete": True
            }
    
    def get_history(self) -> list[dict[str, Any]]:
        """Get the full conversation history."""
        return self.context.messages.copy()
    
    def plan(self, objective: str) -> list[dict[str, Any]]:
        """
        Generate a high-level plan for achieving an objective.
        
        This is a synchronous planning method for inspection purposes.
        The actual planning during execution happens in _think().
        
        Args:
            objective: The goal to plan for.
            
        Returns:
            List of planned steps.
        """
        # This would typically involve a call to the LLM for planning
        # For now, return a placeholder structure
        return [
            {"step": 1, "action": "analyze_objective", "description": f"Analyze: {objective}"},
            {"step": 2, "action": "gather_requirements", "description": "Gather necessary information"},
            {"step": 3, "action": "execute_plan", "description": "Execute the planned actions"},
            {"step": 4, "action": "verify_results", "description": "Verify the results"},
        ]
    
    async def _execute_tool(self, tool_call: ToolCall) -> ToolResult:
        """Execute a tool with approval check if needed."""
        tool = self.tool_registry.get(tool_call.name)
        
        if tool is None:
            return ToolResult(
                tool_call_id=tool_call.id,
                success=False,
                output=None,
                error=f"Unknown tool: {tool_call.name}"
            )
        
        # Check if approval is needed
        if self.tool_registry.requires_approval(tool_call.name):
            self.context.state = AgentState.WAITING_APPROVAL
            
            if self._approval_callback:
                approved = await self._approval_callback(tool_call)
                if not approved:
                    return ToolResult(
                        tool_call_id=tool_call.id,
                        success=False,
                        output=None,
                        error="Action rejected by human reviewer",
                        requires_approval=True
                    )
            else:
                logger.warning(
                    "Tool requires approval but no callback set",
                    tool_name=tool_call.name
                )
        
        # Execute the tool
        start_time = asyncio.get_event_loop().time()
        try:
            result = await tool.execute(**tool_call.arguments)
            execution_time = (asyncio.get_event_loop().time() - start_time) * 1000
            result.execution_time_ms = execution_time
            return result
        except Exception as e:
            execution_time = (asyncio.get_event_loop().time() - start_time) * 1000
            return ToolResult(
                tool_call_id=tool_call.id,
                success=False,
                output=None,
                error=str(e),
                execution_time_ms=execution_time
            )
    
    # ==========================================================================
    # Abstract methods to be implemented by subclasses
    # ==========================================================================
    
    @abstractmethod
    async def _observe(self) -> dict[str, Any]:
        """
        Observe the current state and gather context.
        
        Returns:
            Observations dictionary containing relevant context.
        """
        pass
    
    @abstractmethod
    async def _think(self, observations: dict[str, Any]) -> dict[str, Any]:
        """
        Plan the next actions based on observations.
        
        Args:
            observations: Current observations from _observe().
            
        Returns:
            Plan dictionary with actions to take.
        """
        pass
    
    @abstractmethod
    async def _act(self, plan: dict[str, Any]) -> dict[str, Any]:
        """
        Execute the planned actions.
        
        Args:
            plan: Plan from _think() containing actions.
            
        Returns:
            Results of executing the actions.
        """
        pass
    
    @abstractmethod
    async def _reflect(self, results: dict[str, Any]) -> bool:
        """
        Reflect on the results and decide whether to continue.
        
        Args:
            results: Results from _act().
            
        Returns:
            True if the agent should continue, False if done.
        """
        pass


class SimpleAgent(BaseAgent):
    """
    A simple concrete agent implementation for basic use cases.
    
    Uses a straightforward approach without actual LLM calls -
    useful for testing and as a template for more complex agents.
    """
    
    async def _observe(self) -> dict[str, Any]:
        """Gather basic observations."""
        return {
            "message_count": len(self.context.messages),
            "pending_tools": len(self.context.pending_tool_calls),
            "state": self.context.state.value,
        }
    
    async def _think(self, observations: dict[str, Any]) -> dict[str, Any]:
        """Simple planning logic."""
        # Get the last user message
        user_messages = [
            m for m in self.context.messages
            if m["role"] == "user"
        ]
        
        if not user_messages:
            return {"complete": True, "response": "No user input to process."}
        
        last_message = user_messages[-1]["content"]
        
        # For this simple agent, just mark as complete and respond
        return {
            "complete": True,
            "response": f"Processed your request: {last_message[:100]}..."
        }
    
    async def _act(self, plan: dict[str, Any]) -> dict[str, Any]:
        """Execute planned actions."""
        # This simple agent doesn't execute tools
        return {"actions_taken": 0}
    
    async def _reflect(self, results: dict[str, Any]) -> bool:
        """Reflect on results."""
        # Simple agent always completes after one iteration
        return False
