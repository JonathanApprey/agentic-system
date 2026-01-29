"""Unit tests for core agent module."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.core.agent import (
    BaseAgent,
    SimpleAgent,
    AgentContext,
    AgentState,
    ToolRegistry,
    Tool,
    ToolCall,
    ToolResult,
    MessageRole,
)


class TestAgentContext:
    """Tests for AgentContext."""
    
    def test_create_context(self):
        """Test context creation with defaults."""
        ctx = AgentContext()
        assert ctx.state == AgentState.IDLE
        assert len(ctx.messages) == 0
        assert ctx.agent_id is not None
        assert ctx.session_id is not None
    
    def test_add_message(self):
        """Test adding messages to context."""
        ctx = AgentContext()
        ctx.add_message(MessageRole.USER, "Hello")
        
        assert len(ctx.messages) == 1
        assert ctx.messages[0]["role"] == "user"
        assert ctx.messages[0]["content"] == "Hello"
    
    def test_add_tool_call(self):
        """Test adding tool calls."""
        ctx = AgentContext()
        tool_call = ToolCall(
            id="test-123",
            name="test_tool",
            arguments={"arg1": "value1"}
        )
        
        ctx.add_tool_call(tool_call)
        assert len(ctx.pending_tool_calls) == 1
        assert ctx.pending_tool_calls[0]["id"] == "test-123"
    
    def test_complete_tool_call(self):
        """Test completing a tool call."""
        ctx = AgentContext()
        tool_call = ToolCall(
            id="test-123",
            name="test_tool",
            arguments={}
        )
        ctx.add_tool_call(tool_call)
        
        result = ToolResult(
            tool_call_id="test-123",
            success=True,
            output="result"
        )
        ctx.complete_tool_call(result)
        
        assert len(ctx.pending_tool_calls) == 0
        assert len(ctx.completed_tool_calls) == 1
        assert ctx.completed_tool_calls[0]["result"]["success"] is True
    
    def test_get_messages_for_model(self):
        """Test getting messages formatted for LLM."""
        ctx = AgentContext()
        ctx.add_message(MessageRole.SYSTEM, "You are helpful")
        ctx.add_message(MessageRole.USER, "Hello")
        
        messages = ctx.get_messages_for_model()
        
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
    
    def test_truncate_history(self):
        """Test history truncation."""
        ctx = AgentContext()
        ctx.add_message(MessageRole.SYSTEM, "System prompt")
        
        # Add many messages
        for i in range(20):
            ctx.add_message(MessageRole.USER, f"Message {i}")
        
        ctx.truncate_history(keep_recent=5)
        
        # Should keep system message + 5 recent
        assert len(ctx.messages) == 6
        assert ctx.messages[0]["role"] == "system"


class TestToolRegistry:
    """Tests for ToolRegistry."""
    
    def test_register_tool(self):
        """Test tool registration."""
        registry = ToolRegistry()
        
        # Create mock tool
        mock_tool = MagicMock(spec=Tool)
        mock_tool.name = "test_tool"
        mock_tool.requires_approval = False
        
        registry.register(mock_tool)
        
        assert "test_tool" in registry.list_tools()
        assert registry.get("test_tool") == mock_tool
    
    def test_get_unknown_tool(self):
        """Test getting unknown tool returns None."""
        registry = ToolRegistry()
        assert registry.get("unknown") is None
    
    def test_requires_approval(self):
        """Test approval requirement check."""
        registry = ToolRegistry()
        
        # Unknown tool returns False if not in HITL actions (default)
        # The implementation checks settings.hitl_required_actions
        assert registry.requires_approval("unknown") is False
        
        # Register tool without approval requirement
        mock_tool = MagicMock(spec=Tool)
        mock_tool.name = "safe_tool"
        mock_tool.requires_approval = False
        registry.register(mock_tool)
        
        assert registry.requires_approval("safe_tool") is False


class TestSimpleAgent:
    """Tests for SimpleAgent."""
    
    @pytest.fixture
    def agent(self):
        """Create a simple agent for testing."""
        return SimpleAgent(
            name="test_agent",
            system_prompt="You are a test agent."
        )
    
    def test_agent_initialization(self, agent):
        """Test agent initializes correctly."""
        assert agent.name == "test_agent"
        assert agent.context.state == AgentState.IDLE
        assert len(agent.context.messages) == 1  # System prompt
    
    @pytest.mark.asyncio
    async def test_agent_run(self, agent):
        """Test agent run method."""
        response = await agent.run("Hello, agent!")
        
        assert response is not None
        assert agent.context.state == AgentState.COMPLETED
    
    @pytest.mark.asyncio
    async def test_agent_run_step(self, agent):
        """Test single step execution."""
        agent.context.add_message(MessageRole.USER, "Test input")
        
        result = await agent.run_step()
        
        assert "state" in result
        assert result["complete"] is True
    
    def test_get_history(self, agent):
        """Test getting conversation history."""
        agent.context.add_message(MessageRole.USER, "Hello")
        
        history = agent.get_history()
        
        assert len(history) == 2  # System + user
        assert history[1]["content"] == "Hello"
    
    def test_plan(self, agent):
        """Test planning method."""
        plan = agent.plan("Build a feature")
        
        assert isinstance(plan, list)
        assert len(plan) > 0
        assert "step" in plan[0]


class TestToolResult:
    """Tests for ToolResult."""
    
    def test_success_result(self):
        """Test creating success result."""
        result = ToolResult(
            tool_call_id="test-id",
            success=True,
            output={"key": "value"},
        )
        
        assert result.success is True
        assert result.output == {"key": "value"}
        assert result.tool_call_id == "test-id"
    
    def test_error_result(self):
        """Test creating error result."""
        result = ToolResult(
            tool_call_id="test-id",
            success=False,
            output=None,
            error="Something went wrong",
        )
        
        assert result.success is False
        assert result.error == "Something went wrong"
        assert result.output is None
