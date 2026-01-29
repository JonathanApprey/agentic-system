# Agentic System

An enterprise-grade agentic system for automating complex workflows, operating software interfaces (CUA), and integrating with physical hardware processes.

## Features

- **Agent Framework**: Modular agent runtime with Observe → Think → Act → Reflect loop
- **Tool Integration**: Extensible tool system with HTTP, file system, browser automation, and database tools
- **Computer Use Agents (CUA)**: Playwright-based browser automation with anti-flake strategies
- **RAG Engine**: Document ingestion, vector search, and knowledge retrieval
- **Security**: Prompt injection detection, PII redaction, sandboxed code execution
- **Hardware Integration**: Sensor/actuator abstractions with rate limiting and safety interlocks
- **Observability**: OpenTelemetry tracing, structured logging, and metrics collection

## Project Structure

```
agentic_system/
├── src/
│   ├── config/           # Configuration and settings
│   ├── core/             # Agent framework
│   ├── hardware/         # Hardware interfaces
│   ├── observability/    # Tracing, logging, metrics
│   ├── security/         # Guardrails and sandboxing
│   └── tools/            # Tool implementations
├── tests/
│   ├── unit/             # Unit tests
│   └── integration/      # Integration tests
└── scripts/              # Utility scripts
```

## Installation

```bash
# Install with pip
pip install -e .

# Install with development dependencies
pip install -e ".[dev]"

# Install for local inference
pip install -e ".[local-inference]"
```

## Configuration

Create a `.env` file with required configuration:

```env
# Model Configuration
AGENTIC_DEFAULT_MODEL_PROVIDER=anthropic
AGENTIC_ANTHROPIC_API_KEY=your-api-key
AGENTIC_OPENAI_API_KEY=your-openai-key  # Optional

# Database
AGENTIC_POSTGRES_HOST=localhost
AGENTIC_POSTGRES_PASSWORD=your-password
AGENTIC_REDIS_HOST=localhost

# Vector Database (RAG)
AGENTIC_PINECONE_API_KEY=your-pinecone-key
AGENTIC_PINECONE_INDEX_NAME=agentic-knowledge

# Security
AGENTIC_SANDBOX_ENABLED=true
AGENTIC_ALLOWED_FILE_PATHS=/tmp/agentic,/app/workspace

# Observability
AGENTIC_OTLP_ENDPOINT=http://localhost:4317
AGENTIC_LOG_LEVEL=INFO
```

See `src/config/settings.py` for all available configuration options.

## Quick Start

```python
from src.core import SimpleAgent, ToolRegistry
from src.tools import FileSystemTool, HTTPClientTool

# Create tool registry
registry = ToolRegistry()
registry.register(FileSystemTool())
registry.register(HTTPClientTool())

# Create agent
agent = SimpleAgent(
    name="my-agent",
    system_prompt="You are a helpful assistant.",
    tool_registry=registry
)

# Run agent
import asyncio
response = asyncio.run(agent.run("What files are in /tmp?"))
print(response)
```

## Security

The system includes multiple security layers:

- **Prompt Injection Detection**: Pattern-based detection of injection attempts
- **PII Redaction**: Automatic detection and redaction of sensitive data
- **Sandboxed Execution**: Docker-based isolation for code execution
- **Least Privilege**: Scoped tool permissions with HITL approval for sensitive actions

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/unit/test_agent.py -v
```

## License

MIT
