"""
Sandboxed Code Execution Environment.

Provides secure, isolated execution of untrusted code using Docker containers
with configurable resource limits, network isolation, and timeout enforcement.
"""

from __future__ import annotations

import asyncio
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog

from src.config import get_settings

logger = structlog.get_logger(__name__)


@dataclass
class SandboxConfig:
    """Configuration for sandbox execution environment."""
    
    # Resource limits
    timeout_seconds: int = 30
    memory_limit_mb: int = 512
    cpu_limit: float = 1.0  # Number of CPUs
    
    # Network
    network_enabled: bool = False
    
    # File system
    working_directory: str = "/workspace"
    mount_readonly: bool = True
    allowed_paths: list[str] = field(default_factory=list)
    
    # Execution
    user: str = "sandbox"  # Run as non-root user
    enable_seccomp: bool = True  # Enable syscall filtering
    
    # Docker settings
    image: str = "python:3.11-slim"
    pull_if_missing: bool = True
    
    @classmethod
    def from_settings(cls) -> "SandboxConfig":
        """Create config from application settings."""
        settings = get_settings()
        return cls(
            timeout_seconds=settings.sandbox_timeout_seconds,
            memory_limit_mb=settings.sandbox_memory_limit_mb,
            allowed_paths=settings.allowed_file_paths,
        )


@dataclass
class SandboxResult:
    """Result of sandboxed code execution."""
    
    execution_id: str
    success: bool
    stdout: str
    stderr: str
    exit_code: int
    execution_time_ms: float
    timed_out: bool = False
    error: str | None = None
    output_files: dict[str, bytes] = field(default_factory=dict)
    
    @property
    def output(self) -> str:
        """Get combined output."""
        if self.success:
            return self.stdout
        return f"STDERR: {self.stderr}\nSTDOUT: {self.stdout}"


class Sandbox:
    """
    Secure sandbox for executing untrusted code.
    
    Uses Docker containers with strict resource limits and isolation
    to safely execute user-provided code.
    """
    
    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig.from_settings()
        self._docker_client: Any = None
        self._initialized = False
    
    async def initialize(self) -> None:
        """Initialize the Docker client."""
        if self._initialized:
            return
        
        try:
            import docker
            self._docker_client = docker.from_env()
            
            # Verify Docker is available
            self._docker_client.ping()
            
            # Pull image if needed
            if self.config.pull_if_missing:
                await self._ensure_image()
            
            self._initialized = True
            logger.info("Sandbox initialized", image=self.config.image)
            
        except Exception as e:
            logger.error("Failed to initialize sandbox", error=str(e))
            raise RuntimeError(f"Sandbox initialization failed: {e}")
    
    async def _ensure_image(self) -> None:
        """Ensure the Docker image is available."""
        try:
            self._docker_client.images.get(self.config.image)
        except Exception:
            logger.info("Pulling sandbox image", image=self.config.image)
            # Run in executor to avoid blocking
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                self._docker_client.images.pull,
                self.config.image
            )
    
    async def execute_python(
        self,
        code: str,
        input_files: dict[str, bytes] | None = None,
        environment: dict[str, str] | None = None,
    ) -> SandboxResult:
        """
        Execute Python code in a sandboxed container.
        
        Args:
            code: Python code to execute.
            input_files: Optional dict of filename -> content to make available.
            environment: Optional environment variables.
            
        Returns:
            SandboxResult with execution output.
        """
        if not self._initialized:
            await self.initialize()
        
        execution_id = str(uuid.uuid4())[:8]
        start_time = datetime.now(timezone.utc)
        
        logger.info("Starting sandboxed execution", execution_id=execution_id)
        
        # Create temporary directory for code and files
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Write the code file
            code_file = temp_path / "main.py"
            code_file.write_text(code)
            
            # Write any input files
            if input_files:
                for filename, content in input_files.items():
                    file_path = temp_path / filename
                    file_path.parent.mkdir(parents=True, exist_ok=True)
                    file_path.write_bytes(content)
            
            # Build container configuration
            container_config = self._build_container_config(
                temp_path,
                environment or {}
            )
            
            try:
                result = await self._run_container(
                    container_config,
                    execution_id
                )
                
                # Collect output files
                output_files = self._collect_output_files(temp_path)
                result.output_files = output_files
                
            except asyncio.TimeoutError:
                result = SandboxResult(
                    execution_id=execution_id,
                    success=False,
                    stdout="",
                    stderr="",
                    exit_code=-1,
                    execution_time_ms=self.config.timeout_seconds * 1000,
                    timed_out=True,
                    error=f"Execution timed out after {self.config.timeout_seconds}s"
                )
            except Exception as e:
                result = SandboxResult(
                    execution_id=execution_id,
                    success=False,
                    stdout="",
                    stderr="",
                    exit_code=-1,
                    execution_time_ms=0,
                    error=str(e)
                )
        
        elapsed = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
        result.execution_time_ms = elapsed
        
        logger.info(
            "Sandboxed execution complete",
            execution_id=execution_id,
            success=result.success,
            elapsed_ms=elapsed
        )
        
        return result
    
    def _build_container_config(
        self,
        workspace_path: Path,
        environment: dict[str, str]
    ) -> dict[str, Any]:
        """Build Docker container configuration."""
        config: dict[str, Any] = {
            "image": self.config.image,
            "command": ["python", "/workspace/main.py"],
            "working_dir": "/workspace",
            "user": self.config.user if self.config.user != "root" else None,
            "detach": True,
            "mem_limit": f"{self.config.memory_limit_mb}m",
            "nano_cpus": int(self.config.cpu_limit * 1e9),
            "network_disabled": not self.config.network_enabled,
            "read_only": self.config.mount_readonly,
            "volumes": {
                str(workspace_path): {
                    "bind": "/workspace",
                    "mode": "rw"  # Need write for output
                }
            },
            "environment": {
                **environment,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
            },
        }
        
        # Add security options
        if self.config.enable_seccomp:
            config["security_opt"] = ["no-new-privileges"]
        
        return config
    
    async def _run_container(
        self,
        config: dict[str, Any],
        execution_id: str
    ) -> SandboxResult:
        """Run a Docker container and collect results."""
        loop = asyncio.get_event_loop()
        
        # Create and start container
        container = await loop.run_in_executor(
            None,
            lambda: self._docker_client.containers.run(**config)
        )
        
        try:
            # Wait for completion with timeout
            exit_result = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: container.wait(timeout=self.config.timeout_seconds)
                ),
                timeout=self.config.timeout_seconds + 5
            )
            
            exit_code = exit_result.get("StatusCode", -1)
            
            # Get logs
            stdout = container.logs(stdout=True, stderr=False).decode("utf-8")
            stderr = container.logs(stdout=False, stderr=True).decode("utf-8")
            
            return SandboxResult(
                execution_id=execution_id,
                success=exit_code == 0,
                stdout=stdout,
                stderr=stderr,
                exit_code=exit_code,
                execution_time_ms=0,  # Will be set by caller
            )
            
        finally:
            # Always cleanup the container
            try:
                await loop.run_in_executor(None, container.remove, True)
            except Exception as e:
                logger.warning("Failed to remove container", error=str(e))
    
    def _collect_output_files(self, workspace_path: Path) -> dict[str, bytes]:
        """Collect any output files from the workspace."""
        output_files: dict[str, bytes] = {}
        
        output_dir = workspace_path / "output"
        if output_dir.exists():
            for file_path in output_dir.rglob("*"):
                if file_path.is_file():
                    relative_path = file_path.relative_to(output_dir)
                    output_files[str(relative_path)] = file_path.read_bytes()
        
        return output_files
    
    async def execute_shell(
        self,
        command: str,
        environment: dict[str, str] | None = None,
    ) -> SandboxResult:
        """
        Execute a shell command in a sandboxed container.
        
        Args:
            command: Shell command to execute.
            environment: Optional environment variables.
            
        Returns:
            SandboxResult with execution output.
        """
        if not self._initialized:
            await self.initialize()
        
        execution_id = str(uuid.uuid4())[:8]
        start_time = datetime.now(timezone.utc)
        
        logger.info(
            "Starting sandboxed shell execution",
            execution_id=execution_id,
            command=command[:100]
        )
        
        with tempfile.TemporaryDirectory() as temp_dir:
            config: dict[str, Any] = {
                "image": self.config.image,
                "command": ["/bin/sh", "-c", command],
                "working_dir": "/workspace",
                "detach": True,
                "mem_limit": f"{self.config.memory_limit_mb}m",
                "nano_cpus": int(self.config.cpu_limit * 1e9),
                "network_disabled": not self.config.network_enabled,
                "read_only": True,
                "volumes": {
                    temp_dir: {"bind": "/workspace", "mode": "ro"}
                },
                "environment": environment or {},
            }
            
            try:
                result = await self._run_container(config, execution_id)
            except asyncio.TimeoutError:
                result = SandboxResult(
                    execution_id=execution_id,
                    success=False,
                    stdout="",
                    stderr="",
                    exit_code=-1,
                    execution_time_ms=self.config.timeout_seconds * 1000,
                    timed_out=True,
                    error=f"Execution timed out after {self.config.timeout_seconds}s"
                )
            except Exception as e:
                result = SandboxResult(
                    execution_id=execution_id,
                    success=False,
                    stdout="",
                    stderr="",
                    exit_code=-1,
                    execution_time_ms=0,
                    error=str(e)
                )
        
        elapsed = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
        result.execution_time_ms = elapsed
        
        return result
    
    async def cleanup(self) -> None:
        """Cleanup any resources."""
        if self._docker_client:
            try:
                self._docker_client.close()
            except Exception as e:
                logger.warning("Error closing Docker client", error=str(e))
        self._initialized = False
