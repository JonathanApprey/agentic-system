"""
File System Tool.

Provides safe file system operations with path validation,
sandboxing, and audit logging.
"""

from __future__ import annotations

import os
import shutil
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import structlog

from src.config import get_settings
from src.tools.base import BaseTool, ToolCategory, ToolParameter, ToolResult

logger = structlog.get_logger(__name__)


class FileAction(str, Enum):
    """Available file system actions."""
    READ = "read"
    WRITE = "write"
    APPEND = "append"
    DELETE = "delete"
    LIST = "list"
    MKDIR = "mkdir"
    MOVE = "move"
    COPY = "copy"
    EXISTS = "exists"
    STAT = "stat"


class FileSystemTool(BaseTool):
    """
    Safe file system operations tool.
    
    All operations are restricted to allowed paths and logged
    for audit purposes.
    """
    
    name = "filesystem"
    description = "Perform file system operations: read, write, list, delete files and directories"
    category = ToolCategory.FILE_SYSTEM
    requires_approval = False  # Write/delete operations may need approval
    
    def __init__(self, allowed_paths: list[str] | None = None) -> None:
        super().__init__()
        settings = get_settings()
        self.allowed_paths = [
            Path(p).resolve()
            for p in (allowed_paths or settings.allowed_file_paths)
        ]
        
        # Define parameters
        self._parameters = [
            ToolParameter(
                name="action",
                param_type="string",
                description="File system action to perform",
                enum=[a.value for a in FileAction],
            ),
            ToolParameter(
                name="path",
                param_type="string",
                description="Target file or directory path",
            ),
            ToolParameter(
                name="content",
                param_type="string",
                description="Content to write (for write/append actions)",
                required=False,
            ),
            ToolParameter(
                name="destination",
                param_type="string",
                description="Destination path (for move/copy actions)",
                required=False,
            ),
            ToolParameter(
                name="options",
                param_type="object",
                description="Additional options for the action",
                required=False,
            ),
        ]
    
    def _validate_path(self, path: str) -> tuple[bool, Path | None, str | None]:
        """
        Validate that a path is within allowed directories.
        
        Returns:
            Tuple of (is_valid, resolved_path, error_message).
        """
        try:
            resolved = Path(path).resolve()
            
            # Check if path is within any allowed directory
            for allowed in self.allowed_paths:
                try:
                    resolved.relative_to(allowed)
                    return True, resolved, None
                except ValueError:
                    continue
            
            return False, None, f"Path {path} is outside allowed directories"
            
        except Exception as e:
            return False, None, f"Invalid path: {e}"
    
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute a file system action."""
        action = FileAction(kwargs.get("action", ""))
        path = kwargs.get("path", "")
        tool_call_id = kwargs.get("tool_call_id", str(uuid.uuid4())[:8])
        
        # Validate path
        is_valid, resolved_path, error = self._validate_path(path)
        if not is_valid:
            logger.warning("Path validation failed", path=path, error=error)
            return ToolResult.error_result(tool_call_id, error or "Invalid path")
        
        assert resolved_path is not None
        
        try:
            if action == FileAction.READ:
                return await self._read(tool_call_id, resolved_path, kwargs.get("options", {}))
            
            elif action == FileAction.WRITE:
                return await self._write(tool_call_id, resolved_path, kwargs.get("content", ""), kwargs.get("options", {}))
            
            elif action == FileAction.APPEND:
                return await self._append(tool_call_id, resolved_path, kwargs.get("content", ""))
            
            elif action == FileAction.DELETE:
                return await self._delete(tool_call_id, resolved_path, kwargs.get("options", {}))
            
            elif action == FileAction.LIST:
                return await self._list(tool_call_id, resolved_path, kwargs.get("options", {}))
            
            elif action == FileAction.MKDIR:
                return await self._mkdir(tool_call_id, resolved_path)
            
            elif action == FileAction.MOVE:
                dest = kwargs.get("destination", "")
                if not dest:
                    return ToolResult.error_result(tool_call_id, "Destination required for move")
                dest_valid, dest_path, dest_error = self._validate_path(dest)
                if not dest_valid:
                    return ToolResult.error_result(tool_call_id, dest_error or "Invalid destination")
                return await self._move(tool_call_id, resolved_path, dest_path)
            
            elif action == FileAction.COPY:
                dest = kwargs.get("destination", "")
                if not dest:
                    return ToolResult.error_result(tool_call_id, "Destination required for copy")
                dest_valid, dest_path, dest_error = self._validate_path(dest)
                if not dest_valid:
                    return ToolResult.error_result(tool_call_id, dest_error or "Invalid destination")
                return await self._copy(tool_call_id, resolved_path, dest_path)
            
            elif action == FileAction.EXISTS:
                return await self._exists(tool_call_id, resolved_path)
            
            elif action == FileAction.STAT:
                return await self._stat(tool_call_id, resolved_path)
            
            else:
                return ToolResult.error_result(tool_call_id, f"Unknown action: {action}")
                
        except Exception as e:
            logger.error("File system action failed", action=action.value, path=str(resolved_path), error=str(e))
            return ToolResult.error_result(tool_call_id, str(e))
    
    async def _read(
        self,
        tool_call_id: str,
        path: Path,
        options: dict[str, Any]
    ) -> ToolResult:
        """Read file contents."""
        if not path.exists():
            return ToolResult.error_result(tool_call_id, f"File not found: {path}")
        
        if not path.is_file():
            return ToolResult.error_result(tool_call_id, f"Not a file: {path}")
        
        encoding = options.get("encoding", "utf-8")
        max_size = options.get("max_size", 10 * 1024 * 1024)  # 10MB default
        
        # Check file size
        size = path.stat().st_size
        if size > max_size:
            return ToolResult.error_result(
                tool_call_id,
                f"File too large: {size} bytes (max: {max_size})"
            )
        
        try:
            content = path.read_text(encoding=encoding)
            logger.info("File read", path=str(path), size=size)
            
            return ToolResult.success_result(
                tool_call_id,
                {
                    "content": content,
                    "path": str(path),
                    "size": size,
                    "encoding": encoding,
                }
            )
        except UnicodeDecodeError:
            # Try binary read
            content = path.read_bytes()
            return ToolResult.success_result(
                tool_call_id,
                {
                    "content": content.hex(),
                    "path": str(path),
                    "size": size,
                    "encoding": "binary",
                }
            )
    
    async def _write(
        self,
        tool_call_id: str,
        path: Path,
        content: str,
        options: dict[str, Any]
    ) -> ToolResult:
        """Write content to file."""
        if not content:
            return ToolResult.error_result(tool_call_id, "Content required for write")
        
        encoding = options.get("encoding", "utf-8")
        create_parents = options.get("create_parents", True)
        
        # Create parent directories if needed
        if create_parents:
            path.parent.mkdir(parents=True, exist_ok=True)
        
        path.write_text(content, encoding=encoding)
        size = path.stat().st_size
        
        logger.info("File written", path=str(path), size=size)
        
        return ToolResult.success_result(
            tool_call_id,
            {
                "path": str(path),
                "size": size,
                "created": True,
            }
        )
    
    async def _append(
        self,
        tool_call_id: str,
        path: Path,
        content: str
    ) -> ToolResult:
        """Append content to file."""
        if not content:
            return ToolResult.error_result(tool_call_id, "Content required for append")
        
        with open(path, "a") as f:
            f.write(content)
        
        size = path.stat().st_size
        logger.info("File appended", path=str(path), added=len(content))
        
        return ToolResult.success_result(
            tool_call_id,
            {
                "path": str(path),
                "size": size,
                "appended": len(content),
            }
        )
    
    async def _delete(
        self,
        tool_call_id: str,
        path: Path,
        options: dict[str, Any]
    ) -> ToolResult:
        """Delete file or directory."""
        if not path.exists():
            return ToolResult.success_result(
                tool_call_id,
                {"path": str(path), "deleted": False, "reason": "not found"}
            )
        
        recursive = options.get("recursive", False)
        
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            if recursive:
                shutil.rmtree(path)
            else:
                path.rmdir()  # Will fail if not empty
        
        logger.info("File deleted", path=str(path), recursive=recursive)
        
        return ToolResult.success_result(
            tool_call_id,
            {"path": str(path), "deleted": True}
        )
    
    async def _list(
        self,
        tool_call_id: str,
        path: Path,
        options: dict[str, Any]
    ) -> ToolResult:
        """List directory contents."""
        if not path.exists():
            return ToolResult.error_result(tool_call_id, f"Directory not found: {path}")
        
        if not path.is_dir():
            return ToolResult.error_result(tool_call_id, f"Not a directory: {path}")
        
        recursive = options.get("recursive", False)
        pattern = options.get("pattern", "*")
        
        if recursive:
            entries = list(path.rglob(pattern))
        else:
            entries = list(path.glob(pattern))
        
        items = []
        for entry in entries[:1000]:  # Limit to 1000 entries
            items.append({
                "name": entry.name,
                "path": str(entry),
                "is_file": entry.is_file(),
                "is_dir": entry.is_dir(),
                "size": entry.stat().st_size if entry.is_file() else None,
            })
        
        return ToolResult.success_result(
            tool_call_id,
            {
                "path": str(path),
                "items": items,
                "count": len(items),
                "truncated": len(entries) > 1000,
            }
        )
    
    async def _mkdir(self, tool_call_id: str, path: Path) -> ToolResult:
        """Create directory."""
        path.mkdir(parents=True, exist_ok=True)
        logger.info("Directory created", path=str(path))
        
        return ToolResult.success_result(
            tool_call_id,
            {"path": str(path), "created": True}
        )
    
    async def _move(
        self,
        tool_call_id: str,
        source: Path,
        destination: Path
    ) -> ToolResult:
        """Move file or directory."""
        if not source.exists():
            return ToolResult.error_result(tool_call_id, f"Source not found: {source}")
        
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        
        logger.info("File moved", source=str(source), destination=str(destination))
        
        return ToolResult.success_result(
            tool_call_id,
            {"source": str(source), "destination": str(destination)}
        )
    
    async def _copy(
        self,
        tool_call_id: str,
        source: Path,
        destination: Path
    ) -> ToolResult:
        """Copy file or directory."""
        if not source.exists():
            return ToolResult.error_result(tool_call_id, f"Source not found: {source}")
        
        destination.parent.mkdir(parents=True, exist_ok=True)
        
        if source.is_file():
            shutil.copy2(str(source), str(destination))
        else:
            shutil.copytree(str(source), str(destination))
        
        logger.info("File copied", source=str(source), destination=str(destination))
        
        return ToolResult.success_result(
            tool_call_id,
            {"source": str(source), "destination": str(destination)}
        )
    
    async def _exists(self, tool_call_id: str, path: Path) -> ToolResult:
        """Check if path exists."""
        exists = path.exists()
        
        return ToolResult.success_result(
            tool_call_id,
            {
                "path": str(path),
                "exists": exists,
                "is_file": path.is_file() if exists else None,
                "is_dir": path.is_dir() if exists else None,
            }
        )
    
    async def _stat(self, tool_call_id: str, path: Path) -> ToolResult:
        """Get file/directory statistics."""
        if not path.exists():
            return ToolResult.error_result(tool_call_id, f"Path not found: {path}")
        
        stat = path.stat()
        
        return ToolResult.success_result(
            tool_call_id,
            {
                "path": str(path),
                "size": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                "created": datetime.fromtimestamp(stat.st_ctime, tz=timezone.utc).isoformat(),
                "is_file": path.is_file(),
                "is_dir": path.is_dir(),
                "mode": oct(stat.st_mode),
            }
        )
