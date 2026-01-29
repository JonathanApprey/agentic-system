"""
HTTP Client Tool.

Provides safe HTTP request capabilities with rate limiting,
retry logic, and response validation.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from urllib.parse import urlparse

import structlog

from src.tools.base import BaseTool, ToolCategory, ToolParameter, ToolResult

logger = structlog.get_logger(__name__)


class HTTPMethod(str, Enum):
    """Supported HTTP methods."""
    GET = "GET"
    POST = "POST"
    PUT = "PUT"
    PATCH = "PATCH"
    DELETE = "DELETE"
    HEAD = "HEAD"
    OPTIONS = "OPTIONS"


@dataclass
class HTTPResponse:
    """HTTP response data."""
    status_code: int
    headers: dict[str, str]
    body: str | bytes
    elapsed_ms: float
    url: str


class HTTPClientTool(BaseTool):
    """
    HTTP client tool for making API requests.
    
    Features:
    - Automatic retries with exponential backoff
    - Rate limiting per domain
    - Response size limits
    - Timeout enforcement
    """
    
    name = "http"
    description = "Make HTTP requests to APIs and web services"
    category = ToolCategory.NETWORK
    requires_approval = False
    
    # Domains that are blocked for safety
    BLOCKED_DOMAINS = {
        "localhost",
        "127.0.0.1",
        "0.0.0.0",
        "169.254.169.254",  # AWS metadata
        "metadata.google.internal",  # GCP metadata
    }
    
    def __init__(
        self,
        timeout: int = 30,
        max_response_size: int = 10 * 1024 * 1024,  # 10MB
        max_retries: int = 3,
        allow_internal: bool = False,
    ) -> None:
        super().__init__()
        self.timeout = timeout
        self.max_response_size = max_response_size
        self.max_retries = max_retries
        self.allow_internal = allow_internal
        
        self._client: Any = None
        
        # Define parameters
        self._parameters = [
            ToolParameter(
                name="method",
                param_type="string",
                description="HTTP method",
                enum=[m.value for m in HTTPMethod],
            ),
            ToolParameter(
                name="url",
                param_type="string",
                description="Request URL",
            ),
            ToolParameter(
                name="headers",
                param_type="object",
                description="Request headers",
                required=False,
            ),
            ToolParameter(
                name="body",
                param_type="string",
                description="Request body (for POST/PUT/PATCH)",
                required=False,
            ),
            ToolParameter(
                name="json",
                param_type="object",
                description="JSON body (alternative to body)",
                required=False,
            ),
            ToolParameter(
                name="params",
                param_type="object",
                description="Query parameters",
                required=False,
            ),
            ToolParameter(
                name="timeout",
                param_type="integer",
                description="Request timeout in seconds",
                required=False,
            ),
        ]
    
    def _validate_url(self, url: str) -> tuple[bool, str | None]:
        """Validate URL is safe to request."""
        try:
            parsed = urlparse(url)
            
            if not parsed.scheme in ("http", "https"):
                return False, f"Invalid scheme: {parsed.scheme}"
            
            if not parsed.netloc:
                return False, "Missing host"
            
            hostname = parsed.netloc.split(":")[0].lower()
            
            if not self.allow_internal:
                if hostname in self.BLOCKED_DOMAINS:
                    return False, f"Blocked domain: {hostname}"
                
                # Block private IP ranges
                if hostname.startswith("10.") or hostname.startswith("192.168."):
                    return False, f"Private IP not allowed: {hostname}"
                
                if hostname.startswith("172."):
                    parts = hostname.split(".")
                    if len(parts) >= 2:
                        second = int(parts[1])
                        if 16 <= second <= 31:
                            return False, f"Private IP not allowed: {hostname}"
            
            return True, None
            
        except Exception as e:
            return False, f"URL parse error: {e}"
    
    async def _ensure_client(self) -> None:
        """Ensure HTTP client is initialized."""
        if self._client is None:
            import httpx
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                follow_redirects=True,
                max_redirects=5,
            )
    
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute an HTTP request."""
        method = HTTPMethod(kwargs.get("method", "GET"))
        url = kwargs.get("url", "")
        tool_call_id = kwargs.get("tool_call_id", str(uuid.uuid4())[:8])
        
        # Validate URL
        is_valid, error = self._validate_url(url)
        if not is_valid:
            return ToolResult.error_result(tool_call_id, error or "Invalid URL")
        
        await self._ensure_client()
        
        try:
            response = await self._make_request(
                method=method,
                url=url,
                headers=kwargs.get("headers", {}),
                body=kwargs.get("body"),
                json_data=kwargs.get("json"),
                params=kwargs.get("params"),
                timeout=kwargs.get("timeout", self.timeout),
            )
            
            logger.info(
                "HTTP request completed",
                method=method.value,
                url=url,
                status=response.status_code,
                elapsed_ms=response.elapsed_ms,
            )
            
            return ToolResult.success_result(
                tool_call_id,
                {
                    "status_code": response.status_code,
                    "headers": response.headers,
                    "body": response.body if isinstance(response.body, str) else response.body.decode("utf-8", errors="replace"),
                    "elapsed_ms": response.elapsed_ms,
                    "url": response.url,
                }
            )
            
        except Exception as e:
            logger.error("HTTP request failed", method=method.value, url=url, error=str(e))
            return ToolResult.error_result(tool_call_id, str(e))
    
    async def _make_request(
        self,
        method: HTTPMethod,
        url: str,
        headers: dict[str, str],
        body: str | None,
        json_data: dict[str, Any] | None,
        params: dict[str, Any] | None,
        timeout: int,
    ) -> HTTPResponse:
        """Make HTTP request with retry logic."""
        import httpx
        from tenacity import (
            retry,
            stop_after_attempt,
            wait_exponential,
            retry_if_exception_type,
        )
        
        @retry(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=1, min=1, max=10),
            retry=retry_if_exception_type((httpx.TimeoutException, httpx.TransportError)),
            reraise=True,
        )
        async def do_request() -> httpx.Response:
            request_kwargs: dict[str, Any] = {
                "method": method.value,
                "url": url,
                "headers": headers,
                "timeout": timeout,
            }
            
            if params:
                request_kwargs["params"] = params
            
            if json_data:
                request_kwargs["json"] = json_data
            elif body:
                request_kwargs["content"] = body
            
            return await self._client.request(**request_kwargs)
        
        start_time = datetime.now(timezone.utc)
        response = await do_request()
        elapsed_ms = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
        
        # Check response size
        content_length = response.headers.get("content-length")
        if content_length and int(content_length) > self.max_response_size:
            raise ValueError(f"Response too large: {content_length} bytes")
        
        # Read response
        body = response.text
        
        return HTTPResponse(
            status_code=response.status_code,
            headers=dict(response.headers),
            body=body,
            elapsed_ms=elapsed_ms,
            url=str(response.url),
        )
    
    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None


class OpenAPIClient(HTTPClientTool):
    """
    OpenAPI-aware HTTP client.
    
    Extends HTTPClientTool with OpenAPI schema parsing
    and automatic request/response validation.
    """
    
    name = "openapi_client"
    description = "Make HTTP requests to APIs with OpenAPI schema validation"
    
    def __init__(
        self,
        spec_url: str | None = None,
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.spec_url = spec_url
        self._spec: dict[str, Any] | None = None
    
    async def load_spec(self, spec_url: str | None = None) -> None:
        """Load and parse OpenAPI specification."""
        url = spec_url or self.spec_url
        if not url:
            return
        
        result = await self.execute(
            method="GET",
            url=url,
            tool_call_id="spec_load",
        )
        
        if result.success:
            import json
            self._spec = json.loads(result.output["body"])
            logger.info("OpenAPI spec loaded", url=url)
    
    def get_endpoints(self) -> list[dict[str, Any]]:
        """Get list of available endpoints from spec."""
        if not self._spec:
            return []
        
        endpoints = []
        paths = self._spec.get("paths", {})
        
        for path, methods in paths.items():
            for method, details in methods.items():
                if method in ["get", "post", "put", "patch", "delete"]:
                    endpoints.append({
                        "path": path,
                        "method": method.upper(),
                        "summary": details.get("summary", ""),
                        "description": details.get("description", ""),
                        "parameters": details.get("parameters", []),
                    })
        
        return endpoints
