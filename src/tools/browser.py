"""
Browser Automation Tool.

Provides Playwright-based browser automation with anti-flake strategies,
screenshot capture, and self-healing selectors.
"""

from __future__ import annotations

import asyncio
import base64
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import structlog

from src.config import get_settings
from src.tools.base import BaseTool, ToolCategory, ToolParameter, ToolResult

logger = structlog.get_logger(__name__)


class BrowserAction(str, Enum):
    """Available browser actions."""
    NAVIGATE = "navigate"
    CLICK = "click"
    TYPE = "type"
    EXTRACT_TEXT = "extract_text"
    SCREENSHOT = "screenshot"
    WAIT = "wait"
    SCROLL = "scroll"
    SELECT = "select"
    HOVER = "hover"
    EVALUATE = "evaluate"


@dataclass
class ElementSelector:
    """Represents an element selector with fallbacks."""
    primary: str  # Primary CSS/XPath selector
    fallbacks: list[str] = field(default_factory=list)  # Fallback selectors
    text_content: str | None = None  # Optional text to match
    role: str | None = None  # ARIA role
    label: str | None = None  # ARIA label
    
    def get_locator_strategy(self) -> list[dict[str, Any]]:
        """Get ordered list of locator strategies."""
        strategies = [{"type": "css", "value": self.primary}]
        
        for fallback in self.fallbacks:
            if fallback.startswith("//"):
                strategies.append({"type": "xpath", "value": fallback})
            else:
                strategies.append({"type": "css", "value": fallback})
        
        if self.text_content:
            strategies.append({"type": "text", "value": self.text_content})
        
        if self.role:
            strategies.append({"type": "role", "value": self.role, "label": self.label})
        
        return strategies


@dataclass
class BrowserState:
    """Current state of the browser."""
    url: str
    title: str
    cookies: list[dict[str, Any]] = field(default_factory=list)
    local_storage: dict[str, str] = field(default_factory=dict)
    viewport_size: tuple[int, int] = (1920, 1080)
    is_loading: bool = False


class BrowserTool(BaseTool):
    """
    Browser automation tool using Playwright.
    
    Provides navigation, interaction, and data extraction capabilities
    with built-in retry logic and anti-detection measures.
    """
    
    name = "browser"
    description = "Automate web browser interactions including navigation, clicking, typing, and data extraction"
    category = ToolCategory.BROWSER
    requires_approval = False
    
    def __init__(
        self,
        headless: bool = True,
        slow_mo: int = 50,
        screenshot_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.headless = headless
        self.slow_mo = slow_mo
        self.screenshot_dir = screenshot_dir or Path("/tmp/agentic/screenshots")
        
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._initialized = False
        
        # Define parameters
        self._parameters = [
            ToolParameter(
                name="action",
                param_type="string",
                description="Browser action to perform",
                enum=[a.value for a in BrowserAction]
            ),
            ToolParameter(
                name="url",
                param_type="string",
                description="URL to navigate to (for navigate action)",
                required=False,
            ),
            ToolParameter(
                name="selector",
                param_type="string",
                description="CSS selector for element interaction",
                required=False,
            ),
            ToolParameter(
                name="text",
                param_type="string",
                description="Text to type or search for",
                required=False,
            ),
            ToolParameter(
                name="options",
                param_type="object",
                description="Additional options for the action",
                required=False,
            ),
        ]
    
    async def initialize(self) -> None:
        """Initialize the browser instance."""
        if self._initialized:
            return
        
        try:
            from playwright.async_api import async_playwright
            
            self._playwright = await async_playwright().start()
            
            # Launch browser with anti-detection options
            self._browser = await self._playwright.chromium.launch(
                headless=self.headless,
                slow_mo=self.slow_mo,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--disable-dev-shm-usage",
                    "--no-sandbox",
                ]
            )
            
            # Create context with realistic settings
            self._context = await self._browser.new_context(
                viewport={"width": 1920, "height": 1080},
                user_agent=(
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
                locale="en-US",
                timezone_id="America/New_York",
            )
            
            self._page = await self._context.new_page()
            self._initialized = True
            
            # Create screenshot directory
            self.screenshot_dir.mkdir(parents=True, exist_ok=True)
            
            logger.info("Browser initialized", headless=self.headless)
            
        except Exception as e:
            logger.error("Failed to initialize browser", error=str(e))
            raise
    
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute a browser action."""
        if not self._initialized:
            await self.initialize()
        
        action = BrowserAction(kwargs.get("action", ""))
        tool_call_id = kwargs.get("tool_call_id", str(uuid.uuid4())[:8])
        
        try:
            if action == BrowserAction.NAVIGATE:
                return await self._navigate(tool_call_id, kwargs.get("url", ""))
            
            elif action == BrowserAction.CLICK:
                return await self._click(tool_call_id, kwargs.get("selector", ""), kwargs.get("options", {}))
            
            elif action == BrowserAction.TYPE:
                return await self._type(
                    tool_call_id,
                    kwargs.get("selector", ""),
                    kwargs.get("text", ""),
                    kwargs.get("options", {})
                )
            
            elif action == BrowserAction.EXTRACT_TEXT:
                return await self._extract_text(tool_call_id, kwargs.get("selector", ""))
            
            elif action == BrowserAction.SCREENSHOT:
                return await self._screenshot(tool_call_id, kwargs.get("options", {}))
            
            elif action == BrowserAction.WAIT:
                return await self._wait(tool_call_id, kwargs.get("selector", ""), kwargs.get("options", {}))
            
            elif action == BrowserAction.SCROLL:
                return await self._scroll(tool_call_id, kwargs.get("options", {}))
            
            elif action == BrowserAction.EVALUATE:
                return await self._evaluate(tool_call_id, kwargs.get("text", ""))
            
            else:
                return ToolResult.error_result(
                    tool_call_id,
                    f"Unknown action: {action}"
                )
                
        except Exception as e:
            logger.error("Browser action failed", action=action.value, error=str(e))
            # Take error screenshot
            await self._screenshot(tool_call_id, {"name": f"error_{tool_call_id}"})
            return ToolResult.error_result(tool_call_id, str(e))
    
    async def _navigate(self, tool_call_id: str, url: str) -> ToolResult:
        """Navigate to a URL."""
        if not url:
            return ToolResult.error_result(tool_call_id, "URL is required for navigate action")
        
        response = await self._page.goto(url, wait_until="networkidle", timeout=30000)
        
        return ToolResult.success_result(
            tool_call_id,
            {
                "url": self._page.url,
                "title": await self._page.title(),
                "status": response.status if response else None,
            }
        )
    
    async def _click(
        self,
        tool_call_id: str,
        selector: str,
        options: dict[str, Any]
    ) -> ToolResult:
        """Click an element with retry logic."""
        if not selector:
            return ToolResult.error_result(tool_call_id, "Selector is required for click action")
        
        max_retries = options.get("retries", 3)
        
        for attempt in range(max_retries):
            try:
                await self._page.click(
                    selector,
                    timeout=10000,
                    force=options.get("force", False),
                )
                return ToolResult.success_result(
                    tool_call_id,
                    {"clicked": selector, "attempt": attempt + 1}
                )
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(0.5 * (attempt + 1))
        
        return ToolResult.error_result(tool_call_id, f"Failed to click {selector}")
    
    async def _type(
        self,
        tool_call_id: str,
        selector: str,
        text: str,
        options: dict[str, Any]
    ) -> ToolResult:
        """Type text into an element."""
        if not selector:
            return ToolResult.error_result(tool_call_id, "Selector is required for type action")
        
        # Clear existing content if requested
        if options.get("clear", True):
            await self._page.fill(selector, "")
        
        # Type with realistic delay
        delay = options.get("delay", 50)
        await self._page.type(selector, text, delay=delay)
        
        # Optionally press Enter
        if options.get("submit", False):
            await self._page.press(selector, "Enter")
        
        return ToolResult.success_result(
            tool_call_id,
            {"typed": text, "selector": selector}
        )
    
    async def _extract_text(self, tool_call_id: str, selector: str) -> ToolResult:
        """Extract text content from elements."""
        if selector:
            elements = await self._page.query_selector_all(selector)
            texts = [await el.text_content() for el in elements]
            return ToolResult.success_result(
                tool_call_id,
                {"texts": texts, "count": len(texts)}
            )
        else:
            # Extract all visible text
            text = await self._page.evaluate("() => document.body.innerText")
            return ToolResult.success_result(
                tool_call_id,
                {"text": text}
            )
    
    async def _screenshot(self, tool_call_id: str, options: dict[str, Any]) -> ToolResult:
        """Take a screenshot."""
        name = options.get("name", f"screenshot_{tool_call_id}")
        full_page = options.get("full_page", False)
        
        path = self.screenshot_dir / f"{name}.png"
        
        screenshot_bytes = await self._page.screenshot(
            path=str(path),
            full_page=full_page,
        )
        
        # Also return base64 for inline use
        b64_screenshot = base64.b64encode(screenshot_bytes).decode("utf-8")
        
        return ToolResult.success_result(
            tool_call_id,
            {
                "path": str(path),
                "base64": b64_screenshot[:100] + "...",  # Truncated for logging
                "size": len(screenshot_bytes),
            }
        )
    
    async def _wait(
        self,
        tool_call_id: str,
        selector: str,
        options: dict[str, Any]
    ) -> ToolResult:
        """Wait for an element or condition."""
        timeout = options.get("timeout", 30000)
        state = options.get("state", "visible")  # visible, hidden, attached, detached
        
        if selector:
            await self._page.wait_for_selector(selector, state=state, timeout=timeout)
            return ToolResult.success_result(
                tool_call_id,
                {"waited_for": selector, "state": state}
            )
        else:
            # Wait for network idle
            await self._page.wait_for_load_state("networkidle", timeout=timeout)
            return ToolResult.success_result(
                tool_call_id,
                {"waited_for": "networkidle"}
            )
    
    async def _scroll(self, tool_call_id: str, options: dict[str, Any]) -> ToolResult:
        """Scroll the page or element."""
        direction = options.get("direction", "down")
        amount = options.get("amount", 500)
        selector = options.get("selector")
        
        if selector:
            element = await self._page.query_selector(selector)
            if element:
                await element.scroll_into_view_if_needed()
        else:
            if direction == "down":
                await self._page.evaluate(f"window.scrollBy(0, {amount})")
            elif direction == "up":
                await self._page.evaluate(f"window.scrollBy(0, -{amount})")
            elif direction == "bottom":
                await self._page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            elif direction == "top":
                await self._page.evaluate("window.scrollTo(0, 0)")
        
        return ToolResult.success_result(
            tool_call_id,
            {"scrolled": direction, "amount": amount}
        )
    
    async def _evaluate(self, tool_call_id: str, script: str) -> ToolResult:
        """Evaluate JavaScript in the page context."""
        if not script:
            return ToolResult.error_result(tool_call_id, "Script is required for evaluate action")
        
        result = await self._page.evaluate(script)
        
        return ToolResult.success_result(
            tool_call_id,
            {"result": result}
        )
    
    async def get_state(self) -> BrowserState:
        """Get current browser state."""
        if not self._initialized:
            return BrowserState(url="", title="")
        
        return BrowserState(
            url=self._page.url,
            title=await self._page.title(),
            viewport_size=(1920, 1080),
            is_loading=False,
        )
    
    async def close(self) -> None:
        """Close the browser."""
        if self._browser:
            await self._browser.close()
        if hasattr(self, "_playwright") and self._playwright:
            await self._playwright.stop()
        self._initialized = False
        logger.info("Browser closed")
