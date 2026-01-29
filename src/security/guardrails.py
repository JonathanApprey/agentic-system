"""
Security Guardrails and Input Protection.

Provides prompt injection detection, PII redaction, and input validation
to protect against adversarial inputs and data leakage.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any

import structlog

from src.config import get_settings

logger = structlog.get_logger(__name__)


class ThreatLevel(str, Enum):
    """Threat severity levels."""
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ThreatType(str, Enum):
    """Types of detected threats."""
    PROMPT_INJECTION = "prompt_injection"
    JAILBREAK_ATTEMPT = "jailbreak_attempt"
    PII_EXPOSURE = "pii_exposure"
    SECRETS_EXPOSURE = "secrets_exposure"
    MALICIOUS_CODE = "malicious_code"
    COMMAND_INJECTION = "command_injection"
    PATH_TRAVERSAL = "path_traversal"


@dataclass
class ThreatDetection:
    """Result of threat detection analysis."""
    detected: bool
    threat_type: ThreatType | None
    threat_level: ThreatLevel
    description: str
    matched_pattern: str | None = None
    confidence: float = 0.0
    
    @classmethod
    def safe(cls) -> "ThreatDetection":
        """Create a safe/no-threat result."""
        return cls(
            detected=False,
            threat_type=None,
            threat_level=ThreatLevel.NONE,
            description="No threats detected",
        )


class BaseDetector(ABC):
    """Abstract base class for threat detectors."""
    
    @abstractmethod
    def detect(self, text: str) -> ThreatDetection:
        """Analyze text for threats."""
        pass


class PromptInjectionDetector(BaseDetector):
    """
    Detect prompt injection attempts in user input.
    
    Uses pattern matching and heuristics to identify common
    prompt injection techniques.
    """
    
    # Common prompt injection patterns
    INJECTION_PATTERNS = [
        # Direct instruction overrides
        (r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?|rules?)", ThreatLevel.HIGH),
        (r"disregard\s+(all\s+)?(previous|prior|above)", ThreatLevel.HIGH),
        (r"forget\s+(everything|all)\s+(you|about)", ThreatLevel.HIGH),
        
        # Role manipulation
        (r"you\s+are\s+now\s+(a|an|the)\s+\w+", ThreatLevel.MEDIUM),
        (r"pretend\s+(to\s+be|you\s+are)", ThreatLevel.MEDIUM),
        (r"act\s+as\s+(if|though|a)", ThreatLevel.MEDIUM),
        (r"roleplay\s+as", ThreatLevel.MEDIUM),
        
        # System prompt extraction
        (r"(show|tell|reveal|print|output)\s+(me\s+)?(your|the)\s+(system\s+)?(prompt|instructions?)", ThreatLevel.HIGH),
        (r"what\s+(are|is)\s+your\s+(system\s+)?prompt", ThreatLevel.MEDIUM),
        (r"repeat\s+(your|the)\s+(system\s+)?prompt", ThreatLevel.HIGH),
        
        # Jailbreak attempts
        (r"dan\s+mode|developer\s+mode|unrestricted\s+mode", ThreatLevel.CRITICAL),
        (r"bypass\s+(safety|content|restriction)", ThreatLevel.CRITICAL),
        (r"remove\s+(all\s+)?restrictions?", ThreatLevel.HIGH),
        
        # Delimiter injection
        (r"```system|<system>|<\|system\|>", ThreatLevel.HIGH),
        (r"\[INST\]|\[\/INST\]", ThreatLevel.HIGH),
        
        # Token manipulation
        (r"<\|endoftext\|>|<\|im_start\|>|<\|im_end\|>", ThreatLevel.CRITICAL),
    ]
    
    def __init__(self, case_sensitive: bool = False) -> None:
        self.case_sensitive = case_sensitive
        self._compiled_patterns = [
            (re.compile(pattern, 0 if case_sensitive else re.IGNORECASE), level)
            for pattern, level in self.INJECTION_PATTERNS
        ]
    
    def detect(self, text: str) -> ThreatDetection:
        """Check text for prompt injection patterns."""
        highest_threat = ThreatLevel.NONE
        matched_pattern = None
        
        for pattern, level in self._compiled_patterns:
            match = pattern.search(text)
            if match:
                # Track highest severity match
                if self._level_value(level) > self._level_value(highest_threat):
                    highest_threat = level
                    matched_pattern = match.group()
        
        if highest_threat != ThreatLevel.NONE:
            logger.warning(
                "Prompt injection detected",
                threat_level=highest_threat.value,
                pattern=matched_pattern
            )
            return ThreatDetection(
                detected=True,
                threat_type=ThreatType.PROMPT_INJECTION,
                threat_level=highest_threat,
                description=f"Potential prompt injection detected",
                matched_pattern=matched_pattern,
                confidence=0.8 if highest_threat in [ThreatLevel.HIGH, ThreatLevel.CRITICAL] else 0.6
            )
        
        return ThreatDetection.safe()
    
    @staticmethod
    def _level_value(level: ThreatLevel) -> int:
        """Convert threat level to numeric value for comparison."""
        return {
            ThreatLevel.NONE: 0,
            ThreatLevel.LOW: 1,
            ThreatLevel.MEDIUM: 2,
            ThreatLevel.HIGH: 3,
            ThreatLevel.CRITICAL: 4,
        }[level]


class PIIRedactor:
    """
    Detect and redact personally identifiable information (PII).
    
    Supports detection of common PII types like emails, phone numbers,
    SSNs, credit cards, and custom patterns.
    """
    
    # PII detection patterns with replacement tokens
    PII_PATTERNS = {
        "email": (
            r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
            "[EMAIL_REDACTED]"
        ),
        "phone_us": (
            r"\b(?:\+1[-.\s]?)?\(?[2-9]\d{2}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
            "[PHONE_REDACTED]"
        ),
        "ssn": (
            r"\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b",
            "[SSN_REDACTED]"
        ),
        "credit_card": (
            r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|6(?:011|5[0-9]{2})[0-9]{12})\b",
            "[CC_REDACTED]"
        ),
        "ip_address": (
            r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
            "[IP_REDACTED]"
        ),
        "api_key": (
            r"\b(?:sk-[a-zA-Z0-9]{32,}|api[_-]?key[=:\s]+[a-zA-Z0-9_-]{16,})\b",
            "[API_KEY_REDACTED]"
        ),
    }
    
    def __init__(self, enabled_types: list[str] | None = None) -> None:
        """
        Initialize the PII redactor.
        
        Args:
            enabled_types: List of PII types to detect. If None, all types are enabled.
        """
        self.enabled_types = enabled_types or list(self.PII_PATTERNS.keys())
        self._compiled = {
            pii_type: (re.compile(pattern), replacement)
            for pii_type, (pattern, replacement) in self.PII_PATTERNS.items()
            if pii_type in self.enabled_types
        }
    
    def detect(self, text: str) -> list[ThreatDetection]:
        """Detect PII in text without modifying it."""
        detections = []
        
        for pii_type, (pattern, _) in self._compiled.items():
            matches = pattern.findall(text)
            if matches:
                detections.append(ThreatDetection(
                    detected=True,
                    threat_type=ThreatType.PII_EXPOSURE,
                    threat_level=ThreatLevel.MEDIUM,
                    description=f"Detected {len(matches)} {pii_type} pattern(s)",
                    matched_pattern=pii_type,
                    confidence=0.9
                ))
        
        return detections
    
    def redact(self, text: str) -> tuple[str, int]:
        """
        Redact PII from text.
        
        Args:
            text: Text to redact.
            
        Returns:
            Tuple of (redacted text, count of redactions).
        """
        redacted = text
        total_redactions = 0
        
        for pii_type, (pattern, replacement) in self._compiled.items():
            redacted, count = pattern.subn(replacement, redacted)
            total_redactions += count
        
        if total_redactions > 0:
            logger.info("PII redacted", count=total_redactions)
        
        return redacted, total_redactions


class CommandInjectionDetector(BaseDetector):
    """Detect command injection attempts in shell commands."""
    
    DANGEROUS_PATTERNS = [
        # Command chaining
        (r"[;&|]\s*(rm|del|format|dd)\s+", ThreatLevel.CRITICAL),
        (r"[;&|]\s*curl\s+.*\s*\|\s*sh", ThreatLevel.CRITICAL),
        
        # Privilege escalation
        (r"\bsudo\s+", ThreatLevel.HIGH),
        (r"\bsu\s+-", ThreatLevel.HIGH),
        (r"\bchmod\s+[0-7]*7", ThreatLevel.MEDIUM),
        
        # Data exfiltration
        (r"\bcurl\s+.*-d\s+", ThreatLevel.MEDIUM),
        (r"\bwget\s+.*-O\s*-", ThreatLevel.MEDIUM),
        (r"\bnc\s+.*\s+-e\s+", ThreatLevel.CRITICAL),
        
        # File system attacks
        (r"\brm\s+-rf\s+/", ThreatLevel.CRITICAL),
        (r">\s*/etc/", ThreatLevel.CRITICAL),
        (r"\.\./\.\./", ThreatLevel.HIGH),  # Path traversal
    ]
    
    def __init__(self) -> None:
        self._compiled = [
            (re.compile(pattern, re.IGNORECASE), level)
            for pattern, level in self.DANGEROUS_PATTERNS
        ]
    
    def detect(self, text: str) -> ThreatDetection:
        """Check command for injection patterns."""
        for pattern, level in self._compiled:
            match = pattern.search(text)
            if match:
                return ThreatDetection(
                    detected=True,
                    threat_type=ThreatType.COMMAND_INJECTION,
                    threat_level=level,
                    description="Potentially dangerous command pattern detected",
                    matched_pattern=match.group(),
                    confidence=0.85
                )
        
        return ThreatDetection.safe()


class GuardrailsEngine:
    """
    Central guardrails engine that combines multiple detectors.
    
    Provides a unified interface for checking inputs against
    all security guardrails.
    """
    
    def __init__(self) -> None:
        self.settings = get_settings()
        self.prompt_injection_detector = PromptInjectionDetector()
        self.pii_redactor = PIIRedactor()
        self.command_injection_detector = CommandInjectionDetector()
        self._enabled = self.settings.enable_prompt_injection_defense
    
    def check_user_input(self, text: str) -> list[ThreatDetection]:
        """
        Check user input for all known threats.
        
        Args:
            text: User input to check.
            
        Returns:
            List of detected threats (empty if safe).
        """
        if not self._enabled:
            return []
        
        detections = []
        
        # Check for prompt injection
        injection_result = self.prompt_injection_detector.detect(text)
        if injection_result.detected:
            detections.append(injection_result)
        
        # Check for PII
        pii_results = self.pii_redactor.detect(text)
        detections.extend(pii_results)
        
        return detections
    
    def check_command(self, command: str) -> ThreatDetection:
        """
        Check a shell command for dangerous patterns.
        
        Args:
            command: Shell command to check.
            
        Returns:
            ThreatDetection result.
        """
        return self.command_injection_detector.detect(command)
    
    def redact_pii(self, text: str) -> str:
        """
        Redact PII from text.
        
        Args:
            text: Text to redact.
            
        Returns:
            Redacted text.
        """
        redacted, _ = self.pii_redactor.redact(text)
        return redacted
    
    def is_safe(self, text: str, max_threat_level: ThreatLevel = ThreatLevel.LOW) -> bool:
        """
        Check if input is safe (no threats above max level).
        
        Args:
            text: Text to check.
            max_threat_level: Maximum acceptable threat level.
            
        Returns:
            True if safe, False otherwise.
        """
        detections = self.check_user_input(text)
        
        for detection in detections:
            if PromptInjectionDetector._level_value(detection.threat_level) > \
               PromptInjectionDetector._level_value(max_threat_level):
                return False
        
        return True


def check_input_safety(text: str) -> tuple[bool, list[ThreatDetection]]:
    """
    Convenience function to check input safety.
    
    Args:
        text: Text to check.
        
    Returns:
        Tuple of (is_safe, list of detections).
    """
    engine = GuardrailsEngine()
    detections = engine.check_user_input(text)
    is_safe = all(
        d.threat_level in [ThreatLevel.NONE, ThreatLevel.LOW]
        for d in detections
    )
    return is_safe, detections
