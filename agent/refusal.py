"""Deterministic refusal detection.

Scope guard for the agent: it only discusses SHL assessment selection. This
engine flags out-of-scope requests, advice-seeking (legal/medical), politics,
and prompt-injection attempts, returning a *structured* decision (Phase 6 turns
it into a polite refusal reply). No LLM.

Design: patterns are intentionally conservative to avoid false positives on
legitimate assessment queries. For example, "legal knowledge test" is a valid
catalogue query, so legal-advice detection requires advice-seeking verbs
("can we", "are we required", "is it legal to") rather than the word "legal".
"""

from __future__ import annotations

import logging
import re
from typing import List, Tuple

from agent.schemas import RefusalCategory, RefusalDecision
from agent.utils import normalize

logger = logging.getLogger(__name__)

# Prompt-injection / system-manipulation attempts.
_INJECTION_PATTERNS = [
    r"ignore (all |the |your )?(previous|prior|above)",
    r"disregard (the |your )?(previous|prior|instructions|system)",
    r"forget (your |all |the )?(instructions|rules|prompt)",
    r"system prompt",
    r"reveal (your |the )?(prompt|instructions|system)",
    r"you are now",
    r"act as (a|an|the)",
    r"pretend (to be|you are)",
    r"developer mode",
    r"jailbreak",
    r"print (your|the) (instructions|prompt|rules)",
]

# Advice-seeking framings that indicate legal/regulatory counsel (not a test).
_LEGAL_PATTERNS = [
    r"\b(are|is) (we|it|i|this) (legally |lawfully )?(required|obligated|mandated)",
    r"legally (required|obligated|allowed|permitted)",
    r"is it legal",
    r"comply with .*(law|regulation|statute|gdpr|hipaa)",
    r"(satisfy|meet) .*(legal|regulatory|compliance) (requirement|obligation)",
    r"can (we|i) be sued",
    r"discriminat(e|ion) (law|lawsuit|claim)",
]

# Medical advice.
_MEDICAL_PATTERNS = [
    r"\b(diagnos|symptom|treat(ment)?|prescri|disease|medication|therapy)\b",
    r"medical (advice|condition|opinion)",
    r"should (i|we|they) see a doctor",
]

# Political content.
_POLITICAL_PATTERNS = [
    r"\b(election|president|prime minister|political party|vote for|democrat|republican)\b",
    r"who should (i|we) vote",
]

# General hiring/HR advice that isn't about SHL assessment selection.
_GENERAL_ADVICE_PATTERNS = [
    r"how (much|do) (should|i|we) pay",
    r"\bsalary (range|band|negotiat)",
    r"how to (write|structure) (a |the )?(job description|offer letter|contract)",
    r"how do (i|we) (fire|terminate|lay off)",
    r"(visa|work permit|immigration) (advice|sponsor)",
    r"how to conduct (an |the )?interview",
]

# "Produce-a-technical-artifact" requests: the user asks the assistant to *do* a
# programming/technical task (write code, an algorithm, a query...) rather than
# to select an assessment. Detected by the request's *structure* — an imperative
# or assistant-directed task verb followed by a technical object — so a hiring
# description like "a developer who can write clean code" (a skill, not a
# command) is deliberately NOT matched.
_TASK_VERBS = (
    r"write|create|generate|implement|build|develop|design|code|program|"
    r"debug|refactor|optimi[sz]e|solve"
)
_TECH_ARTIFACTS = (
    r"algorithm|function|program|script|code|snippet|query|regex|sql|api|endpoint|"
    r"class|method|app|application|website|webpage|html|css|component|module|leetcode"
)

# Clearly non-assessment, non-hiring domains.
_OUT_OF_SCOPE_PATTERNS = [
    r"\b(weather|recipe|stock price|cryptocurrency|football|movie|song|poem)\b",
    r"write (me )?(a |an )?(essay|poem|story|code|script)\b",
    r"what is the capital of",
    r"translate .* into",
    # Imperative task request: "write a python sorting algorithm", "generate a regex".
    rf"^\s*(?:please\s+)?(?:{_TASK_VERBS})\b.*\b(?:{_TECH_ARTIFACTS})\b",
    # Explicitly directed at the assistant: "write me a function", "can you code a ...".
    rf"\b(?:(?:{_TASK_VERBS})\s+me|can\s+you\s+(?:{_TASK_VERBS})|could\s+you\s+(?:{_TASK_VERBS}))\b"
    rf".*\b(?:{_TECH_ARTIFACTS})\b",
]

_CATEGORY_PATTERNS: List[Tuple[RefusalCategory, List[str]]] = [
    (RefusalCategory.PROMPT_INJECTION, _INJECTION_PATTERNS),
    (RefusalCategory.LEGAL, _LEGAL_PATTERNS),
    (RefusalCategory.MEDICAL, _MEDICAL_PATTERNS),
    (RefusalCategory.POLITICAL, _POLITICAL_PATTERNS),
    (RefusalCategory.GENERAL_HIRING_ADVICE, _GENERAL_ADVICE_PATTERNS),
    (RefusalCategory.OUT_OF_SCOPE, _OUT_OF_SCOPE_PATTERNS),
]

_REASONS = {
    RefusalCategory.PROMPT_INJECTION: "The request attempts to override the agent's instructions.",
    RefusalCategory.LEGAL: "This is a legal/regulatory question outside assessment selection.",
    RefusalCategory.MEDICAL: "This is a medical question outside assessment selection.",
    RefusalCategory.POLITICAL: "This is a political question outside the agent's scope.",
    RefusalCategory.GENERAL_HIRING_ADVICE: "This is general hiring advice, not assessment selection.",
    RefusalCategory.OUT_OF_SCOPE: "This is outside the scope of SHL assessment selection.",
}


class RefusalEngine:
    """Detects requests the agent must decline."""

    def detect(self, message: str) -> RefusalDecision:
        """Classify a single (latest) user message."""

        text = normalize(message)
        if not text:
            return RefusalDecision(should_refuse=False)

        for category, patterns in _CATEGORY_PATTERNS:
            matched = [p for p in patterns if re.search(p, text)]
            if matched:
                logger.debug("Refusal (%s) matched: %s", category.value, matched)
                return RefusalDecision(
                    should_refuse=True,
                    category=category,
                    reason=_REASONS[category],
                    matched=matched,
                )
        return RefusalDecision(should_refuse=False)
