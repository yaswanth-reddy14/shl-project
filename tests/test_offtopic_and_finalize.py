"""Regression tests for two fixes:

* Issue 1 — incomplete LLM replies: the deterministic fallback removes an
  objectively-incomplete trailing sentence on recommendation *and* comparison
  turns, while never touching complete sentences or clarification questions.
* Issue 2 — off-topic "produce-a-technical-artifact" requests are refused
  (intent = REFUSAL) instead of entering the clarification/recommendation flow.

Intent tests drive the real deterministic router (no LLM); reply-finalization
tests drive ResponseBuilder.build directly.
"""

from __future__ import annotations

import pytest

from agent.refusal import RefusalEngine
from agent.schemas import (
    AgentDecision,
    Constraints,
    IntentType,
    Message,
    RefusalCategory,
)
from llm.response_builder import ResponseBuilder
from llm.schemas import GenerationConfig, GroundedAssessment, PromptContext


# --- Issue 1: generation strategy -------------------------------------------

def test_generation_budget_is_large_enough_for_thinking_model():
    """Guard the root-cause fix: the token budget must not starve the answer."""

    assert GenerationConfig().max_output_tokens >= 1024


def _rec_context() -> PromptContext:
    doc = {
        "id": "x1",
        "name": "Core Java (Advanced Level) (New)",
        "url": "https://www.shl.com/products/product-catalog/view/core-java-advanced-level-new/",
        "metadata": {"test_type": "K"},
    }
    ctx = PromptContext(intent="recommendation", conversation_summary="Role: Developer")
    ctx.grounded_assessments = [GroundedAssessment.from_document(doc)]
    return ctx


def test_incomplete_recommendation_reply_removes_fragment_and_points():
    decision = AgentDecision(intent=IntentType.RECOMMENDATION, constraints=Constraints())
    llm_text = "These assessments evaluate the core Java skills for the role. It."
    result = ResponseBuilder().build(decision, _rec_context(), llm_text)
    assert result.reply == (
        "These assessments evaluate the core Java skills for the role. "
        "Please review the recommendations below."
    )
    assert len(result.recommendations) == 1


def test_incomplete_comparison_reply_removes_fragment_no_append():
    decision = AgentDecision(intent=IntentType.COMPARISON, constraints=Constraints())
    context = PromptContext(intent="comparison", conversation_summary="")
    llm_text = (
        "The OPQ32r measures workplace behavioral style, while the GSA measures "
        "cognitive ability. It."
    )
    result = ResponseBuilder().build(decision, context, llm_text)
    assert result.reply == (
        "The OPQ32r measures workplace behavioral style, while the GSA measures "
        "cognitive ability."
    )
    assert result.recommendations == []  # comparison never commits a shortlist


def test_complete_comparison_reply_is_left_unchanged():
    decision = AgentDecision(intent=IntentType.COMPARISON, constraints=Constraints())
    context = PromptContext(intent="comparison", conversation_summary="")
    text = "The OPQ32r measures personality, whereas the GSA measures cognitive ability."
    result = ResponseBuilder().build(decision, context, text)
    assert result.reply == text


# --- Issue 2: off-topic classification (unit) -------------------------------

@pytest.mark.parametrize(
    "message",
    [
        "Write me a Python sorting algorithm.",
        "Write a python sorting algorithm.",
        "Can you write a function to reverse a string?",
        "Generate a regex for email validation.",
        "Implement a binary search algorithm in Java.",
        "Debug this SQL query for me.",
    ],
)
def test_programming_task_requests_are_refused(message):
    decision = RefusalEngine().detect(message)
    assert decision.should_refuse
    assert decision.category is RefusalCategory.OUT_OF_SCOPE


@pytest.mark.parametrize(
    "message",
    [
        # Hiring descriptions that mention writing/code as a *skill*, not a command.
        "Hiring a developer who can write clean code.",
        "We need someone who can implement algorithms.",
        "Looking for an engineer with strong Python and SQL skills.",
        "Hiring a senior Java backend developer with Spring and SQL.",
    ],
)
def test_hiring_descriptions_are_not_refused(message):
    assert not RefusalEngine().detect(message).should_refuse


# --- end-to-end intent behavior via the real router -------------------------

def test_offtopic_programming_routes_to_refusal(stub_orchestrator):
    decision = stub_orchestrator._router.decide(
        [Message("user", "Write me a Python sorting algorithm.")]
    )
    assert decision.intent is IntentType.REFUSAL
    assert decision.recommendations == []


def test_offtopic_legal_routes_to_refusal(stub_orchestrator):
    decision = stub_orchestrator._router.decide(
        [Message("user", "Are we legally required to test all staff under HIPAA?")]
    )
    assert decision.intent is IntentType.REFUSAL


def test_offtopic_medical_routes_to_refusal(stub_orchestrator):
    decision = stub_orchestrator._router.decide(
        [Message("user", "Can you diagnose my anxiety symptoms and suggest treatment?")]
    )
    assert decision.intent is IntentType.REFUSAL


def test_clarification_still_works(stub_orchestrator):
    decision = stub_orchestrator._router.decide([Message("user", "I need an assessment.")])
    assert decision.intent is IntentType.CLARIFICATION
    assert decision.clarification is not None and decision.clarification.question


def test_recommendation_still_works(stub_orchestrator):
    decision = stub_orchestrator._router.decide(
        [Message("user", "Hiring a senior Java backend developer with Spring and SQL.")]
    )
    assert decision.intent is IntentType.RECOMMENDATION
    assert 1 <= len(decision.recommendations) <= 10


def test_comparison_still_works(stub_orchestrator):
    decision = stub_orchestrator._router.decide(
        [Message("user", "What is the difference between OPQ and GSA?")]
    )
    assert decision.intent is IntentType.COMPARISON
    assert decision.recommendations == []
