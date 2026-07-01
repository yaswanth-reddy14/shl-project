"""Deterministic, rule-based keyword expansion.

Purpose
-------
Bridge the vocabulary gap between how hiring managers speak ("hiring a Java
developer") and how the catalogue is written ("Core Java (Advanced Level)").
Each rule maps a trigger term to related role/skill search phrases.

Guarantees
----------
* **Deterministic**: same input text always yields the same expansions, in a
  stable order (rule declaration order, de-duplicated).
* **Grounded**: a rule only fires when its trigger actually occurs in the
  assessment's own text. We never attach "leadership" keywords to a Java test,
  and we never invent facts about the assessment — expansions are generic
  search synonyms only.

Matching
--------
Plain alphanumeric single-word triggers match on word boundaries (so ``java``
does not fire inside ``javascript``). Multi-word or symbol-bearing triggers
(``c#``, ``.net``, ``contact center``) match as substrings, since word
boundaries are unreliable around punctuation.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

# Trigger term -> related search phrases. Ordered thematically; order is part of
# the deterministic contract, so append new rules rather than reordering.
EXPANSION_RULES: Dict[str, List[str]] = {
    # --- Programming languages & technical stacks ---
    "java": ["java developer", "backend developer", "software engineer", "programming"],
    "spring": ["java framework", "backend developer", "spring boot"],
    "python": ["python developer", "scripting", "software engineer", "programming"],
    "javascript": ["frontend developer", "web developer", "programming"],
    "angular": ["frontend developer", "web developer", "frontend framework"],
    "react": ["frontend developer", "web developer", "frontend framework"],
    ".net": ["dotnet developer", "microsoft stack", "backend developer"],
    "c#": ["dotnet developer", "microsoft stack", "programming"],
    "c++": ["systems programming", "software engineer", "programming"],
    "c programming": ["systems programming", "embedded", "programming"],
    "sql": ["database", "relational database", "data query", "data analyst"],
    "aws": ["cloud", "cloud engineer", "devops", "amazon web services"],
    "azure": ["cloud", "cloud engineer", "microsoft cloud"],
    "docker": ["containers", "devops", "cloud native"],
    "kubernetes": ["containers", "devops", "orchestration"],
    "linux": ["systems administration", "devops", "operating system"],
    "networking": ["network engineer", "infrastructure", "systems"],
    "selenium": ["test automation", "qa engineer", "automation testing"],
    "hadoop": ["big data", "data engineer", "distributed systems"],
    "kafka": ["data streaming", "data engineer", "distributed systems"],
    "spark": ["big data", "data engineer", "analytics"],
    "automata": ["coding simulation", "live coding", "programming test"],
    "data science": ["machine learning", "analytics", "data analyst"],
    # --- Roles & seniority ---
    "leadership": ["manager", "people management", "supervisor", "team lead"],
    "manager": ["management", "people management", "supervisor", "leadership"],
    "executive": ["senior leadership", "cxo", "c-suite", "leadership"],
    "director": ["senior leadership", "executive", "leadership"],
    "supervisor": ["front line manager", "team lead", "people management"],
    "graduate": ["campus hire", "early careers", "trainee", "entry level"],
    "entry-level": ["junior", "early careers", "fresher", "entry level"],
    "sales": ["sales representative", "account manager", "business development", "selling"],
    "customer service": ["customer support", "contact center", "service representative"],
    "contact center": ["call center", "customer service", "customer support", "agent"],
    "call center": ["contact center", "customer service", "customer support"],
    "administrative": ["admin assistant", "office administration", "clerical"],
    "clerical": ["administrative", "office support", "data entry"],
    "finance": ["financial analyst", "accounting", "banking"],
    "accounting": ["finance", "bookkeeping", "financial"],
    "healthcare": ["medical", "clinical", "patient care"],
    "operator": ["frontline worker", "plant operator", "production"],
    "safety": ["dependability", "reliability", "compliance", "risk"],
    # --- Assessment concepts ---
    "personality": ["behaviour", "culture fit", "work style", "temperament"],
    "behavior": ["personality", "work style", "culture fit"],
    "cognitive": ["reasoning", "aptitude", "mental ability", "problem solving"],
    "reasoning": ["cognitive ability", "aptitude", "logical thinking"],
    "numerical": ["numerical reasoning", "quantitative", "data interpretation"],
    "verbal": ["verbal reasoning", "comprehension", "language ability"],
    "inductive": ["logical reasoning", "abstract reasoning", "pattern recognition"],
    "deductive": ["logical reasoning", "problem solving"],
    "situational": ["situational judgment", "decision making", "work scenarios"],
    "simulation": ["simulated task", "hands on", "practical assessment"],
    "aptitude": ["ability", "cognitive", "potential"],
    "competenc": ["skills", "capability", "behavioural competency"],
    "communication": ["verbal communication", "written communication", "interpersonal"],
    # --- Office / productivity tools ---
    "excel": ["spreadsheet", "microsoft office", "data entry", "office skills"],
    "word": ["microsoft office", "document editing", "office skills"],
    "powerpoint": ["presentation", "microsoft office", "office skills"],
    "outlook": ["email", "microsoft office", "office skills"],
}


# Trigger term -> tight synonym aliases (alternative names for the same
# role/skill). Aliases are a narrower set than EXPANSION_RULES: they are the
# terms a user might type *instead of* the catalogue's wording. Same grounding
# and determinism guarantees apply.
ALIAS_RULES: Dict[str, List[str]] = {
    # Technical roles
    "java": ["java developer", "java programmer", "software engineer"],
    "python": ["python developer", "python programmer"],
    "javascript": ["javascript developer", "js developer", "front end developer"],
    "angular": ["angular developer", "front end developer"],
    "react": ["react developer", "front end developer"],
    "sql": ["sql developer", "database developer"],
    ".net": ["dotnet developer", ".net developer"],
    "c#": ["c-sharp developer", "dotnet developer"],
    "c++": ["c++ developer", "cpp developer"],
    "aws": ["cloud engineer", "aws developer"],
    # People / leadership roles
    "manager": ["people manager", "team lead", "supervisor"],
    "leadership": ["leader", "people leader", "team lead"],
    "executive": ["senior executive", "c-suite leader"],
    "director": ["senior leader", "department head"],
    "supervisor": ["team lead", "shift supervisor"],
    # Early careers
    "graduate": ["fresher", "entry level", "campus hire"],
    "entry-level": ["fresher", "junior", "entry level"],
    # Commercial / operations roles
    "sales": ["salesperson", "sales rep", "account executive"],
    "customer service": ["customer support agent", "service rep"],
    "contact center": ["call center agent", "contact centre agent"],
    "finance": ["finance professional", "financial analyst"],
    "accounting": ["accountant", "accounts professional"],
    "safety": ["safety compliance", "dependability"],
    # Assessment concepts
    "personality": ["behaviour", "behavioral", "work style", "culture fit"],
    "behavior": ["behaviour", "behavioral", "work style"],
    "cognitive": ["cognitive ability", "mental ability"],
    "numerical": ["numerical reasoning", "quantitative reasoning"],
    "verbal": ["verbal reasoning", "verbal ability"],
    "situational": ["situational judgment", "sjt"],
    "simulation": ["simulated task", "practical test"],
    "communication": ["business communication", "interpersonal skills"],
    # Office tools
    "excel": ["ms excel", "spreadsheet skills"],
    "word": ["ms word", "word processing"],
}


def _is_boundary_trigger(trigger: str) -> bool:
    """True for single-word alphanumeric triggers matched on word boundaries."""

    return bool(re.fullmatch(r"[a-z0-9]+", trigger)) and len(trigger) >= 3


def _apply_rules(rules: Dict[str, List[str]], source_text: str) -> Tuple[List[str], List[str]]:
    """Apply a rule set to source text.

    Shared engine for both keyword expansion and alias generation so the
    matching/grounding/de-duplication logic lives in exactly one place.

    Returns ``(phrases, fired_triggers)`` — de-duplicated phrases in stable
    (rule-declaration) order, plus the triggers that fired.
    """

    phrases: List[str] = []
    fired: List[str] = []
    seen: set[str] = set()

    for trigger, expansions in rules.items():
        if _is_boundary_trigger(trigger):
            matched = re.search(rf"\b{re.escape(trigger)}\b", source_text) is not None
        else:
            matched = trigger in source_text
        if not matched:
            continue
        fired.append(trigger)
        for phrase in expansions:
            if phrase not in seen:
                seen.add(phrase)
                phrases.append(phrase)

    return phrases, fired


def expand(source_text: str) -> Tuple[List[str], List[str]]:
    """Grounded keyword expansion. Returns ``(keywords, fired_triggers)``.

    ``source_text`` must be already lowercased (name + description + categories
    + job levels).
    """

    return _apply_rules(EXPANSION_RULES, source_text)


def expand_aliases(source_text: str) -> List[str]:
    """Grounded search-alias generation. Returns de-duplicated aliases."""

    return _apply_rules(ALIAS_RULES, source_text)[0]
