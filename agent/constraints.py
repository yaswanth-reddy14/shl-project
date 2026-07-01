"""Structured constraint extraction.

Turns free-text hiring intent into a typed :class:`Constraints` object using
deterministic vocabularies. Extraction is *additive*: the analyzer runs it over
the whole history so constraints accumulate across turns (the API is stateless).

The vocabularies are curated to the SHL catalogue's domain. They are not
exhaustive of all technology on earth — they cover the entities the catalogue
can actually assess, which is what matters for grounded retrieval.
"""

from __future__ import annotations

import logging
import re
from typing import Dict

from agent.schemas import Constraints
from agent.utils import find_mapped, normalize, unique_preserve

logger = logging.getLogger(__name__)

# --- Vocabularies (trigger -> canonical label) ------------------------------

PROGRAMMING_LANGUAGES: Dict[str, str] = {
    "java": "Java", "python": "Python", "javascript": "JavaScript",
    "typescript": "TypeScript", "c++": "C++", "c#": "C#", "c programming": "C",
    "golang": "Go", "go lang": "Go", "ruby": "Ruby", "php": "PHP",
    "scala": "Scala", "kotlin": "Kotlin", "swift": "Swift", "perl": "Perl",
    "r programming": "R", "objective-c": "Objective-C", "sql": "SQL",
    "pl/sql": "PL/SQL", "shell": "Shell scripting",
}

FRAMEWORKS: Dict[str, str] = {
    "spring": "Spring", "spring boot": "Spring Boot", "hibernate": "Hibernate",
    "angular": "Angular", "react": "React", "vue": "Vue", "node": "Node.js",
    "node.js": "Node.js", "django": "Django", "flask": "Flask", ".net": ".NET",
    "asp.net": "ASP.NET", "express": "Express", "rest": "REST APIs",
    "restful": "REST APIs", "graphql": "GraphQL", "selenium": "Selenium",
}

DATABASES: Dict[str, str] = {
    "sql": "SQL", "mysql": "MySQL", "postgresql": "PostgreSQL", "postgres": "PostgreSQL",
    "oracle": "Oracle", "mongodb": "MongoDB", "mongo": "MongoDB", "redis": "Redis",
    "cassandra": "Cassandra", "hbase": "HBase", "hive": "Hive",
    "relational database": "Relational databases", "nosql": "NoSQL",
}

CLOUD_PLATFORMS: Dict[str, str] = {
    "aws": "AWS", "amazon web services": "AWS", "azure": "Azure",
    "gcp": "GCP", "google cloud": "GCP", "docker": "Docker",
    "kubernetes": "Kubernetes", "k8s": "Kubernetes", "devops": "DevOps",
    "ci/cd": "CI/CD", "cloud native": "Cloud-native", "terraform": "Terraform",
}

# Broader skills / domains beyond raw tech tokens.
SKILLS: Dict[str, str] = {
    "networking": "Networking", "linux": "Linux", "big data": "Big data",
    "data science": "Data science", "machine learning": "Machine learning",
    "hadoop": "Hadoop", "kafka": "Kafka", "spark": "Spark",
    "microservice": "Microservices", "excel": "Microsoft Excel",
    "word": "Microsoft Word", "powerpoint": "Microsoft PowerPoint",
    "accounting": "Accounting", "financial": "Finance", "finance": "Finance",
    "customer service": "Customer service", "sales": "Sales",
    "data entry": "Data entry", "coding": "Coding",
}

INDUSTRIES: Dict[str, str] = {
    "healthcare": "Healthcare", "medical": "Healthcare", "hospital": "Healthcare",
    "finance": "Financial services", "banking": "Banking", "retail": "Retail",
    "manufacturing": "Manufacturing", "industrial": "Manufacturing",
    "chemical": "Chemical", "contact centre": "Contact centre",
    "contact center": "Contact centre", "call center": "Contact centre",
    "call centre": "Contact centre", "logistics": "Logistics",
    "insurance": "Insurance", "telecom": "Telecom",
}

# Seniority ranked from junior to senior; later matches win (more senior).
SENIORITY_ORDER = [
    ("intern", "Intern"), ("entry-level", "Entry-level"), ("entry level", "Entry-level"),
    ("fresher", "Entry-level"), ("graduate", "Graduate"), ("junior", "Junior"),
    ("mid-level", "Mid-level"), ("mid level", "Mid-level"), ("mid-professional", "Mid-level"),
    ("intermediate", "Mid-level"), ("senior", "Senior"), ("lead", "Lead"),
    ("principal", "Principal"), ("staff engineer", "Staff"), ("manager", "Manager"),
    ("supervisor", "Supervisor"), ("director", "Director"), ("head of", "Director"),
    ("vp", "Executive"), ("vice president", "Executive"), ("executive", "Executive"),
    ("cxo", "Executive"), ("ceo", "Executive"), ("cto", "Executive"), ("cfo", "Executive"),
    ("c-suite", "Executive"), ("leadership", "Executive"),
]

ROLE_HINTS: Dict[str, str] = {
    "developer": "Developer", "engineer": "Engineer", "programmer": "Developer",
    "analyst": "Analyst", "administrator": "Administrator", "admin assistant": "Administrative assistant",
    "assistant": "Assistant", "manager": "Manager", "operator": "Operator",
    "representative": "Representative", "agent": "Agent", "consultant": "Consultant",
    "accountant": "Accountant", "designer": "Designer", "architect": "Architect",
    "technician": "Technician", "nurse": "Nurse", "trainee": "Trainee",
    "leader": "Leader", "specialist": "Specialist", "clerk": "Clerk",
}

# Assessment-type asks -> the Constraints boolean flag they set.
_TYPE_FLAGS: Dict[str, str] = {
    "personality": "wants_personality", "behavioural fit": "wants_personality",
    "work style": "wants_personality", "culture fit": "wants_personality",
    "cognitive": "wants_cognitive", "reasoning": "wants_cognitive",
    "aptitude": "wants_cognitive", "ability test": "wants_cognitive",
    "numerical": "wants_cognitive", "verbal reasoning": "wants_cognitive",
    "technical": "wants_technical", "knowledge test": "wants_technical",
    "coding test": "wants_technical", "behavioural": "wants_behavioral",
    "behavioral": "wants_behavioral", "leadership": "wants_leadership",
    "communication": "wants_communication", "situational": "wants_situational",
    "judgement": "wants_situational", "judgment": "wants_situational",
    "safety": "wants_safety", "dependability": "wants_safety",
    "simulation": "wants_simulation", "hands-on": "wants_simulation",
}

_YEARS_RE = re.compile(r"(\d{1,2})\+?\s*(?:years|yrs|yoe)")
_TEAM_RE = re.compile(r"(\d{2,5})\s*(?:candidates|people|agents|applicants|hires|roles)")
_REMOTE_TRUE = ["remote", "work from home", "wfh", "distributed team"]
_REMOTE_FALSE = ["on-site", "onsite", "in office", "in-office", "on premise"]


class ConstraintExtractor:
    """Extracts a :class:`Constraints` object from text."""

    def extract(self, text: str) -> Constraints:
        """Extract constraints from a single blob of text (e.g. all user turns)."""

        lowered = normalize(text)
        constraints = Constraints(
            programming_languages=find_mapped(lowered, PROGRAMMING_LANGUAGES),
            frameworks=find_mapped(lowered, FRAMEWORKS),
            databases=find_mapped(lowered, DATABASES),
            cloud_platforms=find_mapped(lowered, CLOUD_PLATFORMS),
            skills=find_mapped(lowered, SKILLS),
            industries=find_mapped(lowered, INDUSTRIES),
            roles=find_mapped(lowered, ROLE_HINTS),
        )

        constraints.seniority = self._extract_seniority(lowered)
        constraints.experience_years = self._extract_int(_YEARS_RE, lowered)
        constraints.team_size = self._extract_int(_TEAM_RE, lowered)
        constraints.remote = self._extract_remote(lowered)
        self._extract_type_flags(lowered, constraints)
        return constraints

    # -- helpers --------------------------------------------------------------

    @staticmethod
    def _extract_seniority(text: str) -> "str | None":
        found = None
        for trigger, label in SENIORITY_ORDER:
            # Single hyphen/word tokens use word boundaries; phrases use substring.
            if " " not in trigger:
                matched = re.search(rf"\b{re.escape(trigger)}\b", text) is not None
            else:
                matched = trigger in text
            if matched:
                found = label  # last (more senior) match in the ordered list wins
        return found

    @staticmethod
    def _extract_int(pattern: re.Pattern, text: str) -> "int | None":
        match = pattern.search(text)
        return int(match.group(1)) if match else None

    @staticmethod
    def _extract_remote(text: str) -> "bool | None":
        if any(p in text for p in _REMOTE_FALSE):
            return False
        if any(p in text for p in _REMOTE_TRUE):
            return True
        return None

    @staticmethod
    def _extract_type_flags(text: str, constraints: Constraints) -> None:
        for trigger, flag in _TYPE_FLAGS.items():
            if trigger in text:
                setattr(constraints, flag, True)


def merge_constraints(base: Constraints, new: Constraints) -> Constraints:
    """Merge ``new`` into ``base`` (lists unioned, scalars/flags overwritten)."""

    base.roles = unique_preserve(base.roles + new.roles)
    base.skills = unique_preserve(base.skills + new.skills)
    base.programming_languages = unique_preserve(base.programming_languages + new.programming_languages)
    base.frameworks = unique_preserve(base.frameworks + new.frameworks)
    base.databases = unique_preserve(base.databases + new.databases)
    base.cloud_platforms = unique_preserve(base.cloud_platforms + new.cloud_platforms)
    base.industries = unique_preserve(base.industries + new.industries)
    base.spoken_languages = unique_preserve(base.spoken_languages + new.spoken_languages)

    base.seniority = new.seniority or base.seniority
    base.experience_years = new.experience_years or base.experience_years
    base.team_size = new.team_size or base.team_size
    if new.remote is not None:
        base.remote = new.remote

    for flag in (
        "wants_personality", "wants_cognitive", "wants_technical", "wants_behavioral",
        "wants_leadership", "wants_communication", "wants_situational",
        "wants_safety", "wants_simulation",
    ):
        setattr(base, flag, getattr(base, flag) or getattr(new, flag))
    return base
