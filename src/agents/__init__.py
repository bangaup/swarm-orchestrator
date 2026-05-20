"""SwarmAgent specialised agent implementations.

Each agent extends :class:`BaseAgent` and provides domain-specific
capabilities used by the orchestrator.

Agents
------
- :class:`ResearcherAgent` — Web search, document analysis, summarisation.
- :class:`CoderAgent` — Code generation, refactoring, test writing.
- :class:`ReviewerAgent` — Code review, security analysis, style checks.
- :class:`ExecutorAgent` — Sandboxed code execution with output capture.
"""

from src.agents.researcher_agent import ResearcherAgent
from src.agents.coder_agent import CoderAgent
from src.agents.reviewer_agent import ReviewerAgent
from src.agents.executor_agent import ExecutorAgent

__all__ = [
    "ResearcherAgent",
    "CoderAgent",
    "ReviewerAgent",
    "ExecutorAgent",
]
