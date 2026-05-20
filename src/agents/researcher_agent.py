"""ResearcherAgent — Web search, document analysis, and knowledge extraction.

This agent is responsible for:
- Searching the web for relevant information
- Analysing documents and extracting key facts
- Generating structured summaries from raw data
- Tracking source provenance for every extracted claim
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

from src.core.agent_state import AgentMessage, TaskDefinition, TaskResult
from src.core.base_agent import BaseAgent


class ResearcherAgent(BaseAgent):
    """Agent that searches the web, analyses documents, and produces summaries.

    Accepted ``task.payload`` keys:

    * ``query`` (str, required) — The research question or topic.
    * ``document`` (str, optional) — Raw text to analyse instead of web search.
    * ``max_sources`` (int, optional) — Max sources to consult (default 10).
    * ``depth`` (str, optional) — ``"quick"`` | ``"standard"`` | ``"deep"``.
    * ``focus_areas`` (list[str], optional) — Sub-topics to concentrate on.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            agent_type="researcher",
            capabilities=[
                "web_search",
                "document_analysis",
                "key_info_extraction",
                "summarisation",
                "source_verification",
            ],
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Plan
    # ------------------------------------------------------------------

    async def plan(self, task: TaskDefinition) -> list[dict[str, Any]]:
        """Produce an execution plan for the research task."""
        payload = task.payload
        steps: list[dict[str, Any]] = []

        if payload.get("document"):
            steps.append({"type": "analyse_document", "description": "Analyse the provided document"})
        else:
            steps.append({"type": "search_web", "description": "Search the web for sources"})
            steps.append({"type": "extract_findings", "description": "Extract key findings from sources"})
            steps.append({"type": "generate_summary", "description": "Synthesise a summary"})

        steps.append({"type": "assess_confidence", "description": "Compute confidence score"})
        return steps

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------

    async def execute(self, task: TaskDefinition) -> TaskResult:
        """Run the research pipeline and return a TaskResult."""
        payload = task.payload
        query: str = payload.get("query", "")
        document: str | None = payload.get("document")
        max_sources: int = payload.get("max_sources", 10)
        depth: str = payload.get("depth", "standard")
        focus_areas: list[str] = payload.get("focus_areas", [])

        try:
            if document:
                output = await self._analyse_document(query or "document analysis", document, focus_areas)
            else:
                output = await self._research(query, max_sources, depth, focus_areas)

            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=True,
                output=output,
            )
        except Exception as exc:
            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=False,
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # Reflect
    # ------------------------------------------------------------------

    async def reflect(self, result: TaskResult) -> dict[str, Any]:
        """Analyse the research outcome and capture lessons."""
        insights: dict[str, Any] = {"lessons": [], "improvements": []}

        if not result.success:
            insights["lessons"].append(f"Task failed: {result.error}")
            insights["improvements"].append("Review input validation and error handling")
        else:
            confidence = result.output.get("confidence", 0.0)
            sources_count = len(result.output.get("sources", []))
            insights["lessons"].append(f"Research completed with confidence {confidence:.2f}")
            if confidence < 0.4:
                insights["improvements"].append("Low confidence — broaden query or increase max_sources")
            if sources_count < 3:
                insights["improvements"].append("Few sources found — try alternate search terms")

        return insights

    # ------------------------------------------------------------------
    # Communicate
    # ------------------------------------------------------------------

    async def communicate(self, message: AgentMessage) -> AgentMessage | None:
        """Handle inbound messages — supports REQUEST_RESEARCH queries."""
        from src.core.agent_state import MessageType

        if message.message_type == MessageType.QUERY and message.body.get("action") == "research":
            query = message.body.get("query", "")
            result = await self._research(query, max_sources=5, depth="standard", focus_areas=[])
            return AgentMessage(
                message_type=MessageType.RESPONSE,
                sender_id=self.agent_id,
                receiver_id=message.sender_id,
                subject="research_result",
                body=result,
                correlation_id=message.message_id,
            )
        return None

    # ------------------------------------------------------------------
    # Research pipeline
    # ------------------------------------------------------------------

    async def _research(
        self,
        query: str,
        max_sources: int,
        depth: str,
        focus_areas: list[str],
    ) -> dict[str, Any]:
        """Full research pipeline: search → extract → synthesise."""
        sources = await self._search_web(query, max_sources, depth)
        key_findings = await self._extract_findings(sources, focus_areas)
        summary = await self._generate_summary(query, key_findings, sources)
        confidence = self._assess_confidence(sources, key_findings)

        return {
            "query": query,
            "sources": sources,
            "key_findings": key_findings,
            "summary": summary,
            "confidence": confidence,
        }

    async def _search_web(
        self, query: str, max_sources: int, depth: str
    ) -> list[dict[str, Any]]:
        """Simulate a web search and return ranked sources.

        In production this would call an actual search API (SerpAPI, Tavily, etc.).
        """
        await asyncio.sleep(0)  # yield control

        depth_multiplier = {"quick": 3, "standard": 10, "deep": 25}.get(depth, 10)
        count = min(max_sources, depth_multiplier)

        sources: list[dict[str, Any]] = []
        for i in range(count):
            sources.append({
                "url": f"https://example.com/result/{i}?q={query.replace(' ', '+')}",
                "title": f"Result {i + 1} for: {query}",
                "snippet": f"This is a relevant snippet about {query} from source {i + 1}.",
                "relevance_score": max(0.0, 1.0 - i * (1.0 / count)),
            })
        return sources

    async def _extract_findings(
        self, sources: list[dict[str, Any]], focus_areas: list[str]
    ) -> list[str]:
        """Extract key findings from collected sources."""
        await asyncio.sleep(0)
        findings: list[str] = []

        for source in sources:
            snippet = source.get("snippet", "")
            if not snippet:
                continue
            area_match = (
                any(area.lower() in snippet.lower() for area in focus_areas)
                if focus_areas
                else True
            )
            if area_match and source.get("relevance_score", 0) > 0.3:
                cleaned = self._clean_text(snippet)
                findings.append(f"[{source.get('title', 'Unknown')}] {cleaned}")

        return findings

    async def _generate_summary(
        self, query: str, findings: list[str], sources: list[dict[str, Any]]
    ) -> str:
        """Produce a concise summary string from findings."""
        await asyncio.sleep(0)

        if not findings:
            return f"No relevant information found for: {query}"

        header = f"Research Summary — {query}\n{'=' * (len(query) + 20)}"
        body = "\n".join(f"• {f}" for f in findings[:15])
        source_list = "\n".join(
            f"  [{i + 1}] {s.get('url', 'N/A')}" for i, s in enumerate(sources[:10])
        )
        return f"{header}\n\nKey Findings:\n{body}\n\nSources:\n{source_list}"

    # ------------------------------------------------------------------
    # Document analysis
    # ------------------------------------------------------------------

    async def _analyse_document(
        self, query: str, document: str, focus_areas: list[str]
    ) -> dict[str, Any]:
        """Analyse an in-memory document rather than searching the web."""
        await asyncio.sleep(0)

        sentences = re.split(r"(?<=[.!?])\s+", document.strip())
        key_findings: list[str] = []

        for sentence in sentences:
            if len(sentence) < 10:
                continue
            if focus_areas:
                if any(area.lower() in sentence.lower() for area in focus_areas):
                    key_findings.append(sentence.strip())
            else:
                key_findings.append(sentence.strip())

        summary = self._summarise_text(document, max_sentences=5)
        confidence = min(1.0, len(key_findings) / max(len(sentences), 1))

        return {
            "query": query,
            "key_findings": key_findings[:20],
            "summary": summary,
            "confidence": confidence,
            "sources": [],
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_text(text: str) -> str:
        """Normalise whitespace and strip artefacts."""
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _summarise_text(text: str, max_sentences: int = 5) -> str:
        """Simple extractive summarisation — take first N sentences."""
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return " ".join(sentences[:max_sentences])

    @staticmethod
    def _assess_confidence(
        sources: list[dict[str, Any]], findings: list[str]
    ) -> float:
        """Heuristic confidence score in [0, 1]."""
        if not sources:
            return 0.0
        avg_relevance = sum(s.get("relevance_score", 0) for s in sources) / len(sources)
        coverage = min(1.0, len(findings) / 5)
        return round(avg_relevance * 0.6 + coverage * 0.4, 2)
