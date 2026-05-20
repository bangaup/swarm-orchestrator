"""ReviewerAgent — Code review, security analysis, performance suggestions, style checks.

This agent is responsible for:
- Performing thorough code reviews with actionable feedback
- Detecting common security vulnerabilities
- Suggesting performance improvements
- Enforcing coding style guidelines
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

from src.core.agent_state import AgentMessage, TaskDefinition, TaskResult
from src.core.base_agent import BaseAgent


# ---------------------------------------------------------------------------
# Severity helpers
# ---------------------------------------------------------------------------
_SEVERITY_ORDER = ["critical", "high", "medium", "low", "info"]
_SEVERITY_WEIGHTS = {"critical": 10, "high": 5, "medium": 2, "low": 0.5, "info": 0.1}


# ---------------------------------------------------------------------------
# Security pattern definitions
# ---------------------------------------------------------------------------
_SECURITY_PATTERNS: list[dict[str, Any]] = [
    {
        "pattern": r"eval\s*\(",
        "title": "Use of eval()",
        "description": "eval() executes arbitrary code and is a major security risk.",
        "severity": "critical",
        "suggestion": "Replace eval() with ast.literal_eval() for data parsing, or use a safe alternative.",
        "rule_id": "SEC-001",
    },
    {
        "pattern": r"exec\s*\(",
        "title": "Use of exec()",
        "description": "exec() runs dynamically generated code and is dangerous.",
        "severity": "critical",
        "suggestion": "Refactor to avoid dynamic code execution.",
        "rule_id": "SEC-002",
    },
    {
        "pattern": r"subprocess\.call\s*\([^)]*shell\s*=\s*True",
        "title": "Shell injection via subprocess",
        "description": "subprocess with shell=True is vulnerable to shell injection.",
        "severity": "high",
        "suggestion": "Use subprocess.run() with a list of arguments and shell=False.",
        "rule_id": "SEC-003",
    },
    {
        "pattern": r"os\.system\s*\(",
        "title": "Shell command via os.system()",
        "description": "os.system() is vulnerable to injection. Use subprocess instead.",
        "severity": "high",
        "suggestion": "Replace with subprocess.run([...], check=True).",
        "rule_id": "SEC-004",
    },
    {
        "pattern": r"(?:password|secret|api_key|token)\s*=\s*['\"][^'\"]+['\"]",
        "title": "Hardcoded secret",
        "description": "Potential hardcoded credential detected.",
        "severity": "high",
        "suggestion": "Move secrets to environment variables or a secrets manager.",
        "rule_id": "SEC-005",
    },
    {
        "pattern": r"pickle\.loads?\s*\(",
        "title": "Unsafe deserialisation (pickle)",
        "description": "pickle can execute arbitrary code during deserialisation.",
        "severity": "high",
        "suggestion": "Use json or a safe serialisation format for untrusted data.",
        "rule_id": "SEC-006",
    },
    {
        "pattern": r"SELECT\s+.*\s+FROM\s+.*\s+WHERE\s+.*['\"]?\s*\+\s*",
        "title": "Potential SQL injection",
        "description": "String concatenation in SQL queries is a SQL injection risk.",
        "severity": "critical",
        "suggestion": "Use parameterised queries or an ORM.",
        "rule_id": "SEC-008",
    },
    {
        "pattern": r"innerHTML\s*=",
        "title": "innerHTML assignment (XSS risk)",
        "description": "Setting innerHTML with unsanitised input leads to XSS.",
        "severity": "high",
        "suggestion": "Use textContent or a sanitisation library like DOMPurify.",
        "rule_id": "SEC-009",
    },
    {
        "pattern": r"disable.*ssl.*verify|verify\s*=\s*False",
        "title": "SSL verification disabled",
        "description": "Disabling SSL verification exposes the connection to MITM attacks.",
        "severity": "high",
        "suggestion": "Always verify SSL certificates in production.",
        "rule_id": "SEC-010",
    },
]

# ---------------------------------------------------------------------------
# Performance pattern definitions
# ---------------------------------------------------------------------------
_PERFORMANCE_PATTERNS: list[dict[str, Any]] = [
    {
        "pattern": r"for\s+\w+\s+in\s+.*:\s*\n\s*\w+\.append\(",
        "title": "Loop-append pattern",
        "description": "Consider using a list comprehension for better performance.",
        "severity": "low",
        "suggestion": "Replace 'for x in y: lst.append(f(x))' with '[f(x) for x in y]'.",
        "rule_id": "PERF-001",
    },
    {
        "pattern": r"\+\s*=\s*\[",
        "title": "List concatenation with +=",
        "description": "Repeated list concatenation is O(n²). Use extend() or list comprehension.",
        "severity": "medium",
        "suggestion": "Use lst.extend(iterable) instead of lst += [item].",
        "rule_id": "PERF-002",
    },
    {
        "pattern": r"len\s*\(\s*\w+\s*\)\s*==\s*0",
        "title": "len(x) == 0",
        "description": "Use 'not x' instead of 'len(x) == 0' for idiomatic and slightly faster checks.",
        "severity": "info",
        "suggestion": "Replace with 'if not container:'.",
        "rule_id": "PERF-003",
    },
    {
        "pattern": r"re\.\w+\(.*\).*\n.*re\.\w+\(",
        "title": "Repeated regex compilation",
        "description": "Compile regex patterns outside loops for better performance.",
        "severity": "low",
        "suggestion": "Pre-compile regex with re.compile() and reuse the pattern object.",
        "rule_id": "PERF-004",
    },
]

# ---------------------------------------------------------------------------
# Style / correctness patterns
# ---------------------------------------------------------------------------
_STYLE_PATTERNS: list[dict[str, Any]] = [
    {
        "pattern": r"except\s*:",
        "title": "Bare except clause",
        "description": "Bare 'except:' catches SystemExit and KeyboardInterrupt.",
        "severity": "medium",
        "suggestion": "Change to 'except Exception:'.",
        "rule_id": "STYLE-001",
    },
    {
        "pattern": r"==\s*True|==\s*False|==\s*None",
        "title": "Comparison to singleton with ==",
        "description": "Use 'is True', 'is False', 'is None' for singleton comparisons.",
        "severity": "low",
        "suggestion": "Replace '==' with 'is' for True/False/None.",
        "rule_id": "STYLE-002",
    },
    {
        "pattern": r"import \*",
        "title": "Wildcard import",
        "description": "'from X import *' pollutes the namespace and hides dependencies.",
        "severity": "medium",
        "suggestion": "Import specific names explicitly.",
        "rule_id": "STYLE-003",
    },
    {
        "pattern": r"TODO|FIXME|HACK|XXX",
        "title": "TODO/FIXME marker found",
        "description": "Code contains unresolved TODO/FIXME markers.",
        "severity": "info",
        "suggestion": "Track TODO items in your issue tracker and resolve them.",
        "rule_id": "STYLE-005",
    },
]


class ReviewerAgent(BaseAgent):
    """Agent that performs code review, security analysis, and style checks.

    Accepted ``task.payload`` keys:

    * ``code`` (str, required) — Source code to review.
    * ``language`` (str, optional) — Language hint (default auto-detect).
    * ``review_scope`` (list[str], optional) — Categories to check.
    * ``severity_threshold`` (str, optional) — Minimum severity to report.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            agent_type="reviewer",
            capabilities=[
                "code_review",
                "security_analysis",
                "performance_review",
                "style_check",
                "correctness_check",
                "maintainability_review",
            ],
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Plan
    # ------------------------------------------------------------------

    async def plan(self, task: TaskDefinition) -> list[dict[str, Any]]:
        """Produce an execution plan for the review task."""
        scope = task.payload.get("review_scope", [
            "security", "performance", "style", "correctness",
            "maintainability", "documentation", "testing",
        ])
        return [{"type": f"check_{cat}", "description": f"Run {cat} analysis"} for cat in scope]

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------

    async def execute(self, task: TaskDefinition) -> TaskResult:
        """Run the full review pipeline."""
        payload = task.payload
        code: str = payload["code"]
        language: str = payload.get("language", self._detect_language(code))
        scope: list[str] = payload.get("review_scope", [
            "security", "performance", "style", "correctness",
            "maintainability", "documentation", "testing",
        ])
        severity_threshold: str = payload.get("severity_threshold", "info")

        try:
            output = await self._review(code, language, scope, severity_threshold)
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
        """Analyse review outcome and capture lessons."""
        insights: dict[str, Any] = {"lessons": [], "improvements": []}

        if not result.success:
            insights["lessons"].append(f"Review failed: {result.error}")
            return insights

        critical = result.output.get("critical_count", 0)
        score = result.output.get("overall_score", 0)

        if critical > 0:
            insights["improvements"].append(f"Found {critical} critical issues — immediate attention required")
        if score < 0.5:
            insights["lessons"].append("Code quality is below acceptable threshold")
        if not result.output.get("issues"):
            insights["lessons"].append("No issues found — review may need deeper analysis")

        return insights

    # ------------------------------------------------------------------
    # Communicate
    # ------------------------------------------------------------------

    async def communicate(self, message: AgentMessage) -> AgentMessage | None:
        """Handle inbound messages — supports REVIEW_CODE queries."""
        from src.core.agent_state import MessageType

        if message.message_type == MessageType.QUERY and message.body.get("action") == "review_code":
            task_def = TaskDefinition(task_type="code_review", payload=message.body)
            result = await self.execute(task_def)
            return AgentMessage(
                message_type=MessageType.RESPONSE,
                sender_id=self.agent_id,
                receiver_id=message.sender_id,
                subject="review_result",
                body=result.output if result.success else {"error": result.error},
                correlation_id=message.message_id,
            )
        return None

    # ------------------------------------------------------------------
    # Review pipeline
    # ------------------------------------------------------------------

    async def _review(
        self, code: str, language: str, scope: list[str], severity_threshold: str,
    ) -> dict[str, Any]:
        """Run the full review pipeline."""
        issues: list[dict[str, Any]] = []
        lines = code.splitlines()

        checkers = {
            "security": self._check_security,
            "performance": self._check_performance,
            "style": self._check_style,
            "correctness": lambda c, l: self._check_correctness(c, l, language),
            "maintainability": self._check_maintainability,
            "documentation": lambda c, l: self._check_documentation(c, l, language),
            "testing": lambda c, l: self._check_testing(c, l, language),
        }

        for cat in scope:
            checker = checkers.get(cat)
            if checker:
                issues.extend(checker(code, lines))

        # Filter by severity threshold
        threshold_idx = _SEVERITY_ORDER.index(severity_threshold) if severity_threshold in _SEVERITY_ORDER else 0
        allowed = set(_SEVERITY_ORDER[threshold_idx:])
        issues = [i for i in issues if i["severity"] in allowed]

        # Sort: critical first
        issues.sort(key=lambda i: _SEVERITY_ORDER.index(i["severity"]))

        # Tally counts
        counts = {s: sum(1 for i in issues if i["severity"] == s) for s in _SEVERITY_ORDER}
        score = self._compute_score(issues, len(lines))
        summary = self._build_summary(issues, score, len(lines), language, counts)

        return {
            "issues": issues,
            "summary": summary,
            "overall_score": score,
            "language": language,
            "lines_reviewed": len(lines),
            "critical_count": counts.get("critical", 0),
            "high_count": counts.get("high", 0),
            "medium_count": counts.get("medium", 0),
            "low_count": counts.get("low", 0),
        }

    # ------------------------------------------------------------------
    # Category-specific checks
    # ------------------------------------------------------------------

    @staticmethod
    def _check_patterns(code: str, patterns: list[dict[str, Any]], category: str) -> list[dict[str, Any]]:
        issues: list[dict[str, Any]] = []
        for rule in patterns:
            for match in re.finditer(rule["pattern"], code, re.IGNORECASE | re.MULTILINE):
                line_num = code[:match.start()].count("\n") + 1
                issues.append({
                    "category": category,
                    "severity": rule["severity"],
                    "title": rule["title"],
                    "description": rule["description"],
                    "line_number": line_num,
                    "suggestion": rule.get("suggestion", ""),
                    "rule_id": rule.get("rule_id", ""),
                })
        return issues

    def _check_security(self, code: str, lines: list[str]) -> list[dict[str, Any]]:
        return self._check_patterns(code, _SECURITY_PATTERNS, "security")

    def _check_performance(self, code: str, lines: list[str]) -> list[dict[str, Any]]:
        return self._check_patterns(code, _PERFORMANCE_PATTERNS, "performance")

    def _check_style(self, code: str, lines: list[str]) -> list[dict[str, Any]]:
        return self._check_patterns(code, _STYLE_PATTERNS, "style")

    @staticmethod
    def _check_correctness(code: str, lines: list[str], language: str) -> list[dict[str, Any]]:
        """Heuristic correctness checks."""
        issues: list[dict[str, Any]] = []

        # Unreachable code after return/raise
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith(("return ", "raise ")) and i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                if next_line and not next_line.startswith(("except", "finally", "else", "elif", "#")):
                    indent_curr = len(line) - len(line.lstrip())
                    indent_next = len(lines[i + 1]) - len(lines[i + 1].lstrip())
                    if indent_next >= indent_curr and next_line not in ("", "pass"):
                        issues.append({
                            "category": "correctness",
                            "severity": "medium",
                            "title": "Potentially unreachable code",
                            "description": f"Line {i + 2} may be unreachable after return/raise on line {i + 1}.",
                            "line_number": i + 2,
                            "suggestion": "",
                            "rule_id": "CORR-001",
                        })

        # Empty except blocks
        for i, line in enumerate(lines):
            if re.match(r"\s*except\s*(Exception)?\s*:\s*$", line):
                if i + 1 < len(lines) and lines[i + 1].strip() in ("pass", ""):
                    issues.append({
                        "category": "correctness",
                        "severity": "medium",
                        "title": "Empty except block",
                        "description": f"Line {i + 1} catches exceptions silently.",
                        "line_number": i + 1,
                        "suggestion": "Log the exception or handle it explicitly.",
                        "rule_id": "CORR-002",
                    })

        return issues

    @staticmethod
    def _check_maintainability(code: str, lines: list[str]) -> list[dict[str, Any]]:
        """Check maintainability signals: long functions, deep nesting, etc."""
        issues: list[dict[str, Any]] = []

        func_starts = [
            (i, m.group(1))
            for i, line in enumerate(lines)
            if (m := re.match(r"\s*(?:async\s+)?def\s+(\w+)", line))
        ]
        for idx, (start, name) in enumerate(func_starts):
            end = func_starts[idx + 1][0] if idx + 1 < len(func_starts) else len(lines)
            length = end - start
            if length > 50:
                issues.append({
                    "category": "maintainability",
                    "severity": "medium",
                    "title": f"Long function '{name}'",
                    "description": f"Function '{name}' is {length} lines long; consider splitting.",
                    "line_number": start + 1,
                    "suggestion": "Break into smaller, single-purpose functions.",
                    "rule_id": "MAINT-001",
                })

        # Deep nesting (> 4 levels)
        for i, line in enumerate(lines):
            indent = len(line) - len(line.lstrip()) if line.strip() else 0
            nesting = indent // 4
            if nesting > 4:
                issues.append({
                    "category": "maintainability",
                    "severity": "low",
                    "title": "Deep nesting detected",
                    "description": f"Line {i + 1} has nesting depth {nesting}.",
                    "line_number": i + 1,
                    "suggestion": "Use guard clauses or extract inner logic into helpers.",
                    "rule_id": "MAINT-002",
                })
                break

        return issues

    @staticmethod
    def _check_documentation(code: str, lines: list[str], language: str) -> list[dict[str, Any]]:
        """Check for missing docstrings / comments."""
        issues: list[dict[str, Any]] = []

        if language in ("python", ""):
            func_pattern = re.compile(r"\s*(?:async\s+)?def\s+(\w+)\s*\(")
            for i, line in enumerate(lines):
                if func_pattern.match(line):
                    found_doc = False
                    for j in range(i + 1, min(i + 3, len(lines))):
                        stripped = lines[j].strip()
                        if stripped:
                            if stripped.startswith(('"""', "'''", '#')):
                                found_doc = True
                            break
                    if not found_doc:
                        issues.append({
                            "category": "documentation",
                            "severity": "low",
                            "title": "Missing docstring",
                            "description": f"Function on line {i + 1} lacks a docstring.",
                            "line_number": i + 1,
                            "suggestion": "Add a docstring describing purpose, parameters, and return value.",
                            "rule_id": "DOC-001",
                        })

        return issues

    @staticmethod
    def _check_testing(code: str, lines: list[str], language: str) -> list[dict[str, Any]]:
        """Check for test coverage signals."""
        issues: list[dict[str, Any]] = []
        func_count = sum(1 for line in lines if re.match(r"\s*(?:async\s+)?def\s+\w+", line))
        test_count = sum(1 for line in lines if re.match(r"\s*(?:async\s+)?def\s+test_", line))

        if func_count > 3 and test_count == 0:
            issues.append({
                "category": "testing",
                "severity": "low",
                "title": "No test functions found",
                "description": f"File has {func_count} functions but no test functions.",
                "line_number": None,
                "suggestion": "Add unit tests for critical functions.",
                "rule_id": "TEST-001",
            })

        return issues

    # ------------------------------------------------------------------
    # Scoring & summary
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_score(issues: list[dict[str, Any]], line_count: int) -> float:
        """Compute an overall quality score (0.0 = worst, 1.0 = best)."""
        if line_count == 0:
            return 1.0
        penalty = sum(_SEVERITY_WEIGHTS.get(i["severity"], 0) for i in issues)
        normalised = penalty / max(line_count / 10, 1) * 0.1
        return round(max(0.0, 1.0 - normalised), 2)

    @staticmethod
    def _build_summary(
        issues: list[dict[str, Any]], score: float, line_count: int,
        language: str, counts: dict[str, int],
    ) -> str:
        verdict = "APPROVED ✅" if score >= 0.7 else ("NEEDS CHANGES ⚠️" if score >= 0.4 else "REJECTED ❌")
        return (
            f"Code Review Summary ({language or 'unknown'})\n"
            f"{'=' * 40}\n"
            f"Lines reviewed: {line_count}\n"
            f"Issues: {len(issues)} total — "
            f"{counts.get('critical', 0)} critical, {counts.get('high', 0)} high, "
            f"{counts.get('medium', 0)} medium, {counts.get('low', 0)} low\n"
            f"Score: {score:.2f}/1.00\n"
            f"Verdict: {verdict}"
        )

    # ------------------------------------------------------------------
    # Language detection
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_language(code: str) -> str:
        """Best-effort language detection from source heuristics."""
        if re.search(r"\bdef\s+\w+\s*\(.*\)\s*:", code):
            return "python"
        if re.search(r"\bfunc\s+\w+\s*\(", code) and "package " in code:
            return "go"
        if re.search(r"\bfn\s+\w+", code) and "let mut" in code:
            return "rust"
        if re.search(r"\bfunction\s+\w+", code) or "=>" in code:
            return "javascript"
        if re.search(r"public\s+static\s+void\s+main", code):
            return "java"
        return "unknown"
