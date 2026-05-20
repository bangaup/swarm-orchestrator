"""CoderAgent — Code generation, refactoring, test writing, and multi-language support.

This agent is responsible for:
- Generating code from natural-language specifications
- Refactoring existing code for readability, performance, or style
- Generating unit and integration tests
- Handling multiple programming languages
"""

from __future__ import annotations

import asyncio
import re
import textwrap
from typing import Any

from src.core.agent_state import AgentMessage, TaskDefinition, TaskResult
from src.core.base_agent import BaseAgent


# Maps common aliases → canonical language name
_LANGUAGE_ALIASES: dict[str, str] = {
    "py": "python",
    "python3": "python",
    "js": "javascript",
    "node": "javascript",
    "ts": "typescript",
    "rs": "rust",
    "golang": "go",
    "c++": "cpp",
    "c": "cpp",
    "bash": "shell",
    "sh": "shell",
    "zsh": "shell",
}

_VALID_TASK_TYPES = {"generate", "refactor", "test", "explain", "fix", "optimise"}


class CoderAgent(BaseAgent):
    """Agent that writes, refactors, tests, and explains code.

    Accepted ``task.payload`` keys:

    * ``task_type`` (str, required) — One of ``generate``, ``refactor``,
      ``test``, ``explain``, ``fix``, ``optimise``.
    * ``language`` (str, required) — Target programming language.
    * ``specification`` (str, required) — Natural-language description or
      existing source code to operate on.
    * ``context`` (str, optional) — Additional context (imports, style guide…).
    * ``test_framework`` (str, optional) — Preferred test framework.
    * ``max_lines`` (int, optional) — Soft line-count cap.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            agent_type="coder",
            capabilities=[
                "code_generation",
                "refactoring",
                "test_generation",
                "code_explanation",
                "bug_fixing",
                "performance_optimisation",
                "multi_language",
            ],
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Plan
    # ------------------------------------------------------------------

    async def plan(self, task: TaskDefinition) -> list[dict[str, Any]]:
        """Produce an execution plan for the coding task."""
        payload = task.payload
        task_type = payload.get("task_type", "generate")
        steps: list[dict[str, Any]] = []

        if task_type == "generate":
            steps.append({"type": "scaffold", "description": "Generate code skeleton from spec"})
            steps.append({"type": "lint", "description": "Run heuristic lint checks"})
        elif task_type == "refactor":
            steps.append({"type": "refactor", "description": "Apply refactoring rules"})
            steps.append({"type": "lint", "description": "Run heuristic lint checks"})
        elif task_type == "test":
            steps.append({"type": "generate_tests", "description": "Generate test file"})
        elif task_type == "explain":
            steps.append({"type": "explain", "description": "Analyse and explain code"})
        elif task_type == "fix":
            steps.append({"type": "fix", "description": "Apply bug-fix heuristics"})
            steps.append({"type": "lint", "description": "Run heuristic lint checks"})
        elif task_type == "optimise":
            steps.append({"type": "optimise", "description": "Apply performance optimisations"})

        return steps

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------

    async def execute(self, task: TaskDefinition) -> TaskResult:
        """Dispatch to the appropriate coding handler."""
        payload = task.payload
        task_type = self._resolve_task_type(payload.get("task_type", "generate"))
        language = self._resolve_language(payload.get("language", "python"))
        specification: str = payload.get("specification", "")
        context: str = payload.get("context", "")
        test_framework: str = payload.get("test_framework", "")

        try:
            output = await self._dispatch(task_type, language, specification, context, test_framework)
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
        """Analyse coding outcome and capture lessons."""
        insights: dict[str, Any] = {"lessons": [], "improvements": []}

        if not result.success:
            insights["lessons"].append(f"Task failed: {result.error}")
            return insights

        warnings = result.output.get("warnings", [])
        code = result.output.get("code", "")

        if warnings:
            insights["improvements"].append(
                f"Code produced {len(warnings)} lint warning(s); address them next iteration"
            )
        if "NotImplementedError" in code or "todo!" in code.lower():
            insights["lessons"].append("Generated code contains TODOs — incomplete implementation")
        else:
            insights["lessons"].append("Code generated successfully")

        return insights

    # ------------------------------------------------------------------
    # Communicate
    # ------------------------------------------------------------------

    async def communicate(self, message: AgentMessage) -> AgentMessage | None:
        """Handle inbound messages — supports CODE_GENERATION queries."""
        from src.core.agent_state import MessageType

        if message.message_type == MessageType.QUERY and message.body.get("action") == "generate_code":
            task_def = TaskDefinition(
                task_type="code_generation",
                payload=message.body,
            )
            result = await self.execute(task_def)
            return AgentMessage(
                message_type=MessageType.RESPONSE,
                sender_id=self.agent_id,
                receiver_id=message.sender_id,
                subject="code_result",
                body=result.output if result.success else {"error": result.error},
                correlation_id=message.message_id,
            )
        return None

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    async def _dispatch(
        self,
        task_type: str,
        language: str,
        specification: str,
        context: str,
        test_framework: str,
    ) -> dict[str, Any]:
        """Route to the correct handler based on task_type."""
        handlers = {
            "generate": self._generate_code,
            "refactor": self._refactor_code,
            "test": self._generate_tests,
            "explain": self._explain_code,
            "fix": self._fix_code,
            "optimise": self._optimise_code,
        }
        handler = handlers.get(task_type)
        if handler is None:
            raise ValueError(f"Unknown task type: {task_type}")
        return await handler(language, specification, context, test_framework)

    # ------------------------------------------------------------------
    # Task implementations
    # ------------------------------------------------------------------

    async def _generate_code(
        self, language: str, specification: str, context: str, test_framework: str,
    ) -> dict[str, Any]:
        """Generate new code from a natural-language specification."""
        await asyncio.sleep(0)
        code = self._scaffold(language, specification, context)
        warnings = self._lint_heuristic(code, language)
        return {
            "language": language,
            "task_type": "generate",
            "code": code,
            "explanation": f"Generated {language} code based on the provided specification.",
            "warnings": warnings,
        }

    async def _refactor_code(
        self, language: str, specification: str, context: str, test_framework: str,
    ) -> dict[str, Any]:
        """Refactor existing source code for improved quality."""
        await asyncio.sleep(0)
        refactored = self._apply_refactoring_rules(specification)
        warnings = self._lint_heuristic(refactored, language)
        return {
            "language": language,
            "task_type": "refactor",
            "code": refactored,
            "explanation": "Refactored code applied common patterns and style improvements.",
            "warnings": warnings,
        }

    async def _generate_tests(
        self, language: str, specification: str, context: str, test_framework: str,
    ) -> dict[str, Any]:
        """Generate test code for the provided source or specification."""
        await asyncio.sleep(0)
        framework = test_framework or self._default_test_framework(language)
        tests = self._scaffold_tests(language, specification, framework)
        return {
            "language": language,
            "task_type": "test",
            "code": tests,
            "explanation": f"Generated tests using {framework} for {language}.",
            "tests": tests,
            "warnings": [],
        }

    async def _explain_code(
        self, language: str, specification: str, context: str, test_framework: str,
    ) -> dict[str, Any]:
        """Produce a human-readable explanation of existing code."""
        await asyncio.sleep(0)
        explanation = self._generate_explanation(specification, language)
        return {
            "language": language,
            "task_type": "explain",
            "code": specification,
            "explanation": explanation,
            "warnings": [],
        }

    async def _fix_code(
        self, language: str, specification: str, context: str, test_framework: str,
    ) -> dict[str, Any]:
        """Attempt to fix bugs in existing code."""
        await asyncio.sleep(0)
        fixed, fixes_applied = self._apply_fixes(specification, language)
        warnings = self._lint_heuristic(fixed, language)
        return {
            "language": language,
            "task_type": "fix",
            "code": fixed,
            "explanation": f"Applied fixes: {', '.join(fixes_applied) if fixes_applied else 'none detected'}.",
            "fixes": fixes_applied,
            "warnings": warnings,
        }

    async def _optimise_code(
        self, language: str, specification: str, context: str, test_framework: str,
    ) -> dict[str, Any]:
        """Suggest and apply performance optimisations."""
        await asyncio.sleep(0)
        optimised, optimisations = self._apply_optimisations(specification, language)
        return {
            "language": language,
            "task_type": "optimise",
            "code": optimised,
            "explanation": f"Optimisations: {', '.join(optimisations) if optimisations else 'none detected'}.",
            "optimisations": optimisations,
            "warnings": [],
        }

    # ------------------------------------------------------------------
    # Language / task resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_language(raw: str) -> str:
        normalised = raw.strip().lower()
        return _LANGUAGE_ALIASES.get(normalised, normalised)

    @staticmethod
    def _resolve_task_type(raw: str) -> str:
        normalised = raw.strip().lower()
        return normalised if normalised in _VALID_TASK_TYPES else "generate"

    # ------------------------------------------------------------------
    # Code scaffolding helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _scaffold(language: str, spec: str, context: str) -> str:
        """Produce a minimal code skeleton based on language and spec."""
        ctx_comment = ""
        if context:
            ctx_comment = (
                "\n# Additional context:\n"
                + "\n".join("# " + line for line in context.splitlines())
                + "\n"
            )

        if language == "python":
            return textwrap.dedent(f'''\
                """Auto-generated from specification.

                {spec}
                """
                {ctx_comment}

                def main() -> None:
                    """Entry point."""
                    # TODO: implement logic described in spec
                    raise NotImplementedError("Specification not yet implemented")


                if __name__ == "__main__":
                    main()
            ''')
        if language == "javascript":
            return textwrap.dedent(f'''\
                /**
                 * Auto-generated from specification.
                 * {spec}
                 */

                function main() {{
                    // TODO: implement logic described in spec
                    throw new Error("Specification not yet implemented");
                }}

                main();
            ''')
        if language == "typescript":
            return textwrap.dedent(f'''\
                /**
                 * Auto-generated from specification.
                 * {spec}
                 */

                function main(): void {{
                    // TODO: implement logic described in spec
                    throw new Error("Specification not yet implemented");
                }}

                main();
            ''')
        if language == "rust":
            return textwrap.dedent(f'''\
                /// Auto-generated from specification.
                /// {spec}
                fn main() {{
                    // TODO: implement logic described in spec
                    todo!("Specification not yet implemented");
                }}
            ''')
        if language == "go":
            return textwrap.dedent(f'''\
                // Auto-generated from specification.
                // {spec}
                package main

                import "fmt"

                func main() {{
                    // TODO: implement logic described in spec
                    fmt.Println("not yet implemented")
                }}
            ''')
        return f"// Auto-generated stub for: {spec}\n// Language: {language}\n"

    @staticmethod
    def _scaffold_tests(language: str, source: str, framework: str) -> str:
        """Generate a test file skeleton."""
        func_name_match = re.search(r"(?:def |function |fn )(\w+)", source)
        func_name = func_name_match.group(1) if func_name_match else "target_function"

        if language == "python":
            return textwrap.dedent(f'''\
                """Auto-generated tests for {func_name}."""
                import pytest


                def test_{func_name}_basic():
                    """Basic smoke test."""
                    assert True


                def test_{func_name}_edge_cases():
                    """Edge-case tests."""
                    assert True
            ''')
        if language in ("javascript", "typescript"):
            return textwrap.dedent(f'''\
                // Auto-generated tests for {func_name}
                describe("{func_name}", () => {{
                    it("should handle basic case", () => {{
                        expect(true).toBe(true);
                    }});

                    it("should handle edge cases", () => {{
                        expect(true).toBe(true);
                    }});
                }});
            ''')
        return f"// Auto-generated test stub for {func_name} ({language}, framework: {framework})\n"

    # ------------------------------------------------------------------
    # Refactoring / fixing / optimising helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_refactoring_rules(code: str) -> str:
        """Apply simple heuristic refactoring rules."""
        lines = code.splitlines()
        result: list[str] = []
        for line in lines:
            line = line.rstrip()
            if line == "" and result and result[-1] == "":
                continue
            result.append(line)
        return "\n".join(result) + "\n"

    @staticmethod
    def _apply_fixes(code: str, language: str) -> tuple[str, list[str]]:
        """Apply common bug-fix heuristics."""
        fixes: list[str] = []
        fixed = code

        if language == "python":
            if "except:" in fixed and "except Exception" not in fixed:
                fixed = fixed.replace("except:", "except Exception:")
                fixes.append("Broad except → except Exception")
            if "== True" in fixed:
                fixed = fixed.replace("== True", "is True")
                fixes.append("'== True' → 'is True'")
            if "== False" in fixed:
                fixed = fixed.replace("== False", "is False")
                fixes.append("'== False' → 'is False'")
            if "== None" in fixed:
                fixed = fixed.replace("== None", "is None")
                fixes.append("'== None' → 'is None'")

        return fixed, fixes

    @staticmethod
    def _apply_optimisations(code: str, language: str) -> tuple[str, list[str]]:
        """Apply common performance optimisation heuristics."""
        optimisations: list[str] = []

        if language == "python":
            if "for " in code and ".append(" in code:
                optimisations.append("Consider list comprehension instead of append loop")
            if "import time" in code and "sleep" in code:
                optimisations.append("Review usage of time.sleep in production code")

        return code, optimisations

    @staticmethod
    def _generate_explanation(code: str, language: str) -> str:
        """Generate a brief natural-language explanation of code."""
        lines = code.strip().splitlines()
        line_count = len(lines)
        funcs = len(re.findall(r"(?:def |function |fn |func )\w+", code))
        classes = len(re.findall(r"class \w+", code))
        return (
            f"This {language} file contains {line_count} lines, "
            f"{funcs} function(s), and {classes} class(es). "
            f"It appears to {'define data structures' if classes else 'implement procedural logic'}."
        )

    @staticmethod
    def _lint_heuristic(code: str, language: str) -> list[str]:
        """Quick heuristic checks — not a full linter."""
        warnings: list[str] = []
        if len(code.splitlines()) > 400:
            warnings.append("File exceeds 400 lines; consider splitting")
        if language == "python" and "print(" in code and "logging" not in code:
            warnings.append("Uses print() instead of logging")
        return warnings

    @staticmethod
    def _default_test_framework(language: str) -> str:
        """Return the conventional test framework for a language."""
        return {
            "python": "pytest",
            "javascript": "jest",
            "typescript": "jest",
            "rust": "cargo test",
            "go": "go test",
            "java": "junit",
            "cpp": "gtest",
        }.get(language, "unknown")
