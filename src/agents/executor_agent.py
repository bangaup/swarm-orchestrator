"""ExecutorAgent — Runs code in a sandbox, captures output, handles timeouts, reports results.

This agent is responsible for:
- Executing code snippets in an isolated subprocess
- Capturing stdout, stderr, and exit codes
- Enforcing configurable timeouts
- Reporting structured execution results
"""

from __future__ import annotations

import asyncio
import os
import signal
import tempfile
import time
from pathlib import Path
from typing import Any

from src.core.agent_state import AgentMessage, TaskDefinition, TaskResult
from src.core.base_agent import BaseAgent


# Maps language → (file extension, run command template)
_RUNTIME_MAP: dict[str, dict[str, Any]] = {
    "python": {
        "extension": ".py",
        "command": ["python3", "{file}"],
    },
    "python3": {
        "extension": ".py",
        "command": ["python3", "{file}"],
    },
    "javascript": {
        "extension": ".js",
        "command": ["node", "{file}"],
    },
    "typescript": {
        "extension": ".ts",
        "command": ["npx", "ts-node", "{file}"],
    },
    "go": {
        "extension": ".go",
        "command": ["go", "run", "{file}"],
    },
    "rust": {
        "extension": ".rs",
        "command": ["sh", "-c", "rustc {file} -o {output} && {output}"],
    },
    "shell": {
        "extension": ".sh",
        "command": ["bash", "{file}"],
    },
    "bash": {
        "extension": ".sh",
        "command": ["bash", "{file}"],
    },
    "java": {
        "extension": ".java",
        "command": ["java", "{file}"],
    },
    "c": {
        "extension": ".c",
        "command": ["sh", "-c", "gcc {file} -o {output} && {output}"],
    },
    "cpp": {
        "extension": ".cpp",
        "command": ["sh", "-c", "g++ {file} -o {output} && {output}"],
    },
}


class ExecutorAgent(BaseAgent):
    """Agent that executes code in an isolated subprocess.

    Accepted ``task.payload`` keys:

    * ``code`` (str, required) — Source code to execute.
    * ``language`` (str, required) — Programming language of the code.
    * ``timeout`` (float, optional) — Max execution time in seconds (default 30).
    * ``stdin_data`` (str, optional) — Data to pipe into the process stdin.
    * ``env`` (dict[str, str], optional) — Extra environment variables.
    * ``working_dir`` (str, optional) — Working directory for execution.
    * ``cleanup`` (bool, optional) — Remove temp files after execution (default True).
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            agent_type="executor",
            capabilities=[
                "code_execution",
                "output_capture",
                "timeout_enforcement",
                "multi_language_execution",
                "sandbox_isolation",
            ],
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Plan
    # ------------------------------------------------------------------

    async def plan(self, task: TaskDefinition) -> list[dict[str, Any]]:
        """Produce an execution plan."""
        language = task.payload.get("language", "unknown")
        return [
            {"type": "write_source", "description": f"Write {language} source to temp file"},
            {"type": "execute", "description": "Run in sandboxed subprocess"},
            {"type": "capture_output", "description": "Collect stdout, stderr, exit code"},
            {"type": "classify_result", "description": "Determine execution status"},
        ]

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------

    async def execute(self, task: TaskDefinition) -> TaskResult:
        """Run code in a sandboxed subprocess and return results."""
        payload = task.payload
        code: str = payload["code"]
        language: str = payload["language"].strip().lower()
        timeout: float = payload.get("timeout", 30.0)
        stdin_data: str | None = payload.get("stdin_data")
        env: dict[str, str] = payload.get("env", {})
        working_dir: str | None = payload.get("working_dir")
        cleanup: bool = payload.get("cleanup", True)

        try:
            output = await self._run_code(
                code=code,
                language=language,
                timeout=timeout,
                stdin_data=stdin_data,
                extra_env=env,
                working_dir=working_dir,
                cleanup=cleanup,
            )
            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=output["status"] == "success",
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
        """Analyse execution outcome and capture lessons."""
        insights: dict[str, Any] = {"lessons": [], "improvements": []}

        if not result.success:
            insights["lessons"].append(f"Execution failed: {result.error}")
            return insights

        status = result.output.get("status", "unknown")
        exec_time = result.output.get("execution_time", 0)

        if status == "timeout":
            insights["improvements"].append("Execution timed out — increase timeout or optimise code")
        elif status == "success":
            insights["lessons"].append(f"Execution succeeded in {exec_time:.2f}s")
            stderr = result.output.get("stderr", "")
            if stderr:
                insights["lessons"].append("Code produced stderr output even on success — review warnings")
        else:
            insights["lessons"].append(f"Execution ended with status: {status}")

        return insights

    # ------------------------------------------------------------------
    # Communicate
    # ------------------------------------------------------------------

    async def communicate(self, message: AgentMessage) -> AgentMessage | None:
        """Handle inbound messages — supports EXECUTE_CODE commands."""
        from src.core.agent_state import MessageType

        if message.message_type == MessageType.COMMAND and message.body.get("action") == "execute_code":
            task_def = TaskDefinition(task_type="code_execution", payload=message.body)
            result = await self.execute(task_def)
            return AgentMessage(
                message_type=MessageType.RESPONSE,
                sender_id=self.agent_id,
                receiver_id=message.sender_id,
                subject="execution_result",
                body=result.output if result.success else {"error": result.error},
                correlation_id=message.message_id,
            )
        return None

    # ------------------------------------------------------------------
    # Execution engine
    # ------------------------------------------------------------------

    async def _run_code(
        self,
        code: str,
        language: str,
        timeout: float,
        stdin_data: str | None,
        extra_env: dict[str, str],
        working_dir: str | None,
        cleanup: bool,
    ) -> dict[str, Any]:
        """Write code to a temp file, execute it, capture output."""
        runtime = _RUNTIME_MAP.get(language)
        if runtime is None:
            return {
                "status": "unknown_error",
                "stdout": "",
                "stderr": f"Unsupported language: {language}",
                "exit_code": None,
                "execution_time": 0.0,
                "language": language,
                "timed_out": False,
            }

        tmp_dir = Path(working_dir) if working_dir else Path(tempfile.mkdtemp(prefix="swarm_exec_"))
        tmp_dir.mkdir(parents=True, exist_ok=True)

        ext = runtime["extension"]
        source_file = tmp_dir / f"main{ext}"
        output_binary = tmp_dir / "main_bin"
        files_created: list[str] = []

        try:
            source_file.write_text(code, encoding="utf-8")
            files_created.append(str(source_file))

            cmd = self._build_command(runtime, str(source_file), str(output_binary))

            exec_env = os.environ.copy()
            exec_env.update(extra_env)
            exec_env["HOME"] = str(tmp_dir)

            start = time.monotonic()
            result = await self._subprocess_run(
                cmd=cmd,
                timeout=timeout,
                stdin_data=stdin_data,
                env=exec_env,
                cwd=str(tmp_dir),
            )
            elapsed = time.monotonic() - start

            status = self._classify_exit(result, timeout)

            return {
                "status": status,
                "stdout": result.get("stdout", ""),
                "stderr": result.get("stderr", ""),
                "exit_code": result.get("exit_code"),
                "execution_time": round(elapsed, 4),
                "language": language,
                "timed_out": result.get("timed_out", False),
                "files_created": files_created,
            }
        finally:
            if cleanup:
                self._cleanup_files(source_file, output_binary)

    @staticmethod
    def _build_command(runtime: dict[str, Any], source_path: str, output_path: str) -> list[str]:
        """Resolve the command template into a concrete argument list."""
        return [part.replace("{file}", source_path).replace("{output}", output_path) for part in runtime["command"]]

    # ------------------------------------------------------------------
    # Subprocess management
    # ------------------------------------------------------------------

    async def _subprocess_run(
        self,
        cmd: list[str],
        timeout: float,
        stdin_data: str | None,
        env: dict[str, str],
        cwd: str,
    ) -> dict[str, Any]:
        """Run a subprocess asynchronously with timeout support."""
        timed_out = False
        stdout_data = ""
        stderr_data = ""
        exit_code: int | None = None

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE if stdin_data else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=cwd,
                preexec_fn=os.setsid,  # New process group for clean kill
            )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(input=stdin_data.encode() if stdin_data else None),
                    timeout=timeout,
                )
                stdout_data = stdout_bytes.decode(errors="replace")
                stderr_data = stderr_bytes.decode(errors="replace")
                exit_code = proc.returncode

            except asyncio.TimeoutError:
                timed_out = True
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
                stdout_bytes, stderr_bytes = await proc.communicate()
                stdout_data = stdout_bytes.decode(errors="replace")
                stderr_data = stderr_bytes.decode(errors="replace")
                exit_code = -9

        except FileNotFoundError:
            stderr_data = f"Command not found: {cmd[0]}"
            exit_code = -1
        except PermissionError:
            stderr_data = f"Permission denied running: {' '.join(cmd)}"
            exit_code = -1

        return {
            "stdout": stdout_data,
            "stderr": stderr_data,
            "exit_code": exit_code,
            "timed_out": timed_out,
        }

    # ------------------------------------------------------------------
    # Classification helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_exit(result: dict[str, Any], timeout: float) -> str:
        """Classify the execution outcome."""
        if result.get("timed_out"):
            return "timeout"

        exit_code = result.get("exit_code")
        stderr = result.get("stderr", "").lower()

        if exit_code == 0:
            return "success"
        if exit_code == -1 and "permission denied" in stderr:
            return "permission_error"
        if exit_code == -1 and "command not found" in stderr:
            return "compilation_error"
        if exit_code in (-9, 137, 124):
            return "timeout"
        if any(kw in stderr for kw in ("syntaxerror", "compilation terminated", "error:", "cannot compile")):
            return "compilation_error"

        return "runtime_error"

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    @staticmethod
    def _cleanup_files(*paths: Path) -> None:
        """Remove temporary files and directories."""
        for path in paths:
            try:
                if path.is_file():
                    path.unlink(missing_ok=True)
                elif path.is_dir():
                    for child in path.iterdir():
                        child.unlink(missing_ok=True)
                    path.rmdir()
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Convenience wrappers
    # ------------------------------------------------------------------

    async def run_python(self, code: str, timeout: float = 30.0, stdin_data: str | None = None) -> TaskResult:
        """Convenience: run a Python snippet."""
        task = TaskDefinition(
            task_type="code_execution",
            payload={"code": code, "language": "python", "timeout": timeout, "stdin_data": stdin_data},
        )
        return await self.execute_with_metrics(task)

    async def run_javascript(self, code: str, timeout: float = 30.0) -> TaskResult:
        """Convenience: run a JavaScript snippet."""
        task = TaskDefinition(
            task_type="code_execution",
            payload={"code": code, "language": "javascript", "timeout": timeout},
        )
        return await self.execute_with_metrics(task)

    async def run_shell(self, code: str, timeout: float = 30.0) -> TaskResult:
        """Convenience: run a shell script."""
        task = TaskDefinition(
            task_type="code_execution",
            payload={"code": code, "language": "shell", "timeout": timeout},
        )
        return await self.execute_with_metrics(task)
