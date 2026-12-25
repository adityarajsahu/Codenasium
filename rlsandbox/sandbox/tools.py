"""The five tools the model gets. Bad calls become results, never exceptions."""

import time
from dataclasses import asdict, dataclass

from .docker import DockerSandbox, ExecResult

MAX_CONTENT_CHARS = 100_000
MAX_COMMAND_CHARS = 8_000


def _schema(name: str, description: str, **parameters: str) -> dict:
    properties = {key: {"type": "string", "description": text} for key, text in parameters.items()}
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": list(parameters)},
    }}


TOOL_SCHEMAS = [
    _schema("list_files", "List the files in the workspace."),
    _schema("read_file", "Read a file.", path="path relative to the workspace"),
    _schema("write_file", "Create or overwrite a file.", path="path relative to the workspace",
            content="the full new file content"),
    _schema("run_command", "Run a shell command in the workspace. There is no network.",
            command="the command to run"),
    _schema("submit", "Finish the task."),
]
PARAMETERS = {s["function"]["name"]: set(s["function"]["parameters"]["required"]) for s in TOOL_SCHEMAS}


@dataclass(frozen=True)
class ToolResult(ExecResult):
    invalid: bool = False  # the call itself was malformed


class Toolbox:
    def __init__(self, sandbox: DockerSandbox):
        self.sandbox = sandbox
        self.submitted = False
        self.log: list[dict] = []  # later read by the process-reward signals

    def call(self, name: str, arguments: object) -> ToolResult:
        started = time.time()
        try:
            result = ToolResult(**asdict(self._dispatch(name, arguments)))
        except ValueError as error:  # includes UnicodeEncodeError
            result = ToolResult(f"invalid tool call: {error}", 2, invalid=True)
        return self._record(name, arguments, started, result)

    def reject(self, reason: str) -> ToolResult:
        """Log a call that could not even be parsed."""
        return self._record(None, None, time.time(), ToolResult(f"invalid tool call: {reason}", 2, invalid=True))

    def _record(self, name: object, arguments: object, started: float, result: ToolResult) -> ToolResult:
        self.log.append({"tool": name, "arguments": arguments, "started": started,
                         "duration_s": time.time() - started, **asdict(result)})
        return result

    def _dispatch(self, name: str, arguments: object) -> ExecResult:
        if not isinstance(name, str) or name not in PARAMETERS:
            raise ValueError(f"unknown tool {name!r}; the tools are {', '.join(PARAMETERS)}")
        if not isinstance(arguments, dict) or set(arguments) != PARAMETERS[name]:
            raise ValueError(f"{name} takes exactly these arguments: {sorted(PARAMETERS[name])}")
        if not all(isinstance(value, str) for value in arguments.values()):
            raise ValueError("arguments must be strings")
        if self.submitted:
            raise ValueError("already submitted")

        if name == "list_files":
            return self.sandbox.list_files()
        if name == "read_file":
            return self.sandbox.read(arguments["path"])
        if name == "write_file":
            if len(arguments["content"]) > MAX_CONTENT_CHARS:
                raise ValueError("content is too long")
            result = self.sandbox.write(arguments["path"], arguments["content"])
            if result.exit_code == 0:
                return ExecResult("written", 0)
            return result
        if name == "run_command":
            command = arguments["command"]
            if len(command) > MAX_COMMAND_CHARS or "\0" in command:
                raise ValueError("command is too long or contains a NUL byte")
            command.encode()
            return self.sandbox.run(command)
        self.submitted = True
        return ExecResult("submitted", 0)
