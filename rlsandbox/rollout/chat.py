"""Turning tasks and tool results into tokens, and model text into tool calls.

The conversation is one append-only token list. Earlier turns are never rendered again,
so what the trainer sees is exactly what the model saw and produced.
"""

import json
import re
from dataclasses import dataclass

from ..sandbox import TOOL_SCHEMAS, ToolResult
from ..tasks import Task

SYSTEM = (
    "You are a coding agent working in a folder of files. Solve the task by calling tools, one step at a time. "
    "solution.py is the file to edit. test_solution.py holds an example test, which you can run with "
    "`python3 test_solution.py`; do not change it. When the solution works, call submit."
)
REMINDER = 'No tool call was found. Reply with <tool_call>{"name": ..., "arguments": {...}}</tool_call>.'
FALLBACK_TOOLS = (
    "\n\nYou can call these tools:\n{tools}\n\nTo call one, reply with a JSON object inside tags:\n"
    '<tool_call>\n{{"name": "read_file", "arguments": {{"path": "solution.py"}}}}\n</tool_call>'
)
# A worked example, shown before the task. Without it a 0.5B model calls the task's function as a tool.
# It must not match any toy family, or it would give away an answer.
DEMO_TASK = "Write a function `shout(s)` in solution.py. It should return the string s with '!' added at the end."
DEMO = [  # (tool, arguments, result)
    ("read_file", {"path": "solution.py"}, "def shout(s):\n    pass"),
    ("write_file", {"path": "solution.py", "content": "def shout(s):\n    return s + '!'\n"}, "written"),
    ("run_command", {"command": "python3 test_solution.py"}, "ok"),
    ("submit", {}, ""),
]
REPLY, RESULT = "@@REPLY@@", "@@RESULT{}@@"


@dataclass(frozen=True)
class Call:
    name: object
    arguments: object


@dataclass(frozen=True)
class Malformed:
    reason: str


def parse_calls(text: str) -> list[Call | Malformed]:
    """Find `<tool_call>{...}</tool_call>` blocks. Raw newlines inside JSON strings are accepted."""
    found: list[Call | Malformed] = []
    for block in text.split("<tool_call>")[1:]:
        body, closed, _ = block.partition("</tool_call>")
        body = re.sub(r"^```(?:json)?|```$", "", body.strip()).strip()
        try:
            data = json.loads(body, strict=False)
            if not isinstance(data, dict) or "name" not in data:
                raise ValueError("expected an object with name and arguments")
            arguments = data.get("arguments")
            if isinstance(arguments, str):
                arguments = json.loads(arguments, strict=False)
            found.append(Call(data["name"], {} if arguments is None else arguments))
        except (ValueError, RecursionError) as error:
            reason = f"the JSON is invalid ({error})" if closed else "the call was not finished with </tool_call>"
            found.append(Malformed(reason[:200]))
    return found


def describe(result: ToolResult) -> str:
    text = result.output.rstrip("\n") or "(no output)"
    if result.timed_out:
        return f"{text}\n[timed out]"
    return text if result.exit_code == 0 or result.invalid else f"{text}\n[exit code {result.exit_code}]"


class ChatFormat:
    def __init__(self, tokenizer, eos_ids: list[int] | None = None, max_tool_tokens: int = 400,
                 demo: bool = True, show_files: bool = False):
        self.tokenizer = tokenizer
        self.eos_ids = list(eos_ids or [tokenizer.eos_token_id])
        self.max_tool_tokens = max_tool_tokens
        self.demo, self.show_files = demo, show_files
        self.control = sorted((t.content for t in tokenizer.added_tokens_decoder.values() if len(t.content) > 1),
                              key=len, reverse=True)
        self.native = self._supports_tools()
        # The template's own end-of-turn token. Any other EOS means the model stopped talking altogether.
        self.turn_end = self._encode(self._reply_text("user", 1))[0]
        if self.turn_end not in self.eos_ids:
            raise ValueError("the chat template does not end assistant turns with an EOS token")

    def _supports_tools(self) -> bool:
        """True if the template shows the tools and can carry tool results."""
        try:
            shown = self._render([{"role": "user", "content": "x"}], tools=TOOL_SCHEMAS)
            return "write_file" in shown and RESULT.format(0) in self._reply_text("tool", 1)
        except Exception:  # templates raise their own errors for roles they do not know
            return False

    def _render(self, messages: list[dict], **kwargs) -> str:
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _reply_text(self, role: str, count: int) -> str:
        """Template text that follows an assistant turn: its end token, `count` messages, the next header."""
        messages = [{"role": "user", "content": "x"}, {"role": "assistant", "content": REPLY}]
        messages += [{"role": role, "content": RESULT.format(i)} for i in range(count)]
        return self._render(messages).split(REPLY, 1)[1]

    def neutral(self, text: str) -> str:
        """Break up control strings such as <|im_end|>, so text from files cannot act as chat markup."""
        for token in self.control:
            text = text.replace(token, f"{token[0]} {token[1:]}")
        return text

    def _shorten(self, text: str) -> str:
        ids = self._encode(text)
        if len(ids) <= self.max_tool_tokens:
            return text
        half = self.max_tool_tokens // 2
        head, tail = self.tokenizer.decode(ids[:half]), self.tokenizer.decode(ids[-half:])
        return f"{head}\n... [{len(ids) - 2 * half} tokens omitted] ...\n{tail}"

    def start(self, task: Task) -> list[int]:
        """Tokens of the prompt: instructions, the worked example and the task."""
        prompt = self.neutral(task.prompt)
        if self.show_files:
            prompt += "".join(f"\n\n{name}:\n```\n{self.neutral(text)}```" for name, text in task.files.items())
        turns = []
        if self.demo:
            turns.append(("user", DEMO_TASK))
            for name, arguments, result in DEMO:
                call = json.dumps({"name": name, "arguments": arguments})
                turns += [("assistant", f"<tool_call>\n{call}\n</tool_call>"), ("tool", result)]
            turns.pop()  # nothing follows submit
        turns.append(("user", prompt))
        if self.native:
            messages = [{"role": "system", "content": SYSTEM}] + [{"role": r, "content": c} for r, c in turns]
            return self._encode(self._render(messages, tools=TOOL_SCHEMAS))
        # Not every template accepts a system or tool message, so only user and assistant are used.
        messages = [{"role": "assistant" if r == "assistant" else "user",
                     "content": f"<tool_response>\n{c}\n</tool_response>" if r == "tool" else c} for r, c in turns]
        tools = "\n".join(json.dumps(schema["function"]) for schema in TOOL_SCHEMAS)
        messages[0]["content"] = f"{SYSTEM}{FALLBACK_TOOLS.format(tools=tools)}\n\nTask: {messages[0]['content']}"
        return self._encode(self._render(messages))

    def reply(self, results: list[str], ended: bool, role: str = "tool") -> list[int]:
        """Tokens to append after a model turn. `ended` is False if the turn was cut before its end token."""
        results = [self._shorten(self.neutral(text)) for text in results]
        if role == "tool" and not self.native:
            role, results = "user", ["\n".join(f"<tool_response>\n{r}\n</tool_response>" for r in results)]
        text = self._reply_text(role, len(results))
        parts = re.split(r"@@RESULT(\d+)@@", text)
        text = "".join(results[int(part)] if i % 2 else part for i, part in enumerate(parts))
        ids = self._encode(text)
        return ids[1:] if ended else ids

    def text(self, tokens: list[int]) -> str:
        return self.tokenizer.decode([t for t in tokens if t not in self.eos_ids])
