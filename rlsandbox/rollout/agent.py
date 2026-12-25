"""Run many attempts at once: generate for all of them in one batch, then run their tool calls in parallel."""

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

from ..reward import Verdict, verify
from ..sandbox import DockerSandbox, Limits, SandboxError, Toolbox
from ..tasks import Task
from .backend import Backend, Generation
from .chat import REMINDER, Call, ChatFormat, describe, parse_calls
from .episode import Episode, Turn


@dataclass(frozen=True)
class AgentConfig:
    concurrency: int = 32  # attempts in progress
    verifiers: int = 8  # verifications alongside them, each with its own sandbox
    max_turns: int = 15
    max_turn_tokens: int = 384
    max_episode_tokens: int = 4096  # prompt included
    max_calls_per_turn: int = 4
    max_idle_turns: int = 3  # consecutive turns without a well-formed call
    limits: Limits = Limits()


class _Attempt:
    """One episode and its sandbox. `step` and `verify` run in worker threads."""

    def __init__(self, task: Task, chat: ChatFormat, config: AgentConfig, pool: ThreadPoolExecutor):
        self.task, self.chat, self.config = task, chat, config
        self.episode = Episode(task.id, chat.start(task), metadata={"source": task.source, **task.metadata})
        self.sandbox = DockerSandbox(task.files, image=task.image, limits=config.limits)
        self.tools = Toolbox(self.sandbox)
        self.idle = 0
        self.partial = Generation([], [], "paused")  # the current turn so far
        self.started = time.monotonic()
        # The first generation does not need the sandbox, so it starts in the meantime.
        self.ready: Future = pool.submit(self.sandbox.__enter__)

    @property
    def context(self) -> list[int]:
        return self.episode.context + self.partial.tokens

    @property
    def turn_limit(self) -> int:
        return self.config.max_turn_tokens - len(self.partial.tokens)

    def step(self, generation: Generation) -> None:
        """Record a model turn, run its tool calls and append the results, or set the end reason."""
        turn = Generation(self.partial.tokens + generation.tokens, self.partial.logprobs + generation.logprobs,
                          generation.finish)
        if turn.finish == "paused":
            self.partial = turn
            return
        self.partial = Generation([], [], "paused")
        try:
            self._step(turn)
            if self.episode.end_reason:
                self._release()
        except SandboxError as error:
            self.episode.end_reason, self.episode.error = "infra", str(error)
            self.close()

    def _step(self, generation: Generation) -> None:
        episode, config = self.episode, self.config
        start = len(episode.completion_ids)
        episode.add_model(generation.tokens, generation.logprobs)
        text = self.chat.text(generation.tokens)
        parsed = parse_calls(text)[: config.max_calls_per_turn]
        good = sum(isinstance(p, Call) for p in parsed)
        episode.turns.append(Turn(start, len(episode.completion_ids), generation.finish, text, good, len(parsed) - good))
        self.idle = 0 if good else self.idle + 1

        self.ready.result()
        results = []
        for item in parsed:
            if isinstance(item, Call):
                result = self.tools.call(item.name, item.arguments)
            else:
                result = self.tools.reject(item.reason)
            results.append(describe(result))
            if result.sandbox_died:
                episode.end_reason = "sandbox_died"
                return
            if self.tools.submitted:
                episode.end_reason = "submitted"
                return
        if not parsed:
            self.tools.reject("no tool call")

        ended = generation.finish == "stop"
        if ended and generation.tokens[-1] != self.chat.turn_end:
            episode.end_reason = "end_of_text"
        elif self.idle >= config.max_idle_turns:
            episode.end_reason = "no_tool_calls"
        elif len(episode.turns) >= config.max_turns:
            episode.end_reason = "turn_limit"
        else:
            reply = self.chat.reply(results, ended) if parsed else self.chat.reply([REMINDER], ended, role="user")
            if len(episode.context) + len(reply) + config.max_turn_tokens > config.max_episode_tokens:
                episode.end_reason = "token_budget"  # nothing is appended, so the episode ends on a model token
            else:
                episode.add_environment(reply)

    def _release(self) -> None:
        """Export the workspace and destroy the sandbox, so it is not held while waiting for a verifier."""
        if self.episode.end_reason != "sandbox_died":
            try:
                self.episode.files = self.sandbox.export()
            except ValueError as error:
                self.episode.error = str(error)
        self.close()

    def verify(self) -> None:
        """Score the exported workspace in a fresh sandbox."""
        episode = self.episode
        episode.tool_log = self.tools.log
        try:
            if episode.end_reason != "infra":
                if episode.files is None:
                    episode.verdict = Verdict.failed(self.task, episode.error or episode.end_reason)
                else:
                    episode.verdict = verify(self.task, episode.files)
        except SandboxError as error:
            episode.end_reason, episode.error, episode.verdict = "infra", str(error), None
        episode.metadata["seconds"] = time.monotonic() - self.started

    def close(self) -> None:
        self.ready.exception()  # wait for the start, whether or not it worked
        self.sandbox.close()


def run_episodes(tasks: list[Task], backend: Backend, chat: ChatFormat,
                 config: AgentConfig = AgentConfig(), timings: dict[str, float] | None = None) -> list[Episode]:
    """Attempt every task once and return the episodes in the order of `tasks`.

    Machine failures end the affected episode with end_reason "infra" and no verdict.
    """
    timings = timings if timings is not None else {}
    attempts: list[_Attempt] = []
    active: list[_Attempt] = []
    finishing: list[Future] = []
    with ThreadPoolExecutor(config.concurrency) as pool, ThreadPoolExecutor(config.verifiers) as verifiers:
        try:
            while active or len(attempts) < len(tasks):
                while len(active) < config.concurrency and len(attempts) < len(tasks):
                    attempt = _Attempt(tasks[len(attempts)], chat, config, pool)
                    attempts.append(attempt)
                    active.append(attempt)

                started = time.monotonic()
                generations = backend.generate([a.context for a in active], [a.turn_limit for a in active])
                generated = time.monotonic()
                list(pool.map(_Attempt.step, active, generations))
                timings["generate"] = timings.get("generate", 0.0) + generated - started
                timings["tools"] = timings.get("tools", 0.0) + time.monotonic() - generated

                finishing += [verifiers.submit(a.verify) for a in active if a.episode.end_reason]
                active = [a for a in active if not a.episode.end_reason]
            started = time.monotonic()
            for future in finishing:
                future.result()
            timings["verify_wait"] = timings.get("verify_wait", 0.0) + time.monotonic() - started
        except BaseException:
            for future in finishing:
                future.cancel()
            for attempt in attempts:
                attempt.close()
            raise
    return [a.episode for a in attempts]
