"""Multi-turn Gym environment and strict XML protocol parser for tool-using agents."""

from __future__ import annotations

import json
import re
import string
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from env.python_sandbox import SandboxResult, python_exec

ALLOWED_TOOLS = frozenset({"wiki_search", "python_exec"})

SYSTEM_PROMPT = """You are a multi-turn reasoning agent solving complex multi-hop questions.
You have at most 5 turns per episode. Always verify facts with tools before answering.

At every turn, output ONLY `<think>...</think>` followed by EITHER `<tool_call>...</tool_call>` OR `<answer>...</answer>`:

<think>
Your concise step-by-step reasoning here.
</think>
<tool_call>
{"name": "wiki_search", "arguments": {"query": "search keywords", "top_k": 3}}
</tool_call>

OR, when ready to give the final answer:

<think>
Your final reasoning here.
</think>
<answer>concise final answer</answer>

Available tools:
1. `wiki_search`: arguments `{"query": str, "top_k": int (optional, 1-10, default 3)}`. Searches the local Wikipedia corpus.
2. `python_exec`: arguments `{"code": str}`. Executes Python code in an isolated sandbox (512MB RAM, 3s timeout, output truncated to 500 chars).

Example:
User: Question: Who designed the Eiffel Tower?
Assistant:
<think>
I need to search for the architect/designer of the Eiffel Tower.
</think>
<tool_call>
{"name": "wiki_search", "arguments": {"query": "Eiffel Tower architect designer", "top_k": 3}}
</tool_call>
User:
<tool_response>
[1] Eiffel Tower
The Eiffel Tower was designed by Gustave Eiffel's engineering company and built for the 1889 World's Fair.
</tool_response>
Assistant:
<think>
The passage confirms Gustave Eiffel's company designed the Eiffel Tower.
</think>
<answer>Gustave Eiffel</answer>

Rules:
- Always emit the exact closing tags `</think>`, `</tool_call>`, and `</answer>`.
- Never output text outside `<think>`, `<tool_call>`, or `<answer>`.
- Never emit `<tool_response>` yourself; tool outputs are provided by the environment.
- Never emit both `<tool_call>` and `<answer>` in the same turn.
- Inside `<answer>...</answer>`, give the shortest possible final answer only (just the name, date, number, entity, or strictly "yes"/"no" for yes/no questions — no full sentences or extra words)."""

_RESPONSE_PATTERN = re.compile(
    r"^\s*<think>(?P<think>.*?)</think>\s*"
    r"(?:<tool_call>(?P<tool_call>.*?)</tool_call>|<answer>(?P<answer>.*?)</answer>)\s*$",
    re.DOTALL,
)

_FORBIDDEN_IN_MODEL_OUTPUT = ("<tool_response>", "</tool_response>")
_PROTOCOL_TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<answer>", "</answer>")


@dataclass
class ParsedAction:
    """Structured result of parsing one agent turn."""

    kind: str  # "tool_call" | "answer" | "invalid"
    think: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)
    answer: str | None = None
    error: str | None = None

    @property
    def is_valid(self) -> bool:
        return self.kind in ("tool_call", "answer")


@dataclass
class StepResult:
    """Return object of MultiTurnAgentEnv.step."""

    observation: str
    reward: float
    done: bool
    info: dict[str, Any]


def format_tool_response(content: str) -> str:
    """Wrap tool output in XML <tool_response> tags."""
    return f"<tool_response>\n{content}\n</tool_response>"


def parse_agent_response(
    text: str,
    allowed_tools: frozenset[str] | set[str] = ALLOWED_TOOLS,
) -> ParsedAction:
    """Strictly parse `<think>...</think>` followed by `<tool_call>` or `<answer>`."""
    if not isinstance(text, str) or not text.strip():
        return ParsedAction(kind="invalid", error="Empty response.")

    for forbidden in _FORBIDDEN_IN_MODEL_OUTPUT:
        if forbidden in text:
            return ParsedAction(kind="invalid", error=f"Model output must not contain {forbidden}.")

    match = _RESPONSE_PATTERN.fullmatch(text)
    if match is None:
        return ParsedAction(
            kind="invalid",
            error="Response must match `<think>...</think>` followed by `<tool_call>...</tool_call>` or `<answer>...</answer>` with no extra text.",
        )

    think_text = match.group("think").strip()
    tool_call_raw = match.group("tool_call")
    answer_raw = match.group("answer")

    # Guard against nested/duplicate protocol tags inside matched bodies.
    if text.count("<think>") != 1 or text.count("</think>") != 1:
        return ParsedAction(kind="invalid", error="Duplicate <think> tags are not allowed.")

    if tool_call_raw is not None:
        if any(tag in think_text or tag in tool_call_raw for tag in _PROTOCOL_TAGS):
            return ParsedAction(kind="invalid", error="Nested protocol tags are not allowed.")
        return _parse_tool_call(think_text, tool_call_raw, allowed_tools)

    answer_text = (answer_raw or "").strip()
    if any(tag in think_text or tag in answer_text for tag in _PROTOCOL_TAGS):
        return ParsedAction(kind="invalid", error="Nested protocol tags are not allowed.")
    if not answer_text:
        return ParsedAction(kind="invalid", error="<answer> body must be non-empty.")

    return ParsedAction(kind="answer", think=think_text, answer=answer_text)


def _parse_tool_call(
    think_text: str,
    tool_call_raw: str,
    allowed_tools: frozenset[str] | set[str],
) -> ParsedAction:
    """Parse and validate JSON payload inside `<tool_call>`."""
    try:
        payload = json.loads(tool_call_raw.strip())
    except json.JSONDecodeError as exc:
        return ParsedAction(kind="invalid", think=think_text, error=f"Invalid JSON in <tool_call>: {exc}")

    if not isinstance(payload, dict):
        return ParsedAction(kind="invalid", think=think_text, error="<tool_call> payload must be a JSON object.")

    if set(payload.keys()) != {"name", "arguments"}:
        return ParsedAction(
            kind="invalid",
            think=think_text,
            error='<tool_call> JSON must have exact keys {"name", "arguments"}.',
        )

    name = payload["name"]
    arguments = payload["arguments"]
    if not isinstance(name, str) or name not in allowed_tools:
        return ParsedAction(
            kind="invalid",
            think=think_text,
            error=f"Unknown tool {name!r}; allowed: {sorted(allowed_tools)}.",
        )
    if not isinstance(arguments, dict):
        return ParsedAction(kind="invalid", think=think_text, error='"arguments" must be a JSON object.')

    if name == "wiki_search":
        unknown = set(arguments.keys()) - {"query", "top_k"}
        if unknown:
            return ParsedAction(kind="invalid", think=think_text, error=f"Unexpected arguments for wiki_search: {sorted(unknown)}")
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return ParsedAction(kind="invalid", think=think_text, error='wiki_search requires non-empty string "query".')
        top_k = arguments.get("top_k", 3)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= 10):
            return ParsedAction(kind="invalid", think=think_text, error='wiki_search "top_k" must be an integer in [1, 10].')
        clean_args = {"query": query.strip(), "top_k": top_k}
    elif name == "python_exec":
        if set(arguments.keys()) != {"code"}:
            return ParsedAction(kind="invalid", think=think_text, error='python_exec requires exact argument {"code": str}.')
        code = arguments.get("code")
        if not isinstance(code, str) or not code.strip():
            return ParsedAction(kind="invalid", think=think_text, error='python_exec requires non-empty string "code".')
        clean_args = {"code": code}
    else:
        clean_args = dict(arguments)

    return ParsedAction(
        kind="tool_call",
        think=think_text,
        tool_name=name,
        tool_args=clean_args,
    )


def normalize_answer(text: str) -> str:
    """Standard HotpotQA/SQuAD answer normalization (lowercase, strip articles & punctuation)."""
    lowered = text.lower()
    no_punc = "".join(ch for ch in lowered if ch not in set(string.punctuation))
    no_articles = re.sub(r"\b(a|an|the)\b", " ", no_punc)
    return " ".join(no_articles.split())


def compute_em(prediction: str, gold_answers: list[str] | str) -> float:
    """Compute Exact Match (1.0 or 0.0) against one or more reference answers."""
    golds = [gold_answers] if isinstance(gold_answers, str) else list(gold_answers)
    norm_pred = normalize_answer(prediction)
    return 1.0 if any(norm_pred == normalize_answer(g) for g in golds) else 0.0


def compute_f1(prediction: str, gold_answers: list[str] | str) -> float:
    """Compute max token-level F1 score against reference answers."""
    golds = [gold_answers] if isinstance(gold_answers, str) else list(gold_answers)
    pred_tokens = normalize_answer(prediction).split()
    best = 0.0
    for gold in golds:
        gold_tokens = normalize_answer(gold).split()
        if not pred_tokens and not gold_tokens:
            best = max(best, 1.0)
            continue
        if not pred_tokens or not gold_tokens:
            continue
        common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
        if common == 0:
            continue
        precision = common / len(pred_tokens)
        recall = common / len(gold_tokens)
        best = max(best, (2 * precision * recall) / (precision + recall))
    return best


class MultiTurnAgentEnv:
    """Multi-turn Gym-style environment supporting `wiki_search` and `python_exec`."""

    def __init__(
        self,
        retriever: Any = None,
        wiki_search_fn: Callable[[str, int], str] | None = None,
        python_exec_fn: Callable[..., SandboxResult | str] | None = None,
        max_turns: int = 5,
        sandbox_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.retriever = retriever
        self._wiki_search_fn = wiki_search_fn
        self._python_exec_fn = python_exec_fn
        self.max_turns = max_turns
        self.sandbox_cfg = dict(sandbox_cfg or {})

        self.turn: int = 0
        self.done: bool = False
        self.question: str = ""
        self.gold_answers: list[str] = []
        self.metadata: dict[str, Any] = {}
        self.messages: list[dict[str, str]] = []
        self.trajectory: list[dict[str, Any]] = []

    def reset(
        self,
        question: str,
        gold_answer: str | None = None,
        answer_aliases: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Reset episode state for a new question and return initial prompt text."""
        self.turn = 0
        self.done = False
        self.question = question
        self.gold_answers = []
        if gold_answer is not None:
            self.gold_answers.append(gold_answer)
        if answer_aliases:
            for alias in answer_aliases:
                if alias and alias not in self.gold_answers:
                    self.gold_answers.append(alias)
        self.metadata = dict(metadata or {})
        self.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}"},
        ]
        self.trajectory = []
        return self.messages[-1]["content"]

    def _run_wiki_search(self, query: str, top_k: int) -> str:
        if self._wiki_search_fn is not None:
            return str(self._wiki_search_fn(query, top_k))
        if self.retriever is None:
            return "Search error: no retriever configured."
        results = self.retriever.search(query, top_k=top_k)
        return self.retriever.format_results(results)

    def _run_python_exec_with_status(self, code: str) -> tuple[str, bool]:
        max_chars = int(self.sandbox_cfg.get("max_output_chars", 500))
        if self._python_exec_fn is not None:
            out = self._python_exec_fn(code)
            if isinstance(out, SandboxResult):
                return out.to_tool_output(max_chars), (not out.success)
            out_str = str(out)[:max_chars]
            return out_str, out_str.startswith("Execution error:")

        res = python_exec(
            code=code,
            timeout_sec=float(self.sandbox_cfg.get("timeout_sec", 3.0)),
            memory_limit_mb=int(self.sandbox_cfg.get("memory_limit_mb", 512)),
            cpu_limit_sec=int(self.sandbox_cfg.get("cpu_limit_sec", 2)),
            max_output_chars=max_chars,
        )
        return res.to_tool_output(max_chars), (not res.success)

    def _run_python_exec(self, code: str) -> str:
        out_str, _ = self._run_python_exec_with_status(code)
        return out_str

    def step(self, agent_output: str) -> StepResult:
        """Advance episode by one model turn."""
        if self.done:
            raise RuntimeError("Episode already finished. Call reset() before step().")

        self.turn += 1
        self.messages.append({"role": "assistant", "content": agent_output})
        parsed = parse_agent_response(agent_output)

        if parsed.kind == "invalid":
            obs = format_tool_response(f"Format error: {parsed.error}")
            self.messages.append({"role": "user", "content": obs})
            truncated = self.turn >= self.max_turns
            self.done = truncated
            info = {
                "turn": self.turn,
                "format_valid": False,
                "action_kind": "invalid",
                "error": parsed.error,
                "exec_error": False,
                "truncated": truncated,
            }
            self.trajectory.append({"turn": self.turn, "parsed": parsed, "observation": obs, "info": info})
            return StepResult(observation=obs, reward=0.0, done=self.done, info=info)

        if parsed.kind == "answer":
            self.done = True
            answer = parsed.answer or ""
            em = compute_em(answer, self.gold_answers) if self.gold_answers else 0.0
            f1 = compute_f1(answer, self.gold_answers) if self.gold_answers else 0.0
            info = {
                "turn": self.turn,
                "format_valid": True,
                "action_kind": "answer",
                "answer": answer,
                "em": em,
                "f1": f1,
                "exec_error": False,
                "truncated": False,
            }
            self.trajectory.append({"turn": self.turn, "parsed": parsed, "observation": "", "info": info})
            return StepResult(observation="", reward=em, done=True, info=info)

        # Tool call
        exec_error = False
        if parsed.tool_name == "wiki_search":
            try:
                tool_out = self._run_wiki_search(parsed.tool_args["query"], parsed.tool_args["top_k"])
            except Exception as exc:
                tool_out = f"Search error: {exc}"
            exec_error = tool_out.startswith("Search error:")
        elif parsed.tool_name == "python_exec":
            tool_out, exec_error = self._run_python_exec_with_status(parsed.tool_args["code"])
        else:
            tool_out = f"Unsupported tool: {parsed.tool_name}"
            exec_error = True

        obs = format_tool_response(tool_out)
        self.messages.append({"role": "user", "content": obs})
        truncated = self.turn >= self.max_turns
        self.done = truncated
        info = {
            "turn": self.turn,
            "format_valid": True,
            "action_kind": "tool_call",
            "tool_name": parsed.tool_name,
            "tool_args": parsed.tool_args,
            "exec_error": exec_error,
            "truncated": truncated,
        }
        self.trajectory.append({"turn": self.turn, "parsed": parsed, "observation": obs, "info": info})
        return StepResult(observation=obs, reward=0.0, done=self.done, info=info)
