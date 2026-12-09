"""Evaluation metrics (normalized EM, HotpotQA/SQuAD F1, tool usage, syntax errors, and reporting)."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any

_PUNCT_SET = set(string.punctuation)
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text: str) -> str:
    """Standard SQuAD/HotpotQA answer normalization (lowercase, strip punctuation & articles)."""
    lowered = str(text).lower()
    no_punc = "".join(ch for ch in lowered if ch not in _PUNCT_SET)
    no_articles = _ARTICLES_RE.sub(" ", no_punc)
    return " ".join(no_articles.split())


def compute_em(prediction: str, gold_answers: list[str] | str) -> float:
    """Compute strict normalized Exact Match (1.0 or 0.0) across gold answer + aliases."""
    golds = [gold_answers] if isinstance(gold_answers, str) else list(gold_answers)
    norm_pred = normalize_answer(prediction)
    return 1.0 if any(norm_pred == normalize_answer(g) for g in golds) else 0.0


def compute_f1(prediction: str, gold_answers: list[str] | str) -> float:
    """Compute max token-level F1 score (SQuAD/HotpotQA standard with yes/no/noanswer guard)."""
    golds = [gold_answers] if isinstance(gold_answers, str) else list(gold_answers)
    norm_pred = normalize_answer(prediction)
    pred_tokens = norm_pred.split()
    best = 0.0
    for gold in golds:
        norm_gold = normalize_answer(gold)
        if norm_pred in {"yes", "no", "noanswer"} and norm_pred != norm_gold:
            continue
        if norm_gold in {"yes", "no", "noanswer"} and norm_pred != norm_gold:
            continue
        gold_tokens = norm_gold.split()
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
        best = max(best, (2.0 * precision * recall) / (precision + recall))
    return best


def _is_tool_call_syntax_error(step: dict[str, Any]) -> bool:
    """Detect whether an invalid turn specifically failed `<tool_call>` syntax/schema."""
    if step.get("action_kind") != "invalid":
        return False
    raw = str(step.get("raw_output", ""))
    err = str(step.get("error", "")).lower()
    if "<tool_call>" in raw or "</tool_call>" in raw:
        return True
    return any(tok in err for tok in ("tool_call", "unknown tool", "wiki_search", "python_exec", "json"))


def summarize_episode(episode: dict[str, Any]) -> dict[str, Any]:
    """Ensure consistent per-episode summary fields derived from trajectory steps."""
    steps = episode.get("steps") or []
    if steps:
        num_turns = len(steps)
        num_wiki_search = sum(
            1 for s in steps if s.get("action_kind") == "tool_call" and s.get("tool_name") == "wiki_search"
        )
        num_python_exec = sum(
            1 for s in steps if s.get("action_kind") == "tool_call" and s.get("tool_name") == "python_exec"
        )
        num_format_errors = sum(1 for s in steps if s.get("action_kind") == "invalid")
        num_tool_call_syntax_errors = sum(1 for s in steps if _is_tool_call_syntax_error(s))
        answered = any(s.get("action_kind") == "answer" for s in steps)
        predicted = next((str(s.get("answer", "")) for s in reversed(steps) if s.get("action_kind") == "answer"), "")
    else:
        num_turns = int(episode.get("num_turns", 0))
        num_wiki_search = int(episode.get("num_wiki_search", 0))
        num_python_exec = int(episode.get("num_python_exec", 0))
        num_format_errors = int(episode.get("num_format_errors", 0))
        num_tool_call_syntax_errors = int(episode.get("num_tool_call_syntax_errors", 0))
        answered = bool(episode.get("answered", False))
        predicted = str(episode.get("predicted_answer", ""))

    golds: list[str] = []
    if episode.get("gold_answer") is not None:
        golds.append(str(episode["gold_answer"]))
    for alias in episode.get("answer_aliases") or []:
        if alias and str(alias) not in golds:
            golds.append(str(alias))

    em = compute_em(predicted, golds) if (answered and golds) else float(episode.get("em", 0.0) if answered else 0.0)
    f1 = compute_f1(predicted, golds) if (answered and golds) else float(episode.get("f1", 0.0) if answered else 0.0)

    out = dict(episode)
    out["predicted_answer"] = predicted
    out["answered"] = answered
    out["em"] = round(em, 6)
    out["f1"] = round(f1, 6)
    out["num_turns"] = num_turns
    out["num_wiki_search"] = num_wiki_search
    out["num_python_exec"] = num_python_exec
    out["num_format_errors"] = num_format_errors
    out["num_tool_call_syntax_errors"] = num_tool_call_syntax_errors
    out["had_format_error"] = num_format_errors > 0
    out["hit_max_turns_without_answer"] = not answered
    return out


def compute_dataset_metrics(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate accuracy, tool usage, syntax error rates, and timeout/truncation rate."""
    n = len(episodes)
    if n == 0:
        return {
            "num_episodes": 0,
            "em": 0.0,
            "f1": 0.0,
            "avg_turns": 0.0,
            "avg_wiki_search": 0.0,
            "avg_python_exec": 0.0,
            "syntax_error_turn_rate": 0.0,
            "syntax_error_episode_rate": 0.0,
            "tool_call_error_rate": 0.0,
            "max_turns_no_answer_rate": 0.0,
        }

    summarized = [summarize_episode(ep) for ep in episodes]
    total_turns = sum(ep["num_turns"] for ep in summarized)
    total_wiki = sum(ep["num_wiki_search"] for ep in summarized)
    total_python = sum(ep["num_python_exec"] for ep in summarized)
    total_fmt_errs = sum(ep["num_format_errors"] for ep in summarized)
    total_tc_errs = sum(ep["num_tool_call_syntax_errors"] for ep in summarized)
    total_tc_attempts = total_wiki + total_python + total_tc_errs

    return {
        "num_episodes": n,
        "em": round(sum(ep["em"] for ep in summarized) / n, 4),
        "f1": round(sum(ep["f1"] for ep in summarized) / n, 4),
        "avg_turns": round(total_turns / n, 4),
        "avg_wiki_search": round(total_wiki / n, 4),
        "avg_python_exec": round(total_python / n, 4),
        "syntax_error_turn_rate": round(total_fmt_errs / max(total_turns, 1), 4),
        "syntax_error_episode_rate": round(sum(1 for ep in summarized if ep["had_format_error"]) / n, 4),
        "tool_call_error_rate": round(total_tc_errs / max(total_tc_attempts, 1), 4),
        "max_turns_no_answer_rate": round(
            sum(1 for ep in summarized if ep["hit_max_turns_without_answer"]) / n, 4
        ),
    }


def compute_metrics_by_source(episodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute metrics overall and broken down by dataset source (`hotpotqa`, `musique`)."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for ep in episodes:
        src = str(ep.get("source") or "unknown").lower()
        grouped.setdefault(src, []).append(ep)

    results: dict[str, dict[str, Any]] = {"overall": compute_dataset_metrics(episodes)}
    for src in ("hotpotqa", "musique"):
        if src in grouped:
            results[src] = compute_dataset_metrics(grouped[src])
    for src, eps in sorted(grouped.items()):
        if src not in results:
            results[src] = compute_dataset_metrics(eps)
    return results


def format_metrics_table(metrics_by_group: dict[str, dict[str, Any]], title: str = "") -> str:
    """Render a clean Markdown summary table from `compute_metrics_by_source` output."""
    lines: list[str] = []
    if title:
        lines.append(f"### {title}")
    lines.append(
        "| Split / Source | N | EM | F1 | Avg `wiki_search` | Avg `python_exec` | Syntax Err (Turns) | Tool-Call Err | Max-Turns No-Ans |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in metrics_by_group.items():
        lines.append(
            f"| {name} | {m['num_episodes']} | {m['em']:.4f} | {m['f1']:.4f} | "
            f"{m['avg_wiki_search']:.2f} | {m['avg_python_exec']:.2f} | "
            f"{m['syntax_error_turn_rate'] * 100:.2f}% | {m['tool_call_error_rate'] * 100:.2f}% | "
            f"{m['max_turns_no_answer_rate'] * 100:.2f}% |"
        )
    return "\n".join(lines)


def select_sample_trajectories(
    episodes: list[dict[str, Any]],
    num_success: int = 1,
    num_fail: int = 2,
) -> list[dict[str, Any]]:
    """Deterministically pick representative successful and failed trajectories for inspection."""
    summarized = [summarize_episode(ep) for ep in episodes]
    successes = [ep for ep in summarized if ep["em"] >= 1.0]
    failures = [ep for ep in summarized if ep["em"] < 1.0]

    # Prefer multi-turn successes that used at least one tool call
    successes.sort(key=lambda ep: (-(ep["num_wiki_search"] + ep["num_python_exec"]), ep["num_turns"]))
    selected_success = successes[:num_success]

    # Prefer diverse failure modes: 1 wrong-answer despite answering, 1 max-turns/syntax failure
    wrong_answered = [ep for ep in failures if ep["answered"] and not ep["had_format_error"]]
    no_answer_or_syntax = [ep for ep in failures if not ep["answered"] or ep["had_format_error"]]

    selected_fail: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for pool in (wrong_answered, no_answer_or_syntax, failures):
        for ep in pool:
            if len(selected_fail) >= num_fail:
                break
            qid = str(ep.get("question_id", id(ep)))
            if qid not in seen_ids:
                seen_ids.add(qid)
                selected_fail.append(ep)
            if pool is wrong_answered or pool is no_answer_or_syntax:
                break

    return selected_success + selected_fail
