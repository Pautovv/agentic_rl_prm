"""Stage 5: Two-phase Best-of-N test-time scaling (vLLM generation -> PRM scoring & aggregation)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

# Must be set before importing torch or vllm on Colab
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("USE_JAX", "0")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from env.gym_env import MultiTurnAgentEnv
from env.retriever import HybridRetriever
from eval.metrics import (
    compute_em,
    compute_f1,
    compute_metrics_by_source,
    normalize_answer,
    summarize_episode,
)
from eval.run_eval import resolve_lora_path
from inference.common import (
    AGGREGATION_METHODS,
    append_jsonl_records,
    compute_all_aggregations,
    default_plain_prompt_formatter,
    load_jsonl_records_by_qid,
    lora_ckpt_tag,
    release_vllm_engine,
    resolve_stage5_output_dir,
    select_eval_subset,
)
from prm.model import SUPPORTED_AGGREGATIONS, load_prm_checkpoint, score_steps
from rl.rollout_engine import VLLMRolloutEngine, _call_generate_fn
from utils.config import load_config, load_env_file, resolve_artifacts_dir
from utils.io import read_jsonl, write_json_atomic, write_jsonl_atomic

METHOD_DISPLAY_NAMES: dict[str, str] = {
    "single_sample_avg": "Single-sample (avg)",
    "majority_voting": "Majority Voting @ N",
    "prm_bon_min": "PRM Best-of-N (min)",
    "prm_bon_mean": "PRM Best-of-N (mean)",
    "prm_bon_product": "PRM Best-of-N (product)",
    "prm_bon_last": "PRM Best-of-N (last)",
    "oracle_pass_at_n": "Oracle Pass@N",
}


def generate_best_of_n_candidates(
    questions: Sequence[dict[str, Any]],
    *,
    env_factory: Callable[[], MultiTurnAgentEnv],
    generate_fn: Callable[..., list[str]],
    prompt_formatter: Callable[[list[dict[str, str]]], str] | None = None,
    n_samples: int = 4,
    max_turns: int = 5,
    batch_size: int = 16,
    output_jsonl: str | Path | None = None,
    resume: bool = True,
    split_name: str = "test",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Phase 1: Generate N independent multi-turn trajectories per question and save incrementally."""
    n = max(1, int(n_samples))
    fmt = prompt_formatter or default_plain_prompt_formatter
    out_path = Path(output_jsonl) if output_jsonl is not None else None

    if not resume and out_path is not None and out_path.exists():
        out_path.unlink()

    completed_map = load_jsonl_records_by_qid(out_path) if (resume and out_path is not None) else {}
    pending_pairs: list[tuple[int, dict[str, Any]]] = []
    for q_idx, item in enumerate(questions):
        qid = str(item.get("id", q_idx))
        existing = completed_map.get(qid)
        if existing is not None and len(existing.get("candidates") or []) >= n:
            continue
        pending_pairs.append((q_idx, dict(item)))

    if completed_map:
        done_cnt = len(questions) - len(pending_pairs)
        print(f"[Best-of-N Phase 1] Resume: {done_cnt}/{len(questions)} completed in {out_path}; {len(pending_pairs)} remaining.")

    chunk_cap = max(1, int(batch_size))
    for start in range(0, len(pending_pairs), chunk_cap):
        t0 = time.perf_counter()
        chunk = pending_pairs[start : start + chunk_cap]

        envs: list[MultiTurnAgentEnv] = []
        step_logs: list[list[dict[str, Any]]] = []
        meta_refs: list[tuple[int, int, int]] = []  # (local_q_idx, global_q_idx, sample_idx)

        for local_idx, (global_q_idx, item) in enumerate(chunk):
            for sample_idx in range(n):
                env = env_factory()
                env.reset(
                    question=item["question"],
                    gold_answer=item.get("answer"),
                    answer_aliases=item.get("answer_aliases"),
                    metadata={"id": item.get("id"), "source": item.get("source"), "sample_idx": sample_idx},
                )
                envs.append(env)
                step_logs.append([])
                meta_refs.append((local_idx, global_q_idx, sample_idx))

        for turn_idx in range(int(max_turns)):
            active = [i for i, env in enumerate(envs) if not env.done]
            if not active:
                break
            prompts = [fmt(envs[i].messages) for i in active]
            seeds = [
                int(seed + meta_refs[i][1] * 100_000 + meta_refs[i][2] * 1_000 + turn_idx * 17)
                for i in active
            ]
            raw_outputs = _call_generate_fn(generate_fn, prompts, seeds)
            if len(raw_outputs) != len(active):
                raise RuntimeError(
                    f"generate_fn returned {len(raw_outputs)} outputs for {len(active)} prompts."
                )
            for idx, raw_out in zip(active, raw_outputs):
                step_res = envs[idx].step(raw_out)
                step_logs[idx].append(
                    {
                        "turn": step_res.info.get("turn"),
                        "raw_output": raw_out,
                        "action_kind": step_res.info.get("action_kind"),
                        "tool_name": step_res.info.get("tool_name"),
                        "tool_args": step_res.info.get("tool_args"),
                        "answer": step_res.info.get("answer"),
                        "error": step_res.info.get("error"),
                        "exec_error": bool(step_res.info.get("exec_error", False)),
                        "format_valid": bool(step_res.info.get("format_valid", False)),
                        "observation": step_res.observation,
                    }
                )

        per_q_candidates: list[list[dict[str, Any]]] = [[] for _ in chunk]
        for (local_idx, _global_q_idx, sample_idx), env, steps in zip(meta_refs, envs, step_logs):
            item = chunk[local_idx][1]
            cand_raw = {
                "question_id": str(item.get("id", "")),
                "source": str(item.get("source", "unknown")),
                "split": split_name,
                "sample_idx": int(sample_idx),
                "question": str(item["question"]),
                "gold_answer": str(item.get("answer", "")),
                "answer_aliases": [str(a) for a in (item.get("answer_aliases") or [])],
                "messages": [dict(m) for m in env.messages],
                "steps": steps,
            }
            per_q_candidates[local_idx].append(summarize_episode(cand_raw))

        chunk_records: list[dict[str, Any]] = []
        for (_global_q_idx, item), cands in zip(chunk, per_q_candidates):
            qid = str(item.get("id", ""))
            rec = {
                "question_id": qid,
                "source": str(item.get("source", "unknown")),
                "split": split_name,
                "question": str(item["question"]),
                "gold_answer": str(item.get("answer", "")),
                "answer_aliases": [str(a) for a in (item.get("answer_aliases") or [])],
                "gold_titles": list(item.get("gold_titles") or []),
                "n_samples": n,
                "candidates": cands,
            }
            chunk_records.append(rec)
            completed_map[qid] = rec

        if out_path is not None:
            append_jsonl_records(out_path, chunk_records)

        dt = time.perf_counter() - t0
        done_new = min(start + len(chunk), len(pending_pairs))
        print(
            f"[Best-of-N Phase 1] Progress {done_new}/{len(pending_pairs)} new questions "
            f"(N={n}, {len(envs)} trajectories, {dt:.1f}s)"
        )

    ordered: list[dict[str, Any]] = []
    for q_idx, q in enumerate(questions):
        qid = str(q.get("id", q_idx))
        if qid in completed_map:
            rec = copy.deepcopy(completed_map[qid])
            rec["candidates"] = list((rec.get("candidates") or [])[:n])
            rec["n_samples"] = len(rec["candidates"])
            ordered.append(rec)
    return ordered


def _record_gold_answers(record: dict[str, Any]) -> list[str]:
    golds: list[str] = []
    if record.get("gold_answer") is not None:
        golds.append(str(record["gold_answer"]))
    for alias in record.get("answer_aliases") or []:
        if alias and str(alias) not in golds:
            golds.append(str(alias))
    return golds


def _candidate_to_episode(
    record: dict[str, Any],
    cand: dict[str, Any],
    *,
    mode: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ep = summarize_episode(
        {
            **cand,
            "question_id": str(record.get("question_id", cand.get("question_id", ""))),
            "source": str(record.get("source", cand.get("source", "unknown"))),
            "split": str(record.get("split", cand.get("split", "test"))),
            "question": str(record.get("question", cand.get("question", ""))),
            "gold_answer": str(record.get("gold_answer", cand.get("gold_answer", ""))),
            "answer_aliases": list(record.get("answer_aliases") or cand.get("answer_aliases") or []),
            "mode": mode,
        }
    )
    if extra:
        ep.update(extra)
    return ep


def select_majority_vote_candidate(record: dict[str, Any]) -> dict[str, Any]:
    """Select the majority-voted normalized answer across candidates (self-consistency)."""
    candidates = list(record.get("candidates") or [])
    if not candidates:
        return summarize_episode(
            {
                "question_id": str(record.get("question_id", "")),
                "source": str(record.get("source", "unknown")),
                "question": str(record.get("question", "")),
                "gold_answer": str(record.get("gold_answer", "")),
                "answer_aliases": list(record.get("answer_aliases") or []),
                "mode": "majority_voting",
                "answered": False,
                "predicted_answer": "",
                "num_samples": 0,
                "vote_counts": {},
            }
        )

    answered_cands: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    first_raw_for_norm: dict[str, str] = {}
    first_cand_for_norm: dict[str, dict[str, Any]] = {}

    for cand in candidates:
        summ = summarize_episode(cand)
        if not summ.get("answered"):
            continue
        ans = str(summ.get("predicted_answer", "")).strip()
        norm = normalize_answer(ans)
        if not norm:
            continue
        answered_cands.append(summ)
        counts[norm] += 1
        first_raw_for_norm.setdefault(norm, ans)
        first_cand_for_norm.setdefault(norm, summ)

    if not answered_cands:
        base_cand = summarize_episode(candidates[0])
        return _candidate_to_episode(
            record,
            base_cand,
            mode="majority_voting",
            extra={
                "answered": False,
                "predicted_answer": "",
                "em": 0.0,
                "f1": 0.0,
                "num_samples": len(candidates),
                "vote_counts": {},
            },
        )

    winning_norm, _ = counts.most_common(1)[0]
    winning_ans = first_raw_for_norm[winning_norm]
    base_cand = first_cand_for_norm[winning_norm]
    golds = _record_gold_answers(record)
    ep = _candidate_to_episode(
        record,
        base_cand,
        mode="majority_voting",
        extra={
            "predicted_answer": winning_ans,
            "answered": True,
            "em": round(compute_em(winning_ans, golds), 6) if golds else float(base_cand.get("em", 0.0)),
            "f1": round(compute_f1(winning_ans, golds), 6) if golds else float(base_cand.get("f1", 0.0)),
            "num_samples": len(candidates),
            "vote_counts": dict(counts),
        },
    )
    return ep


def select_prm_best_candidate(record: dict[str, Any], aggregation: str = "min") -> dict[str, Any]:
    """Select the candidate maximizing PRM score under the given aggregation (`min`/`mean`/`product`/`last`)."""
    if aggregation not in SUPPORTED_AGGREGATIONS:
        raise ValueError(f"Unsupported aggregation {aggregation!r}; expected one of {SUPPORTED_AGGREGATIONS}.")
    candidates = list(record.get("candidates") or [])
    if not candidates:
        return summarize_episode(
            {
                "question_id": str(record.get("question_id", "")),
                "source": str(record.get("source", "unknown")),
                "question": str(record.get("question", "")),
                "gold_answer": str(record.get("gold_answer", "")),
                "answer_aliases": list(record.get("answer_aliases") or []),
                "mode": f"prm_bon_{aggregation}",
                "answered": False,
                "predicted_answer": "",
            }
        )

    best_idx, best_cand = max(
        enumerate(candidates),
        key=lambda pair: (
            float((pair[1].get("prm_scores") or {}).get(aggregation, 0.0)),
            1 if pair[1].get("answered") else 0,
            -int(pair[1].get("sample_idx", pair[0])),
        ),
    )
    scores = dict(best_cand.get("prm_scores") or {})
    return _candidate_to_episode(
        record,
        best_cand,
        mode=f"prm_bon_{aggregation}",
        extra={
            "selected_sample_idx": int(best_cand.get("sample_idx", best_idx)),
            "selected_prm_score": float(scores.get(aggregation, 0.0)),
            "selected_step_scores": list(best_cand.get("prm_step_scores") or []),
            "selected_prm_scores": scores,
        },
    )


def select_oracle_candidate(record: dict[str, Any]) -> dict[str, Any]:
    """Select the highest-EM/F1 candidate (Oracle Pass@N upper bound)."""
    candidates = list(record.get("candidates") or [])
    if not candidates:
        return summarize_episode(
            {
                "question_id": str(record.get("question_id", "")),
                "source": str(record.get("source", "unknown")),
                "question": str(record.get("question", "")),
                "gold_answer": str(record.get("gold_answer", "")),
                "answer_aliases": list(record.get("answer_aliases") or []),
                "mode": "oracle_pass_at_n",
                "answered": False,
                "predicted_answer": "",
            }
        )

    summarized = [summarize_episode(c) for c in candidates]
    best_idx, best_cand = max(
        enumerate(summarized),
        key=lambda pair: (
            float(pair[1].get("em", 0.0)),
            float(pair[1].get("f1", 0.0)),
            1 if pair[1].get("answered") else 0,
            -int(pair[1].get("sample_idx", pair[0])),
        ),
    )
    return _candidate_to_episode(
        record,
        best_cand,
        mode="oracle_pass_at_n",
        extra={"selected_sample_idx": int(best_cand.get("sample_idx", best_idx))},
    )


def _compute_single_sample_group_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n_q = len(records)
    if n_q == 0:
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

    q_em: list[float] = []
    q_f1: list[float] = []
    q_turns: list[float] = []
    q_wiki: list[float] = []
    q_py: list[float] = []
    q_fmt_ep: list[float] = []
    q_no_ans: list[float] = []
    total_turns = 0
    total_fmt_errs = 0
    total_tc_errs = 0
    total_tc_attempts = 0

    for rec in records:
        cands = [summarize_episode(c) for c in (rec.get("candidates") or [])]
        if not cands:
            q_em.append(0.0)
            q_f1.append(0.0)
            q_turns.append(0.0)
            q_wiki.append(0.0)
            q_py.append(0.0)
            q_fmt_ep.append(0.0)
            q_no_ans.append(1.0)
            continue

        m = float(len(cands))
        q_em.append(sum(float(c["em"]) for c in cands) / m)
        q_f1.append(sum(float(c["f1"]) for c in cands) / m)
        q_turns.append(sum(float(c["num_turns"]) for c in cands) / m)
        q_wiki.append(sum(float(c["num_wiki_search"]) for c in cands) / m)
        q_py.append(sum(float(c["num_python_exec"]) for c in cands) / m)
        q_fmt_ep.append(sum(1.0 if c["had_format_error"] else 0.0 for c in cands) / m)
        q_no_ans.append(sum(1.0 if c["hit_max_turns_without_answer"] else 0.0 for c in cands) / m)

        for c in cands:
            total_turns += int(c["num_turns"])
            total_fmt_errs += int(c["num_format_errors"])
            tc_err = int(c["num_tool_call_syntax_errors"])
            total_tc_errs += tc_err
            total_tc_attempts += int(c["num_wiki_search"]) + int(c["num_python_exec"]) + tc_err

    return {
        "num_episodes": n_q,
        "em": round(sum(q_em) / n_q, 4),
        "f1": round(sum(q_f1) / n_q, 4),
        "avg_turns": round(sum(q_turns) / n_q, 4),
        "avg_wiki_search": round(sum(q_wiki) / n_q, 4),
        "avg_python_exec": round(sum(q_py) / n_q, 4),
        "syntax_error_turn_rate": round(total_fmt_errs / max(total_turns, 1), 4),
        "syntax_error_episode_rate": round(sum(q_fmt_ep) / n_q, 4),
        "tool_call_error_rate": round(total_tc_errs / max(total_tc_attempts, 1), 4),
        "max_turns_no_answer_rate": round(sum(q_no_ans) / n_q, 4),
    }


def compute_single_sample_avg_metrics(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute Single-sample (avg across N candidates) metrics overall and by source."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        src = str(rec.get("source") or "unknown").lower()
        grouped[src].append(rec)

    results: dict[str, dict[str, Any]] = {"overall": _compute_single_sample_group_metrics(records)}
    for src in ("hotpotqa", "musique"):
        if src in grouped:
            results[src] = _compute_single_sample_group_metrics(grouped[src])
    for src in sorted(grouped):
        if src not in results:
            results[src] = _compute_single_sample_group_metrics(grouped[src])
    return results


def score_candidates_with_prm(
    records: Sequence[dict[str, Any]],
    *,
    prm_model: Any | None = None,
    prm_tokenizer: Any | None = None,
    score_fn: Callable[[Sequence[Sequence[dict[str, str]]]], list[dict[str, Any]]] | None = None,
    max_seq_len: int = 2560,
    batch_size: int = 8,
    device: str | None = None,
    only_missing: bool = False,
) -> list[dict[str, Any]]:
    """Phase 2a: Score all candidate trajectories with the PRM and attach all aggregations."""
    if score_fn is None and (prm_model is None or prm_tokenizer is None):
        raise ValueError("Provide either (prm_model, prm_tokenizer) or a custom score_fn.")

    scored_records = copy.deepcopy(list(records))
    to_score_refs: list[tuple[int, int]] = []
    to_score_messages: list[list[dict[str, str]]] = []

    for r_idx, rec in enumerate(scored_records):
        for c_idx, cand in enumerate(rec.get("candidates") or []):
            if only_missing and "prm_scores" in cand and "prm_step_scores" in cand:
                continue
            msgs = cand.get("messages") or []
            if len(msgs) >= 2:
                to_score_refs.append((r_idx, c_idx))
                to_score_messages.append(msgs)
            else:
                cand["prm_step_scores"] = []
                cand["prm_step_logits"] = []
                cand["prm_scores"] = compute_all_aggregations([])

    if to_score_messages:
        t0 = time.perf_counter()
        if score_fn is not None:
            raw_scores = score_fn(to_score_messages)
        else:
            raw_scores = score_steps(
                prm_model,
                prm_tokenizer,
                to_score_messages,
                max_seq_len=max_seq_len,
                batch_size=batch_size,
                device=device,
                aggregation="min",
            )
        if len(raw_scores) != len(to_score_refs):
            raise RuntimeError(
                f"PRM scorer returned {len(raw_scores)} items for {len(to_score_refs)} trajectories."
            )
        for (r_idx, c_idx), score_res in zip(to_score_refs, raw_scores):
            step_scores = [round(float(s), 6) for s in (score_res.get("step_scores") or [])]
            step_logits = [round(float(l), 6) for l in (score_res.get("step_logits") or [])]
            cand = scored_records[r_idx]["candidates"][c_idx]
            cand["prm_step_scores"] = step_scores
            cand["prm_step_logits"] = step_logits
            cand["prm_scores"] = compute_all_aggregations(step_scores)
        dt = time.perf_counter() - t0
        print(f"[Best-of-N Phase 2] Scored {len(to_score_messages)} candidate trajectories in {dt:.1f}s.")

    return scored_records


def evaluate_best_of_n_records(scored_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Phase 2b: Compute EM/F1 metrics for Single-sample, Majority Voting, PRM BoN (4 aggs), and Oracle."""
    majority_eps = [select_majority_vote_candidate(rec) for rec in scored_records]
    prm_eps_by_agg = {
        agg: [select_prm_best_candidate(rec, aggregation=agg) for rec in scored_records]
        for agg in AGGREGATION_METHODS
    }
    oracle_eps = [select_oracle_candidate(rec) for rec in scored_records]

    methods_metrics: dict[str, dict[str, dict[str, Any]]] = {
        "single_sample_avg": compute_single_sample_avg_metrics(scored_records),
        "majority_voting": compute_metrics_by_source(majority_eps),
    }
    for agg in AGGREGATION_METHODS:
        methods_metrics[f"prm_bon_{agg}"] = compute_metrics_by_source(prm_eps_by_agg[agg])
    methods_metrics["oracle_pass_at_n"] = compute_metrics_by_source(oracle_eps)

    selected_episodes = {
        "majority_voting": majority_eps,
        **{f"prm_bon_{agg}": prm_eps_by_agg[agg] for agg in AGGREGATION_METHODS},
        "oracle_pass_at_n": oracle_eps,
    }
    return {
        "methods": methods_metrics,
        "selected_episodes": selected_episodes,
    }


def format_best_of_n_table(
    methods_metrics: dict[str, dict[str, dict[str, Any]]],
    n_samples: int,
    title: str = "",
) -> str:
    """Render a unified Markdown comparison table across all Stage 5 Best-of-N methods."""
    lines: list[str] = []
    if title:
        lines.append(f"### {title}")
    lines.append(
        "| Method | N | Overall EM | Overall F1 | HotpotQA EM | HotpotQA F1 | MuSiQue EM | MuSiQue F1 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

    ordered_keys = [
        "single_sample_avg",
        "majority_voting",
        "prm_bon_min",
        "prm_bon_mean",
        "prm_bon_product",
        "prm_bon_last",
        "oracle_pass_at_n",
    ]
    for key in ordered_keys:
        if key not in methods_metrics:
            continue
        grp = methods_metrics[key]
        overall = grp.get("overall", {})
        hp = grp.get("hotpotqa", {})
        mq = grp.get("musique", {})
        label = METHOD_DISPLAY_NAMES.get(key, key)
        if key == "majority_voting":
            label = f"Majority Voting @{n_samples}"
        elif key == "oracle_pass_at_n":
            label = f"Oracle Pass@{n_samples}"
        lines.append(
            f"| {label} | {overall.get('num_episodes', 0)} | "
            f"{overall.get('em', 0.0):.4f} | {overall.get('f1', 0.0):.4f} | "
            f"{hp.get('em', 0.0):.4f} | {hp.get('f1', 0.0):.4f} | "
            f"{mq.get('em', 0.0):.4f} | {mq.get('f1', 0.0):.4f} |"
        )
    return "\n".join(lines)


def _log_best_of_n_to_wandb(
    methods_metrics: dict[str, dict[str, dict[str, Any]]],
    *,
    split: str,
    model_name: str,
    lora_path: str | None,
    prm_path: str,
    n_samples: int,
    temperature: float,
    max_turns: int,
    project: str = "agentic-rl-prm",
) -> str | None:
    """Log Best-of-N comparison table and metrics to Weights & Biases."""
    try:
        import wandb
    except ImportError:
        print("[W&B] wandb not installed; skipping W&B logging.")
        return None

    api_key = os.environ.get("WANDB_API_KEY")
    project_name = os.environ.get("WANDB_PROJECT", project)
    ckpt_tag = lora_ckpt_tag(lora_path)
    try:
        if api_key:
            wandb.login(key=api_key, relogin=False)
        run = wandb.init(
            project=project_name,
            name=f"stage5_bon{n_samples}_{ckpt_tag}_{split}",
            config={
                "stage": "stage5_best_of_n",
                "split": split,
                "model": model_name,
                "lora_path": lora_path,
                "prm_path": prm_path,
                "n_samples": n_samples,
                "temperature": temperature,
                "max_turns": max_turns,
            },
            reinit=True,
        )
        flat: dict[str, Any] = {}
        table = wandb.Table(
            columns=[
                "method",
                "num_questions",
                "overall_em",
                "overall_f1",
                "hotpotqa_em",
                "hotpotqa_f1",
                "musique_em",
                "musique_f1",
            ]
        )
        for method_key, by_source in methods_metrics.items():
            for source_name, m in by_source.items():
                flat[f"{split}/{method_key}/{source_name}/em"] = m.get("em", 0.0)
                flat[f"{split}/{method_key}/{source_name}/f1"] = m.get("f1", 0.0)
            ov = by_source.get("overall", {})
            hp = by_source.get("hotpotqa", {})
            mq = by_source.get("musique", {})
            table.add_data(
                METHOD_DISPLAY_NAMES.get(method_key, method_key),
                ov.get("num_episodes", 0),
                ov.get("em", 0.0),
                ov.get("f1", 0.0),
                hp.get("em", 0.0),
                hp.get("f1", 0.0),
                mq.get("em", 0.0),
                mq.get("f1", 0.0),
            )
        wandb.log({**flat, f"{split}/best_of_n_comparison": table})
        run_url = getattr(run, "url", None)
        run.finish()
        return str(run_url) if run_url else None
    except Exception as exc:
        print(f"[W&B] Warning: logging failed ({exc}); continuing.")
        return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 5: Two-phase Best-of-N scaling with PRM.")
    parser.add_argument("--config", type=str, default="configs/beam_search.yaml")
    parser.add_argument("--env-config", type=str, default="configs/env.yaml")
    parser.add_argument("--split", type=str, default=None, choices=["train", "val", "test"])
    parser.add_argument("--model", type=str, default=None, help="Override policy base model.")
    parser.add_argument("--lora-path", type=str, default=None, help="Override policy LoRA checkpoint.")
    parser.add_argument("--prm-path", type=str, default=None, help="Override trained PRM checkpoint dir.")
    parser.add_argument("--n-samples", "-n", type=int, default=None, help="Number of candidates per question.")
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None, help="Questions per generation batch.")
    parser.add_argument("--prm-batch-size", type=int, default=None, help="Trajectories per PRM scoring batch.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--score-agg", type=str, default=None, choices=list(SUPPORTED_AGGREGATIONS))
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on evaluation questions.")
    parser.add_argument("--no-stratify", action="store_true", help="Take first --limit questions without source stratification.")
    parser.add_argument("--candidates-jsonl", type=str, default=None, help="Override Phase 1 raw candidates JSONL path.")
    parser.add_argument("--output", type=str, default=None, help="Override Phase 2 scored JSONL path.")
    parser.add_argument("--skip-generation", action="store_true", help="Skip Phase 1 and score existing candidates JSONL.")
    parser.add_argument(
        "--skip-scoring",
        action="store_true",
        help="Run Phase 1 generation only and exit after saving candidates JSONL so Phase 2 can run in a clean process with --skip-generation.",
    )
    parser.add_argument("--resume", action="store_true", help="Force resume from existing candidates JSONL.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing candidates JSONL and regenerate.")
    parser.add_argument("--smoke-test", action="store_true", help="Quick smoke test (defaults to --limit 10, disables W&B).")
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging.")
    parser.add_argument("--seed", type=int, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    load_env_file()

    cfg = load_config(args.config)
    env_cfg = load_config(args.env_config)
    policy_cfg = cfg.get("policy", {})
    prm_cfg = cfg.get("prm", {})
    bon_cfg = cfg.get("best_of_n", {})
    eval_cfg = cfg.get("eval", {})

    split_name = str(args.split or eval_cfg.get("split", "test"))
    base_model = str(args.model or policy_cfg.get("base_model", "Qwen/Qwen2.5-3B-Instruct"))
    raw_lora = args.lora_path if args.lora_path is not None else policy_cfg.get("lora_path")
    lora_path = resolve_lora_path(raw_lora)
    ckpt_tag = lora_ckpt_tag(lora_path)
    prm_path = str(args.prm_path or prm_cfg.get("model_path", "/content/drive/MyDrive/agentic_rl_prm/checkpoints/prm/best"))

    n_samples = int(args.n_samples or bon_cfg.get("n_samples", 4))
    max_turns = int(args.max_turns or bon_cfg.get("max_turns", 5))
    max_seq_len = int(args.max_seq_len or bon_cfg.get("max_seq_len", policy_cfg.get("max_seq_len", 2560)))
    max_new_tokens = int(args.max_tokens or policy_cfg.get("max_new_tokens_per_turn", 512))
    temperature = float(args.temperature if args.temperature is not None else policy_cfg.get("temperature", 0.7))
    top_p = float(args.top_p if args.top_p is not None else policy_cfg.get("top_p", 0.9))
    batch_size = int(args.batch_size or bon_cfg.get("batch_size", 16))
    prm_batch_size = int(args.prm_batch_size or prm_cfg.get("batch_size", 8))
    gpu_mem_util = float(
        args.gpu_memory_utilization
        if args.gpu_memory_utilization is not None
        else policy_cfg.get("best_of_n_gpu_memory_utilization", 0.75)
    )
    enforce_eager = bool(policy_cfg.get("enforce_eager", True))
    max_lora_rank = int(policy_cfg.get("max_lora_rank", 64))
    max_num_seqs = int(policy_cfg.get("vllm_max_num_seqs", 64))
    seed = int(args.seed if args.seed is not None else bon_cfg.get("seed", 42))
    primary_agg = str(args.score_agg or prm_cfg.get("score_agg", "min"))
    torch_dtype = str(prm_cfg.get("torch_dtype", "bfloat16"))
    attn_impl = str(prm_cfg.get("attn_implementation", "sdpa"))

    limit = args.limit if args.limit is not None else (10 if args.smoke_test else None)
    use_resume = (not args.no_resume) and (bool(eval_cfg.get("resume", True)) or args.resume)

    artifacts_dir = resolve_artifacts_dir(env_cfg)
    splits_dir = artifacts_dir / "splits"
    split_path = splits_dir / f"{split_name}.jsonl"
    all_questions = read_jsonl(split_path)
    questions = select_eval_subset(all_questions, limit, stratified=not args.no_stratify)

    out_dir = resolve_stage5_output_dir(cfg)
    prefix = f"best_of_{n_samples}_{ckpt_tag}_{split_name}" + ("_smoke" if args.smoke_test else "")
    candidates_jsonl = Path(args.candidates_jsonl) if args.candidates_jsonl else (out_dir / f"{prefix}_candidates.jsonl")
    scored_jsonl = Path(args.output) if args.output else (out_dir / f"{prefix}_scored.jsonl")
    summary_path = scored_jsonl.with_name(f"{prefix}_summary.json")

    print(
        f"[Best-of-N Init] split={split_name} | questions={len(questions)}/{len(all_questions)} | "
        f"N={n_samples} | model={base_model} | lora={lora_path} | prm={prm_path} | "
        f"max_seq_len={max_seq_len} | enforce_eager={enforce_eager} | vllm_mem={gpu_mem_util}"
    )

    # Check whether Phase 1 actually has pending questions before initializing vLLM & retriever
    completed_before = load_jsonl_records_by_qid(candidates_jsonl) if use_resume else {}
    pending_count = sum(
        1
        for idx, q in enumerate(questions)
        if len((completed_before.get(str(q.get("id", idx))) or {}).get("candidates") or []) < n_samples
    )

    if args.skip_generation or pending_count == 0:
        if pending_count == 0:
            print(f"[Best-of-N Phase 1] All {len(questions)} questions already present in {candidates_jsonl}; skipping vLLM.")
        else:
            print(f"[Best-of-N Phase 1] --skip-generation set; loading existing candidates from {candidates_jsonl}.")
        raw_records = generate_best_of_n_candidates(
            questions,
            env_factory=lambda: MultiTurnAgentEnv(max_turns=max_turns),
            generate_fn=lambda prompts, seeds=None: [],
            n_samples=n_samples,
            max_turns=max_turns,
            batch_size=batch_size,
            output_jsonl=candidates_jsonl,
            resume=True,
            split_name=split_name,
            seed=seed,
        )
    else:
        retriever = HybridRetriever.from_config(env_cfg, index_dir=artifacts_dir)
        sandbox_cfg = env_cfg.get("sandbox", {})
        engine: VLLMRolloutEngine | None = None

        def env_factory() -> MultiTurnAgentEnv:
            return MultiTurnAgentEnv(retriever=retriever, max_turns=max_turns, sandbox_cfg=sandbox_cfg)

        try:
            engine = VLLMRolloutEngine(
                model_name=base_model,
                max_model_len=max_seq_len,
                gpu_memory_utilization=gpu_mem_util,
                max_new_tokens=max_new_tokens,
                enable_sleep_mode=False,
                enable_lora=bool(lora_path),
                max_lora_rank=max_lora_rank,
                enforce_eager=enforce_eager,
                max_num_seqs=max(max_num_seqs, batch_size * n_samples),
                lora_path=lora_path,
                seed=seed,
            )
            raw_records = generate_best_of_n_candidates(
                questions,
                env_factory=env_factory,
                generate_fn=lambda prompts, seeds: engine.generate_batch(
                    prompts,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_new_tokens,
                    seeds=seeds,
                ),
                prompt_formatter=engine.format_messages,
                n_samples=n_samples,
                max_turns=max_turns,
                batch_size=batch_size,
                output_jsonl=candidates_jsonl,
                resume=use_resume,
                split_name=split_name,
                seed=seed,
            )
        finally:
            retriever.close()
            release_vllm_engine(engine)
            engine = None

    if args.skip_scoring:
        print(f"[Best-of-N Phase 1] --skip-scoring set; saved {len(raw_records)} candidate records to {candidates_jsonl}. Exiting before Phase 2.")
        return

    # Phase 2: Load PRM after vLLM is completely freed from GPU
    print(f"[Best-of-N Phase 2] Loading PRM checkpoint from {prm_path} ...")
    prm_model, prm_tokenizer, _prm_meta = load_prm_checkpoint(
        prm_path,
        base_model=base_model,
        torch_dtype=torch_dtype,
        attn_implementation=attn_impl,
    )
    scored_records = score_candidates_with_prm(
        raw_records,
        prm_model=prm_model,
        prm_tokenizer=prm_tokenizer,
        max_seq_len=max_seq_len,
        batch_size=prm_batch_size,
    )
    write_jsonl_atomic(scored_jsonl, scored_records)

    eval_out = evaluate_best_of_n_records(scored_records)
    methods_metrics = eval_out["methods"]

    wandb_url: str | None = None
    if not args.no_wandb and not args.smoke_test:
        wandb_url = _log_best_of_n_to_wandb(
            methods_metrics,
            split=split_name,
            model_name=base_model,
            lora_path=lora_path,
            prm_path=prm_path,
            n_samples=n_samples,
            temperature=temperature,
            max_turns=max_turns,
            project=str(eval_cfg.get("wandb_project", "agentic-rl-prm")),
        )

    summary_payload = {
        "stage": "stage5_best_of_n",
        "split": split_name,
        "num_questions": len(scored_records),
        "n_samples": n_samples,
        "model": base_model,
        "lora_path": lora_path,
        "prm_path": prm_path,
        "primary_score_agg": primary_agg,
        "temperature": temperature,
        "top_p": top_p,
        "max_turns": max_turns,
        "max_seq_len": max_seq_len,
        "candidates_jsonl": str(candidates_jsonl),
        "scored_jsonl": str(scored_jsonl),
        "wandb_url": wandb_url,
        "methods": methods_metrics,
    }
    write_json_atomic(summary_path, summary_payload)

    table_md = format_best_of_n_table(
        methods_metrics,
        n_samples=n_samples,
        title=f"Stage 5 Best-of-{n_samples} | {ckpt_tag} | split={split_name} (Q={len(scored_records)})",
    )
    print("\n" + table_md + "\n")
    print("=== STAGE5_BEST_OF_N_SUMMARY_BEGIN ===")
    print(json.dumps(summary_payload, indent=2, ensure_ascii=False))
    print("=== STAGE5_BEST_OF_N_SUMMARY_END ===")


if __name__ == "__main__":
    main()
