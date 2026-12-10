"""Stage 4: Monte Carlo rollout data collection for Process Reward Model (PRM) training."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from collections import defaultdict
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
from eval.metrics import normalize_answer
from prm.model import build_prm_step_sequence
from rl.rollout_engine import VLLMRolloutEngine, _call_generate_fn, _default_prompt_formatter
from utils.config import load_config, load_env_file, resolve_artifacts_dir, resolve_project_root
from utils.io import ensure_dir, read_jsonl, write_json_atomic


def resolve_lora_adapter_path(lora_path: str | None) -> str | None:
    """Resolve optional LoRA path, supporting both `step_XXXXX` and `step_XXXXX/adapter`."""
    if lora_path is None:
        return None
    raw = str(lora_path).strip()
    if not raw or raw.lower() == "none":
        return None

    cand = Path(raw)
    adapter_sub = cand / "adapter"
    if (adapter_sub / "adapter_config.json").exists():
        return str(adapter_sub)
    if (cand / "adapter_config.json").exists() or cand.exists():
        return str(cand)
    raise FileNotFoundError(f"Policy LoRA adapter path not found: {lora_path}")


def select_train_questions(
    train_questions: Sequence[dict[str, Any]],
    *,
    val_questions: Sequence[dict[str, Any]] | None = None,
    test_questions: Sequence[dict[str, Any]] | None = None,
    num_questions: int | None = 700,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select stratified train questions strictly non-overlapping with val and test."""
    blocked_ids: set[str] = set()
    blocked_norms: set[str] = set()
    for split in (val_questions or (), test_questions or ()):
        for item in split:
            if item.get("id") is not None:
                blocked_ids.add(str(item["id"]))
            q_text = str(item.get("question", "")).strip()
            if q_text:
                blocked_norms.add(normalize_answer(q_text))

    eligible_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[str] = set()
    excluded_overlap = 0
    for item in train_questions:
        qid = str(item.get("id", ""))
        q_norm = normalize_answer(str(item.get("question", "")))
        if (qid and qid in blocked_ids) or (q_norm and q_norm in blocked_norms):
            excluded_overlap += 1
            continue
        if qid and qid in seen_ids:
            continue
        if qid:
            seen_ids.add(qid)
        src = str(item.get("source", "unknown"))
        eligible_by_source[src].append(dict(item))

    rng = random.Random(int(seed))
    for src in sorted(eligible_by_source):
        rng.shuffle(eligible_by_source[src])

    total_eligible = sum(len(v) for v in eligible_by_source.values())
    if num_questions is None or int(num_questions) >= total_eligible:
        selected: list[dict[str, Any]] = []
        for src in sorted(eligible_by_source):
            selected.extend(eligible_by_source[src])
        rng.shuffle(selected)
    else:
        target = max(0, int(num_questions))
        selected = []
        # Stratified proportional allocation across sources
        remaining = target
        sources = sorted(eligible_by_source)
        taken_per_source: dict[str, int] = {s: 0 for s in sources}
        for idx, src in enumerate(sources):
            pool = eligible_by_source[src]
            if idx == len(sources) - 1:
                take = min(len(pool), remaining)
            else:
                share = round(target * (len(pool) / max(1, total_eligible)))
                take = min(len(pool), remaining, share)
            taken_per_source[src] = take
            selected.extend(pool[:take])
            remaining -= take

        if remaining > 0:
            leftovers: list[dict[str, Any]] = []
            for src in sources:
                leftovers.extend(eligible_by_source[src][taken_per_source[src] :])
            rng.shuffle(leftovers)
            selected.extend(leftovers[:remaining])
        rng.shuffle(selected)

    source_counts: dict[str, int] = defaultdict(int)
    for item in selected:
        source_counts[str(item.get("source", "unknown"))] += 1

    stats = {
        "total_train_pool": len(train_questions),
        "excluded_val_test_overlap": excluded_overlap,
        "total_eligible": total_eligible,
        "selected_count": len(selected),
        "selected_by_source": dict(sorted(source_counts.items())),
    }
    return selected, stats


def extract_step_prefixes(
    messages: Sequence[dict[str, str]],
    steps: Sequence[dict[str, Any]],
    *,
    max_turns: int = 5,
    include_invalid_steps: bool = False,
    include_terminal_answer_step: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Slice a completed episode into causal step prefixes after each turn."""
    prefixes: list[dict[str, Any]] = []
    filter_counts = {
        "filtered_invalid_steps": 0,
        "filtered_empty_assistant": 0,
        "filtered_no_remaining_turns": 0,
    }

    msg_cursor = 2
    step_idx = 0
    for step in steps:
        if msg_cursor >= len(messages):
            break
        asst_msg = messages[msg_cursor]
        if asst_msg.get("role") != "assistant":
            break

        action_kind = str(step.get("action_kind", ""))
        turn = int(step.get("turn") or (step_idx + 1))
        has_asst_text = bool(str(asst_msg.get("content", "")).strip())

        if action_kind == "answer":
            end_msg_idx = msg_cursor
            msg_cursor += 1
            if not has_asst_text:
                filter_counts["filtered_empty_assistant"] += 1
                continue
            if include_terminal_answer_step:
                prefixes.append(
                    {
                        "step_idx": step_idx,
                        "turn": turn,
                        "end_msg_idx": end_msg_idx,
                        "action_kind": action_kind,
                        "tool_name": None,
                        "is_terminal": True,
                        "remaining_turns": 0,
                        "em": float(step.get("em", 0.0)),
                        "f1": float(step.get("f1", 0.0)),
                        "prefix_messages": copy.deepcopy(list(messages[: end_msg_idx + 1])),
                    }
                )
                step_idx += 1
            break

        # Tool call or invalid format step (environment appended <tool_response> as user msg)
        if msg_cursor + 1 < len(messages) and messages[msg_cursor + 1].get("role") == "user":
            end_msg_idx = msg_cursor + 1
            msg_cursor += 2
        else:
            end_msg_idx = msg_cursor
            msg_cursor += 1

        if not has_asst_text:
            filter_counts["filtered_empty_assistant"] += 1
            continue

        if action_kind == "invalid" and not include_invalid_steps:
            filter_counts["filtered_invalid_steps"] += 1
            continue

        remaining_turns = int(max_turns) - turn
        if remaining_turns <= 0:
            filter_counts["filtered_no_remaining_turns"] += 1
            continue

        prefixes.append(
            {
                "step_idx": step_idx,
                "turn": turn,
                "end_msg_idx": end_msg_idx,
                "action_kind": action_kind,
                "tool_name": step.get("tool_name"),
                "is_terminal": False,
                "remaining_turns": remaining_turns,
                "prefix_messages": copy.deepcopy(list(messages[: end_msg_idx + 1])),
            }
        )
        step_idx += 1

    return prefixes, filter_counts


def compute_mc_step_stats(mc_outcomes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute empirical step success rate `v_t` (mean EM) and mean F1 from MC rollouts."""
    if not mc_outcomes:
        return {
            "v_t": 0.0,
            "f1_mean": 0.0,
            "answered_rate": 0.0,
            "num_mc_rollouts": 0,
            "mc_em": [],
            "mc_f1": [],
        }
    em_vals = [float(o.get("em", 0.0)) for o in mc_outcomes]
    f1_vals = [float(o.get("f1", 0.0)) for o in mc_outcomes]
    answered_vals = [1.0 if o.get("answered") else 0.0 for o in mc_outcomes]
    n = float(len(mc_outcomes))
    return {
        "v_t": round(sum(em_vals) / n, 6),
        "f1_mean": round(sum(f1_vals) / n, 6),
        "answered_rate": round(sum(answered_vals) / n, 6),
        "num_mc_rollouts": len(mc_outcomes),
        "mc_em": em_vals,
        "mc_f1": f1_vals,
    }


def load_completed_mc_records(jsonl_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load already-collected MC trajectory records keyed by `question_id`, tolerating tail corruption."""
    path = Path(jsonl_path)
    completed: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return completed

    with path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print(f"[MC Resume] Skipping corrupted JSONL line {line_num} in {path}.")
                continue
            qid = rec.get("question_id") or rec.get("id")
            if qid is not None:
                completed[str(qid)] = rec
    return completed


def append_mc_records_jsonl(jsonl_path: str | Path, records: Sequence[dict[str, Any]]) -> None:
    """Append MC trajectory records to JSONL with flush + fsync for Drive crash-safety."""
    if not records:
        return
    path = Path(jsonl_path)
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def summarize_mc_dataset(
    records: Sequence[dict[str, Any]],
    filter_stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Compute class balance, step distribution, and quality statistics for an MC dataset."""
    all_steps = [s for r in records for s in (r.get("steps") or [])]
    inter_steps = [s for s in all_steps if not s.get("is_terminal")]
    term_steps = [s for s in all_steps if s.get("is_terminal")]

    v_vals = [float(s.get("v_t", 0.0)) for s in all_steps]
    f1_vals = [float(s.get("f1_mean", 0.0)) for s in all_steps]

    zero_cnt = sum(1 for v in v_vals if v <= 0.0)
    one_cnt = sum(1 for v in v_vals if v >= 1.0)
    partial_cnt = len(v_vals) - zero_cnt - one_cnt

    inter_v = [float(s.get("v_t", 0.0)) for s in inter_steps]
    inter_zero = sum(1 for v in inter_v if v <= 0.0)
    inter_one = sum(1 for v in inter_v if v >= 1.0)
    inter_partial = len(inter_v) - inter_zero - inter_one

    by_source: dict[str, dict[str, Any]] = {}
    src_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        src_groups[str(r.get("source", "unknown"))].append(r)
    for src, recs in sorted(src_groups.items()):
        s_steps = [s for r in recs for s in (r.get("steps") or [])]
        s_v = [float(s.get("v_t", 0.0)) for s in s_steps]
        by_source[src] = {
            "num_trajectories": len(recs),
            "num_steps": len(s_steps),
            "base_em_mean": round(sum(float(r.get("base_em", 0.0)) for r in recs) / max(len(recs), 1), 4),
            "v_t_mean": round(sum(s_v) / max(len(s_v), 1), 4),
        }

    by_turn: dict[str, dict[str, Any]] = {}
    turn_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for s in all_steps:
        turn_groups[int(s.get("turn", 0))].append(s)
    for turn in sorted(turn_groups):
        t_steps = turn_groups[turn]
        t_v = [float(s.get("v_t", 0.0)) for s in t_steps]
        by_turn[str(turn)] = {
            "count": len(t_steps),
            "v_t_mean": round(sum(t_v) / max(len(t_v), 1), 4),
            "v_t_zero": sum(1 for v in t_v if v <= 0.0),
            "v_t_partial": sum(1 for v in t_v if 0.0 < v < 1.0),
            "v_t_one": sum(1 for v in t_v if v >= 1.0),
        }

    n_steps = max(len(v_vals), 1)
    n_inter = max(len(inter_v), 1)
    return {
        "num_trajectories": len(records),
        "num_steps": len(all_steps),
        "num_intermediate_steps": len(inter_steps),
        "num_terminal_steps": len(term_steps),
        "base_em_mean": round(sum(float(r.get("base_em", 0.0)) for r in records) / max(len(records), 1), 4),
        "base_f1_mean": round(sum(float(r.get("base_f1", 0.0)) for r in records) / max(len(records), 1), 4),
        "v_t_mean": round(sum(v_vals) / n_steps, 4),
        "f1_mean": round(sum(f1_vals) / n_steps, 4),
        "class_balance": {
            "v_t_eq_0": zero_cnt,
            "v_t_partial": partial_cnt,
            "v_t_eq_1": one_cnt,
            "frac_v_t_eq_0": round(zero_cnt / n_steps, 4),
            "frac_v_t_partial": round(partial_cnt / n_steps, 4),
            "frac_v_t_eq_1": round(one_cnt / n_steps, 4),
        },
        "intermediate_class_balance": {
            "v_t_eq_0": inter_zero,
            "v_t_partial": inter_partial,
            "v_t_eq_1": inter_one,
            "frac_v_t_eq_0": round(inter_zero / n_inter, 4),
            "frac_v_t_partial": round(inter_partial / n_inter, 4),
            "frac_v_t_eq_1": round(inter_one / n_inter, 4),
        },
        "by_source": by_source,
        "by_turn": by_turn,
        "filter_stats": dict(filter_stats or {}),
    }


def _run_envs_to_completion(
    envs: Sequence[MultiTurnAgentEnv],
    step_turns_list: list[list[dict[str, Any]]],
    *,
    prompt_formatter: Callable[[list[dict[str, str]]], str],
    generate_fn: Callable[..., list[str]],
    max_remaining_turns: int,
    base_seed: int,
    seed_offset: int,
) -> None:
    """Drive a batch of `MultiTurnAgentEnv` instances until done or `max_remaining_turns`."""
    for turn_offset in range(max_remaining_turns):
        active = [i for i, env in enumerate(envs) if not env.done]
        if not active:
            break
        prompts = [prompt_formatter(envs[i].messages) for i in active]
        seeds = [
            int(base_seed + seed_offset + turn_offset * 100_000 + idx)
            for idx in active
        ]
        raw_outputs = _call_generate_fn(generate_fn, prompts, seeds)
        if len(raw_outputs) != len(active):
            raise RuntimeError(
                f"generate_fn returned {len(raw_outputs)} outputs for {len(active)} prompts."
            )
        for idx, raw_out in zip(active, raw_outputs):
            res = envs[idx].step(raw_out)
            step_turns_list[idx].append(
                {
                    "turn": res.info.get("turn"),
                    "raw_output": raw_out,
                    "action_kind": res.info.get("action_kind"),
                    "tool_name": res.info.get("tool_name"),
                    "tool_args": res.info.get("tool_args"),
                    "answer": res.info.get("answer"),
                    "em": res.info.get("em", 0.0),
                    "f1": res.info.get("f1", 0.0),
                    "error": res.info.get("error"),
                    "exec_error": bool(res.info.get("exec_error", False)),
                    "format_valid": bool(res.info.get("format_valid", False)),
                    "observation": res.observation,
                }
            )


def _extract_terminal_outcome(steps: Sequence[dict[str, Any]]) -> dict[str, Any]:
    for s in reversed(steps):
        if s.get("action_kind") == "answer":
            return {
                "answered": True,
                "answer": str(s.get("answer", "")),
                "em": float(s.get("em", 0.0)),
                "f1": float(s.get("f1", 0.0)),
            }
    return {"answered": False, "answer": "", "em": 0.0, "f1": 0.0}


def collect_mc_dataset(
    questions: Sequence[dict[str, Any]],
    *,
    env_factory: Callable[[], MultiTurnAgentEnv],
    generate_fn: Callable[..., list[str]],
    prompt_formatter: Callable[[list[dict[str, str]]], str] | None = None,
    tokenizer: Any | None = None,
    mc_rollouts_per_step: int = 4,
    max_turns: int = 5,
    max_seq_len: int | None = 2560,
    checkpoint_every: int = 16,
    rollout_batch_size: int = 64,
    output_jsonl: str | Path | None = None,
    resume: bool = True,
    include_invalid_steps: bool = False,
    include_terminal_answer_step: bool = True,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect base trajectories and Monte Carlo step success estimates `v_t` in batches."""
    fmt = prompt_formatter or (
        (lambda msgs: _default_prompt_formatter(msgs, tokenizer))
        if tokenizer is not None
        else (lambda msgs: "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in msgs) + "\n\n[assistant]\n")
    )

    out_path = Path(output_jsonl) if output_jsonl is not None else None
    completed_map = load_completed_mc_records(out_path) if (resume and out_path is not None) else {}
    if not resume and out_path is not None and out_path.exists():
        out_path.unlink()

    pending = [dict(q) for q in questions if str(q.get("id", "")) not in completed_map]
    if completed_map:
        print(f"[MC Resume] Found {len(completed_map)} completed questions in {out_path}; {len(pending)} remaining.")

    filter_totals: dict[str, int] = {
        "filtered_invalid_steps": 0,
        "filtered_empty_assistant": 0,
        "filtered_no_remaining_turns": 0,
        "filtered_seq_len_steps": 0,
        "filtered_empty_trajectories": 0,
    }

    chunk_size = max(1, int(checkpoint_every))
    mc_batch_cap = max(1, int(rollout_batch_size))
    m_rollouts = max(1, int(mc_rollouts_per_step))

    for chunk_idx, start in enumerate(range(0, len(pending), chunk_size)):
        t0 = time.perf_counter()
        chunk_questions = pending[start : start + chunk_size]

        # Phase 1: Base trajectory per question
        base_envs: list[MultiTurnAgentEnv] = []
        base_steps: list[list[dict[str, Any]]] = [[] for _ in chunk_questions]
        for item in chunk_questions:
            env = env_factory()
            env.reset(
                question=item["question"],
                gold_answer=item.get("answer"),
                answer_aliases=item.get("answer_aliases"),
                metadata={"id": item.get("id"), "source": item.get("source")},
            )
            base_envs.append(env)

        _run_envs_to_completion(
            base_envs,
            base_steps,
            prompt_formatter=fmt,
            generate_fn=generate_fn,
            max_remaining_turns=int(max_turns),
            base_seed=int(seed),
            seed_offset=chunk_idx * 1_000_000,
        )

        # Phase 2: Build intermediate step prefix clones and run M Monte Carlo completions
        mc_jobs: list[dict[str, Any]] = []
        per_q_prefixes: list[list[dict[str, Any]]] = []
        for q_local_idx, (item, env, steps) in enumerate(zip(chunk_questions, base_envs, base_steps)):
            prefixes, f_counts = extract_step_prefixes(
                env.messages,
                steps,
                max_turns=int(max_turns),
                include_invalid_steps=include_invalid_steps,
                include_terminal_answer_step=include_terminal_answer_step,
            )
            for k, v in f_counts.items():
                filter_totals[k] += int(v)
            per_q_prefixes.append(prefixes)

            for p in prefixes:
                if p["is_terminal"]:
                    continue
                for mc_idx in range(m_rollouts):
                    mc_env = env_factory()
                    mc_env.reset(
                        question=item["question"],
                        gold_answer=item.get("answer"),
                        answer_aliases=item.get("answer_aliases"),
                        metadata={"id": item.get("id"), "source": item.get("source")},
                    )
                    mc_env.messages = copy.deepcopy(p["prefix_messages"])
                    mc_env.turn = int(p["turn"])
                    mc_env.done = False
                    mc_jobs.append(
                        {
                            "q_local_idx": q_local_idx,
                            "step_idx": int(p["step_idx"]),
                            "mc_idx": mc_idx,
                            "remaining_turns": int(p["remaining_turns"]),
                            "env": mc_env,
                            "steps": [],
                        }
                    )

        # Execute MC jobs in sub-batches bounded by `rollout_batch_size`
        for job_start in range(0, len(mc_jobs), mc_batch_cap):
            sub_jobs = mc_jobs[job_start : job_start + mc_batch_cap]
            sub_envs = [j["env"] for j in sub_jobs]
            sub_steps = [j["steps"] for j in sub_jobs]
            max_rem = max(int(j["remaining_turns"]) for j in sub_jobs)
            _run_envs_to_completion(
                sub_envs,
                sub_steps,
                prompt_formatter=fmt,
                generate_fn=generate_fn,
                max_remaining_turns=max_rem,
                base_seed=int(seed),
                seed_offset=(chunk_idx + 1) * 10_000_000 + job_start * 1_000,
            )

        # Group MC outcomes back to (q_local_idx, step_idx)
        mc_outcomes_map: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
        for job in mc_jobs:
            key = (int(job["q_local_idx"]), int(job["step_idx"]))
            mc_outcomes_map[key].append(_extract_terminal_outcome(job["steps"]))

        # Assemble trajectory records for this chunk
        chunk_records: list[dict[str, Any]] = []
        for q_local_idx, (item, env, steps, prefixes) in enumerate(
            zip(chunk_questions, base_envs, base_steps, per_q_prefixes)
        ):
            base_out = _extract_terminal_outcome(steps)

            # Optional exact max_seq_len alignment check when tokenizer is available
            valid_end_msgs: set[int] | None = None
            if tokenizer is not None and max_seq_len is not None:
                seq_info = build_prm_step_sequence(env.messages, tokenizer, max_seq_len=max_seq_len)
                valid_end_msgs = {int(s["end_msg_idx"]) for s in seq_info["steps"]}

            step_records: list[dict[str, Any]] = []
            for p in prefixes:
                if valid_end_msgs is not None and int(p["end_msg_idx"]) not in valid_end_msgs:
                    filter_totals["filtered_seq_len_steps"] += 1
                    continue

                if p["is_terminal"]:
                    step_stats = {
                        "v_t": round(float(p["em"]), 6),
                        "f1_mean": round(float(p["f1"]), 6),
                        "answered_rate": 1.0,
                        "num_mc_rollouts": 1,
                        "mc_em": [float(p["em"])],
                        "mc_f1": [float(p["f1"])],
                    }
                else:
                    outcomes = mc_outcomes_map.get((q_local_idx, int(p["step_idx"])), [])
                    step_stats = compute_mc_step_stats(outcomes)

                step_records.append(
                    {
                        "step_idx": int(p["step_idx"]),
                        "turn": int(p["turn"]),
                        "end_msg_idx": int(p["end_msg_idx"]),
                        "action_kind": p["action_kind"],
                        "tool_name": p["tool_name"],
                        "is_terminal": bool(p["is_terminal"]),
                        **step_stats,
                    }
                )

            if not step_records:
                filter_totals["filtered_empty_trajectories"] += 1
                continue

            rec = {
                "question_id": str(item.get("id", start + q_local_idx)),
                "source": str(item.get("source", "unknown")),
                "question": str(item["question"]),
                "gold_answer": str(item.get("answer", "")),
                "answer_aliases": [str(a) for a in (item.get("answer_aliases") or [])],
                "messages": [dict(m) for m in env.messages],
                "base_em": float(base_out["em"]),
                "base_f1": float(base_out["f1"]),
                "base_answered": bool(base_out["answered"]),
                "num_turns": len(steps),
                "steps": step_records,
            }
            chunk_records.append(rec)
            completed_map[rec["question_id"]] = rec

        if out_path is not None and chunk_records:
            append_mc_records_jsonl(out_path, chunk_records)

        dt = time.perf_counter() - t0
        done_cnt = min(start + len(chunk_questions), len(pending))
        chunk_steps = sum(len(r["steps"]) for r in chunk_records)
        print(
            f"[MC Collect] Chunk {done_cnt}/{len(pending)} | "
            f"saved_records={len(chunk_records)} | steps={chunk_steps} | "
            f"mc_rollouts={len(mc_jobs)} | time={dt:.1f}s"
        )

    ordered_records: list[dict[str, Any]] = []
    for q in questions:
        qid = str(q.get("id", ""))
        if qid in completed_map:
            ordered_records.append(completed_map[qid])

    summary = summarize_mc_dataset(ordered_records, filter_stats=filter_totals)
    if out_path is not None:
        write_json_atomic(out_path.with_name(f"{out_path.stem}_stats.json"), summary)
    return ordered_records, summary


def _resolve_output_jsonl(cfg: dict[str, Any], override: str | None, smoke_test: bool) -> Path:
    if override:
        return Path(override)
    mc_cfg = cfg.get("mc_collection", {})
    proj_root = resolve_project_root(cfg)
    if smoke_test:
        if str(proj_root).startswith("/content/drive"):
            return proj_root / "data" / "prm_mc_dataset_smoke.jsonl"
        return resolve_artifacts_dir(cfg) / "data" / "prm_mc_dataset_smoke.jsonl"

    configured = mc_cfg.get("output_path")
    if configured and Path(str(configured)).parent.parent.exists():
        return Path(str(configured))
    if str(proj_root).startswith("/content/drive"):
        return proj_root / "data" / "prm_mc_dataset.jsonl"
    return resolve_artifacts_dir(cfg) / "data" / "prm_mc_dataset.jsonl"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 4: Monte Carlo Rollout data collection for PRM.")
    parser.add_argument("--config", type=str, default="configs/prm.yaml")
    parser.add_argument("--env-config", type=str, default="configs/env.yaml")
    parser.add_argument("--policy-lora", type=str, default=None, help="Override policy LoRA checkpoint path.")
    parser.add_argument("--model", type=str, default=None, help="Override base model name or path.")
    parser.add_argument("--output", type=str, default=None, help="Override output JSONL path.")
    parser.add_argument("--num-questions", type=int, default=None, help="Number of train questions to collect.")
    parser.add_argument("--limit", type=int, default=None, help="Hard cap on questions (overrides --num-questions).")
    parser.add_argument("--mc-rollouts", type=int, default=None, help="MC rollouts per intermediate step.")
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None, help="Questions per incremental JSONL flush.")
    parser.add_argument("--rollout-batch-size", type=int, default=None, help="Max concurrent MC rollouts per vLLM batch.")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Force resume from existing output JSONL.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing output JSONL and overwrite.")
    parser.add_argument("--smoke-test", action="store_true", help="Quick smoke test (defaults to --limit 10).")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    load_env_file()
    prm_cfg = load_config(args.config)
    env_cfg = load_config(args.env_config)
    mc_cfg = prm_cfg.get("mc_collection", {})

    base_model = str(args.model or mc_cfg.get("base_model", "Qwen/Qwen2.5-3B-Instruct"))
    raw_lora = args.policy_lora if args.policy_lora is not None else mc_cfg.get("policy_lora_path")
    lora_path = resolve_lora_adapter_path(raw_lora)

    num_questions = args.limit if args.limit is not None else (
        10 if args.smoke_test else (args.num_questions if args.num_questions is not None else mc_cfg.get("num_questions", 700))
    )
    mc_rollouts = int(args.mc_rollouts or mc_cfg.get("mc_rollouts_per_step", 4))
    max_turns = int(args.max_turns or mc_cfg.get("max_turns", 5))
    max_seq_len = int(args.max_seq_len or mc_cfg.get("max_seq_len", 2560))
    max_new_tokens = int(mc_cfg.get("max_new_tokens_per_turn", 512))
    temperature = float(args.temperature if args.temperature is not None else mc_cfg.get("temperature", 0.7))
    top_p = float(mc_cfg.get("top_p", 0.95))
    checkpoint_every = int(args.checkpoint_every or mc_cfg.get("checkpoint_every", 16))
    rollout_batch_size = int(args.rollout_batch_size or mc_cfg.get("rollout_batch_size", 64))
    seed = int(args.seed or mc_cfg.get("seed", 42))
    enforce_eager = bool(mc_cfg.get("vllm_enforce_eager", True))
    gpu_mem_util = float(mc_cfg.get("vllm_gpu_memory_utilization", 0.75))
    max_num_seqs = int(mc_cfg.get("vllm_max_num_seqs", 64))
    max_lora_rank = int(mc_cfg.get("max_lora_rank", 64))
    include_invalid = bool(mc_cfg.get("include_invalid_steps", False))
    include_terminal = bool(mc_cfg.get("include_terminal_answer_step", True))

    output_jsonl = _resolve_output_jsonl(prm_cfg, args.output, args.smoke_test)
    use_resume = (not args.no_resume) and (not args.smoke_test or args.resume)

    artifacts_dir = resolve_artifacts_dir(env_cfg)
    splits_dir = artifacts_dir / "splits"
    train_qs = read_jsonl(splits_dir / f"{mc_cfg.get('split', 'train')}.jsonl")
    val_qs = read_jsonl(splits_dir / "val.jsonl") if (splits_dir / "val.jsonl").exists() else []
    test_qs = read_jsonl(splits_dir / "test.jsonl") if (splits_dir / "test.jsonl").exists() else []

    selected_qs, select_stats = select_train_questions(
        train_qs,
        val_questions=val_qs,
        test_questions=test_qs,
        num_questions=int(num_questions),
        seed=seed,
    )
    print(
        f"[MC Init] model={base_model} | lora={lora_path} | "
        f"questions={len(selected_qs)} | M={mc_rollouts} | max_turns={max_turns} | "
        f"max_seq_len={max_seq_len} | enforce_eager={enforce_eager} | output={output_jsonl}"
    )
    print(f"[MC Split Selection] {json.dumps(select_stats)}")

    retriever = HybridRetriever.from_config(env_cfg, index_dir=artifacts_dir)
    sandbox_cfg = env_cfg.get("sandbox", {})

    def env_factory() -> MultiTurnAgentEnv:
        return MultiTurnAgentEnv(retriever=retriever, max_turns=max_turns, sandbox_cfg=sandbox_cfg)

    engine = VLLMRolloutEngine(
        model_name=base_model,
        max_model_len=max_seq_len,
        gpu_memory_utilization=gpu_mem_util,
        max_new_tokens=max_new_tokens,
        enable_sleep_mode=False,
        enable_lora=bool(lora_path),
        max_lora_rank=max_lora_rank,
        enforce_eager=enforce_eager,
        max_num_seqs=max_num_seqs,
        lora_path=lora_path,
        seed=seed,
    )

    try:
        _, summary = collect_mc_dataset(
            selected_qs,
            env_factory=env_factory,
            generate_fn=lambda prompts, seeds: engine.generate_batch(
                prompts,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_new_tokens,
                seeds=seeds,
            ),
            prompt_formatter=engine.format_messages,
            tokenizer=engine.tokenizer,
            mc_rollouts_per_step=mc_rollouts,
            max_turns=max_turns,
            max_seq_len=max_seq_len,
            checkpoint_every=checkpoint_every,
            rollout_batch_size=rollout_batch_size,
            output_jsonl=output_jsonl,
            resume=use_resume,
            include_invalid_steps=include_invalid,
            include_terminal_answer_step=include_terminal,
            seed=seed,
        )
        print("=== STAGE4_MC_COLLECTION_SUMMARY_BEGIN ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print("=== STAGE4_MC_COLLECTION_SUMMARY_END ===")
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
