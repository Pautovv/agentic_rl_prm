"""Stage 5: Step-level PRM-guided Beam Search for multi-turn tool-using agents."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import time
from dataclasses import dataclass, field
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

import torch

from env.gym_env import MultiTurnAgentEnv
from env.retriever import HybridRetriever
from eval.metrics import (
    compute_metrics_by_source,
    format_metrics_table,
    select_sample_trajectories,
    summarize_episode,
)
from eval.run_eval import resolve_lora_path
from inference.common import (
    append_jsonl_records,
    clone_env,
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
from utils.io import read_jsonl, write_json_atomic


class OffloadablePRMScorer:
    """PRM batch scorer that keeps weights on CPU and moves to GPU only during scoring."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_seq_len: int = 2560,
        batch_size: int = 4,
        offload_to_cpu: bool = True,
        cuda_device: str = "cuda:0",
        vllm_engine: Any = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.batch_size = max(1, int(batch_size))
        self.offload_to_cpu = bool(offload_to_cpu)
        self.cuda_device = str(cuda_device)
        self.vllm_engine = vllm_engine

    def score(self, trajectories: Sequence[Sequence[dict[str, str]]]) -> list[dict[str, Any]]:
        """Score a batch of message prefixes, offloading back to CPU if configured."""
        if not trajectories:
            return []

        use_offload = self.offload_to_cpu and torch.cuda.is_available()
        if use_offload:
            put_to_sleep = False
            if self.vllm_engine is not None and getattr(self.vllm_engine, "enable_sleep_mode", False):
                self.vllm_engine.sleep(level=1)
                put_to_sleep = True
            self.model.to(self.cuda_device)
            try:
                return score_steps(
                    self.model,
                    self.tokenizer,
                    trajectories,
                    max_seq_len=self.max_seq_len,
                    batch_size=self.batch_size,
                    device=self.cuda_device,
                    aggregation="min",
                )
            finally:
                self.model.to("cpu")
                gc.collect()
                torch.cuda.empty_cache()
                if put_to_sleep and self.vllm_engine is not None:
                    self.vllm_engine.wake_up()

        target_dev = self.cuda_device if torch.cuda.is_available() else None
        return score_steps(
            self.model,
            self.tokenizer,
            trajectories,
            max_seq_len=self.max_seq_len,
            batch_size=self.batch_size,
            device=target_dev,
            aggregation="min",
        )


@dataclass
class _BeamState:
    env: MultiTurnAgentEnv
    steps: list[dict[str, Any]] = field(default_factory=list)
    step_scores: list[float] = field(default_factory=list)
    prm_scores: dict[str, float] = field(default_factory=dict)
    agg_score: float = 0.0
    answered: bool = False
    predicted_answer: str = ""
    order_idx: int = 0


def run_beam_search(
    questions: Sequence[dict[str, Any]],
    *,
    env_factory: Callable[[], MultiTurnAgentEnv],
    generate_fn: Callable[..., list[str]],
    score_fn: Callable[[Sequence[Sequence[dict[str, str]]]], list[dict[str, Any]]],
    prompt_formatter: Callable[[list[dict[str, str]]], str] | None = None,
    beam_width: int = 2,
    branch_factor: int = 2,
    max_turns: int = 5,
    score_agg: str = "min",
    batch_size: int = 8,
    output_jsonl: str | Path | None = None,
    resume: bool = True,
    split_name: str = "test",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run step-level PRM-guided Beam Search across questions with incremental JSONL resume."""
    if score_agg not in SUPPORTED_AGGREGATIONS:
        raise ValueError(f"Unsupported score_agg {score_agg!r}; expected one of {SUPPORTED_AGGREGATIONS}.")
    b_width = max(1, int(beam_width))
    k_branch = max(1, int(branch_factor))
    n_turns = max(1, int(max_turns))
    fmt = prompt_formatter or default_plain_prompt_formatter
    out_path = Path(output_jsonl) if output_jsonl is not None else None

    if not resume and out_path is not None and out_path.exists():
        out_path.unlink()

    completed_map = load_jsonl_records_by_qid(out_path) if (resume and out_path is not None) else {}
    pending_pairs: list[tuple[int, dict[str, Any]]] = []
    for q_idx, item in enumerate(questions):
        qid = str(item.get("id", q_idx))
        if qid in completed_map:
            continue
        pending_pairs.append((q_idx, dict(item)))

    if completed_map:
        done_cnt = len(questions) - len(pending_pairs)
        print(f"[BeamSearch] Resume: {done_cnt}/{len(questions)} completed in {out_path}; {len(pending_pairs)} remaining.")

    chunk_cap = max(1, int(batch_size))
    for start in range(0, len(pending_pairs), chunk_cap):
        t0 = time.perf_counter()
        chunk = pending_pairs[start : start + chunk_cap]

        question_beams: list[list[_BeamState]] = []
        expansion_counts: list[int] = [0 for _ in chunk]
        next_order_ids: list[int] = [1 for _ in chunk]

        for _global_idx, item in chunk:
            root_env = env_factory()
            root_env.reset(
                question=item["question"],
                gold_answer=item.get("answer"),
                answer_aliases=item.get("answer_aliases"),
                metadata={"id": item.get("id"), "source": item.get("source")},
            )
            question_beams.append([_BeamState(env=root_env, order_idx=0)])

        for turn_idx in range(n_turns):
            # Collect all expansions across active beams in this chunk
            tasks: list[tuple[int, _BeamState]] = []
            done_by_q: list[list[_BeamState]] = [[] for _ in chunk]
            had_live_by_q: list[bool] = [False for _ in chunk]

            for local_idx, beams in enumerate(question_beams):
                done_beams = [b for b in beams if b.env.done]
                live_beams = [b for b in beams if not b.env.done]
                done_by_q[local_idx] = done_beams
                if not live_beams:
                    continue
                had_live_by_q[local_idx] = True

                # At turn 0 there is 1 root beam: sample B * K initial branches so PRM picks top B.
                children_per_beam = (b_width * k_branch) if (turn_idx == 0 and len(live_beams) == 1) else k_branch
                for parent in live_beams:
                    for _ in range(children_per_beam):
                        tasks.append((local_idx, parent))

            if not tasks:
                break

            prompts = [fmt(parent.env.messages) for _local_idx, parent in tasks]
            seeds = [
                int(seed + chunk[local_idx][0] * 100_000 + turn_idx * 1_000 + task_idx)
                for task_idx, (local_idx, _parent) in enumerate(tasks)
            ]
            raw_outputs = _call_generate_fn(generate_fn, prompts, seeds)
            if len(raw_outputs) != len(tasks):
                raise RuntimeError(
                    f"generate_fn returned {len(raw_outputs)} outputs for {len(tasks)} beam expansions."
                )

            children_created: list[tuple[int, _BeamState]] = []
            for (local_idx, parent), raw_out in zip(tasks, raw_outputs):
                child_env = clone_env(parent.env, env_factory)
                step_res = child_env.step(raw_out)
                child_steps = copy.deepcopy(parent.steps)
                child_steps.append(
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
                answered = parent.answered or (step_res.info.get("action_kind") == "answer")
                pred_ans = (
                    str(step_res.info.get("answer", ""))
                    if step_res.info.get("action_kind") == "answer"
                    else parent.predicted_answer
                )
                order_id = next_order_ids[local_idx]
                next_order_ids[local_idx] += 1
                expansion_counts[local_idx] += 1

                children_created.append(
                    (
                        local_idx,
                        _BeamState(
                            env=child_env,
                            steps=child_steps,
                            answered=answered,
                            predicted_answer=pred_ans,
                            order_idx=order_id,
                        ),
                    )
                )

            # Batch-score all new prefix trajectories with the PRM
            score_results = score_fn([child.env.messages for _local_idx, child in children_created])
            if len(score_results) != len(children_created):
                raise RuntimeError(
                    f"score_fn returned {len(score_results)} results for {len(children_created)} children."
                )

            new_children_by_q: list[list[_BeamState]] = [[] for _ in chunk]
            for (local_idx, child), s_res in zip(children_created, score_results):
                step_scores = [round(float(s), 6) for s in (s_res.get("step_scores") or [])]
                prm_scores = compute_all_aggregations(step_scores)
                child.step_scores = step_scores
                child.prm_scores = prm_scores
                child.agg_score = float(prm_scores[score_agg])
                new_children_by_q[local_idx].append(child)

            # Prune each question's beam pool down to top `beam_width`
            for local_idx in range(len(chunk)):
                if not had_live_by_q[local_idx]:
                    continue
                pool = done_by_q[local_idx] + new_children_by_q[local_idx]
                pool.sort(key=lambda b: (-float(b.agg_score), int(b.order_idx)))
                question_beams[local_idx] = pool[:b_width]

        chunk_episodes: list[dict[str, Any]] = []
        for local_idx, ((_global_idx, item), beams) in enumerate(zip(chunk, question_beams)):
            answered_beams = [b for b in beams if b.answered]
            selection_pool = answered_beams if answered_beams else beams
            best_beam = max(selection_pool, key=lambda b: (float(b.agg_score), -int(b.order_idx)))

            qid = str(item.get("id", ""))
            raw_ep = {
                "question_id": qid,
                "source": str(item.get("source", "unknown")),
                "split": split_name,
                "mode": "beam_search",
                "question": str(item["question"]),
                "gold_answer": str(item.get("answer", "")),
                "answer_aliases": [str(a) for a in (item.get("answer_aliases") or [])],
                "gold_titles": list(item.get("gold_titles") or []),
                "messages": [dict(m) for m in best_beam.env.messages],
                "steps": best_beam.steps,
                "beam_width": b_width,
                "branch_factor": k_branch,
                "score_agg": score_agg,
                "selected_prm_score": float(best_beam.agg_score),
                "selected_step_scores": list(best_beam.step_scores),
                "selected_prm_scores": dict(best_beam.prm_scores),
                "num_expansions": int(expansion_counts[local_idx]),
                "final_beams": [
                    {
                        "answered": bool(b.answered),
                        "predicted_answer": str(b.predicted_answer),
                        "agg_score": float(b.agg_score),
                        "prm_scores": dict(b.prm_scores),
                        "step_scores": list(b.step_scores),
                        "num_turns": len(b.steps),
                    }
                    for b in beams
                ],
            }
            ep = summarize_episode(raw_ep)
            chunk_episodes.append(ep)
            completed_map[qid] = ep

        if out_path is not None:
            append_jsonl_records(out_path, chunk_episodes)

        dt = time.perf_counter() - t0
        done_new = min(start + len(chunk), len(pending_pairs))
        print(
            f"[BeamSearch] Progress {done_new}/{len(pending_pairs)} new questions "
            f"(B={b_width}, K={k_branch}, agg={score_agg}, {dt:.1f}s)"
        )

    ordered: list[dict[str, Any]] = []
    for q_idx, q in enumerate(questions):
        qid = str(q.get("id", q_idx))
        if qid in completed_map:
            ordered.append(summarize_episode(completed_map[qid]))
    return ordered


def _log_beam_search_to_wandb(
    metrics_by_source: dict[str, dict[str, Any]],
    samples: list[dict[str, Any]],
    *,
    split: str,
    model_name: str,
    lora_path: str | None,
    prm_path: str,
    beam_width: int,
    branch_factor: int,
    score_agg: str,
    temperature: float,
    max_turns: int,
    project: str = "agentic-rl-prm",
) -> str | None:
    """Log Beam Search metrics and sample trajectories to Weights & Biases."""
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
            name=f"stage5_beam_B{beam_width}K{branch_factor}_{score_agg}_{ckpt_tag}_{split}",
            config={
                "stage": "stage5_beam_search",
                "split": split,
                "model": model_name,
                "lora_path": lora_path,
                "prm_path": prm_path,
                "beam_width": beam_width,
                "branch_factor": branch_factor,
                "score_agg": score_agg,
                "temperature": temperature,
                "max_turns": max_turns,
            },
            reinit=True,
        )
        flat: dict[str, Any] = {}
        for source_name, m in metrics_by_source.items():
            for k, v in m.items():
                flat[f"{split}/beam_search/{source_name}/{k}"] = v
        wandb.log(flat)

        if samples:
            table = wandb.Table(
                columns=[
                    "question_id",
                    "source",
                    "question",
                    "gold_answer",
                    "predicted_answer",
                    "em",
                    "f1",
                    "num_turns",
                    "selected_prm_score",
                ]
            )
            for s in samples:
                table.add_data(
                    s.get("question_id", ""),
                    s.get("source", ""),
                    s.get("question", ""),
                    s.get("gold_answer", ""),
                    s.get("predicted_answer", ""),
                    s.get("em", 0.0),
                    s.get("f1", 0.0),
                    s.get("num_turns", 0),
                    s.get("selected_prm_score", 0.0),
                )
            wandb.log({f"{split}/beam_search_samples": table})

        run_url = getattr(run, "url", None)
        run.finish()
        return str(run_url) if run_url else None
    except Exception as exc:
        print(f"[W&B] Warning: logging failed ({exc}); continuing.")
        return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 5: Step-level PRM-guided Beam Search.")
    parser.add_argument("--config", type=str, default="configs/beam_search.yaml")
    parser.add_argument("--env-config", type=str, default="configs/env.yaml")
    parser.add_argument("--split", type=str, default=None, choices=["train", "val", "test"])
    parser.add_argument("--model", type=str, default=None, help="Override policy base model.")
    parser.add_argument("--lora-path", type=str, default=None, help="Override policy LoRA checkpoint.")
    parser.add_argument("--prm-path", type=str, default=None, help="Override trained PRM checkpoint dir.")
    parser.add_argument("--beam-width", "-B", type=int, default=None, help="Number of surviving beams per turn.")
    parser.add_argument("--branch-factor", "-K", type=int, default=None, help="Expansions sampled per active beam.")
    parser.add_argument("--score-agg", type=str, default=None, choices=list(SUPPORTED_AGGREGATIONS))
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None, help="Questions processed concurrently per chunk.")
    parser.add_argument("--prm-batch-size", type=int, default=None, help="Prefixes per PRM scoring micro-batch.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=None, help="vLLM GPU memory fraction (default 0.45).")
    parser.add_argument(
        "--prm-offload",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep PRM on CPU and move to GPU only during batch scoring (default True for L4/T4 safety).",
    )
    parser.add_argument(
        "--vllm-sleep-mode",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Offload vLLM to CPU via sleep mode while PRM scores (auto-enabled on <18GB GPUs such as T4).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on evaluation questions.")
    parser.add_argument("--no-stratify", action="store_true", help="Take first --limit questions without source stratification.")
    parser.add_argument("--output", type=str, default=None, help="Override output JSONL path.")
    parser.add_argument("--resume", action="store_true", help="Force resume from existing output JSONL.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing output JSONL and rerun.")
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
    bs_cfg = cfg.get("beam_search", {})
    eval_cfg = cfg.get("eval", {})

    split_name = str(args.split or eval_cfg.get("split", "test"))
    base_model = str(args.model or policy_cfg.get("base_model", "Qwen/Qwen2.5-3B-Instruct"))
    raw_lora = args.lora_path if args.lora_path is not None else policy_cfg.get("lora_path")
    lora_path = resolve_lora_path(raw_lora)
    ckpt_tag = lora_ckpt_tag(lora_path)
    prm_path = str(args.prm_path or prm_cfg.get("model_path", "/content/drive/MyDrive/agentic_rl_prm/checkpoints/prm/best"))

    beam_width = int(args.beam_width or bs_cfg.get("beam_width", 2))
    branch_factor = int(args.branch_factor or bs_cfg.get("branch_factor", 2))
    score_agg = str(args.score_agg or bs_cfg.get("score_agg", prm_cfg.get("score_agg", "min")))
    max_turns = int(args.max_turns or bs_cfg.get("max_turns", 5))
    max_seq_len = int(args.max_seq_len or bs_cfg.get("max_seq_len", policy_cfg.get("max_seq_len", 2560)))
    max_new_tokens = int(args.max_tokens or policy_cfg.get("max_new_tokens_per_turn", 512))
    temperature = float(args.temperature if args.temperature is not None else policy_cfg.get("temperature", 0.7))
    top_p = float(args.top_p if args.top_p is not None else policy_cfg.get("top_p", 0.9))
    batch_size = int(args.batch_size or bs_cfg.get("batch_size", 8))
    prm_batch_size = int(args.prm_batch_size or prm_cfg.get("beam_search_batch_size", 4))
    gpu_mem_util = float(
        args.gpu_memory_utilization
        if args.gpu_memory_utilization is not None
        else policy_cfg.get("beam_search_gpu_memory_utilization", 0.45)
    )
    enforce_eager = bool(policy_cfg.get("enforce_eager", True))
    max_lora_rank = int(policy_cfg.get("max_lora_rank", 64))
    max_num_seqs = int(policy_cfg.get("vllm_max_num_seqs", 64))
    seed = int(args.seed if args.seed is not None else bs_cfg.get("seed", 42))
    prm_offload = bool(args.prm_offload) if args.prm_offload is not None else bool(prm_cfg.get("offload_to_cpu", True))
    gpu_total_gb = (
        float(torch.cuda.get_device_properties(0).total_memory) / (1024.0**3)
        if torch.cuda.is_available()
        else 0.0
    )
    use_vllm_sleep = (
        bool(args.vllm_sleep_mode)
        if args.vllm_sleep_mode is not None
        else (0.0 < gpu_total_gb < 18.0)
    )
    if use_vllm_sleep and args.gpu_memory_utilization is None:
        gpu_mem_util = max(gpu_mem_util, 0.70)
    torch_dtype = str(prm_cfg.get("torch_dtype", "bfloat16"))
    attn_impl = str(prm_cfg.get("attn_implementation", "sdpa"))

    limit = args.limit if args.limit is not None else (10 if args.smoke_test else None)
    use_resume = (not args.no_resume) and (bool(eval_cfg.get("resume", True)) or args.resume)

    artifacts_dir = resolve_artifacts_dir(env_cfg)
    split_path = artifacts_dir / "splits" / f"{split_name}.jsonl"
    all_questions = read_jsonl(split_path)
    questions = select_eval_subset(all_questions, limit, stratified=not args.no_stratify)

    out_dir = resolve_stage5_output_dir(cfg)
    prefix = f"beam_B{beam_width}_K{branch_factor}_{score_agg}_{ckpt_tag}_{split_name}" + (
        "_smoke" if args.smoke_test else ""
    )
    output_jsonl = Path(args.output) if args.output else (out_dir / f"{prefix}.jsonl")
    summary_path = output_jsonl.with_name(f"{output_jsonl.stem}_summary.json")

    print(
        f"[BeamSearch Init] split={split_name} | questions={len(questions)}/{len(all_questions)} | "
        f"B={beam_width} | K={branch_factor} | agg={score_agg} | prm_offload={prm_offload} | "
        f"vllm_sleep={use_vllm_sleep} | model={base_model} | lora={lora_path} | prm={prm_path} | vllm_mem={gpu_mem_util}"
    )

    completed_before = load_jsonl_records_by_qid(output_jsonl) if use_resume else {}
    pending_count = sum(1 for idx, q in enumerate(questions) if str(q.get("id", idx)) not in completed_before)

    if pending_count == 0:
        print(f"[BeamSearch] All {len(questions)} questions already present in {output_jsonl}; skipping model load.")
        episodes = run_beam_search(
            questions,
            env_factory=lambda: MultiTurnAgentEnv(max_turns=max_turns),
            generate_fn=lambda prompts, seeds=None: [],
            score_fn=lambda trajs: [],
            beam_width=beam_width,
            branch_factor=branch_factor,
            max_turns=max_turns,
            score_agg=score_agg,
            batch_size=batch_size,
            output_jsonl=output_jsonl,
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
                enable_sleep_mode=use_vllm_sleep,
                enable_lora=bool(lora_path),
                max_lora_rank=max_lora_rank,
                enforce_eager=enforce_eager,
                max_num_seqs=max(max_num_seqs, batch_size * beam_width * branch_factor),
                lora_path=lora_path,
                seed=seed,
            )
            prm_device = "cpu" if prm_offload else ("cuda:0" if torch.cuda.is_available() else "cpu")
            prm_model, prm_tokenizer, _prm_meta = load_prm_checkpoint(
                prm_path,
                base_model=base_model,
                device=prm_device,
                torch_dtype=torch_dtype,
                attn_implementation=attn_impl,
            )
            prm_scorer = OffloadablePRMScorer(
                prm_model,
                prm_tokenizer,
                max_seq_len=max_seq_len,
                batch_size=prm_batch_size,
                offload_to_cpu=prm_offload,
                vllm_engine=engine,
            )
            episodes = run_beam_search(
                questions,
                env_factory=env_factory,
                generate_fn=lambda prompts, seeds: engine.generate_batch(
                    prompts,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_new_tokens,
                    seeds=seeds,
                ),
                score_fn=prm_scorer.score,
                prompt_formatter=engine.format_messages,
                beam_width=beam_width,
                branch_factor=branch_factor,
                max_turns=max_turns,
                score_agg=score_agg,
                batch_size=batch_size,
                output_jsonl=output_jsonl,
                resume=use_resume,
                split_name=split_name,
                seed=seed,
            )
        finally:
            retriever.close()
            release_vllm_engine(engine)
            engine = None

    metrics_by_source = compute_metrics_by_source(episodes)
    samples = select_sample_trajectories(episodes, num_success=1, num_fail=2)

    wandb_url: str | None = None
    if not args.no_wandb and not args.smoke_test:
        wandb_url = _log_beam_search_to_wandb(
            metrics_by_source,
            samples,
            split=split_name,
            model_name=base_model,
            lora_path=lora_path,
            prm_path=prm_path,
            beam_width=beam_width,
            branch_factor=branch_factor,
            score_agg=score_agg,
            temperature=temperature,
            max_turns=max_turns,
            project=str(eval_cfg.get("wandb_project", "agentic-rl-prm")),
        )

    summary_payload = {
        "stage": "stage5_beam_search",
        "split": split_name,
        "num_questions": len(episodes),
        "beam_width": beam_width,
        "branch_factor": branch_factor,
        "score_agg": score_agg,
        "prm_offload": prm_offload,
        "model": base_model,
        "lora_path": lora_path,
        "prm_path": prm_path,
        "temperature": temperature,
        "top_p": top_p,
        "max_turns": max_turns,
        "max_seq_len": max_seq_len,
        "output_jsonl": str(output_jsonl),
        "wandb_url": wandb_url,
        "metrics": metrics_by_source,
    }
    write_json_atomic(summary_path, summary_payload)

    print(
        "\n"
        + format_metrics_table(
            metrics_by_source,
            title=f"Stage 5 Beam Search (B={beam_width}, K={branch_factor}, agg={score_agg}) | {ckpt_tag} | split={split_name}",
        )
        + "\n"
    )
    print("=== STAGE5_BEAM_SEARCH_SUMMARY_BEGIN ===")
    print(json.dumps(summary_payload, indent=2, ensure_ascii=False))
    print("=== STAGE5_BEAM_SEARCH_SUMMARY_END ===")


if __name__ == "__main__":
    main()
