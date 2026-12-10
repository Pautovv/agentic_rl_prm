"""Unified multi-turn evaluation runner via vLLM (zero_shot, grpo, majority_voting, beam_search)."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable

# Prevent JAX/XLA/TF from preallocating GPU VRAM in vLLM processes on Colab
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("USE_JAX", "0")

from env.gym_env import MultiTurnAgentEnv
from env.retriever import HybridRetriever
from eval.metrics import (
    compute_em,
    compute_f1,
    compute_metrics_by_source,
    format_metrics_table,
    normalize_answer,
    select_sample_trajectories,
    summarize_episode,
)
from utils.config import load_config, load_env_file, resolve_artifacts_dir, resolve_project_root
from utils.io import ensure_dir, read_jsonl, write_json_atomic

STOP_SEQUENCES = ["</tool_call>", "</answer>"]
SUPPORTED_MODES = ("zero_shot", "grpo", "majority_voting", "beam_search")
CHAT_SPECIAL_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|end_of_text|>")


def clean_model_output(text: str) -> str:
    """Strip chat/EOS special tokens while preserving XML protocol tags (`</tool_call>`, `</answer>`)."""
    cleaned = text
    for tok in CHAT_SPECIAL_TOKENS:
        cleaned = cleaned.replace(tok, "")
    return cleaned.strip()


def resolve_eval_dir(cfg: dict[str, Any]) -> Path:
    """Return eval output directory on Google Drive (or local artifacts/eval)."""
    proj_root = resolve_project_root(cfg)
    if str(proj_root).startswith("/content/drive"):
        return ensure_dir(proj_root / "eval")
    return ensure_dir(resolve_artifacts_dir(cfg) / "eval")


def build_sampling_kwargs(
    mode: str,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Build vLLM SamplingParams kwargs with required XML stop strings included."""
    effective_temp = float(temperature)
    effective_top_p = 1.0 if effective_temp == 0.0 else float(top_p)
    return {
        "temperature": effective_temp,
        "top_p": effective_top_p,
        "max_tokens": int(max_tokens),
        "stop": list(STOP_SEQUENCES),
        "include_stop_str_in_output": True,
        "skip_special_tokens": False,
        "seed": int(seed),
    }


def load_completed_episodes(jsonl_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load already-evaluated episodes keyed by question_id, tolerating partial trailing lines."""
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
                print(f"[Resume] Skipping corrupted JSONL line {line_num} in {path}.")
                continue
            qid = rec.get("question_id") or rec.get("id")
            if qid is not None:
                completed[str(qid)] = rec
    return completed


def append_episodes_jsonl(jsonl_path: str | Path, episodes: list[dict[str, Any]]) -> None:
    """Append episode records to JSONL and fsync for Drive crash-safety."""
    if not episodes:
        return
    path = Path(jsonl_path)
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _model_short_tag(model_name: str) -> str:
    lower = model_name.lower()
    m = re.search(r"(\d+(?:\.\d+)?b)", lower)
    return m.group(1) if m else "model"


def resolve_lora_path(lora_path: str | None) -> str | None:
    """Resolve optional LoRA directory, supporting both `step_XXXXX` and `step_XXXXX/adapter`."""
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
    raise FileNotFoundError(f"LoRA adapter directory not found: {lora_path}")


def _lora_ckpt_tag(lora_path: str | None) -> str | None:
    if not lora_path:
        return None
    p = Path(lora_path)
    return p.parent.name if p.name == "adapter" and p.parent.name else p.name


class VLLMGenerator:
    """Lazy-loading vLLM wrapper with Qwen chat formatting and length protection."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        *,
        lora_path: str | None = None,
        max_model_len: int = 8192,
        gpu_memory_utilization: float = 0.80,
        max_new_tokens: int = 512,
        enforce_eager: bool = False,
        seed: int = 42,
    ) -> None:
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self._SamplingParams = SamplingParams
        self.model_name = model_name
        self.lora_path = lora_path
        self.max_model_len = int(max_model_len)
        self.max_new_tokens = int(max_new_tokens)

        token = os.environ.get("HF_TOKEN") or None
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)

        llm_kwargs: dict[str, Any] = {
            "model": model_name,
            "dtype": "bfloat16",
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "enforce_eager": bool(enforce_eager),
            "seed": int(seed),
            "trust_remote_code": False,
        }
        if lora_path:
            from vllm.lora.request import LoRARequest

            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_lora_rank"] = 64
            self.lora_request = LoRARequest("eval_adapter", 1, lora_path)
        else:
            self.lora_request = None

        self.llm = LLM(**llm_kwargs)

    def format_messages(self, messages: list[dict[str, str]]) -> str:
        """Apply chat template and trim oversized tool observations if near context limit."""
        budget = max(self.max_model_len - self.max_new_tokens - 64, 512)
        msgs = [dict(m) for m in messages]
        prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if len(self.tokenizer.encode(prompt, add_special_tokens=False)) <= budget:
            return prompt

        # Trim oldest user <tool_response> blocks (preserving system + initial question)
        for idx in range(2, len(msgs)):
            if msgs[idx].get("role") == "user" and "<tool_response>" in msgs[idx].get("content", ""):
                msgs[idx]["content"] = "<tool_response>\n[earlier observation truncated for context length]\n</tool_response>"
                prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                if len(self.tokenizer.encode(prompt, add_special_tokens=False)) <= budget:
                    return prompt
        return prompt

    def generate_batch(self, prompts: list[str], sampling_kwargs: dict[str, Any]) -> list[str]:
        """Generate one completion per prompt using vLLM."""
        if not prompts:
            return []
        params = self._SamplingParams(**sampling_kwargs)
        gen_kwargs: dict[str, Any] = {"use_tqdm": False}
        if self.lora_request is not None:
            gen_kwargs["lora_request"] = self.lora_request
        req_outputs = self.llm.generate(prompts, params, **gen_kwargs)
        results: list[str] = []
        for out in req_outputs:
            if not out.outputs:
                results.append("")
                continue
            comp = out.outputs[0]
            cleaned = clean_model_output(comp.text)
            stop_reason = getattr(comp, "stop_reason", None)
            if isinstance(stop_reason, str) and stop_reason in STOP_SEQUENCES and not cleaned.endswith(stop_reason):
                cleaned = f"{cleaned}{stop_reason}"
            results.append(cleaned)
        return results


def _default_prompt_formatter(messages: list[dict[str, str]]) -> str:
    """Fallback plain prompt formatter used in unit tests without a HF tokenizer."""
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages) + "\n\n[assistant]\n"


def _run_single_rollout_batch(
    batch_items: list[dict[str, Any]],
    *,
    env_factory: Callable[[], MultiTurnAgentEnv],
    prompt_formatter: Callable[[list[dict[str, str]]], str],
    generate_fn: Callable[[list[str]], list[str]],
    max_turns: int,
    split_name: str,
    mode: str,
) -> list[dict[str, Any]]:
    """Run one batched multi-turn rollout for each question in batch_items."""
    envs: list[MultiTurnAgentEnv] = []
    step_logs: list[list[dict[str, Any]]] = [[] for _ in batch_items]

    for item in batch_items:
        env = env_factory()
        env.reset(
            question=item["question"],
            gold_answer=item.get("answer"),
            answer_aliases=item.get("answer_aliases"),
            metadata={"id": item.get("id"), "source": item.get("source")},
        )
        envs.append(env)

    for _turn in range(max_turns):
        active_indices = [i for i, env in enumerate(envs) if not env.done]
        if not active_indices:
            break
        prompts = [prompt_formatter(envs[i].messages) for i in active_indices]
        raw_outputs = generate_fn(prompts)
        if len(raw_outputs) != len(active_indices):
            raise RuntimeError(
                f"generate_fn returned {len(raw_outputs)} outputs for {len(active_indices)} prompts."
            )
        for idx, raw_out in zip(active_indices, raw_outputs):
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
                    "format_valid": bool(step_res.info.get("format_valid", False)),
                    "observation": step_res.observation,
                }
            )

    episodes: list[dict[str, Any]] = []
    for item, steps in zip(batch_items, step_logs):
        raw_ep = {
            "question_id": str(item["id"]),
            "source": str(item.get("source", "unknown")),
            "split": split_name,
            "mode": mode,
            "question": item["question"],
            "gold_answer": item.get("answer", ""),
            "answer_aliases": list(item.get("answer_aliases") or []),
            "gold_titles": list(item.get("gold_titles") or []),
            "steps": steps,
        }
        episodes.append(summarize_episode(raw_ep))
    return episodes


def _aggregate_majority_vote(
    item: dict[str, Any],
    rollouts: list[dict[str, Any]],
    split_name: str,
) -> dict[str, Any]:
    """Select majority-voted normalized answer across sampled rollouts."""
    answered_rollouts = [r for r in rollouts if r.get("answered") and str(r.get("predicted_answer", "")).strip()]
    if not answered_rollouts:
        chosen = dict(rollouts[0])
        chosen["mode"] = "majority_voting"
        chosen["num_samples"] = len(rollouts)
        chosen["vote_counts"] = {}
        return summarize_episode(chosen)

    counts: Counter[str] = Counter()
    first_raw_for_norm: dict[str, str] = {}
    first_rollout_for_norm: dict[str, dict[str, Any]] = {}
    for r in answered_rollouts:
        ans = str(r["predicted_answer"]).strip()
        norm = normalize_answer(ans)
        counts[norm] += 1
        first_raw_for_norm.setdefault(norm, ans)
        first_rollout_for_norm.setdefault(norm, r)

    # Counter.most_common preserves insertion order for ties
    winning_norm, _ = counts.most_common(1)[0]
    winning_ans = first_raw_for_norm[winning_norm]
    base_ep = dict(first_rollout_for_norm[winning_norm])

    golds = [str(item.get("answer", ""))] + [str(a) for a in (item.get("answer_aliases") or []) if a]
    base_ep["mode"] = "majority_voting"
    base_ep["split"] = split_name
    base_ep["predicted_answer"] = winning_ans
    base_ep["answered"] = True
    base_ep["em"] = round(compute_em(winning_ans, golds), 6)
    base_ep["f1"] = round(compute_f1(winning_ans, golds), 6)
    base_ep["num_samples"] = len(rollouts)
    base_ep["vote_counts"] = dict(counts)
    return base_ep


def run_batched_episodes(
    questions: list[dict[str, Any]],
    *,
    env_factory: Callable[[], MultiTurnAgentEnv],
    prompt_formatter: Callable[[list[dict[str, str]]], str] | None = None,
    generate_fn: Callable[[list[str]], list[str]],
    max_turns: int = 5,
    batch_size: int = 64,
    output_jsonl: str | Path | None = None,
    resume: bool = True,
    split_name: str = "val",
    mode: str = "zero_shot",
    num_samples: int = 1,
    beam_scorer: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate questions in batches with multi-turn interaction and JSONL resume support."""
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {SUPPORTED_MODES}.")
    if mode == "beam_search" and beam_scorer is None:
        raise NotImplementedError("beam_search mode requires a PRM beam_scorer (Stage 4).")

    fmt = prompt_formatter or _default_prompt_formatter
    out_path = Path(output_jsonl) if output_jsonl is not None else None
    completed_map = load_completed_episodes(out_path) if (resume and out_path is not None) else {}
    if not resume and out_path is not None and out_path.exists():
        out_path.unlink()

    pending = [q for q in questions if str(q["id"]) not in completed_map]
    if completed_map:
        print(f"[Resume] Found {len(completed_map)} completed episodes in {out_path}; {len(pending)} remaining.")

    newly_completed: list[dict[str, Any]] = []
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        if mode == "majority_voting" and num_samples > 1:
            per_q_rollouts: list[list[dict[str, Any]]] = [[] for _ in batch]
            for _s in range(num_samples):
                sample_eps = _run_single_rollout_batch(
                    batch,
                    env_factory=env_factory,
                    prompt_formatter=fmt,
                    generate_fn=generate_fn,
                    max_turns=max_turns,
                    split_name=split_name,
                    mode=mode,
                )
                for i, ep in enumerate(sample_eps):
                    per_q_rollouts[i].append(ep)
            batch_eps = [
                _aggregate_majority_vote(item, rollouts, split_name)
                for item, rollouts in zip(batch, per_q_rollouts)
            ]
        elif mode == "beam_search":
            batch_eps = beam_scorer(
                batch,
                env_factory=env_factory,
                prompt_formatter=fmt,
                generate_fn=generate_fn,
                max_turns=max_turns,
                split_name=split_name,
            )
        else:
            batch_eps = _run_single_rollout_batch(
                batch,
                env_factory=env_factory,
                prompt_formatter=fmt,
                generate_fn=generate_fn,
                max_turns=max_turns,
                split_name=split_name,
                mode=mode,
            )

        if out_path is not None:
            append_episodes_jsonl(out_path, batch_eps)
        for ep in batch_eps:
            completed_map[str(ep["question_id"])] = ep
        newly_completed.extend(batch_eps)
        done_count = min(start + len(batch), len(pending))
        print(f"[Eval:{split_name}] Progress {done_count}/{len(pending)} newly evaluated.")

    # Return in deterministic input question order
    ordered: list[dict[str, Any]] = []
    for q in questions:
        qid = str(q["id"])
        if qid in completed_map:
            ordered.append(summarize_episode(completed_map[qid]))
    return ordered


def _log_to_wandb(
    metrics_by_source: dict[str, dict[str, Any]],
    samples: list[dict[str, Any]],
    *,
    mode: str,
    split: str,
    model_name: str,
    temperature: float,
    max_turns: int,
    lora_path: str | None = None,
) -> str | None:
    """Log summary metrics and sample trajectories to Weights & Biases."""
    try:
        import wandb
    except ImportError:
        print("[W&B] wandb not installed; skipping W&B logging.")
        return None

    api_key = os.environ.get("WANDB_API_KEY")
    project = os.environ.get("WANDB_PROJECT", "agentic-rl-prm")
    ckpt_tag = _lora_ckpt_tag(lora_path)
    try:
        if api_key:
            wandb.login(key=api_key, relogin=False)
        run_name = (
            f"{mode}_{_model_short_tag(model_name)}_{ckpt_tag}_{split}"
            if ckpt_tag
            else f"{mode}_{_model_short_tag(model_name)}_{split}"
        )
        run = wandb.init(
            project=project,
            name=run_name,
            config={
                "mode": mode,
                "split": split,
                "model": model_name,
                "lora_path": lora_path,
                "temperature": temperature,
                "max_turns": max_turns,
            },
            reinit=True,
        )
        flat: dict[str, Any] = {}
        for group_name, group_metrics in metrics_by_source.items():
            for k, v in group_metrics.items():
                flat[f"{split}/{group_name}/{k}"] = v
        wandb.log(flat)

        if samples:
            table = wandb.Table(
                columns=["question_id", "source", "question", "gold_answer", "predicted_answer", "em", "f1", "num_turns"]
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
                )
            wandb.log({f"{split}/sample_trajectories": table})

        run_url = getattr(run, "url", None)
        run.finish()
        return str(run_url) if run_url else None
    except Exception as exc:
        print(f"[W&B] Warning: logging failed ({exc}); continuing.")
        return None


def _format_sample_report(samples: list[dict[str, Any]]) -> str:
    """Format selected trajectories cleanly for console inspection."""
    blocks: list[str] = []
    for idx, ep in enumerate(samples, start=1):
        status = "SUCCESS" if ep.get("em", 0.0) >= 1.0 else "FAIL"
        lines = [
            f"--- Trajectory {idx} [{status}] id={ep.get('question_id')} source={ep.get('source')} "
            f"EM={ep.get('em')} F1={ep.get('f1')} turns={ep.get('num_turns')} ---",
            f"Question: {ep.get('question')}",
            f"Gold Answer: {ep.get('gold_answer')} | Predicted: {ep.get('predicted_answer')!r}",
        ]
        for step in ep.get("steps") or []:
            lines.append(
                f"  [Turn {step.get('turn')} | {step.get('action_kind')} | valid={step.get('format_valid')}] "
                f"Output:\n{step.get('raw_output', '').strip()}"
            )
            if step.get("observation"):
                lines.append(f"  Observation:\n{step.get('observation', '').strip()}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified multi-turn evaluation script via vLLM.")
    parser.add_argument("--config", type=str, default="configs/env.yaml", help="Path to env YAML config.")
    parser.add_argument("--mode", type=str, default="zero_shot", choices=list(SUPPORTED_MODES))
    parser.add_argument("--split", type=str, default="val", choices=["val", "test", "train"])
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        choices=["val", "test", "train"],
        help="Optional list of splits to evaluate sequentially in one vLLM session.",
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="Model name or path.")
    parser.add_argument("--lora-path", type=str, default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--enforce-eager", action="store_true", help="Disable CUDA graph capture in vLLM (recommended on L4).")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-samples", type=int, default=1, help="Samples per question for majority_voting.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of questions to evaluate.")
    parser.add_argument("--output", type=str, default=None, help="Override output JSONL path.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing JSONL and rerun from scratch.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging.")
    parser.add_argument("--show-samples", type=int, default=3, help="Print sample trajectories (1 success + 2 fail).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    load_env_file()
    cfg = load_config(args.config)
    artifacts_dir = resolve_artifacts_dir(cfg)
    eval_dir = resolve_eval_dir(cfg)

    resolved_lora_path = resolve_lora_path(args.lora_path)
    ckpt_tag = _lora_ckpt_tag(resolved_lora_path)
    splits_to_run = args.splits if args.splits else [args.split]
    tag = _model_short_tag(args.model)
    max_turns = int(args.max_turns or cfg.get("gym", {}).get("max_turns", 5))
    sandbox_cfg = cfg.get("sandbox", {})

    generator = VLLMGenerator(
        model_name=args.model,
        lora_path=resolved_lora_path,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_new_tokens=args.max_tokens,
        enforce_eager=args.enforce_eager,
        seed=args.seed,
    )
    retriever = HybridRetriever.from_config(cfg, index_dir=artifacts_dir)
    sampling_kwargs = build_sampling_kwargs(
        mode=args.mode,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    def env_factory() -> MultiTurnAgentEnv:
        return MultiTurnAgentEnv(
            retriever=retriever,
            max_turns=max_turns,
            sandbox_cfg=sandbox_cfg,
        )

    try:
        for split_name in splits_to_run:
            split_path = artifacts_dir / "splits" / f"{split_name}.jsonl"
            questions = read_jsonl(split_path)
            if args.limit is not None:
                questions = questions[: args.limit]

            default_name = (
                f"{args.mode}_{tag}_{ckpt_tag}_{split_name}.jsonl"
                if ckpt_tag
                else f"{args.mode}_{tag}_{split_name}.jsonl"
            )
            output_jsonl = (
                Path(args.output)
                if (args.output and len(splits_to_run) == 1)
                else (eval_dir / default_name)
            )
            summary_path = output_jsonl.with_name(f"{output_jsonl.stem}_summary.json")

            episodes = run_batched_episodes(
                questions,
                env_factory=env_factory,
                prompt_formatter=generator.format_messages,
                generate_fn=lambda prompts: generator.generate_batch(prompts, sampling_kwargs),
                max_turns=max_turns,
                batch_size=args.batch_size,
                output_jsonl=output_jsonl,
                resume=not args.no_resume,
                split_name=split_name,
                mode=args.mode,
                num_samples=args.num_samples,
            )

            metrics_by_source = compute_metrics_by_source(episodes)
            samples = (
                select_sample_trajectories(episodes, num_success=1, num_fail=2)
                if args.show_samples > 0
                else []
            )

            wandb_url: str | None = None
            if not args.no_wandb:
                wandb_url = _log_to_wandb(
                    metrics_by_source,
                    samples,
                    mode=args.mode,
                    split=split_name,
                    model_name=args.model,
                    temperature=args.temperature,
                    max_turns=max_turns,
                    lora_path=resolved_lora_path,
                )

            summary_payload = {
                "mode": args.mode,
                "split": split_name,
                "model": args.model,
                "lora_path": resolved_lora_path,
                "temperature": args.temperature,
                "max_turns": max_turns,
                "output_jsonl": str(output_jsonl),
                "wandb_url": wandb_url,
                "metrics": metrics_by_source,
            }
            write_json_atomic(summary_path, summary_payload)

            print(
                format_metrics_table(
                    metrics_by_source,
                    title=f"{args.mode} | {args.model} | split={split_name}",
                )
            )
            print(f"=== STAGE2_EVAL_SUMMARY_BEGIN ({split_name}) ===")
            print(json.dumps(summary_payload, indent=2, ensure_ascii=False))
            print(f"=== STAGE2_EVAL_SUMMARY_END ({split_name}) ===")

            if samples:
                print(f"=== STAGE2_SAMPLES_BEGIN ({split_name}) ===")
                print(_format_sample_report(samples))
                print(f"=== STAGE2_SAMPLES_END ({split_name}) ===")
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
