"""Stage 3 Multi-Turn GRPO trainer (PyTorch/PEFT + vLLM sleep mode + KL via disable_adapter)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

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
import torch.nn.functional as F

from env.gym_env import MultiTurnAgentEnv
from env.retriever import HybridRetriever
from rl.rewards import RewardConfig
from rl.rollout_engine import (
    RolloutTrajectory,
    VLLMRolloutEngine,
    format_loss_mask_example,
    generate_rollout_groups,
)
from utils.config import load_config, load_env_file, resolve_artifacts_dir, resolve_project_root
from utils.io import ensure_dir, read_jsonl, write_json_atomic


def detect_gpu_profile(cfg: dict[str, Any]) -> dict[str, Any]:
    """Inspect active GPU VRAM and fall back to L4 micro-batch/seq-len when VRAM < 36 GB."""
    train_cfg = cfg.get("training", {})
    rollout_cfg = cfg.get("rollout", {})

    default_mb = int(train_cfg.get("micro_batch_size", 2))
    l4_mb = int(train_cfg.get("l4_micro_batch_size", 1))
    default_seq = int(rollout_cfg.get("max_model_len", 4096))
    l4_seq = int(train_cfg.get("l4_max_seq_len", 3072))
    default_vllm_util = float(rollout_cfg.get("gpu_memory_utilization", 0.35))
    l4_vllm_util = float(train_cfg.get("l4_gpu_memory_utilization", 0.45))

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        total_gb = float(props.total_memory) / (1024.0**3)
        gpu_name = str(props.name)
        is_l4_fallback = total_gb < 36.0
        micro_batch_size = l4_mb if is_l4_fallback else default_mb
        max_seq_len = min(default_seq, l4_seq) if is_l4_fallback else default_seq
        vllm_gpu_util = max(default_vllm_util, l4_vllm_util) if is_l4_fallback else default_vllm_util
        enforce_eager = is_l4_fallback
    else:
        total_gb = 0.0
        gpu_name = "cpu"
        is_l4_fallback = False
        micro_batch_size = default_mb
        max_seq_len = default_seq
        vllm_gpu_util = default_vllm_util
        enforce_eager = False

    return {
        "gpu_name": gpu_name,
        "total_vram_gb": round(total_gb, 2),
        "is_l4_fallback": is_l4_fallback,
        "micro_batch_size": max(1, micro_batch_size),
        "max_seq_len": max(512, max_seq_len),
        "vllm_gpu_memory_utilization": round(vllm_gpu_util, 3),
        "vllm_enforce_eager": enforce_eager,
    }


def sample_vram_used_gb() -> float:
    """Measure true CUDA memory occupied on device 0 (including vLLM allocations)."""
    if not torch.cuda.is_available():
        return 0.0
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    used_mem_info = float(total_bytes - free_bytes) / (1024.0**3)
    reserved_torch = float(torch.cuda.max_memory_reserved()) / (1024.0**3)
    return max(used_mem_info, reserved_torch)


def compute_per_token_logps(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute per-token log-probabilities in sequence chunks to avoid full fp32 vocab softmax VRAM spikes."""
    batch_size, seq_len, vocab_size = logits.shape
    chunks: list[torch.Tensor] = []
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        logits_c = logits[:, start:end, :].float()
        targets_c = target_ids[:, start:end]
        nll = F.cross_entropy(
            logits_c.reshape(-1, vocab_size),
            targets_c.reshape(-1),
            reduction="none",
        )
        chunks.append(-nll.view(batch_size, end - start))
    return torch.cat(chunks, dim=1)


def compute_grpo_loss(
    logp_theta: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor,
    shift_mask: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute clipped GRPO policy loss + unbiased k3 KL penalty strictly over `shift_mask == 1` tokens."""
    mask = shift_mask.float()
    valid_count = mask.sum()
    denom = torch.clamp(valid_count, min=1.0)

    adv = advantages.view(-1, 1).float().to(device=logp_theta.device)
    log_ratio = torch.clamp(logp_theta.float() - logp_old.float(), min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps))
    pg_loss_tok = -torch.minimum(ratio * adv, clipped_ratio * adv)

    log_ref_diff = torch.clamp(logp_ref.float() - logp_theta.float(), min=-20.0, max=20.0)
    kl_tok = torch.exp(log_ref_diff) - log_ref_diff - 1.0

    total_tok = pg_loss_tok + float(kl_coef) * kl_tok
    mean_loss = (total_tok * mask).sum() / denom
    mean_pg_loss = (pg_loss_tok * mask).sum() / denom
    mean_kl = (kl_tok * mask).sum() / denom
    return mean_loss, mean_pg_loss, mean_kl, valid_count


def collate_microbatch(
    trajectories: Sequence[RolloutTrajectory],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """Dynamically pad a microbatch of trajectories to its own max sequence length."""
    max_len = max(len(t.input_ids) for t in trajectories)
    batch_size = len(trajectories)

    input_ids = torch.full((batch_size, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    loss_mask = torch.zeros((batch_size, max_len), dtype=torch.float32)
    advantages = torch.tensor([float(t.advantage) for t in trajectories], dtype=torch.float32)

    for row_idx, traj in enumerate(trajectories):
        seq_len = len(traj.input_ids)
        input_ids[row_idx, :seq_len] = torch.tensor(traj.input_ids, dtype=torch.long)
        attention_mask[row_idx, :seq_len] = 1
        loss_mask[row_idx, :seq_len] = torch.tensor(traj.loss_mask, dtype=torch.float32)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "loss_mask": loss_mask,
        "advantages": advantages,
    }


def save_checkpoint(
    output_dir: str | Path,
    *,
    global_step: int,
    data_cursor: int,
    model: Any,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    metrics_history: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> Path:
    """Atomically save LoRA adapter + optimizer/scheduler state for crash-safe Drive resume."""
    out_root = ensure_dir(output_dir)
    ckpt_dir = ensure_dir(out_root / f"step_{int(global_step):05d}")
    adapter_dir = ensure_dir(ckpt_dir / "adapter")

    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    state_path = ckpt_dir / "trainer_state.pt"
    fd, tmp_name = tempfile.mkstemp(dir=str(ckpt_dir), prefix=".trainer_state.", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(
            {
                "global_step": int(global_step),
                "data_cursor": int(data_cursor),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "metrics_history": metrics_history,
                "config": cfg,
            },
            tmp_name,
        )
        os.replace(tmp_name, state_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    write_json_atomic(
        out_root / "latest.json",
        {
            "global_step": int(global_step),
            "data_cursor": int(data_cursor),
            "checkpoint_dir": str(ckpt_dir),
            "adapter_dir": str(adapter_dir),
        },
    )
    return ckpt_dir


def find_latest_checkpoint(output_dir: str | Path) -> Path | None:
    """Locate the most recent complete GRPO checkpoint directory under `output_dir`."""
    out_root = Path(output_dir)
    if not out_root.exists():
        return None

    latest_json = out_root / "latest.json"
    if latest_json.exists():
        try:
            payload = json.loads(latest_json.read_text(encoding="utf-8"))
            cand = Path(payload.get("checkpoint_dir", ""))
            if (cand / "adapter").exists() and (cand / "trainer_state.pt").exists():
                return cand
        except Exception:
            pass

    step_dirs = sorted(
        (p for p in out_root.iterdir() if p.is_dir() and p.name.startswith("step_")),
        key=lambda p: p.name,
        reverse=True,
    )
    for cand in step_dirs:
        if (cand / "adapter").exists() and (cand / "trainer_state.pt").exists():
            return cand
    return None


def load_checkpoint(
    ckpt_dir: str | Path,
    *,
    model: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
) -> tuple[int, int, list[dict[str, Any]]]:
    """Restore LoRA weights, optimizer, scheduler, and cursor from `ckpt_dir`."""
    from peft import load_peft_weights, set_peft_model_state_dict

    ckpt_path = Path(ckpt_dir)
    adapter_dir = ckpt_path / "adapter"
    peft_weights = load_peft_weights(str(adapter_dir))
    set_peft_model_state_dict(model, peft_weights)

    state = torch.load(ckpt_path / "trainer_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    global_step = int(state.get("global_step", 0))
    data_cursor = int(state.get("data_cursor", 0))
    history = list(state.get("metrics_history") or [])
    return global_step, data_cursor, history


def _resolve_checkpoint_dir(cfg: dict[str, Any], override: str | None, smoke_test: bool) -> Path:
    if override:
        return ensure_dir(override)
    proj_root = resolve_project_root(cfg)
    if smoke_test:
        if str(proj_root).startswith("/content/drive"):
            return ensure_dir(proj_root / "checkpoints" / "grpo_smoke")
        return ensure_dir(resolve_artifacts_dir(cfg) / "checkpoints" / "grpo_smoke")
    configured = cfg.get("logging", {}).get("output_dir")
    if configured and Path(str(configured)).parent.parent.exists():
        return ensure_dir(configured)
    if str(proj_root).startswith("/content/drive"):
        return ensure_dir(proj_root / "checkpoints" / "grpo")
    return ensure_dir(resolve_artifacts_dir(cfg) / "checkpoints" / "grpo")


def _build_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    *,
    num_warmup_steps: int,
    num_training_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _sync_lora_to_temp(model: Any, tokenizer: Any, sync_root: Path, step: int) -> Path:
    step_dir = ensure_dir(sync_root / f"step_{step:05d}")
    model.save_pretrained(str(step_dir))
    tokenizer.save_pretrained(str(step_dir))
    for old_dir in sync_root.iterdir():
        if old_dir.is_dir() and old_dir != step_dir:
            shutil.rmtree(old_dir, ignore_errors=True)
    return step_dir


def _init_wandb(cfg: dict[str, Any], *, smoke_test: bool, disabled: bool) -> Any:
    if disabled:
        return None
    try:
        import wandb
    except ImportError:
        print("[W&B] wandb not installed; skipping W&B logging.")
        return None

    log_cfg = cfg.get("logging", {})
    api_key = os.environ.get("WANDB_API_KEY")
    project = os.environ.get("WANDB_PROJECT", str(log_cfg.get("wandb_project", "agentic-rl-prm")))
    base_name = str(log_cfg.get("run_name", "grpo-qwen2.5-3b-multiturn"))
    run_name = f"{base_name}-smoke" if smoke_test else base_name
    try:
        if api_key:
            wandb.login(key=api_key, relogin=False)
        return wandb.init(project=project, name=run_name, config=cfg, resume="allow")
    except Exception as exc:
        print(f"[W&B] Warning: failed to init W&B ({exc}); continuing without W&B.")
        return None


def _select_sample_for_report(trajectories: Sequence[RolloutTrajectory]) -> RolloutTrajectory | None:
    if not trajectories:
        return None
    multi_turn = [t for t in trajectories if t.num_tool_calls > 0 and sum(t.loss_mask) > 0]
    if multi_turn:
        multi_turn.sort(key=lambda t: (-int(t.em > 0), -t.num_tool_calls))
        return multi_turn[0]
    valid = [t for t in trajectories if sum(t.loss_mask) > 0]
    return valid[0] if valid else trajectories[0]


def train_grpo(args: argparse.Namespace) -> dict[str, Any]:
    """Run Multi-Turn GRPO training loop."""
    load_env_file()
    grpo_cfg = load_config(args.config)
    env_cfg = load_config(args.env_config)

    model_cfg = grpo_cfg.get("model", {})
    rollout_cfg = grpo_cfg.get("rollout", {})
    train_cfg = grpo_cfg.get("training", {})
    reward_cfg = RewardConfig.from_dict(grpo_cfg.get("reward"))

    seed = int(args.seed or train_cfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    gpu_profile = detect_gpu_profile(grpo_cfg)
    micro_batch_size = int(args.micro_batch_size or gpu_profile["micro_batch_size"])
    max_seq_len = int(args.max_seq_len or gpu_profile["max_seq_len"])
    max_steps = int(args.max_steps or train_cfg.get("max_steps", 400))
    prompts_per_step = int(args.prompts_per_step or train_cfg.get("prompts_per_step", 8))
    group_size = int(args.group_size or rollout_cfg.get("group_size", 6))
    max_turns = int(args.max_turns or rollout_cfg.get("max_turns", 5))
    max_new_tokens = int(rollout_cfg.get("max_new_tokens_per_turn", 512))
    temperature = float(rollout_cfg.get("temperature", 0.7))
    top_p = float(rollout_cfg.get("top_p", 0.95))
    num_grpo_epochs = int(train_cfg.get("num_grpo_epochs", 1))
    kl_coef = float(train_cfg.get("kl_coef", 0.04))
    clip_eps = float(train_cfg.get("clip_eps", 0.2))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    save_steps = int(args.save_steps or train_cfg.get("save_steps", 25))
    lora_r = int(model_cfg.get("lora_r", 16))
    lora_alpha = int(model_cfg.get("lora_alpha", 32))
    lora_dropout = float(model_cfg.get("lora_dropout", 0.05))
    target_modules = list(
        model_cfg.get(
            "lora_target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
    )
    model_name = str(args.model or model_cfg.get("name_or_path", "Qwen/Qwen2.5-3B-Instruct"))

    artifacts_dir = resolve_artifacts_dir(env_cfg)
    split_path = artifacts_dir / "splits" / f"{args.split}.jsonl"
    questions = read_jsonl(split_path)
    if args.limit is not None:
        questions = questions[: int(args.limit)]
    if not questions:
        raise ValueError(f"No training questions found in {split_path}.")

    rng = random.Random(seed)
    shuffled_indices = list(range(len(questions)))
    rng.shuffle(shuffled_indices)
    ordered_questions = [questions[i] for i in shuffled_indices]

    checkpoint_dir = _resolve_checkpoint_dir(grpo_cfg, args.output_dir, args.smoke_test)
    if args.smoke_test and not args.resume:
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
        ensure_dir(checkpoint_dir)

    vllm_gpu_util = float(gpu_profile["vllm_gpu_memory_utilization"])
    vllm_enforce_eager = bool(gpu_profile["vllm_enforce_eager"])

    print(
        f"[GRPO Init] GPU={gpu_profile['gpu_name']} ({gpu_profile['total_vram_gb']:.2f} GB) | "
        f"L4_fallback={gpu_profile['is_l4_fallback']} | micro_batch={micro_batch_size} | "
        f"max_seq_len={max_seq_len} | vllm_util={vllm_gpu_util} | eager={vllm_enforce_eager} | "
        f"G={group_size} | prompts/step={prompts_per_step} | "
        f"max_steps={max_steps} | questions={len(ordered_questions)}"
    )

    retriever = HybridRetriever.from_config(env_cfg, index_dir=artifacts_dir)
    sandbox_cfg = env_cfg.get("sandbox", {})

    def env_factory() -> MultiTurnAgentEnv:
        return MultiTurnAgentEnv(retriever=retriever, max_turns=max_turns, sandbox_cfg=sandbox_cfg)

    vllm_engine = VLLMRolloutEngine(
        model_name=model_name,
        max_model_len=max_seq_len,
        gpu_memory_utilization=vllm_gpu_util,
        max_new_tokens=max_new_tokens,
        enable_sleep_mode=bool(rollout_cfg.get("enable_sleep_mode", True)),
        enable_lora=True,
        max_lora_rank=max(32, lora_r),
        enforce_eager=vllm_enforce_eager,
        max_num_seqs=64 if gpu_profile["is_l4_fallback"] else None,
        seed=seed,
    )
    vllm_engine.sleep(level=1)

    from bitsandbytes.optim import PagedAdamW8bit
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    hf_token = os.environ.get("HF_TOKEN") or None
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation=str(model_cfg.get("attn_implementation", "sdpa")),
        device_map={"": 0} if torch.cuda.is_available() else None,
        token=hf_token,
    )
    base_model.config.use_cache = False
    if bool(train_cfg.get("gradient_checkpointing", True)):
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    peft_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, peft_cfg)
    model.print_trainable_parameters()

    optimizer = PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(train_cfg.get("learning_rate", 1.0e-5)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    warmup_steps = max(1, int(round(max_steps * float(train_cfg.get("warmup_ratio", 0.05)))))
    scheduler = _build_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_steps,
    )

    global_step = 0
    data_cursor = 0
    metrics_history: list[dict[str, Any]] = []
    sync_root = Path("/tmp/grpo_vllm_lora")
    ensure_dir(sync_root)

    should_resume = (not args.no_resume) and (not args.smoke_test or args.resume)
    if should_resume:
        latest_ckpt = find_latest_checkpoint(checkpoint_dir)
        if latest_ckpt is not None:
            global_step, data_cursor, metrics_history = load_checkpoint(
                latest_ckpt,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
            )
            vllm_engine.set_lora_adapter(latest_ckpt / "adapter", version=max(1, global_step))
            print(f"[Resume] Restored checkpoint {latest_ckpt} at global_step={global_step}.")

    wandb_run = _init_wandb(grpo_cfg, smoke_test=args.smoke_test, disabled=args.no_wandb)
    vram_peak_gb = sample_vram_used_gb()
    last_sample_traj: RolloutTrajectory | None = None

    try:
        while global_step < max_steps:
            step_t0 = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            batch_questions: list[dict[str, Any]] = []
            for _ in range(prompts_per_step):
                batch_questions.append(ordered_questions[data_cursor % len(ordered_questions)])
                data_cursor += 1

            # 1. Rollout phase (vLLM awake -> generate G*B trajectories -> vLLM sleep)
            vllm_engine.wake_up()
            rollout_groups, rollout_metrics = generate_rollout_groups(
                batch_questions,
                env_factory=env_factory,
                tokenizer=vllm_engine.tokenizer,
                generate_fn=lambda prompts, seeds: vllm_engine.generate_batch(
                    prompts,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_new_tokens,
                    seeds=seeds,
                ),
                prompt_formatter=vllm_engine.format_messages,
                group_size=group_size,
                max_turns=max_turns,
                max_seq_len=max_seq_len,
                reward_cfg=reward_cfg,
                base_seed=seed,
                step_idx=global_step,
            )
            vram_peak_gb = max(vram_peak_gb, sample_vram_used_gb())
            vllm_engine.sleep(level=1)

            all_trajs = [t for group in rollout_groups for t in group]
            sample_cand = _select_sample_for_report(all_trajs)
            if sample_cand is not None:
                last_sample_traj = sample_cand

            trainable_trajs = [
                t for t in all_trajs if len(t.input_ids) >= 2 and sum(t.loss_mask[1:]) > 0
            ]

            # 2. GRPO update phase (PyTorch/PEFT + reference KL via disable_adapter)
            model.train()
            optimizer.zero_grad(set_to_none=True)

            total_valid_tokens = sum(sum(int(m) for m in t.loss_mask[1:]) for t in trainable_trajs)
            step_loss_val = 0.0
            step_pg_val = 0.0
            step_kl_val = 0.0
            grad_norm_val = 0.0

            if trainable_trajs and total_valid_tokens > 0:
                device = next(model.parameters()).device
                pad_id = int(vllm_engine.tokenizer.pad_token_id)

                for _epoch in range(num_grpo_epochs):
                    for mb_start in range(0, len(trainable_trajs), micro_batch_size):
                        mb_trajs = trainable_trajs[mb_start : mb_start + micro_batch_size]
                        batch = collate_microbatch(mb_trajs, pad_token_id=pad_id)
                        input_ids = batch["input_ids"].to(device)
                        attention_mask = batch["attention_mask"].to(device)
                        shift_mask = batch["loss_mask"][:, 1:].to(device)
                        target_ids = input_ids[:, 1:]
                        advantages = batch["advantages"].to(device)

                        # Reference logprobs with LoRA disabled (0 GB extra VRAM)
                        with torch.no_grad(), model.disable_adapter():
                            ref_out = model(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                use_cache=False,
                            )
                            logp_ref = compute_per_token_logps(ref_out.logits[:, :-1, :], target_ids)
                            del ref_out

                        # Policy logprobs with LoRA enabled
                        pol_out = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        )
                        logp_theta = compute_per_token_logps(pol_out.logits[:, :-1, :], target_ids)
                        del pol_out

                        logp_old = logp_theta.detach()
                        mb_loss, mb_pg, mb_kl, mb_valid = compute_grpo_loss(
                            logp_theta,
                            logp_old,
                            logp_ref,
                            shift_mask,
                            advantages,
                            clip_eps=clip_eps,
                            kl_coef=kl_coef,
                        )
                        weight = mb_valid / float(total_valid_tokens)
                        (mb_loss * weight).backward()

                        w_float = float(weight.detach().item())
                        step_loss_val += float(mb_loss.detach().item()) * w_float
                        step_pg_val += float(mb_pg.detach().item()) * w_float
                        step_kl_val += float(mb_kl.detach().item()) * w_float

                        vram_peak_gb = max(vram_peak_gb, sample_vram_used_gb())
                        del input_ids, attention_mask, shift_mask, target_ids, advantages
                        del logp_ref, logp_theta, logp_old, mb_loss, mb_pg, mb_kl

                grad_norm_t = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_grad_norm,
                )
                grad_norm_val = float(grad_norm_t.item()) if torch.is_tensor(grad_norm_t) else float(grad_norm_t)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            global_step += 1
            sync_dir = _sync_lora_to_temp(model, vllm_engine.tokenizer, sync_root, global_step)
            vllm_engine.set_lora_adapter(sync_dir, version=global_step)

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            step_time_sec = time.perf_counter() - step_t0
            vram_peak_gb = max(vram_peak_gb, sample_vram_used_gb())
            lr_now = float(scheduler.get_last_lr()[0])

            log_record = {
                "step": global_step,
                "reward/mean": round(rollout_metrics["reward_mean"], 6),
                "metrics/em": round(rollout_metrics["em"], 6),
                "metrics/f1": round(rollout_metrics["f1"], 6),
                "metrics/avg_tool_calls": round(rollout_metrics["avg_tool_calls"], 4),
                "metrics/avg_turns": round(rollout_metrics["avg_turns"], 4),
                "metrics/syntax_err_rate": round(rollout_metrics["syntax_err_rate"], 6),
                "metrics/exec_err_rate": round(rollout_metrics["exec_err_rate"], 6),
                "grpo/zero_std_group_fraction": round(rollout_metrics["zero_std_group_fraction"], 6),
                "grpo/kl": round(step_kl_val, 6),
                "train/loss": round(step_loss_val, 6),
                "train/pg_loss": round(step_pg_val, 6),
                "train/grad_norm": round(grad_norm_val, 4),
                "train/lr": lr_now,
                "sys/vram_peak_gb": round(vram_peak_gb, 3),
                "sys/step_time_sec": round(step_time_sec, 2),
            }
            metrics_history.append(log_record)

            print(
                f"[Step {global_step}/{max_steps}] "
                f"reward={log_record['reward/mean']:.4f} | EM={log_record['metrics/em']:.4f} | "
                f"F1={log_record['metrics/f1']:.4f} | tools={log_record['metrics/avg_tool_calls']:.2f} | "
                f"syn_err={log_record['metrics/syntax_err_rate']:.3f} | "
                f"zero_std={log_record['grpo/zero_std_group_fraction']:.3f} | "
                f"kl={log_record['grpo/kl']:.5f} | vram_peak={log_record['sys/vram_peak_gb']:.2f}GB | "
                f"time={log_record['sys/step_time_sec']:.1f}s"
            )

            if wandb_run is not None:
                try:
                    wandb_run.log(log_record, step=global_step)
                except Exception as exc:
                    print(f"[W&B] Warning: log failed at step {global_step}: {exc}")

            if global_step % save_steps == 0 or global_step == max_steps:
                ckpt_saved = save_checkpoint(
                    checkpoint_dir,
                    global_step=global_step,
                    data_cursor=data_cursor,
                    model=model,
                    tokenizer=vllm_engine.tokenizer,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    metrics_history=metrics_history,
                    cfg=grpo_cfg,
                )
                print(f"[Checkpoint] Saved {ckpt_saved}")

        avg_step_time = sum(m["sys/step_time_sec"] for m in metrics_history) / max(len(metrics_history), 1)
        last_metrics = metrics_history[-1] if metrics_history else {}
        summary = {
            "gpu_profile": gpu_profile,
            "steps_completed": len(metrics_history),
            "vram_peak_gb": round(vram_peak_gb, 3),
            "avg_step_time_sec": round(avg_step_time, 2),
            "last_step": last_metrics,
            "checkpoint_dir": str(checkpoint_dir),
            "wandb_url": getattr(wandb_run, "url", None) if wandb_run is not None else None,
        }
        write_json_atomic(checkpoint_dir / "run_summary.json", summary)

        print("=== STAGE3_SMOKE_TEST_REPORT_BEGIN ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if last_sample_traj is not None:
            print("=== DECODED_LOSS_MASK_EXAMPLE_BEGIN ===")
            print(format_loss_mask_example(last_sample_traj, vllm_engine.tokenizer))
            print("=== DECODED_LOSS_MASK_EXAMPLE_END ===")
        print("=== STAGE3_SMOKE_TEST_REPORT_END ===")
        return summary
    finally:
        if wandb_run is not None:
            try:
                wandb_run.finish()
            except Exception:
                pass
        retriever.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 3 Multi-Turn GRPO trainer.")
    parser.add_argument("--config", type=str, default="configs/grpo.yaml")
    parser.add_argument("--env-config", type=str, default="configs/env.yaml")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val"])
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--prompts-per-step", type=int, default=None)
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true", help="Run isolated smoke test without touching prod checkpoints.")
    parser.add_argument("--resume", action="store_true", help="Force resume even in smoke-test mode.")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh ignoring existing checkpoints.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    train_grpo(args)


if __name__ == "__main__":
    main()
