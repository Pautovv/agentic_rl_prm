"""Stage 4: Train Process Reward Model (PRM) on Monte Carlo step rollouts."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

# Must be set before importing torch on Colab
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("USE_JAX", "0")

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from prm.model import (
    ProcessRewardModel,
    build_prm_model_from_config,
    build_prm_step_sequence,
    compute_prm_step_loss,
    load_prm_checkpoint,
    resolve_cuda_amp_dtype,
    save_prm_checkpoint,
    score_steps,
)
from utils.config import load_config, load_env_file, resolve_artifacts_dir, resolve_project_root
from utils.io import ensure_dir, write_json_atomic

__all__ = [
    "PRMDataset",
    "ProcessRewardModel",
    "build_prm_step_sequence",
    "build_prm_training_example",
    "collate_prm_batch",
    "compute_prm_metrics",
    "compute_prm_step_loss",
    "evaluate_prm",
    "group_split_records",
    "is_better_metric",
    "load_mc_dataset",
    "load_prm_checkpoint",
    "save_prm_checkpoint",
    "score_steps",
    "train_prm",
]


def load_mc_dataset(jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Load MC trajectory records from JSONL, skipping blank or corrupted tail lines."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"MC dataset not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[PRM Data] Skipping corrupted JSONL line {line_num} in {path}.")
    return records


def group_split_records(
    records: Sequence[dict[str, Any]],
    *,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split records into train/val strictly grouped by `question_id` (zero leakage)."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        qid = str(rec.get("question_id") or rec.get("id") or f"row_{idx}")
        grouped[qid].append(dict(rec))

    unique_qids = sorted(grouped.keys())
    if len(unique_qids) < 2 or float(val_ratio) <= 0.0:
        all_recs = [r for qid in unique_qids for r in grouped[qid]]
        return all_recs, []

    rng = random.Random(int(seed))
    rng.shuffle(unique_qids)
    n_val = max(1, min(len(unique_qids) - 1, int(round(len(unique_qids) * float(val_ratio)))))
    val_qids = set(unique_qids[:n_val])

    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    for qid in unique_qids:
        if qid in val_qids:
            val_recs.extend(grouped[qid])
        else:
            train_recs.extend(grouped[qid])

    return train_recs, val_recs


def build_prm_training_example(
    record: dict[str, Any],
    tokenizer: Any,
    *,
    max_seq_len: int | None = 2560,
) -> dict[str, Any] | None:
    """Tokenize a trajectory and align MC `v_t` labels to causal step-end token positions."""
    messages = record.get("messages") or []
    raw_steps = record.get("steps") or []
    if len(messages) < 2 or not raw_steps:
        return None

    seq = build_prm_step_sequence(messages, tokenizer, max_seq_len=max_seq_len)
    input_ids: list[int] = seq["input_ids"]
    seq_steps: list[dict[str, Any]] = seq["steps"]
    if len(input_ids) < 2 or not seq_steps:
        return None

    by_end_msg = {int(s["end_msg_idx"]): int(s["token_pos"]) for s in seq_steps}
    by_step_idx = {int(s["step_idx"]): int(s["token_pos"]) for s in seq_steps}

    step_positions: list[int] = []
    step_targets: list[float] = []
    seen_pos: set[int] = set()

    for idx, st in enumerate(raw_steps):
        pos: int | None = None
        if st.get("end_msg_idx") is not None and int(st["end_msg_idx"]) in by_end_msg:
            pos = by_end_msg[int(st["end_msg_idx"])]
        elif st.get("step_idx") is not None and int(st["step_idx"]) in by_step_idx:
            pos = by_step_idx[int(st["step_idx"])]
        elif idx in by_step_idx:
            pos = by_step_idx[idx]

        if pos is None or pos < 0 or pos >= len(input_ids) or pos in seen_pos:
            continue
        seen_pos.add(pos)
        v_t = float(st.get("v_t", 0.0))
        v_t = max(0.0, min(1.0, v_t))
        step_positions.append(pos)
        step_targets.append(v_t)

    if not step_positions:
        return None

    return {
        "question_id": str(record.get("question_id") or record.get("id") or ""),
        "input_ids": input_ids,
        "step_positions": step_positions,
        "step_targets": step_targets,
    }


class PRMDataset(Dataset):
    """Dataset of tokenized trajectories with per-step soft MC targets."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        tokenizer: Any,
        *,
        max_seq_len: int | None = 2560,
    ) -> None:
        self.examples: list[dict[str, Any]] = []
        self.dropped = 0
        for rec in records:
            ex = build_prm_training_example(rec, tokenizer, max_seq_len=max_seq_len)
            if ex is None:
                self.dropped += 1
            else:
                self.examples.append(ex)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.examples[idx]


def collate_prm_batch(
    examples: Sequence[dict[str, Any]],
    *,
    pad_token_id: int = 0,
) -> dict[str, torch.Tensor]:
    """Dynamically pad a batch of PRM examples and build sparse `step_mask` & `step_targets`."""
    max_len = max(len(ex["input_ids"]) for ex in examples)
    batch_size = len(examples)

    input_ids = torch.full((batch_size, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    step_mask = torch.zeros((batch_size, max_len), dtype=torch.float32)
    step_targets = torch.zeros((batch_size, max_len), dtype=torch.float32)

    for row_idx, ex in enumerate(examples):
        ids = ex["input_ids"]
        seq_len = len(ids)
        input_ids[row_idx, :seq_len] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row_idx, :seq_len] = 1
        for pos, target in zip(ex["step_positions"], ex["step_targets"]):
            if 0 <= int(pos) < seq_len:
                step_mask[row_idx, int(pos)] = 1.0
                step_targets[row_idx, int(pos)] = float(target)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "step_mask": step_mask,
        "step_targets": step_targets,
    }


def compute_prm_metrics(
    probs: Sequence[float] | np.ndarray,
    targets: Sequence[float] | np.ndarray,
    *,
    mean_loss: float,
) -> dict[str, float | None]:
    """Compute validation BCE loss, AUROC (threshold 0.5), Spearman rank correlation, and Brier score."""
    p_arr = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(targets, dtype=np.float64)

    if p_arr.size == 0 or y_arr.size == 0:
        return {
            "val_loss": float(mean_loss),
            "val_auroc": None,
            "val_spearman": 0.0,
            "val_brier": 0.0,
            "num_val_steps": 0,
        }

    brier = float(np.mean((p_arr - y_arr) ** 2))
    y_bin = (y_arr >= 0.5).astype(np.int64)
    auroc: float | None = None
    if np.unique(y_bin).size >= 2:
        auroc = float(roc_auc_score(y_bin, p_arr))

    spearman_val = 0.0
    if p_arr.size >= 2 and np.std(p_arr) > 0.0 and np.std(y_arr) > 0.0:
        res = spearmanr(y_arr, p_arr)
        stat = float(getattr(res, "statistic", res[0]))
        spearman_val = 0.0 if math.isnan(stat) else stat

    return {
        "val_loss": round(float(mean_loss), 6),
        "val_auroc": round(auroc, 6) if auroc is not None else None,
        "val_spearman": round(spearman_val, 6),
        "val_brier": round(brier, 6),
        "num_val_steps": int(y_arr.size),
    }


def evaluate_prm(
    model: ProcessRewardModel,
    dataloader: DataLoader,
    device: torch.device,
    *,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float | None]:
    """Evaluate PRM on validation DataLoader without gradient tracking."""
    was_training = model.training
    model.eval()
    total_loss_sum = 0.0
    total_steps = 0.0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    resolved_amp = amp_dtype or resolve_cuda_amp_dtype(torch.bfloat16)

    try:
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                step_mask = batch["step_mask"].to(device)
                step_targets = batch["step_targets"].to(device)

                if device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=resolved_amp):
                        token_logits = model(input_ids=input_ids, attention_mask=attention_mask)
                else:
                    token_logits = model(input_ids=input_ids, attention_mask=attention_mask)

                loss, valid_cnt = compute_prm_step_loss(token_logits, step_mask, step_targets)
                cnt_val = float(valid_cnt.item())
                if cnt_val > 0.0:
                    total_loss_sum += float(loss.item()) * cnt_val
                    total_steps += cnt_val
                    active = step_mask > 0.5
                    probs_t = torch.sigmoid(token_logits.float()[active]).detach().cpu().numpy()
                    targs_t = step_targets.float()[active].detach().cpu().numpy()
                    all_probs.append(probs_t)
                    all_targets.append(targs_t)
    finally:
        if was_training:
            model.train()

    mean_loss = total_loss_sum / max(total_steps, 1.0)
    probs_cat = np.concatenate(all_probs) if all_probs else np.empty((0,), dtype=np.float64)
    targs_cat = np.concatenate(all_targets) if all_targets else np.empty((0,), dtype=np.float64)
    return compute_prm_metrics(probs_cat, targs_cat, mean_loss=mean_loss)


def is_better_metric(
    curr: dict[str, float | None],
    best: dict[str, float | None] | None,
) -> bool:
    """Select best checkpoint primarily by `val_auroc` (max), falling back to `val_loss` (min)."""
    if best is None:
        return True
    curr_auc = curr.get("val_auroc")
    best_auc = best.get("val_auroc")
    if curr_auc is not None and best_auc is not None:
        if curr_auc != best_auc:
            return float(curr_auc) > float(best_auc)
    elif curr_auc is not None and best_auc is None:
        return True
    elif curr_auc is None and best_auc is not None:
        return False

    curr_loss = float(curr.get("val_loss", float("inf")))
    best_loss = float(best.get("val_loss", float("inf")))
    return curr_loss < best_loss


def _sample_vram_peak_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    used_mem_info = float(total_bytes - free_bytes) / (1024.0**3)
    reserved_torch = float(torch.cuda.max_memory_reserved()) / (1024.0**3)
    return max(used_mem_info, reserved_torch)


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


def _resolve_data_path(cfg: dict[str, Any], override: str | None, smoke_test: bool) -> Path:
    if override:
        return Path(override)
    data_cfg = cfg.get("data", {})
    proj_root = resolve_project_root(cfg)
    artifacts_dir = resolve_artifacts_dir(cfg)
    if smoke_test:
        for cand in (
            proj_root / "data" / "prm_mc_dataset_smoke.jsonl",
            artifacts_dir / "data" / "prm_mc_dataset_smoke.jsonl",
        ):
            if cand.exists():
                return cand
    configured = data_cfg.get("dataset_path")
    if configured and Path(str(configured)).exists():
        return Path(str(configured))
    for cand in (
        proj_root / "data" / "prm_mc_dataset.jsonl",
        artifacts_dir / "data" / "prm_mc_dataset.jsonl",
    ):
        if cand.exists():
            return cand
    return Path(str(configured or (artifacts_dir / "data" / "prm_mc_dataset.jsonl")))


def _resolve_output_dir(cfg: dict[str, Any], override: str | None, smoke_test: bool) -> Path:
    if override:
        return ensure_dir(override)
    proj_root = resolve_project_root(cfg)
    if smoke_test:
        if str(proj_root).startswith("/content/drive"):
            return ensure_dir(proj_root / "checkpoints" / "prm_smoke")
        return ensure_dir(resolve_artifacts_dir(cfg) / "checkpoints" / "prm_smoke")
    configured = cfg.get("logging", {}).get("output_dir")
    if configured and Path(str(configured)).parent.parent.exists():
        return ensure_dir(configured)
    if str(proj_root).startswith("/content/drive"):
        return ensure_dir(proj_root / "checkpoints" / "prm")
    return ensure_dir(resolve_artifacts_dir(cfg) / "checkpoints" / "prm")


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
    base_name = str(log_cfg.get("run_name", "prm-qwen2.5-3b-l4"))
    run_name = f"{base_name}-smoke" if smoke_test else base_name
    try:
        if api_key:
            wandb.login(key=api_key, relogin=False)
        return wandb.init(project=project, name=run_name, config=cfg, resume="allow")
    except Exception as exc:
        print(f"[W&B] Warning: failed to init W&B ({exc}); continuing without W&B.")
        return None


def _build_optimizer(
    model: ProcessRewardModel,
    *,
    lr: float,
    head_lr: float | None = None,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    head_params = [p for p in model.value_head.parameters() if p.requires_grad]
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    resolved_head_lr = float(head_lr if head_lr is not None else lr * 5.0)

    param_groups: list[dict[str, Any]] = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": float(lr), "weight_decay": weight_decay})
    if head_params:
        param_groups.append({"params": head_params, "lr": resolved_head_lr, "weight_decay": weight_decay})
    if not param_groups:
        param_groups.append(
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": float(lr), "weight_decay": weight_decay}
        )

    if torch.cuda.is_available():
        try:
            from bitsandbytes.optim import PagedAdamW8bit

            return PagedAdamW8bit(param_groups, lr=lr, weight_decay=weight_decay)
        except ImportError:
            pass
    return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)


def train_prm(args: argparse.Namespace) -> dict[str, Any]:
    """Train Process Reward Model with LoRA + float32 value head and BCEWithLogitsLoss."""
    load_env_file()
    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})
    log_cfg = cfg.get("logging", {})

    seed = int(args.seed or train_cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    max_seq_len = int(args.max_seq_len or data_cfg.get("max_seq_len", 2560))
    val_ratio = float(data_cfg.get("val_ratio", 0.1))
    micro_batch_size = int(args.micro_batch_size or train_cfg.get("micro_batch_size", 2))
    grad_accum = int(
        args.grad_accum
        if args.grad_accum is not None
        else (2 if args.smoke_test else train_cfg.get("gradient_accumulation_steps", 16))
    )
    num_epochs = int(
        args.epochs
        if args.epochs is not None
        else (1 if args.smoke_test else train_cfg.get("num_epochs", 3))
    )
    eval_steps = int(
        args.eval_steps
        if args.eval_steps is not None
        else (5 if args.smoke_test else train_cfg.get("eval_steps", 50))
    )
    eval_batch_size = int(train_cfg.get("eval_batch_size", 4))
    log_steps = int(log_cfg.get("log_steps", 5))
    lr = float(args.lr or train_cfg.get("learning_rate", 5.0e-5))
    head_lr = float(args.head_lr or train_cfg.get("head_learning_rate", lr * 5.0))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.05))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))

    data_path = _resolve_data_path(cfg, args.data_path, args.smoke_test)
    output_dir = _resolve_output_dir(cfg, args.output_dir, args.smoke_test)
    if args.smoke_test:
        shutil.rmtree(output_dir, ignore_errors=True)
        ensure_dir(output_dir)

    records = load_mc_dataset(data_path)
    limit = args.limit if args.limit is not None else (20 if args.smoke_test else None)
    if limit is not None:
        records = records[: int(limit)]
    if len(records) < 2:
        raise ValueError(f"Need at least 2 records in {data_path}, found {len(records)}.")

    train_records, val_records = group_split_records(records, val_ratio=val_ratio, seed=int(data_cfg.get("seed", seed)))
    train_qids = {str(r.get("question_id")) for r in train_records}
    val_qids = {str(r.get("question_id")) for r in val_records}
    assert train_qids.isdisjoint(val_qids), "question_id leakage detected between train and val!"

    model, tokenizer = build_prm_model_from_config(cfg, model_name=args.model)
    device = next(model.value_head.parameters()).device
    amp_dtype = resolve_cuda_amp_dtype(cfg.get("model", {}).get("torch_dtype", "bfloat16"))
    use_grad_scaler = device.type == "cuda" and amp_dtype == torch.float16
    if use_grad_scaler:
        for param in model.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)

    train_ds = PRMDataset(train_records, tokenizer, max_seq_len=max_seq_len)
    val_ds = PRMDataset(val_records, tokenizer, max_seq_len=max_seq_len)
    if len(train_ds) == 0:
        raise RuntimeError("No valid training examples after step alignment and max_seq_len filtering.")

    print(
        f"[PRM Init] data={data_path} | records={len(records)} | "
        f"train_trajs={len(train_ds)} (qids={len(train_qids)}, dropped={train_ds.dropped}) | "
        f"val_trajs={len(val_ds)} (qids={len(val_qids)}, dropped={val_ds.dropped}) | "
        f"micro_batch={micro_batch_size} | grad_accum={grad_accum} (eff={micro_batch_size * grad_accum}) | "
        f"epochs={num_epochs} | lr={lr:.1e}, head_lr={head_lr:.1e} | dtype={str(amp_dtype).replace('torch.', '')} | "
        f"max_seq_len={max_seq_len} | output={output_dir}"
    )

    collate_fn = lambda batch: collate_prm_batch(batch, pad_token_id=pad_id)
    train_loader = DataLoader(
        train_ds,
        batch_size=micro_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False, collate_fn=collate_fn)
        if len(val_ds) > 0
        else None
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, grad_accum)))
    total_opt_steps = max(1, steps_per_epoch * num_epochs)
    warmup_steps = max(1, int(round(total_opt_steps * warmup_ratio)))

    optimizer = _build_optimizer(model, lr=lr, head_lr=head_lr, weight_decay=weight_decay)
    scheduler = _build_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_opt_steps,
    )

    wandb_run = _init_wandb(cfg, smoke_test=args.smoke_test, disabled=args.no_wandb)
    best_metrics: dict[str, float | None] | None = None
    best_ckpt_dir = output_dir / "best"
    vram_peak_gb = _sample_vram_peak_gb()
    history: list[dict[str, Any]] = []
    global_step = 0

    def _run_val_and_maybe_save(step_idx: int, epoch_idx: int) -> dict[str, float | None]:
        nonlocal best_metrics, vram_peak_gb
        if val_loader is None:
            return {}
        val_m = evaluate_prm(model, val_loader, device, amp_dtype=amp_dtype)
        vram_peak_gb = max(vram_peak_gb, _sample_vram_peak_gb())
        improved = is_better_metric(val_m, best_metrics)
        if improved:
            best_metrics = dict(val_m)
            save_prm_checkpoint(
                best_ckpt_dir,
                model,
                tokenizer=tokenizer,
                metadata={
                    "base_model": str(args.model or cfg.get("model", {}).get("base_model", "Qwen/Qwen2.5-3B-Instruct")),
                    "global_step": step_idx,
                    "epoch": epoch_idx,
                    "max_seq_len": max_seq_len,
                    "val_metrics": val_m,
                },
            )
            write_json_atomic(
                output_dir / "latest.json",
                {
                    "best_checkpoint_dir": str(best_ckpt_dir),
                    "global_step": step_idx,
                    "epoch": epoch_idx,
                    "val_metrics": val_m,
                },
            )
        print(
            f"[PRM Val step={step_idx}] loss={val_m['val_loss']} | "
            f"auroc={val_m['val_auroc']} | spearman={val_m['val_spearman']} | "
            f"brier={val_m['val_brier']} | improved={improved}"
        )
        if wandb_run is not None:
            wb_val: dict[str, Any] = {
                "prm/val_loss": val_m["val_loss"],
                "prm/val_spearman": val_m["val_spearman"],
                "prm/val_brier": val_m["val_brier"],
                "sys/vram_peak_gb": round(vram_peak_gb, 3),
            }
            if val_m["val_auroc"] is not None:
                wb_val["prm/val_auroc"] = val_m["val_auroc"]
            try:
                wandb_run.log(wb_val, step=step_idx)
            except Exception as exc:
                print(f"[W&B] Warning: val log failed: {exc}")
        return val_m

    try:
        for epoch in range(1, num_epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)

            accum_batches: list[dict[str, torch.Tensor]] = []
            num_batches = len(train_loader)
            for batch_idx, batch in enumerate(train_loader):
                accum_batches.append(batch)
                is_window_end = (len(accum_batches) == grad_accum) or (batch_idx == num_batches - 1)
                if not is_window_end:
                    continue

                t0 = time.perf_counter()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()

                # Compute total valid steps in accumulation window for exact mean loss
                total_valid_steps = sum(float(b["step_mask"].sum().item()) for b in accum_batches)
                window_loss_val = 0.0

                if total_valid_steps > 0.0:
                    for mb in accum_batches:
                        input_ids = mb["input_ids"].to(device)
                        attention_mask = mb["attention_mask"].to(device)
                        step_mask = mb["step_mask"].to(device)
                        step_targets = mb["step_targets"].to(device)

                        if device.type == "cuda":
                            with torch.amp.autocast("cuda", dtype=amp_dtype):
                                token_logits = model(input_ids=input_ids, attention_mask=attention_mask)
                        else:
                            token_logits = model(input_ids=input_ids, attention_mask=attention_mask)

                        mb_loss, mb_valid = compute_prm_step_loss(token_logits, step_mask, step_targets)
                        weight = mb_valid / total_valid_steps
                        scaler.scale(mb_loss * weight).backward()
                        window_loss_val += float(mb_loss.detach().item()) * float(weight.detach().item())

                        vram_peak_gb = max(vram_peak_gb, _sample_vram_peak_gb())
                        del input_ids, attention_mask, step_mask, step_targets, token_logits, mb_loss

                    if use_grad_scaler:
                        scaler.unscale_(optimizer)
                    grad_norm_t = torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_grad_norm,
                    )
                    grad_norm_val = float(grad_norm_t.item()) if torch.is_tensor(grad_norm_t) else float(grad_norm_t)
                    if use_grad_scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                else:
                    grad_norm_val = 0.0
                    optimizer.zero_grad(set_to_none=True)

                accum_batches.clear()
                global_step += 1
                lr_now = float(scheduler.get_last_lr()[0])
                vram_peak_gb = max(vram_peak_gb, _sample_vram_peak_gb())
                step_dt = time.perf_counter() - t0

                rec_log = {
                    "step": global_step,
                    "epoch": epoch,
                    "prm/train_loss": round(window_loss_val, 6),
                    "prm/grad_norm": round(grad_norm_val, 4),
                    "prm/lr": lr_now,
                    "sys/vram_peak_gb": round(vram_peak_gb, 3),
                    "sys/step_time_sec": round(step_dt, 2),
                }
                history.append(rec_log)

                if global_step % log_steps == 0 or global_step == 1:
                    print(
                        f"[PRM Train ep={epoch}/{num_epochs} step={global_step}/{total_opt_steps}] "
                        f"loss={rec_log['prm/train_loss']:.4f} | grad_norm={rec_log['prm/grad_norm']:.3f} | "
                        f"lr={lr_now:.2e} | vram_peak={rec_log['sys/vram_peak_gb']:.2f}GB | time={step_dt:.1f}s"
                    )

                if wandb_run is not None:
                    try:
                        wandb_run.log(
                            {
                                "prm/train_loss": rec_log["prm/train_loss"],
                                "prm/grad_norm": rec_log["prm/grad_norm"],
                                "prm/lr": lr_now,
                                "sys/vram_peak_gb": rec_log["sys/vram_peak_gb"],
                            },
                            step=global_step,
                        )
                    except Exception as exc:
                        print(f"[W&B] Warning: train log failed at step {global_step}: {exc}")

                if val_loader is not None and (global_step % eval_steps == 0):
                    _run_val_and_maybe_save(global_step, epoch)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            # End-of-epoch validation
            _run_val_and_maybe_save(global_step, epoch)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if val_loader is None:
            save_prm_checkpoint(
                best_ckpt_dir,
                model,
                tokenizer=tokenizer,
                metadata={
                    "base_model": str(args.model or cfg.get("model", {}).get("base_model", "Qwen/Qwen2.5-3B-Instruct")),
                    "global_step": global_step,
                    "epoch": num_epochs,
                    "max_seq_len": max_seq_len,
                },
            )

        summary = {
            "data_path": str(data_path),
            "output_dir": str(output_dir),
            "best_checkpoint_dir": str(best_ckpt_dir),
            "train_trajectories": len(train_ds),
            "val_trajectories": len(val_ds),
            "global_steps": global_step,
            "vram_peak_gb": round(vram_peak_gb, 3),
            "best_val_metrics": best_metrics or {},
            "last_train_log": history[-1] if history else {},
            "wandb_url": getattr(wandb_run, "url", None) if wandb_run is not None else None,
        }
        write_json_atomic(output_dir / "run_summary.json", summary)
        print("=== STAGE4_PRM_TRAIN_SUMMARY_BEGIN ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print("=== STAGE4_PRM_TRAIN_SUMMARY_END ===")
        return summary
    finally:
        if wandb_run is not None:
            try:
                wandb_run.finish()
            except Exception:
                pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 4: Train Process Reward Model (PRM).")
    parser.add_argument("--config", type=str, default="configs/prm.yaml")
    parser.add_argument("--data-path", type=str, default=None, help="Path to MC dataset JSONL.")
    parser.add_argument("--model", type=str, default=None, help="Override base model name or path.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override checkpoint directory.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--head-lr", type=float, default=None, help="Optional separate learning rate for PRM value_head.")
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Limit total trajectories loaded.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true", help="Quick 1-epoch verification on small subset.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    train_prm(args)


if __name__ == "__main__":
    main()
