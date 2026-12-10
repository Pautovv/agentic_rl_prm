"""Process Reward Model (PRM) architecture, step token alignment, loss, checkpointing, and inference."""

from __future__ import annotations

import inspect
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.io import ensure_dir, write_json_atomic

SUPPORTED_AGGREGATIONS = ("last", "min", "product", "mean")


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    """Tokenize text without adding BOS/EOS wrapper tokens."""
    if not text:
        return []
    ids = tokenizer.encode(text, add_special_tokens=False)
    return [int(t) for t in ids]


def build_prm_step_sequence(
    messages: Sequence[dict[str, str]],
    tokenizer: Any,
    max_seq_len: int | None = 2560,
) -> dict[str, Any]:
    """Tokenize a multi-turn trajectory and locate the exact causal end-token index of each step.

    Guarantees prefix invariance: for every step `k` ending at `end_msg_idx`,
    `input_ids[:token_pos + 1]` equals the tokenization of `messages[:end_msg_idx + 1]`.
    """
    msg_list = [dict(m) for m in messages]
    if len(msg_list) < 2:
        raise ValueError(f"Expected at least [system, user] messages, got {len(msg_list)}.")

    prefix_str = tokenizer.apply_chat_template(
        msg_list[:2],
        tokenize=False,
        add_generation_prompt=False,
    )
    input_ids: list[int] = _encode_no_special(tokenizer, prefix_str)
    rendered_so_far = prefix_str

    steps: list[dict[str, Any]] = []
    step_idx = 0
    i = 2
    while i < len(msg_list):
        role = msg_list[i].get("role")
        if role != "assistant":
            i += 1
            continue

        if i + 1 < len(msg_list) and msg_list[i + 1].get("role") == "user":
            end_msg_idx = i + 1
            has_tool_response = True
            next_i = i + 2
        else:
            end_msg_idx = i
            has_tool_response = False
            next_i = i + 1

        rendered_next = tokenizer.apply_chat_template(
            msg_list[: end_msg_idx + 1],
            tokenize=False,
            add_generation_prompt=False,
        )
        if rendered_next.startswith(rendered_so_far):
            delta = rendered_next[len(rendered_so_far) :]
            delta_ids = _encode_no_special(tokenizer, delta)
        else:
            full_step_ids = _encode_no_special(tokenizer, rendered_next)
            if len(full_step_ids) >= len(input_ids) and full_step_ids[: len(input_ids)] == input_ids:
                delta_ids = full_step_ids[len(input_ids) :]
            else:
                delta_ids = _encode_no_special(tokenizer, rendered_next[len(rendered_so_far) :])

        if delta_ids:
            input_ids.extend(delta_ids)
            token_pos = len(input_ids) - 1
            steps.append(
                {
                    "step_idx": step_idx,
                    "end_msg_idx": end_msg_idx,
                    "token_pos": token_pos,
                    "has_tool_response": has_tool_response,
                }
            )
            step_idx += 1

        rendered_so_far = rendered_next
        i = next_i

    if max_seq_len is not None and len(input_ids) > int(max_seq_len):
        limit = int(max_seq_len)
        input_ids = input_ids[:limit]
        steps = [s for s in steps if int(s["token_pos"]) < limit]

    return {"input_ids": input_ids, "steps": steps}


def _supports_use_cache(module: nn.Module) -> bool:
    try:
        sig = inspect.signature(module.forward)
    except (TypeError, ValueError):
        return False
    return "use_cache" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


class ProcessRewardModel(nn.Module):
    """Causal LLM backbone with a scalar linear head predicting per-step success logits."""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        *,
        head_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.hidden_size = int(hidden_size)
        self.head_dropout = float(head_dropout)
        self._accepts_use_cache = _supports_use_cache(backbone)

        linear = nn.Linear(self.hidden_size, 1)
        nn.init.normal_(linear.weight, mean=0.0, std=0.002)
        nn.init.zeros_(linear.bias)
        self.value_head = nn.Sequential(
            nn.Dropout(self.head_dropout),
            linear,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return per-token scalar logits of shape `[batch_size, seq_len]` in float32."""
        kwargs: dict[str, Any] = {"input_ids": input_ids}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if self._accepts_use_cache:
            kwargs["use_cache"] = False

        outputs = self.backbone(**kwargs)
        hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        head_param = next(self.value_head.parameters())
        hidden_fp32 = hidden.to(device=head_param.device, dtype=head_param.dtype)
        return self.value_head(hidden_fp32).squeeze(-1)


def _resolve_torch_dtype(dtype_name: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype_name, torch.dtype):
        return dtype_name
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = str(dtype_name).strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported torch_dtype {dtype_name!r}")
    return mapping[key]


def resolve_cuda_amp_dtype(requested: str | torch.dtype = "bfloat16") -> torch.dtype:
    """Resolve dtype, falling back from bfloat16 to float16 on pre-Ampere GPUs (e.g. T4 sm_75)."""
    dtype = _resolve_torch_dtype(requested)
    if dtype == torch.bfloat16 and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        if int(major) < 8:
            print(f"[PRM] GPU compute capability {major}.{minor} (<8.0) detected; falling back from bfloat16 to float16.")
            return torch.float16
    return dtype


def build_prm_model_from_config(
    cfg: dict[str, Any],
    *,
    model_name: str | None = None,
    device: str | torch.device | None = None,
) -> tuple[ProcessRewardModel, Any]:
    """Instantiate Qwen2.5-3B + LoRA + float32 value head for L4 bfloat16 training."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    base_name = str(model_name or model_cfg.get("base_model", "Qwen/Qwen2.5-3B-Instruct"))
    torch_dtype = resolve_cuda_amp_dtype(model_cfg.get("torch_dtype", "bfloat16"))
    attn_impl = str(model_cfg.get("attn_implementation", "sdpa"))
    hf_token = os.environ.get("HF_TOKEN") or None

    tokenizer = AutoTokenizer.from_pretrained(base_name, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available() and (device is None or str(device).startswith("cuda"))
    backbone = AutoModel.from_pretrained(
        base_name,
        torch_dtype=torch_dtype,
        attn_implementation=attn_impl,
        device_map={"": 0} if use_cuda else None,
        token=hf_token,
    )
    if hasattr(backbone, "config"):
        backbone.config.use_cache = False

    if bool(train_cfg.get("gradient_checkpointing", True)) and hasattr(backbone, "gradient_checkpointing_enable"):
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(backbone, "enable_input_require_grads"):
            backbone.enable_input_require_grads()

    if bool(model_cfg.get("use_lora", True)):
        lora_r = int(model_cfg.get("lora_r", 16))
        lora_alpha = int(model_cfg.get("lora_alpha", 32))
        lora_dropout = float(model_cfg.get("lora_dropout", 0.05))
        target_modules = list(
            model_cfg.get(
                "lora_target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
        )
        peft_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        backbone = get_peft_model(backbone, peft_cfg)

    hidden_size = int(backbone.config.hidden_size)
    head_dropout = float(model_cfg.get("head_dropout", 0.05))
    prm = ProcessRewardModel(backbone, hidden_size=hidden_size, head_dropout=head_dropout)

    target_device = (
        torch.device(device)
        if device is not None
        else (torch.device("cuda:0") if use_cuda else torch.device("cpu"))
    )
    prm.value_head.to(device=target_device, dtype=torch.float32)
    if not use_cuda and device is not None:
        prm.to(target_device)

    return prm, tokenizer


def compute_prm_step_loss(
    token_logits: torch.Tensor,
    step_mask: torch.Tensor,
    step_targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute BCEWithLogitsLoss strictly over `step_mask == 1` step positions."""
    logits_f = token_logits.float()
    targets_f = step_targets.float().to(device=logits_f.device)
    mask_f = step_mask.float().to(device=logits_f.device)

    per_token_bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    valid_count = mask_f.sum()
    denom = torch.clamp(valid_count, min=1.0)
    mean_loss = (per_token_bce * mask_f).sum() / denom
    return mean_loss, valid_count


def save_prm_checkpoint(
    save_dir: str | Path,
    model: ProcessRewardModel,
    tokenizer: Any | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save PRM LoRA adapter (if PEFT), value head weights, tokenizer, and metadata atomically."""
    out_dir = ensure_dir(save_dir)
    adapter_dir = ensure_dir(out_dir / "adapter")

    if hasattr(model.backbone, "save_pretrained"):
        model.backbone.save_pretrained(str(adapter_dir))
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(adapter_dir))

    head_path = out_dir / "value_head.pt"
    fd, tmp_name = tempfile.mkstemp(dir=str(out_dir), prefix=".value_head.", suffix=".tmp")
    os.close(fd)
    try:
        state_cpu = {k: v.detach().cpu() for k, v in model.value_head.state_dict().items()}
        torch.save(state_cpu, tmp_name)
        os.replace(tmp_name, head_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    cfg_payload: dict[str, Any] = {
        "hidden_size": int(model.hidden_size),
        "head_dropout": float(model.head_dropout),
    }
    if metadata:
        cfg_payload.update(metadata)
    write_json_atomic(out_dir / "prm_config.json", cfg_payload)
    return out_dir


def _resolve_prm_ckpt_dir(ckpt_dir: str | Path) -> Path:
    path = Path(ckpt_dir)
    if (path / "value_head.pt").exists():
        return path
    latest_json = path / "latest.json"
    if latest_json.exists():
        payload = json.loads(latest_json.read_text(encoding="utf-8"))
        best_dir = payload.get("best_checkpoint_dir") or payload.get("checkpoint_dir")
        if best_dir and (Path(best_dir) / "value_head.pt").exists():
            return Path(best_dir)
    best_sub = path / "best"
    if (best_sub / "value_head.pt").exists():
        return best_sub
    return path


def load_prm_checkpoint(
    ckpt_dir: str | Path,
    *,
    base_model: str | None = None,
    device: str | torch.device | None = None,
    torch_dtype: str | torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
) -> tuple[ProcessRewardModel, Any, dict[str, Any]]:
    """Load a saved PRM checkpoint (`best` or explicit dir) for evaluation or Stage 5 inference."""
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer

    resolved_dir = _resolve_prm_ckpt_dir(ckpt_dir)
    prm_cfg = json.loads((resolved_dir / "prm_config.json").read_text(encoding="utf-8"))
    base_name = str(base_model or prm_cfg.get("base_model", "Qwen/Qwen2.5-3B-Instruct"))
    dtype = resolve_cuda_amp_dtype(torch_dtype)
    hf_token = os.environ.get("HF_TOKEN") or None

    adapter_dir = resolved_dir / "adapter"
    tok_source = str(adapter_dir) if adapter_dir.exists() else base_name
    tokenizer = AutoTokenizer.from_pretrained(tok_source, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available() and (device is None or str(device).startswith("cuda"))
    backbone = AutoModel.from_pretrained(
        base_name,
        torch_dtype=dtype,
        attn_implementation=attn_implementation,
        device_map={"": 0} if use_cuda else None,
        token=hf_token,
    )
    if hasattr(backbone, "config"):
        backbone.config.use_cache = False

    if (adapter_dir / "adapter_config.json").exists():
        backbone = PeftModel.from_pretrained(backbone, str(adapter_dir))

    prm = ProcessRewardModel(
        backbone,
        hidden_size=int(prm_cfg.get("hidden_size", backbone.config.hidden_size)),
        head_dropout=float(prm_cfg.get("head_dropout", 0.05)),
    )
    head_state = torch.load(resolved_dir / "value_head.pt", map_location="cpu", weights_only=True)
    prm.value_head.load_state_dict(head_state)

    target_device = (
        torch.device(device)
        if device is not None
        else (torch.device("cuda:0") if use_cuda else torch.device("cpu"))
    )
    prm.value_head.to(device=target_device, dtype=torch.float32)
    if not use_cuda and device is not None:
        prm.to(target_device)
    prm.eval()
    return prm, tokenizer, prm_cfg


def _aggregate_step_scores(scores: Sequence[float], aggregation: str) -> float:
    if not scores:
        return 0.0
    if aggregation == "last":
        return float(scores[-1])
    if aggregation == "min":
        return float(min(scores))
    if aggregation == "product":
        return float(math.prod(float(s) for s in scores))
    if aggregation == "mean":
        return float(sum(scores) / len(scores))
    raise ValueError(f"Unsupported aggregation {aggregation!r}; expected one of {SUPPORTED_AGGREGATIONS}.")


def score_steps(
    model: ProcessRewardModel,
    tokenizer: Any,
    trajectories: Sequence[Sequence[dict[str, str]] | dict[str, Any]],
    *,
    max_seq_len: int | None = 2560,
    batch_size: int = 8,
    device: str | torch.device | None = None,
    aggregation: str = "last",
) -> list[dict[str, Any]]:
    """Score all intermediate/terminal steps of one or more trajectories with a trained PRM.

    Each element of `trajectories` can be either:
      - a list of chat `messages` (`[{"role": ..., "content": ...}, ...]`), or
      - a dict with `"messages"` (or pre-tokenized `"input_ids"` and `"step_positions"`).
    """
    if aggregation not in SUPPORTED_AGGREGATIONS:
        raise ValueError(f"Unsupported aggregation {aggregation!r}; expected one of {SUPPORTED_AGGREGATIONS}.")
    if not trajectories:
        return []

    encoded_items: list[dict[str, Any]] = []
    for item in trajectories:
        if isinstance(item, dict) and "input_ids" in item and "step_positions" in item:
            ids = [int(t) for t in item["input_ids"]]
            if max_seq_len is not None and len(ids) > int(max_seq_len):
                ids = ids[: int(max_seq_len)]
            pos = [int(p) for p in item["step_positions"] if 0 <= int(p) < len(ids)]
            encoded_items.append({"input_ids": ids, "step_positions": pos})
        else:
            msgs = item["messages"] if isinstance(item, dict) else item
            seq = build_prm_step_sequence(msgs, tokenizer, max_seq_len=max_seq_len)
            encoded_items.append(
                {
                    "input_ids": seq["input_ids"],
                    "step_positions": [int(s["token_pos"]) for s in seq["steps"]],
                }
            )

    if device is not None:
        target_device = torch.device(device)
    else:
        try:
            target_device = next(model.parameters()).device
        except StopIteration:
            target_device = torch.device("cpu")

    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    was_training = model.training
    model.eval()
    results: list[dict[str, Any]] = []

    try:
        with torch.no_grad():
            for start in range(0, len(encoded_items), max(1, int(batch_size))):
                chunk = encoded_items[start : start + max(1, int(batch_size))]
                max_len = max(max(len(x["input_ids"]), 1) for x in chunk)
                input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=target_device)
                attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=target_device)

                for row_idx, x in enumerate(chunk):
                    ids = x["input_ids"]
                    if ids:
                        input_ids[row_idx, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=target_device)
                        attention_mask[row_idx, : len(ids)] = 1

                if target_device.type == "cuda":
                    amp_dtype = resolve_cuda_amp_dtype(torch.bfloat16)
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        token_logits = model(input_ids=input_ids, attention_mask=attention_mask)
                else:
                    token_logits = model(input_ids=input_ids, attention_mask=attention_mask)

                token_logits_cpu = token_logits.float().cpu()
                for row_idx, x in enumerate(chunk):
                    positions = x["step_positions"]
                    step_logits = [float(token_logits_cpu[row_idx, pos].item()) for pos in positions]
                    step_scores = [float(torch.sigmoid(torch.tensor(lg)).item()) for lg in step_logits]
                    results.append(
                        {
                            "step_positions": list(positions),
                            "step_logits": step_logits,
                            "step_scores": step_scores,
                            "aggregate_score": _aggregate_step_scores(step_scores, aggregation),
                        }
                    )
    finally:
        if was_training:
            model.train()

    return results
