"""Multi-turn rollout engine with vLLM sleep mode, LoRA hot-swapping, and exact token loss masking."""

from __future__ import annotations

import gc
import inspect
import os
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

from env.gym_env import SYSTEM_PROMPT, MultiTurnAgentEnv  # noqa: F401
from eval.run_eval import STOP_SEQUENCES, clean_model_output
from rl.rewards import RewardBreakdown, RewardConfig, compute_group_advantages, score_episode


def build_rollout_sampling_kwargs(
    *,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 512,
    seed: int | None = None,
) -> dict[str, Any]:
    """Build vLLM SamplingParams kwargs preserving XML protocol stop strings."""
    kwargs: dict[str, Any] = {
        "temperature": float(temperature),
        "top_p": 1.0 if float(temperature) == 0.0 else float(top_p),
        "max_tokens": int(max_tokens),
        "stop": list(STOP_SEQUENCES),
        "include_stop_str_in_output": True,
        "skip_special_tokens": False,
    }
    if seed is not None:
        kwargs["seed"] = int(seed)
    return kwargs


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    """Tokenize text without adding BOS/EOS wrapper tokens."""
    if not text:
        return []
    ids = tokenizer.encode(text, add_special_tokens=False)
    return [int(t) for t in ids]


def build_trajectory_tokens_and_mask(
    messages: Sequence[dict[str, str]],
    tokenizer: Any,
    max_seq_len: int | None = None,
) -> tuple[list[int], list[int]]:
    """Build `(input_ids, loss_mask)` for a multi-turn episode.

    `loss_mask` is strictly:
      - `0` for system prompt, user question, chat template wrappers (`<|im_start|>`, `<|im_end|>`),
        and ALL tokens inside `<tool_response>...</tool_response>`.
      - `1` ONLY for policy-generated assistant tokens (`<think>`, `<tool_call>`, `<answer>`).
    """
    msg_list = [dict(m) for m in messages]
    if len(msg_list) < 2:
        raise ValueError(f"Expected at least [system, user] messages, got {len(msg_list)}.")

    last_asst_idx: int | None = None
    for idx in range(len(msg_list) - 1, 1, -1):
        if msg_list[idx].get("role") == "assistant":
            last_asst_idx = idx
            break

    prefix = msg_list[:2]
    prefix_str = tokenizer.apply_chat_template(prefix, tokenize=False, add_generation_prompt=True)
    prefix_ids = _encode_no_special(tokenizer, prefix_str)

    input_ids: list[int] = list(prefix_ids)
    loss_mask: list[int] = [0] * len(prefix_ids)

    if last_asst_idx is None:
        if max_seq_len is not None and len(input_ids) > max_seq_len:
            return input_ids[:max_seq_len], loss_mask[:max_seq_len]
        return input_ids, loss_mask

    rendered_so_far = prefix_str
    msgs_so_far = list(prefix)

    i = 2
    while i <= last_asst_idx:
        msg = msg_list[i]
        role = msg.get("role")
        content = str(msg.get("content", ""))

        if role == "assistant":
            asst_ids = _encode_no_special(tokenizer, content)
            input_ids.extend(asst_ids)
            loss_mask.extend([1] * len(asst_ids))
            msgs_so_far.append(msg)

            if i + 1 <= last_asst_idx and msg_list[i + 1].get("role") == "user":
                obs_msg = msg_list[i + 1]
                msgs_so_far.append(obs_msg)
                next_prompt_str = tokenizer.apply_chat_template(
                    msgs_so_far,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                expected_prefix = rendered_so_far + content
                if next_prompt_str.startswith(expected_prefix):
                    delta = next_prompt_str[len(expected_prefix) :]
                else:
                    # Fallback if chat template adjusts whitespace around assistant turn
                    without_obs = tokenizer.apply_chat_template(
                        msgs_so_far[:-1],
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                    if next_prompt_str.startswith(without_obs):
                        asst_tail = without_obs[len(rendered_so_far) + len(content) :] if without_obs.startswith(expected_prefix) else ""
                        delta = asst_tail + next_prompt_str[len(without_obs) :]
                    else:
                        delta = f"<|im_end|>\n<|im_start|>user\n{obs_msg.get('content', '')}<|im_end|>\n<|im_start|>assistant\n"

                delta_ids = _encode_no_special(tokenizer, delta)
                input_ids.extend(delta_ids)
                loss_mask.extend([0] * len(delta_ids))
                rendered_so_far = next_prompt_str
                i += 2
            else:
                i += 1
        else:
            # Non-assistant message occurring before last_asst_idx without paired assistant
            msgs_so_far.append(msg)
            next_prompt_str = tokenizer.apply_chat_template(
                msgs_so_far,
                tokenize=False,
                add_generation_prompt=True,
            )
            delta = next_prompt_str[len(rendered_so_far) :] if next_prompt_str.startswith(rendered_so_far) else content
            delta_ids = _encode_no_special(tokenizer, delta)
            input_ids.extend(delta_ids)
            loss_mask.extend([0] * len(delta_ids))
            rendered_so_far = next_prompt_str
            i += 1

    if max_seq_len is not None and len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        loss_mask = loss_mask[:max_seq_len]

    assert len(input_ids) == len(loss_mask), "Token IDs and loss_mask length mismatch."
    return input_ids, loss_mask


def decode_loss_mask_debug(
    input_ids: Sequence[int],
    loss_mask: Sequence[int],
    tokenizer: Any,
) -> dict[str, Any]:
    """Decode contiguous spans of masked (0) and unmasked (1) tokens for auditing."""
    if len(input_ids) != len(loss_mask):
        raise ValueError(f"Length mismatch: input_ids={len(input_ids)}, loss_mask={len(loss_mask)}")

    spans: list[dict[str, Any]] = []
    if input_ids:
        cur_mask = int(loss_mask[0])
        cur_tokens = [int(input_ids[0])]
        for tok, m in zip(input_ids[1:], loss_mask[1:]):
            m_int = int(m)
            if m_int == cur_mask:
                cur_tokens.append(int(tok))
            else:
                spans.append(
                    {
                        "mask": cur_mask,
                        "num_tokens": len(cur_tokens),
                        "text": tokenizer.decode(cur_tokens, skip_special_tokens=False),
                    }
                )
                cur_mask = m_int
                cur_tokens = [int(tok)]
        spans.append(
            {
                "mask": cur_mask,
                "num_tokens": len(cur_tokens),
                "text": tokenizer.decode(cur_tokens, skip_special_tokens=False),
            }
        )

    unmasked_ids = [int(t) for t, m in zip(input_ids, loss_mask) if int(m) == 1]
    masked_ids = [int(t) for t, m in zip(input_ids, loss_mask) if int(m) == 0]

    return {
        "total_tokens": len(input_ids),
        "unmasked_tokens": len(unmasked_ids),
        "masked_tokens": len(masked_ids),
        "unmasked_text": tokenizer.decode(unmasked_ids, skip_special_tokens=False) if unmasked_ids else "",
        "masked_text": tokenizer.decode(masked_ids, skip_special_tokens=False) if masked_ids else "",
        "spans": spans,
        "unmasked_spans": [s for s in spans if s["mask"] == 1],
        "masked_spans": [s for s in spans if s["mask"] == 0],
    }


def format_loss_mask_example(trajectory: "RolloutTrajectory", tokenizer: Any) -> str:
    """Format a human-readable decoded loss_mask inspection report."""
    dbg = decode_loss_mask_debug(trajectory.input_ids, trajectory.loss_mask, tokenizer)
    lines = [
        f"question_id={trajectory.question_id} | source={trajectory.source} | "
        f"turns={trajectory.num_turns} | reward={trajectory.reward:.4f} | "
        f"em={trajectory.em:.1f} | f1={trajectory.f1:.4f}",
        f"tokens: total={dbg['total_tokens']}, loss_mask==1 ({dbg['unmasked_tokens']}), "
        f"loss_mask==0 ({dbg['masked_tokens']})",
        "--- Spans ---",
    ]
    for idx, sp in enumerate(dbg["spans"], start=1):
        label = "POLICY (mask=1)" if sp["mask"] == 1 else "PROMPT/ENV (mask=0)"
        text = sp["text"]
        if sp["mask"] == 0 and idx == 1 and len(text) > 360:
            text = text[:160] + "\n...[SYSTEM_PROMPT truncated for display]...\n" + text[-160:]
        lines.append(f"[{idx}] {label} [{sp['num_tokens']} toks]:\n{text}")
    return "\n".join(lines)


@dataclass
class RolloutTrajectory:
    """Single multi-turn trajectory with exact loss mask and GRPO reward/advantage."""

    question_id: str
    source: str
    question: str
    gold_answer: str
    answer_aliases: list[str]
    messages: list[dict[str, str]]
    steps: list[dict[str, Any]]
    input_ids: list[int]
    loss_mask: list[int]
    reward_breakdown: RewardBreakdown
    reward: float
    advantage: float = 0.0
    em: float = 0.0
    f1: float = 0.0
    num_turns: int = 0
    num_tool_calls: int = 0
    num_wiki_search: int = 0
    num_python_exec: int = 0
    has_syntax_error: bool = False
    has_exec_error: bool = False
    answered: bool = False
    predicted_answer: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def _resolve_vllm_dtype(requested: str = "bfloat16") -> str:
    """Fall back from bfloat16 to float16 on pre-Ampere GPUs (e.g. T4 sm_75)."""
    if str(requested).strip().lower() in ("bfloat16", "bf16"):
        try:
            import torch

            if torch.cuda.is_available() and int(torch.cuda.get_device_capability(0)[0]) < 8:
                print("[vLLM] Pre-Ampere GPU detected (e.g. T4); using dtype=float16 instead of bfloat16.")
                return "float16"
        except Exception:
            pass
    return str(requested)


class VLLMRolloutEngine:
    """vLLM rollout engine supporting `sleep(level=1)` / `wake_up()` and LoRA hot-reloading."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        *,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.35,
        max_new_tokens: int = 512,
        enable_sleep_mode: bool = True,
        enable_lora: bool = True,
        max_lora_rank: int = 32,
        enforce_eager: bool = False,
        max_num_seqs: int | None = None,
        lora_path: str | None = None,
        seed: int = 42,
    ) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self._SamplingParams = SamplingParams
        self.model_name = model_name
        self.max_model_len = int(max_model_len)
        self.max_new_tokens = int(max_new_tokens)
        self.enable_sleep_mode = bool(enable_sleep_mode)
        self.enable_lora = bool(enable_lora)
        self.is_sleeping = False

        token = os.environ.get("HF_TOKEN") or None
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        llm_kwargs: dict[str, Any] = {
            "model": model_name,
            "dtype": _resolve_vllm_dtype("bfloat16"),
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "enable_sleep_mode": self.enable_sleep_mode,
            "enforce_eager": bool(enforce_eager),
            "seed": int(seed),
            "trust_remote_code": False,
        }
        if max_num_seqs is not None:
            llm_kwargs["max_num_seqs"] = int(max_num_seqs)
        if self.enable_lora:
            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_lora_rank"] = int(max_lora_rank)
            llm_kwargs["max_loras"] = 1

        self.llm = LLM(**llm_kwargs)
        self.lora_request: Any = None
        if lora_path:
            self.set_lora_adapter(lora_path, version=1)

    def sleep(self, level: int = 1) -> None:
        """Offload vLLM KV cache & weights so PyTorch GRPO backward pass has maximum VRAM."""
        if self.is_sleeping:
            return
        if self.enable_sleep_mode and hasattr(self.llm, "sleep"):
            self.llm.sleep(level=int(level))
        self.is_sleeping = True
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def wake_up(self) -> None:
        """Restore vLLM weights/KV cache on GPU for the next rollout batch."""
        if not self.is_sleeping:
            return
        if self.enable_sleep_mode and hasattr(self.llm, "wake_up"):
            self.llm.wake_up()
        self.is_sleeping = False

    def set_lora_adapter(self, adapter_path: str | Path, version: int) -> None:
        """Point vLLM at the latest LoRA checkpoint with a strictly increasing lora_int_id."""
        if not self.enable_lora:
            return
        from vllm.lora.request import LoRARequest

        self.lora_request = LoRARequest(
            f"grpo_adapter_v{int(version)}",
            int(version),
            str(adapter_path),
        )

    def format_messages(self, messages: list[dict[str, str]]) -> str:
        """Apply Qwen chat template, trimming oldest `<tool_response>` if near context limit."""
        budget = max(self.max_model_len - self.max_new_tokens - 64, 512)
        msgs = [dict(m) for m in messages]
        prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if len(_encode_no_special(self.tokenizer, prompt)) <= budget:
            return prompt

        for idx in range(2, len(msgs)):
            if msgs[idx].get("role") == "user" and "<tool_response>" in msgs[idx].get("content", ""):
                msgs[idx]["content"] = (
                    "<tool_response>\n[earlier observation truncated for context length]\n</tool_response>"
                )
                prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                if len(_encode_no_special(self.tokenizer, prompt)) <= budget:
                    return prompt
        return prompt

    def generate_batch(
        self,
        prompts: list[str],
        *,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int | None = None,
        seeds: list[int] | None = None,
    ) -> list[str]:
        """Generate one completion per prompt with optional per-prompt seeds."""
        if not prompts:
            return []
        max_tok = int(max_tokens or self.max_new_tokens)
        if seeds is not None:
            if len(seeds) != len(prompts):
                raise ValueError(f"Expected {len(prompts)} seeds, got {len(seeds)}.")
            sampling_params: Any = [
                self._SamplingParams(
                    **build_rollout_sampling_kwargs(
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=max_tok,
                        seed=s,
                    )
                )
                for s in seeds
            ]
        else:
            sampling_params = self._SamplingParams(
                **build_rollout_sampling_kwargs(
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tok,
                )
            )

        gen_kwargs: dict[str, Any] = {"use_tqdm": False}
        if self.lora_request is not None:
            gen_kwargs["lora_request"] = self.lora_request

        req_outputs = self.llm.generate(prompts, sampling_params, **gen_kwargs)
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


def _default_prompt_formatter(messages: list[dict[str, str]], tokenizer: Any) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _call_generate_fn(
    generate_fn: Callable[..., list[str]],
    prompts: list[str],
    seeds: list[int],
) -> list[str]:
    """Call `generate_fn(prompts, seeds)` if it accepts a second arg, else `generate_fn(prompts)`."""
    try:
        sig = inspect.signature(generate_fn)
        params = list(sig.parameters.values())
        accepts_seeds = (
            len(params) >= 2
            or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
            or "seeds" in sig.parameters
        )
    except (TypeError, ValueError):
        accepts_seeds = False

    if accepts_seeds:
        return generate_fn(prompts, seeds)
    return generate_fn(prompts)


def generate_rollout_groups(
    questions: Sequence[dict[str, Any]],
    *,
    env_factory: Callable[[], MultiTurnAgentEnv],
    tokenizer: Any,
    generate_fn: Callable[..., list[str]],
    prompt_formatter: Callable[[list[dict[str, str]]], str] | None = None,
    group_size: int = 6,
    max_turns: int = 5,
    max_seq_len: int | None = 4096,
    reward_cfg: RewardConfig | None = None,
    base_seed: int = 42,
    step_idx: int = 0,
) -> tuple[list[list[RolloutTrajectory]], dict[str, float]]:
    """Generate `group_size` multi-turn trajectories per question and compute rewards + group advantages."""
    if not questions:
        return [], {
            "reward_mean": 0.0,
            "em": 0.0,
            "f1": 0.0,
            "avg_tool_calls": 0.0,
            "avg_turns": 0.0,
            "syntax_err_rate": 0.0,
            "exec_err_rate": 0.0,
            "zero_std_group_fraction": 1.0,
        }

    fmt = prompt_formatter or (lambda msgs: _default_prompt_formatter(msgs, tokenizer))
    envs: list[MultiTurnAgentEnv] = []
    q_indices: list[int] = []
    step_logs: list[list[dict[str, Any]]] = []

    for q_idx, item in enumerate(questions):
        for _g in range(group_size):
            env = env_factory()
            env.reset(
                question=item["question"],
                gold_answer=item.get("answer"),
                answer_aliases=item.get("answer_aliases"),
                metadata={"id": item.get("id"), "source": item.get("source")},
            )
            envs.append(env)
            q_indices.append(q_idx)
            step_logs.append([])

    for turn in range(max_turns):
        active_indices = [i for i, env in enumerate(envs) if not env.done]
        if not active_indices:
            break
        prompts = [fmt(envs[i].messages) for i in active_indices]
        seeds = [int(base_seed + step_idx * 100_000 + turn * 10_000 + i) for i in active_indices]
        raw_outputs = _call_generate_fn(generate_fn, prompts, seeds)
        if len(raw_outputs) != len(active_indices):
            raise RuntimeError(
                f"generate_fn returned {len(raw_outputs)} outputs for {len(active_indices)} prompts."
            )
        for env_idx, raw_out in zip(active_indices, raw_outputs):
            step_res = envs[env_idx].step(raw_out)
            step_logs[env_idx].append(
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

    grouped_raw: list[list[RolloutTrajectory]] = [[] for _ in questions]
    for env_idx, (env, steps) in enumerate(zip(envs, step_logs)):
        q_idx = q_indices[env_idx]
        item = questions[q_idx]
        ep_dict = {
            "question_id": str(item.get("id", q_idx)),
            "source": str(item.get("source", "unknown")),
            "question": item["question"],
            "gold_answer": item.get("answer", ""),
            "answer_aliases": list(item.get("answer_aliases") or []),
            "steps": steps,
        }
        rb = score_episode(ep_dict, cfg=reward_cfg)
        input_ids, loss_mask = build_trajectory_tokens_and_mask(
            env.messages,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
        )
        num_wiki = sum(
            1 for s in steps if s.get("action_kind") == "tool_call" and s.get("tool_name") == "wiki_search"
        )
        num_py = sum(
            1 for s in steps if s.get("action_kind") == "tool_call" and s.get("tool_name") == "python_exec"
        )
        answered = any(s.get("action_kind") == "answer" for s in steps)
        predicted = next(
            (str(s.get("answer", "")) for s in reversed(steps) if s.get("action_kind") == "answer"),
            "",
        )
        traj = RolloutTrajectory(
            question_id=str(item.get("id", q_idx)),
            source=str(item.get("source", "unknown")),
            question=str(item["question"]),
            gold_answer=str(item.get("answer", "")),
            answer_aliases=[str(a) for a in (item.get("answer_aliases") or [])],
            messages=[dict(m) for m in env.messages],
            steps=steps,
            input_ids=input_ids,
            loss_mask=loss_mask,
            reward_breakdown=rb,
            reward=rb.reward,
            advantage=0.0,
            em=rb.em,
            f1=rb.f1,
            num_turns=len(steps),
            num_tool_calls=num_wiki + num_py,
            num_wiki_search=num_wiki,
            num_python_exec=num_py,
            has_syntax_error=rb.syntax_error,
            has_exec_error=rb.exec_error,
            answered=answered,
            predicted_answer=predicted,
        )
        grouped_raw[q_idx].append(traj)

    zero_std_groups = 0
    all_trajs: list[RolloutTrajectory] = []
    for group in grouped_raw:
        advs, stats = compute_group_advantages([t.reward for t in group])
        if stats["is_zero_std"]:
            zero_std_groups += 1
        for traj, adv in zip(group, advs):
            traj.advantage = float(adv)
            all_trajs.append(traj)

    n_traj = max(len(all_trajs), 1)
    n_groups = max(len(grouped_raw), 1)
    metrics = {
        "reward_mean": sum(t.reward for t in all_trajs) / n_traj,
        "em": sum(t.em for t in all_trajs) / n_traj,
        "f1": sum(t.f1 for t in all_trajs) / n_traj,
        "avg_tool_calls": sum(t.num_tool_calls for t in all_trajs) / n_traj,
        "avg_turns": sum(t.num_turns for t in all_trajs) / n_traj,
        "syntax_err_rate": sum(1 for t in all_trajs if t.has_syntax_error) / n_traj,
        "exec_err_rate": sum(1 for t in all_trajs if t.has_exec_error) / n_traj,
        "zero_std_group_fraction": zero_std_groups / n_groups,
    }
    return grouped_raw, metrics
