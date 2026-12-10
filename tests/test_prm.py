"""CPU unit tests for Stage 4 (MC rollout collection, PRM alignment, causal masking, training, and scoring)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from env.gym_env import SYSTEM_PROMPT, MultiTurnAgentEnv
from eval.run_eval import resolve_lora_path
from prm.collect_mc_data import (
    collect_mc_dataset,
    compute_mc_step_stats,
    extract_step_prefixes,
    load_completed_mc_records,
    select_train_questions,
)
from prm.model import (
    ProcessRewardModel,
    build_prm_step_sequence,
    compute_prm_step_loss,
    save_prm_checkpoint,
    score_steps,
)
from prm.train_prm import (
    PRMDataset,
    collate_prm_batch,
    compute_prm_metrics,
    evaluate_prm,
    group_split_records,
    is_better_metric,
)
from tests.test_loss_mask import MockQwenChatTokenizer


class TinyCausalBackbone(nn.Module):
    """Minimal strictly causal Transformer-like backbone for CPU PRM verification."""

    def __init__(self, vocab_size: int = 512, hidden_size: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads=4, batch_first=True)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor]:
        del use_cache
        bsz, seq_len = input_ids.shape
        x = self.embed(input_ids)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device),
            diagonal=1,
        )
        key_padding_mask = (
            torch.zeros_like(attention_mask, dtype=x.dtype).masked_fill(attention_mask == 0, float("-inf"))
            if attention_mask is not None
            else None
        )
        attn_out, _ = self.attn(
            x,
            x,
            x,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        out = self.norm(x + self.proj(attn_out))
        return (out,)


def test_extract_step_prefixes_and_truncation() -> None:
    env = MultiTurnAgentEnv(
        wiki_search_fn=lambda q, k: f"[1] Doc\nInfo for {q}",
        python_exec_fn=lambda code: "1960",
        max_turns=3,
    )
    env.reset("When was HBU founded?", gold_answer="1960")

    r1 = env.step('<think>Search</think><tool_call>{"name": "wiki_search", "arguments": {"query": "HBU"}}</tool_call>')
    r2 = env.step("<think>bad</think><answer>x</answer> extra")
    r3 = env.step('<think>Calc</think><tool_call>{"name": "python_exec", "arguments": {"code": "print(1960)"}}</tool_call>')
    assert r3.done is True

    steps = [
        {"turn": 1, "action_kind": "tool_call", "tool_name": "wiki_search", "em": 0.0, "f1": 0.0},
        {"turn": 2, "action_kind": "invalid", "tool_name": None, "em": 0.0, "f1": 0.0},
        {"turn": 3, "action_kind": "tool_call", "tool_name": "python_exec", "em": 0.0, "f1": 0.0},
    ]

    prefixes, counts = extract_step_prefixes(
        env.messages,
        steps,
        max_turns=3,
        include_invalid_steps=False,
        include_terminal_answer_step=True,
    )
    # Turn 1 has remaining_turns=2 (kept); turn 2 invalid (filtered); turn 3 has remaining_turns=0 (filtered)
    assert len(prefixes) == 1
    assert prefixes[0]["turn"] == 1
    assert prefixes[0]["remaining_turns"] == 2
    assert prefixes[0]["end_msg_idx"] == 3
    assert prefixes[0]["prefix_messages"][-1]["role"] == "user"
    assert "<tool_response>" in prefixes[0]["prefix_messages"][-1]["content"]
    assert counts["filtered_invalid_steps"] == 1
    assert counts["filtered_no_remaining_turns"] == 1

    # Also check terminal <answer> step extraction
    env2 = MultiTurnAgentEnv(wiki_search_fn=lambda q, k: "[1] Doc\n1960", max_turns=5)
    env2.reset("Q?", gold_answer="1960")
    s1 = env2.step('<think>s</think><tool_call>{"name": "wiki_search", "arguments": {"query": "q"}}</tool_call>')
    s2 = env2.step("<think>a</think><answer>1960</answer>")
    assert not s1.done and s2.done
    steps2 = [
        {"turn": 1, "action_kind": "tool_call", "tool_name": "wiki_search"},
        {"turn": 2, "action_kind": "answer", "em": 1.0, "f1": 1.0},
    ]
    p2, _ = extract_step_prefixes(env2.messages, steps2, max_turns=5, include_terminal_answer_step=True)
    assert len(p2) == 2
    assert p2[0]["is_terminal"] is False and p2[0]["end_msg_idx"] == 3
    assert p2[1]["is_terminal"] is True and p2[1]["end_msg_idx"] == 4


def test_select_train_questions_excludes_val_test_overlap() -> None:
    train = [
        {"id": "t1", "source": "hotpotqa", "question": "Question One?", "answer": "a"},
        {"id": "val_1", "source": "hotpotqa", "question": "Val by id?", "answer": "b"},
        {"id": "t3", "source": "musique", "question": "The Test Question!", "answer": "c"},
        {"id": "t4", "source": "musique", "question": "Unique Train Q?", "answer": "d"},
        {"id": "t5", "source": "hotpotqa", "question": "Another Train Q?", "answer": "e"},
    ]
    val = [{"id": "val_1", "source": "hotpotqa", "question": "Different text"}]
    test = [{"id": "test_1", "source": "musique", "question": "test question"}]

    selected, stats = select_train_questions(train, val_questions=val, test_questions=test, num_questions=10, seed=42)
    selected_ids = {q["id"] for q in selected}
    assert selected_ids == {"t1", "t4", "t5"}
    assert stats["excluded_val_test_overlap"] == 2
    assert stats["selected_count"] == 3


def test_compute_mc_step_stats_and_collect_mc_dataset_with_resume(tmp_path: Path) -> None:
    stats = compute_mc_step_stats(
        [
            {"em": 1.0, "f1": 1.0, "answered": True},
            {"em": 0.0, "f1": 0.5, "answered": True},
            {"em": 1.0, "f1": 1.0, "answered": True},
            {"em": 0.0, "f1": 0.0, "answered": False},
        ]
    )
    assert stats["v_t"] == 0.5
    assert stats["f1_mean"] == 0.625
    assert stats["answered_rate"] == 0.75
    assert stats["num_mc_rollouts"] == 4

    tok = MockQwenChatTokenizer()
    questions = [
        {"id": "q0", "source": "hotpotqa", "question": "Precompleted Q0?", "answer": "A0", "answer_aliases": []},
        {"id": "q1", "source": "hotpotqa", "question": "Collect Q1?", "answer": "1960", "answer_aliases": []},
        {"id": "q2", "source": "musique", "question": "Collect Q2?", "answer": "Paris", "answer_aliases": []},
    ]
    out_jsonl = tmp_path / "mc.jsonl"
    # Pre-populate q0 + a corrupted partial tail line to verify crash-safe resume
    pre_rec = {
        "question_id": "q0",
        "source": "hotpotqa",
        "question": "Precompleted Q0?",
        "gold_answer": "A0",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Question: Precompleted Q0?"},
            {"role": "assistant", "content": "<think>Done</think><answer>A0</answer>"},
        ],
        "base_em": 1.0,
        "base_f1": 1.0,
        "base_answered": True,
        "num_turns": 1,
        "steps": [
            {"step_idx": 0, "turn": 1, "end_msg_idx": 2, "action_kind": "answer", "is_terminal": True, "v_t": 1.0, "f1_mean": 1.0}
        ],
    }
    with out_jsonl.open("w", encoding="utf-8") as f:
        f.write(json.dumps(pre_rec) + "\n")
        f.write('{"question_id": "q1", "truncated_partial": \n')

    assert list(load_completed_mc_records(out_jsonl).keys()) == ["q0"]

    seen_prompts: list[str] = []
    seen_seeds_per_prompt: list[int] = []

    def mock_generate(prompts: list[str], seeds: list[int]) -> list[str]:
        seen_prompts.extend(prompts)
        seen_seeds_per_prompt.extend(seeds)
        outs: list[str] = []
        for p, s in zip(prompts, seeds):
            assert "Precompleted Q0?" not in p
            if "MOCK_WIKI_OBS" not in p:
                outs.append(
                    '<think>Search first.</think><tool_call>{"name": "wiki_search", "arguments": {"query": "fact", "top_k": 3}}</tool_call>'
                )
            elif "Collect Q1?" in p:
                # Deterministic mix of correct & wrong across MC seeds: 3/4 correct -> v_t=0.75
                if (s % 4) != 0:
                    outs.append("<think>Found 1960.</think><answer>1960</answer>")
                else:
                    outs.append("<think>Wrong guess.</think><answer>1959</answer>")
            else:
                outs.append("<think>Always wrong.</think><answer>Lyon</answer>")
        return outs

    records, summary = collect_mc_dataset(
        questions,
        env_factory=lambda: MultiTurnAgentEnv(wiki_search_fn=lambda q, k: f"[1] Doc\nMOCK_WIKI_OBS {q}", max_turns=5),
        generate_fn=mock_generate,
        tokenizer=tok,
        mc_rollouts_per_step=4,
        max_turns=5,
        max_seq_len=2560,
        checkpoint_every=2,
        rollout_batch_size=4,
        output_jsonl=out_jsonl,
        resume=True,
        seed=42,
    )

    assert [r["question_id"] for r in records] == ["q0", "q1", "q2"]
    q1_rec = records[1]
    assert q1_rec["steps"][0]["is_terminal"] is False
    assert q1_rec["steps"][0]["num_mc_rollouts"] == 4
    assert 0.0 <= q1_rec["steps"][0]["v_t"] <= 1.0
    # At least two distinct outcomes across the 4 MC rollouts (seeds differed)
    assert len(set(seen_seeds_per_prompt)) == len(seen_seeds_per_prompt)
    assert q1_rec["steps"][0]["v_t"] in {0.25, 0.5, 0.75}

    q2_rec = records[2]
    assert q2_rec["steps"][0]["v_t"] == 0.0
    assert summary["num_trajectories"] == 3
    assert summary["class_balance"]["v_t_eq_0"] >= 1
    assert summary["class_balance"]["v_t_eq_1"] >= 1
    assert out_jsonl.with_name(f"{out_jsonl.stem}_stats.json").exists()


def test_group_split_no_question_id_leakage() -> None:
    records = []
    for q_idx in range(30):
        # 2 trajectories per question_id to ensure grouping keeps siblings together
        for copy_idx in range(2):
            records.append(
                {
                    "question_id": f"qid_{q_idx}",
                    "copy_idx": copy_idx,
                    "messages": [],
                    "steps": [],
                }
            )

    train_a, val_a = group_split_records(records, val_ratio=0.1, seed=42)
    train_b, val_b = group_split_records(records, val_ratio=0.1, seed=42)

    train_qids = {r["question_id"] for r in train_a}
    val_qids = {r["question_id"] for r in val_a}
    assert train_qids.isdisjoint(val_qids)
    assert len(val_qids) == 3
    assert len(train_qids) == 27
    assert len(train_a) == 54 and len(val_a) == 6
    assert [r["question_id"] for r in val_a] == [r["question_id"] for r in val_b]
    assert [r["question_id"] for r in train_a] == [r["question_id"] for r in train_b]


def test_prm_token_alignment_causal_non_leakage_and_loss_masking() -> None:
    tok = MockQwenChatTokenizer()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Question: Causal PRM test?"},
        {
            "role": "assistant",
            "content": '<think>Turn 1</think><tool_call>{"name": "wiki_search", "arguments": {"query": "alpha"}}</tool_call>',
        },
        {"role": "user", "content": "<tool_response>\nObs 1 alpha\n</tool_response>"},
        {
            "role": "assistant",
            "content": '<think>Turn 2</think><tool_call>{"name": "python_exec", "arguments": {"code": "print(1+1)"}}</tool_call>',
        },
        {"role": "user", "content": "<tool_response>\nObs 2 two\n</tool_response>"},
        {"role": "assistant", "content": "<think>Final</think><answer>2</answer>"},
    ]

    seq_full = build_prm_step_sequence(messages, tok, max_seq_len=2560)
    assert len(seq_full["steps"]) == 3
    pos1 = seq_full["steps"][0]["token_pos"]
    end1 = seq_full["steps"][0]["end_msg_idx"]

    # Prefix invariance: prefix up to step 1 has identical tokens to slice [:pos1+1]
    seq_prefix1 = build_prm_step_sequence(messages[: end1 + 1], tok, max_seq_len=2560)
    assert seq_prefix1["input_ids"] == seq_full["input_ids"][: pos1 + 1]

    # Truncation safety: short max_seq_len drops steps past cutoff
    seq_trunc = build_prm_step_sequence(messages, tok, max_seq_len=pos1 + 3)
    assert len(seq_trunc["steps"]) == 1
    assert seq_trunc["steps"][0]["token_pos"] == pos1

    # Strict causal non-leakage: perturbing turn 2/3 must NOT alter step 1 logit
    messages_alt = list(messages[:4]) + [
        {"role": "assistant", "content": "<think>Totally different turn 2</think><answer>99999</answer>"}
    ]
    seq_alt = build_prm_step_sequence(messages_alt, tok, max_seq_len=2560)

    torch.manual_seed(0)
    vocab_size = max(max(seq_full["input_ids"] + seq_alt["input_ids"]) + 10, 512)
    backbone = TinyCausalBackbone(vocab_size=vocab_size, hidden_size=32)
    prm = ProcessRewardModel(backbone, hidden_size=32, head_dropout=0.0)
    prm.eval()

    with torch.no_grad():
        logits_full = prm(torch.tensor([seq_full["input_ids"]], dtype=torch.long))
        logits_alt = prm(torch.tensor([seq_alt["input_ids"]], dtype=torch.long))

    assert abs(float(logits_full[0, pos1].item()) - float(logits_alt[0, pos1].item())) < 1e-5

    # Loss masking & gradient isolation: gradients exist ONLY on step_mask == 1 positions
    rec = {
        "question_id": "causal_1",
        "messages": messages,
        "steps": [
            {"step_idx": 0, "end_msg_idx": seq_full["steps"][0]["end_msg_idx"], "v_t": 0.75},
            {"step_idx": 1, "end_msg_idx": seq_full["steps"][1]["end_msg_idx"], "v_t": 0.25},
            {"step_idx": 2, "end_msg_idx": seq_full["steps"][2]["end_msg_idx"], "v_t": 1.0},
        ],
    }
    ds = PRMDataset([rec], tok, max_seq_len=2560)
    assert len(ds) == 1
    batch = collate_prm_batch([ds[0]], pad_token_id=tok.pad_token_id)

    logits_var = prm(batch["input_ids"], batch["attention_mask"]).detach().requires_grad_(True)
    loss, valid_cnt = compute_prm_step_loss(logits_var, batch["step_mask"], batch["step_targets"])
    assert float(valid_cnt.item()) == 3.0
    loss.backward()

    assert logits_var.grad is not None
    masked_pos = batch["step_mask"][0] == 0
    active_pos = batch["step_mask"][0] == 1
    assert torch.all(logits_var.grad[0, masked_pos] == 0.0)
    assert torch.all(logits_var.grad[0, active_pos] != 0.0)


def test_score_steps_aggregations_and_metrics_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    tok = MockQwenChatTokenizer()
    msgs_a = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Question: A?"},
        {"role": "assistant", "content": '<think>t1</think><tool_call>{"name": "wiki_search", "arguments": {"query": "a"}}</tool_call>'},
        {"role": "user", "content": "<tool_response>\nobs a\n</tool_response>"},
        {"role": "assistant", "content": "<think>t2</think><answer>yes</answer>"},
    ]
    msgs_b = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Question: B?"},
        {"role": "assistant", "content": "<think>b1</think><answer>no</answer>"},
    ]
    seq_a = build_prm_step_sequence(msgs_a, tok)
    seq_b = build_prm_step_sequence(msgs_b, tok)

    torch.manual_seed(7)
    vocab_size = max(max(seq_a["input_ids"] + seq_b["input_ids"]) + 10, 512)
    backbone = TinyCausalBackbone(vocab_size=vocab_size, hidden_size=32)
    prm = ProcessRewardModel(backbone, hidden_size=32, head_dropout=0.0)

    out_last = score_steps(prm, tok, [msgs_a, msgs_b], batch_size=1, aggregation="last")
    out_min = score_steps(prm, tok, [msgs_a, msgs_b], batch_size=2, aggregation="min")
    out_prod = score_steps(prm, tok, [msgs_a, msgs_b], batch_size=2, aggregation="product")
    out_mean = score_steps(prm, tok, [msgs_a, msgs_b], batch_size=2, aggregation="mean")

    assert len(out_last) == 2
    assert len(out_last[0]["step_scores"]) == 2
    assert len(out_last[1]["step_scores"]) == 1
    s0, s1 = out_last[0]["step_scores"]
    assert all(0.0 < s < 1.0 for s in (s0, s1))
    assert math.isclose(out_last[0]["aggregate_score"], s1, rel_tol=1e-5)
    assert math.isclose(out_min[0]["aggregate_score"], min(s0, s1), rel_tol=1e-5)
    assert math.isclose(out_prod[0]["aggregate_score"], s0 * s1, rel_tol=1e-5)
    assert math.isclose(out_mean[0]["aggregate_score"], (s0 + s1) / 2.0, rel_tol=1e-5)

    # Metrics + single-class edge case + checkpoint selection helper
    m_mixed = compute_prm_metrics([0.1, 0.2, 0.8, 0.9], [0.0, 0.25, 0.75, 1.0], mean_loss=0.31)
    assert m_mixed["val_auroc"] == 1.0
    assert m_mixed["val_spearman"] == 1.0
    assert m_mixed["val_brier"] is not None and m_mixed["val_brier"] < 0.05

    m_single = compute_prm_metrics([0.2, 0.4], [0.0, 0.0], mean_loss=0.45)
    assert m_single["val_auroc"] is None
    assert is_better_metric({"val_auroc": 0.82, "val_loss": 0.4}, {"val_auroc": 0.79, "val_loss": 0.3}) is True
    assert is_better_metric({"val_auroc": None, "val_loss": 0.30}, {"val_auroc": None, "val_loss": 0.40}) is True

    # Evaluate helper on CPU DataLoader
    rec_a = {
        "question_id": "a",
        "messages": msgs_a,
        "steps": [
            {"step_idx": 0, "end_msg_idx": seq_a["steps"][0]["end_msg_idx"], "v_t": 0.25},
            {"step_idx": 1, "end_msg_idx": seq_a["steps"][1]["end_msg_idx"], "v_t": 1.0},
        ],
    }
    rec_b = {
        "question_id": "b",
        "messages": msgs_b,
        "steps": [{"step_idx": 0, "end_msg_idx": seq_b["steps"][0]["end_msg_idx"], "v_t": 0.0}],
    }
    ds = PRMDataset([rec_a, rec_b], tok)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=2,
        shuffle=False,
        collate_fn=lambda b: collate_prm_batch(b, pad_token_id=tok.pad_token_id),
    )
    val_res = evaluate_prm(prm, loader, torch.device("cpu"))
    assert val_res["num_val_steps"] == 3
    assert val_res["val_loss"] is not None and val_res["val_loss"] > 0.0

    # Value head checkpoint save & reload equivalence
    ckpt_dir = tmp_path / "prm_ckpt"
    save_prm_checkpoint(ckpt_dir, prm, metadata={"base_model": "tiny-mock"})
    assert (ckpt_dir / "value_head.pt").exists()
    assert (ckpt_dir / "prm_config.json").exists()

    prm_reloaded = ProcessRewardModel(backbone, hidden_size=32, head_dropout=0.0)
    prm_reloaded.value_head.load_state_dict(torch.load(ckpt_dir / "value_head.pt", map_location="cpu", weights_only=True))
    out_reloaded = score_steps(prm_reloaded, tok, [msgs_a], aggregation="last")
    assert math.isclose(out_reloaded[0]["aggregate_score"], out_last[0]["aggregate_score"], rel_tol=1e-6)


def test_eval_resolve_lora_path(tmp_path: Path) -> None:
    step_dir = tmp_path / "step_00075"
    adapter_dir = step_dir / "adapter"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    assert resolve_lora_path(None) is None
    assert resolve_lora_path(str(step_dir)) == str(adapter_dir)
    assert resolve_lora_path(str(adapter_dir)) == str(adapter_dir)
    with pytest.raises(FileNotFoundError):
        resolve_lora_path(str(tmp_path / "does_not_exist"))


def test_prm_small_head_init_and_optimizer_param_groups() -> None:
    from prm.train_prm import _build_optimizer

    torch.manual_seed(0)
    backbone = TinyCausalBackbone(vocab_size=64, hidden_size=32)
    prm = ProcessRewardModel(backbone, hidden_size=32, head_dropout=0.0)

    head_linear = prm.value_head[-1]
    assert isinstance(head_linear, nn.Linear)
    assert float(head_linear.weight.std().item()) < 0.01
    assert torch.all(head_linear.bias == 0.0)

    opt = _build_optimizer(prm, lr=1e-4, head_lr=5e-4, weight_decay=0.01)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert opt.param_groups[1]["lr"] == pytest.approx(5e-4)


def test_resolve_cuda_amp_dtype_t4_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from prm.model import resolve_cuda_amp_dtype

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (7, 5))
    assert resolve_cuda_amp_dtype("bfloat16") == torch.float16
    assert resolve_cuda_amp_dtype("float32") == torch.float32

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (8, 9))
    assert resolve_cuda_amp_dtype("bfloat16") == torch.bfloat16
