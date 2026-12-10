"""CPU unit tests for Stage 5 (Two-phase Best-of-N, PRM-guided Beam Search, and resume)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from env.gym_env import MultiTurnAgentEnv
from inference.beam_search import OffloadablePRMScorer, run_beam_search
from inference.best_of_n import (
    evaluate_best_of_n_records,
    format_best_of_n_table,
    generate_best_of_n_candidates,
    score_candidates_with_prm,
    select_majority_vote_candidate,
    select_oracle_candidate,
    select_prm_best_candidate,
)
from inference.common import compute_all_aggregations, select_eval_subset
from prm.model import ProcessRewardModel
from tests.test_loss_mask import MockQwenChatTokenizer
from tests.test_prm import TinyCausalBackbone
from utils.config import load_config


def test_beam_search_yaml_config_l4_constraints() -> None:
    cfg = load_config("configs/beam_search.yaml", load_env=False)
    policy = cfg["policy"]
    prm = cfg["prm"]
    bon = cfg["best_of_n"]
    bs = cfg["beam_search"]

    assert policy["base_model"] == "Qwen/Qwen2.5-3B-Instruct"
    assert policy["lora_path"] == "/content/drive/MyDrive/agentic_rl_prm/checkpoints/grpo/step_00050/adapter"
    assert policy["enforce_eager"] is True
    assert policy["max_seq_len"] == 2560
    assert policy["temperature"] == pytest.approx(0.7)
    assert policy["top_p"] == pytest.approx(0.9)
    assert policy["best_of_n_gpu_memory_utilization"] == pytest.approx(0.75)
    assert policy["beam_search_gpu_memory_utilization"] == pytest.approx(0.45)

    assert prm["model_path"] == "/content/drive/MyDrive/agentic_rl_prm/checkpoints/prm/best"
    assert prm["torch_dtype"] == "bfloat16"
    assert prm["score_agg"] == "min"
    assert prm["offload_to_cpu"] is True

    assert bon["n_samples"] == 4
    assert bon["max_turns"] == 5
    assert bon["max_seq_len"] == 2560

    assert bs["beam_width"] == 2
    assert bs["branch_factor"] == 2
    assert bs["max_turns"] == 5
    assert bs["max_seq_len"] == 2560


def test_select_eval_subset_stratified_and_nested() -> None:
    questions = [
        {"id": f"hp_{i}", "source": "hotpotqa", "question": f"HP {i}", "answer": "a"}
        for i in range(25)
    ] + [
        {"id": f"mq_{i}", "source": "musique", "question": f"MQ {i}", "answer": "b"}
        for i in range(25)
    ]

    sub10 = select_eval_subset(questions, 10, stratified=True)
    sub30 = select_eval_subset(questions, 30, stratified=True)

    assert len(sub10) == 10
    assert sum(1 for q in sub10 if q["source"] == "hotpotqa") == 5
    assert sum(1 for q in sub10 if q["source"] == "musique") == 5

    assert len(sub30) == 30
    assert sum(1 for q in sub30 if q["source"] == "hotpotqa") == 15
    assert sum(1 for q in sub30 if q["source"] == "musique") == 15

    ids10 = {q["id"] for q in sub10}
    ids30 = {q["id"] for q in sub30}
    assert ids10.issubset(ids30)


def test_best_of_n_majority_voting() -> None:
    record = {
        "question_id": "q_mv",
        "source": "hotpotqa",
        "question": "Capital of France?",
        "gold_answer": "Paris",
        "answer_aliases": [],
        "candidates": [
            {"sample_idx": 0, "answered": True, "predicted_answer": "Lyon", "em": 0.0, "f1": 0.0, "num_turns": 1},
            {"sample_idx": 1, "answered": True, "predicted_answer": "The Paris!", "em": 1.0, "f1": 1.0, "num_turns": 2},
            {"sample_idx": 2, "answered": False, "predicted_answer": "", "em": 0.0, "f1": 0.0, "num_turns": 5},
            {"sample_idx": 3, "answered": True, "predicted_answer": "paris", "em": 1.0, "f1": 1.0, "num_turns": 2},
        ],
    }
    ep = select_majority_vote_candidate(record)
    assert ep["answered"] is True
    assert ep["em"] == 1.0
    assert ep["f1"] == 1.0
    assert ep["predicted_answer"] == "The Paris!"
    assert ep["vote_counts"] == {"lyon": 1, "paris": 2}

    # Tie breaking falls back to first-seen normalized answer; unanswered candidates are excluded
    tie_rec = {
        "question_id": "q_tie",
        "source": "musique",
        "question": "Q?",
        "gold_answer": "Beta",
        "candidates": [
            {"sample_idx": 0, "answered": False, "predicted_answer": "", "num_turns": 5},
            {"sample_idx": 1, "answered": True, "predicted_answer": "Alpha", "em": 0.0, "f1": 0.0, "num_turns": 1},
            {"sample_idx": 2, "answered": True, "predicted_answer": "Beta", "em": 1.0, "f1": 1.0, "num_turns": 1},
        ],
    }
    ep_tie = select_majority_vote_candidate(tie_rec)
    assert ep_tie["predicted_answer"] == "Alpha"
    assert ep_tie["em"] == 0.0

    # All-unanswered fallback
    empty_rec = {
        "question_id": "q_none",
        "source": "hotpotqa",
        "question": "Q?",
        "gold_answer": "A",
        "candidates": [
            {"sample_idx": 0, "answered": False, "predicted_answer": "", "num_turns": 5},
            {"sample_idx": 1, "answered": False, "predicted_answer": "", "num_turns": 5},
        ],
    }
    ep_none = select_majority_vote_candidate(empty_rec)
    assert ep_none["answered"] is False
    assert ep_none["em"] == 0.0


def test_best_of_n_prm_aggregations_min_mean_product_last() -> None:
    vectors = [
        [0.78, 0.78, 0.78],  # highest min (0.78)
        [0.99, 0.99, 0.70],  # highest mean (0.893333)
        [0.95, 0.77],        # highest product (0.7315)
        [0.20, 0.98],        # highest last (0.98)
    ]
    candidates = []
    for idx, vec in enumerate(vectors):
        candidates.append(
            {
                "sample_idx": idx,
                "answered": True,
                "predicted_answer": f"ans_{idx}",
                "em": 1.0 if idx == 0 else 0.0,
                "f1": 1.0 if idx == 0 else 0.0,
                "num_turns": len(vec),
                "prm_step_scores": vec,
                "prm_scores": compute_all_aggregations(vec),
            }
        )

    record = {
        "question_id": "q_agg",
        "source": "hotpotqa",
        "question": "Q?",
        "gold_answer": "ans_0",
        "candidates": candidates,
    }

    best_min = select_prm_best_candidate(record, "min")
    best_mean = select_prm_best_candidate(record, "mean")
    best_prod = select_prm_best_candidate(record, "product")
    best_last = select_prm_best_candidate(record, "last")

    assert best_min["selected_sample_idx"] == 0
    assert best_min["selected_prm_score"] == pytest.approx(0.78, abs=1e-5)
    assert best_mean["selected_sample_idx"] == 1
    assert best_mean["selected_prm_score"] == pytest.approx((0.99 + 0.99 + 0.70) / 3.0, abs=1e-5)
    assert best_prod["selected_sample_idx"] == 2
    assert best_prod["selected_prm_score"] == pytest.approx(0.95 * 0.77, abs=1e-5)
    assert best_last["selected_sample_idx"] == 3
    assert best_last["selected_prm_score"] == pytest.approx(0.98, abs=1e-5)


def test_best_of_n_oracle_pass_at_n_and_summary_table() -> None:
    scored_records = [
        {
            "question_id": "hp_1",
            "source": "hotpotqa",
            "question": "Q1",
            "gold_answer": "Paris",
            "answer_aliases": [],
            "candidates": [
                {
                    "sample_idx": 0,
                    "answered": True,
                    "predicted_answer": "Lyon",
                    "em": 0.0,
                    "f1": 0.0,
                    "num_turns": 2,
                    "num_wiki_search": 1,
                    "num_python_exec": 0,
                    "num_format_errors": 0,
                    "num_tool_call_syntax_errors": 0,
                    "prm_scores": compute_all_aggregations([0.30, 0.30]),
                },
                {
                    "sample_idx": 1,
                    "answered": True,
                    "predicted_answer": "Paris",
                    "em": 1.0,
                    "f1": 1.0,
                    "num_turns": 2,
                    "num_wiki_search": 1,
                    "num_python_exec": 0,
                    "num_format_errors": 0,
                    "num_tool_call_syntax_errors": 0,
                    "prm_scores": compute_all_aggregations([0.90, 0.90]),
                },
            ],
        },
        {
            "question_id": "mq_1",
            "source": "musique",
            "question": "Q2",
            "gold_answer": "1960",
            "answer_aliases": [],
            "candidates": [
                {
                    "sample_idx": 0,
                    "answered": True,
                    "predicted_answer": "1959",
                    "em": 0.0,
                    "f1": 0.0,
                    "num_turns": 2,
                    "num_wiki_search": 1,
                    "num_python_exec": 0,
                    "num_format_errors": 0,
                    "num_tool_call_syntax_errors": 0,
                    "prm_scores": compute_all_aggregations([0.80, 0.80]),
                },
                {
                    "sample_idx": 1,
                    "answered": True,
                    "predicted_answer": "1959",
                    "em": 0.0,
                    "f1": 0.0,
                    "num_turns": 2,
                    "num_wiki_search": 1,
                    "num_python_exec": 0,
                    "num_format_errors": 0,
                    "num_tool_call_syntax_errors": 0,
                    "prm_scores": compute_all_aggregations([0.40, 0.40]),
                },
            ],
        },
    ]

    oracle_hp = select_oracle_candidate(scored_records[0])
    oracle_mq = select_oracle_candidate(scored_records[1])
    assert oracle_hp["em"] == 1.0
    assert oracle_mq["em"] == 0.0

    eval_out = evaluate_best_of_n_records(scored_records)
    methods = eval_out["methods"]

    # Single-sample avg: hp=0.5, mq=0.0 => overall=0.25
    assert methods["single_sample_avg"]["overall"]["em"] == pytest.approx(0.25)
    assert methods["single_sample_avg"]["hotpotqa"]["em"] == pytest.approx(0.5)
    assert methods["single_sample_avg"]["musique"]["em"] == pytest.approx(0.0)

    # PRM Best-of-N (min): picks Paris on hp_1 -> overall=0.5
    assert methods["prm_bon_min"]["overall"]["em"] == pytest.approx(0.5)
    assert methods["prm_bon_min"]["hotpotqa"]["em"] == pytest.approx(1.0)
    assert methods["prm_bon_min"]["musique"]["em"] == pytest.approx(0.0)

    # Oracle Pass@N: hp_1=1.0, mq_1=0.0 => overall=0.5
    assert methods["oracle_pass_at_n"]["overall"]["em"] == pytest.approx(0.5)

    table = format_best_of_n_table(methods, n_samples=2, title="Unit Test Table")
    assert "Single-sample (avg)" in table
    assert "Majority Voting @2" in table
    assert "PRM Best-of-N (min)" in table
    assert "Oracle Pass@2" in table


def test_best_of_n_two_phase_with_real_cpu_prm_and_resume(tmp_path: Path) -> None:
    questions = [
        {"id": "q1", "source": "hotpotqa", "question": "Q1?", "answer": "42", "answer_aliases": []},
        {"id": "q2", "source": "musique", "question": "Q2?", "answer": "Rome", "answer_aliases": []},
    ]
    out_jsonl = tmp_path / "bon_candidates.jsonl"

    def env_factory() -> MultiTurnAgentEnv:
        return MultiTurnAgentEnv(wiki_search_fn=lambda q, k: f"[1] Doc\nResult for {q}", max_turns=4)

    gen_calls: list[int] = []

    def mock_generate(prompts: list[str], seeds: list[int]) -> list[str]:
        gen_calls.append(len(prompts))
        outs: list[str] = []
        for p, s in zip(prompts, seeds):
            has_obs = "[user]\n<tool_response>" in p
            if not has_obs:
                outs.append('<think>Search.</think><tool_call>{"name": "wiki_search", "arguments": {"query": "fact"}}</tool_call>')
            else:
                if "Q1?" in p:
                    ans = "42" if s % 2 == 0 else "41"
                else:
                    ans = "Rome"
                outs.append(f"<think>Done.</think><answer>{ans}</answer>")
        return outs

    # Run Phase 1 on first question only, then append a corrupted trailing line
    first_recs = generate_best_of_n_candidates(
        questions[:1],
        env_factory=env_factory,
        generate_fn=mock_generate,
        n_samples=3,
        max_turns=4,
        batch_size=1,
        output_jsonl=out_jsonl,
        resume=True,
        seed=10,
    )
    assert len(first_recs) == 1
    assert len(first_recs[0]["candidates"]) == 3

    with out_jsonl.open("a", encoding="utf-8") as f:
        f.write('{"question_id": "corrupted_partial"\n')

    calls_before_resume = len(gen_calls)
    resumed_recs = generate_best_of_n_candidates(
        questions,
        env_factory=env_factory,
        generate_fn=mock_generate,
        n_samples=3,
        max_turns=4,
        batch_size=2,
        output_jsonl=out_jsonl,
        resume=True,
        seed=10,
    )
    assert len(resumed_recs) == 2
    assert [r["question_id"] for r in resumed_recs] == ["q1", "q2"]
    # Only q2 (3 candidates x 2 turns = 2 generate calls) should have run after resume
    assert len(gen_calls) - calls_before_resume == 2
    assert sum(gen_calls[calls_before_resume:]) == 6

    # Phase 2: score all candidates with a real CPU ProcessRewardModel + MockQwenChatTokenizer
    tokenizer = MockQwenChatTokenizer()
    prm = ProcessRewardModel(TinyCausalBackbone(vocab_size=2048, hidden_size=32), hidden_size=32)
    scored = score_candidates_with_prm(
        resumed_recs,
        prm_model=prm,
        prm_tokenizer=tokenizer,
        max_seq_len=2560,
        batch_size=2,
    )
    for rec in scored:
        for cand in rec["candidates"]:
            assert len(cand["prm_step_scores"]) == 2
            assert all(0.0 <= s <= 1.0 for s in cand["prm_step_scores"])
            assert set(cand["prm_scores"].keys()) == {"min", "mean", "product", "last"}


def test_beam_search_branching_tool_execution_and_pruning(tmp_path: Path) -> None:
    questions = [
        {"id": "bs_1", "source": "hotpotqa", "question": "What is 20 + 22?", "answer": "42", "answer_aliases": []},
    ]
    tool_calls_seen: list[str] = []

    def mock_wiki(query: str, top_k: int) -> str:
        tool_calls_seen.append(query)
        return f"[1] Hint\nQuery={query}"

    def env_factory() -> MultiTurnAgentEnv:
        return MultiTurnAgentEnv(wiki_search_fn=mock_wiki, max_turns=3)

    expansion_batches: list[int] = []

    def mock_generate(prompts: list[str], seeds: list[int]) -> list[str]:
        expansion_batches.append(len(prompts))
        outs: list[str] = []
        for idx, (p, _s) in enumerate(zip(prompts, seeds)):
            obs_count = p.count("[user]\n<tool_response>")
            if obs_count == 0:
                # 4 root branches: tag each branch query so PRM can rank them
                outs.append(
                    f'<think>Branch {idx}</think><tool_call>{{"name": "wiki_search", "arguments": {{"query": "path_{idx}"}}}}</tool_call>'
                )
            elif obs_count == 1:
                if "Query=path_2" in p:
                    # Top beam from turn 1 expands into 2 final answers; idx % 2 == 1 gets higher PRM score
                    ans = "42" if (idx % 2 == 1) else "41"
                    outs.append(f"<think>Answer {ans}</think><answer>{ans}</answer>")
                else:
                    outs.append("<think>Wrong path</think><answer>99</answer>")
            else:
                outs.append("<think>Fallback</think><answer>0</answer>")
        return outs

    def mock_score(trajectories: list[list[dict[str, str]]]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for msgs in trajectories:
            joined = "\n".join(m["content"] for m in msgs)
            if "<answer>42</answer>" in joined:
                results.append({"step_scores": [0.91, 0.96]})
            elif "<answer>41</answer>" in joined:
                results.append({"step_scores": [0.91, 0.60]})
            elif "<answer>99</answer>" in joined:
                results.append({"step_scores": [0.85, 0.30]})
            elif "Query=path_2" in joined:
                results.append({"step_scores": [0.91]})
            elif "Query=path_0" in joined:
                results.append({"step_scores": [0.85]})
            elif "Query=path_1" in joined:
                results.append({"step_scores": [0.40]})
            else:
                results.append({"step_scores": [0.20]})
        return results

    out_jsonl = tmp_path / "beam.jsonl"
    episodes = run_beam_search(
        questions,
        env_factory=env_factory,
        generate_fn=mock_generate,
        score_fn=mock_score,
        beam_width=2,
        branch_factor=2,
        max_turns=3,
        score_agg="min",
        batch_size=1,
        output_jsonl=out_jsonl,
        resume=False,
        seed=42,
    )

    assert len(episodes) == 1
    ep = episodes[0]
    # Turn 0: 1 root -> B*K=4 expansions. Turn 1: 2 surviving beams -> 2*2=4 expansions. All 4 answered -> early stop!
    assert expansion_batches == [4, 4]
    assert set(tool_calls_seen) == {"path_0", "path_1", "path_2", "path_3"}
    assert ep["predicted_answer"] == "42"
    assert ep["em"] == 1.0
    assert ep["selected_prm_score"] == pytest.approx(0.91)
    assert ep["selected_step_scores"] == [0.91, 0.96]
    assert ep["num_expansions"] == 8
    assert out_jsonl.exists()


def test_beam_search_offloadable_prm_scorer_cpu() -> None:
    tokenizer = MockQwenChatTokenizer()
    prm = ProcessRewardModel(TinyCausalBackbone(vocab_size=2048, hidden_size=32), hidden_size=32)
    trajs = [
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Question: Q?"},
            {"role": "assistant", "content": "<think>t</think><answer>A</answer>"},
        ]
    ]
    for offload in (True, False):
        scorer = OffloadablePRMScorer(prm, tokenizer, max_seq_len=256, batch_size=2, offload_to_cpu=offload)
        res = scorer.score(trajs)
        assert len(res) == 1
        assert len(res[0]["step_scores"]) == 1
        assert 0.0 <= res[0]["step_scores"][0] <= 1.0


def test_beam_search_resume_skips_completed_and_handles_corrupted_tail(tmp_path: Path) -> None:
    questions = [
        {"id": "q_a", "source": "hotpotqa", "question": "QA?", "answer": "yes"},
        {"id": "q_b", "source": "musique", "question": "QB?", "answer": "no"},
    ]
    out_jsonl = tmp_path / "beam_resume.jsonl"

    def env_factory() -> MultiTurnAgentEnv:
        return MultiTurnAgentEnv(wiki_search_fn=lambda q, k: "[1] Doc\nOk", max_turns=2)

    seen_prompts: list[str] = []

    def mock_generate(prompts: list[str], seeds: list[int]) -> list[str]:
        del seeds
        seen_prompts.extend(prompts)
        outs = []
        for p in prompts:
            ans = "yes" if "QA?" in p else "no"
            outs.append(f"<think>Direct</think><answer>{ans}</answer>")
        return outs

    def mock_score(trajectories: list[list[dict[str, str]]]) -> list[dict[str, Any]]:
        return [{"step_scores": [0.8]} for _ in trajectories]

    eps1 = run_beam_search(
        questions[:1],
        env_factory=env_factory,
        generate_fn=mock_generate,
        score_fn=mock_score,
        beam_width=2,
        branch_factor=2,
        max_turns=2,
        batch_size=1,
        output_jsonl=out_jsonl,
        resume=True,
    )
    assert len(eps1) == 1
    assert any("QA?" in p for p in seen_prompts)

    # Corrupt trailing JSONL line
    with out_jsonl.open("a", encoding="utf-8") as f:
        f.write('{"question_id": "broken_line"\n')

    seen_prompts.clear()
    eps_all = run_beam_search(
        questions,
        env_factory=env_factory,
        generate_fn=mock_generate,
        score_fn=mock_score,
        beam_width=2,
        branch_factor=2,
        max_turns=2,
        batch_size=2,
        output_jsonl=out_jsonl,
        resume=True,
    )
    assert [e["question_id"] for e in eps_all] == ["q_a", "q_b"]
    assert all(e["em"] == 1.0 for e in eps_all)
    assert not any("QA?" in p for p in seen_prompts)
    assert any("QB?" in p for p in seen_prompts)


def test_inference_package_disables_jax_gpu_preallocation_and_skip_scoring_flag() -> None:
    import os
    import inference
    import env
    from inference.best_of_n import build_arg_parser

    del inference, env
    assert os.environ.get("JAX_PLATFORMS") == "cpu"
    assert os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE") == "false"

    args = build_arg_parser().parse_args(["--skip-scoring"])
    assert args.skip_scoring is True


def test_beam_search_sleep_mode_offload_sequence(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    import inference.beam_search as bs_mod

    events: list[str] = []

    class FakeEngine:
        enable_sleep_mode = True

        def sleep(self, level: int = 1) -> None:
            events.append(f"sleep:{level}")

        def wake_up(self) -> None:
            events.append("wake_up")

    class FakeModel:
        def to(self, device: str) -> "FakeModel":
            events.append(f"to:{device}")
            return self

    def fake_score_steps(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        events.append("score")
        return [{"step_scores": [0.75]}]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    monkeypatch.setattr(bs_mod, "score_steps", fake_score_steps)

    scorer = OffloadablePRMScorer(
        FakeModel(),
        MockQwenChatTokenizer(),
        offload_to_cpu=True,
        vllm_engine=FakeEngine(),
    )
    out = scorer.score([[{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]])
    assert out == [{"step_scores": [0.75]}]
    assert events == ["sleep:1", "to:cuda:0", "score", "to:cpu", "empty_cache", "wake_up"]

    parsed = bs_mod.build_arg_parser().parse_args(["--vllm-sleep-mode"])
    assert parsed.vllm_sleep_mode is True
