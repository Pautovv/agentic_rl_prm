"""Unit tests for Stage 2 evaluation metrics, batched multi-turn rollout, majority voting, and resume."""

from __future__ import annotations

import json
from pathlib import Path

from env.gym_env import MultiTurnAgentEnv, parse_agent_response
from eval.metrics import (
    compute_dataset_metrics,
    compute_em,
    compute_f1,
    compute_metrics_by_source,
    format_metrics_table,
    normalize_answer,
    select_sample_trajectories,
)
from eval.run_eval import (
    STOP_SEQUENCES,
    build_sampling_kwargs,
    clean_model_output,
    load_completed_episodes,
    run_batched_episodes,
)


def test_em_and_f1_normalization() -> None:
    assert normalize_answer("The Eiffel Tower, Paris!") == "eiffel tower paris"
    assert compute_em("The 1960!", ["1961", "1960"]) == 1.0
    assert compute_em("Paris", ["Lyon"]) == 0.0
    assert compute_f1("yes", "no") == 0.0
    assert compute_f1("Barack Obama Jr.", "Barack Obama") > 0.7


def test_sampling_kwargs_stop_sequences() -> None:
    kw = build_sampling_kwargs("zero_shot", temperature=0.0, max_tokens=512, seed=42)
    assert kw["stop"] == STOP_SEQUENCES
    assert kw["include_stop_str_in_output"] is True
    assert kw["skip_special_tokens"] is False
    assert kw["temperature"] == 0.0
    assert kw["top_p"] == 1.0


def test_clean_model_output_preserves_tool_call_and_strips_chat_tokens() -> None:
    raw_tc = (
        '<|im_start|>assistant\n<think>Search first.</think>\n'
        '<tool_call>{"name": "wiki_search", "arguments": {"query": "David O. Russell", "top_k": 3}}'
        '</tool_call><|im_end|><|endoftext|>'
    ).replace("<|im_start|>assistant\n", "<|im_start|>")
    cleaned_tc = clean_model_output(raw_tc)
    assert "<|im_end|>" not in cleaned_tc
    assert "<|endoftext|>" not in cleaned_tc
    assert "<|im_start|>" not in cleaned_tc
    assert cleaned_tc.endswith("</tool_call>")
    parsed_tc = parse_agent_response(cleaned_tc)
    assert parsed_tc.is_valid and parsed_tc.kind == "tool_call"
    assert parsed_tc.tool_name == "wiki_search"
    assert parsed_tc.tool_args == {"query": "David O. Russell", "top_k": 3}

    raw_ans = "<think>Done.</think>\n<answer>no</answer><|im_end|><|end_of_text|>"
    cleaned_ans = clean_model_output(raw_ans)
    assert cleaned_ans.endswith("</answer>")
    parsed_ans = parse_agent_response(cleaned_ans)
    assert parsed_ans.is_valid and parsed_ans.answer == "no"


def test_batched_multiturn_rollout_and_metrics(tmp_path: Path) -> None:
    questions = [
        {
            "id": "hp_1",
            "source": "hotpotqa",
            "question": "What is 1900 + 60?",
            "answer": "1960",
            "answer_aliases": [],
            "gold_titles": ["Doc A"],
        },
        {
            "id": "mq_1",
            "source": "musique",
            "question": "Capital of France?",
            "answer": "Paris",
            "answer_aliases": ["Paris, France"],
            "gold_titles": ["France"],
        },
        {
            "id": "mq_2",
            "source": "musique",
            "question": "Unanswered question",
            "answer": "Unknown",
            "answer_aliases": [],
            "gold_titles": [],
        },
    ]

    def mock_wiki(query: str, top_k: int) -> str:
        return f"[1] MockDoc\nInfo for {query} (k={top_k})."

    def env_factory() -> MultiTurnAgentEnv:
        return MultiTurnAgentEnv(wiki_search_fn=mock_wiki, max_turns=5)

    # Script responses per prompt question substring & turn count
    def mock_generate(prompts: list[str]) -> list[str]:
        outs: list[str] = []
        for p in prompts:
            turn_count = p.count("[user]\n<tool_response>")
            if "What is 1900 + 60?" in p:
                if turn_count == 0:
                    outs.append('<think>Search first.</think><tool_call>{"name": "wiki_search", "arguments": {"query": "1900 60"}}</tool_call>')
                elif turn_count == 1:
                    outs.append('<think>Compute sum.</think><tool_call>{"name": "python_exec", "arguments": {"code": "print(1900 + 60)"}}</tool_call>')
                else:
                    outs.append("<think>Got 1960.</think><answer>1960</answer>")
            elif "Capital of France?" in p:
                if turn_count == 0:
                    # Deliberate malformed JSON in <tool_call>
                    outs.append("<think>Bad call.</think><tool_call>{invalid json}</tool_call>")
                else:
                    outs.append("<think>Guess wrong.</think><answer>Lyon</answer>")
            else:
                # Always keep calling wiki_search -> hits max_turns=5 without <answer>
                outs.append('<think>Keep looking.</think><tool_call>{"name": "wiki_search", "arguments": {"query": "loop"}}</tool_call>')
        return outs

    out_jsonl = tmp_path / "zero_shot_3b_val.jsonl"
    episodes = run_batched_episodes(
        questions,
        env_factory=env_factory,
        generate_fn=mock_generate,
        max_turns=5,
        batch_size=2,
        output_jsonl=out_jsonl,
        resume=False,
        split_name="val",
        mode="zero_shot",
    )

    assert len(episodes) == 3
    assert out_jsonl.exists()

    ep_hp = episodes[0]
    assert ep_hp["em"] == 1.0
    assert ep_hp["num_wiki_search"] == 1
    assert ep_hp["num_python_exec"] == 1
    assert ep_hp["num_turns"] == 3

    ep_mq1 = episodes[1]
    assert ep_mq1["em"] == 0.0
    assert ep_mq1["num_tool_call_syntax_errors"] == 1
    assert ep_mq1["answered"] is True

    ep_mq2 = episodes[2]
    assert ep_mq2["answered"] is False
    assert ep_mq2["hit_max_turns_without_answer"] is True
    assert ep_mq2["num_turns"] == 5

    by_source = compute_metrics_by_source(episodes)
    assert by_source["overall"]["num_episodes"] == 3
    assert abs(by_source["overall"]["em"] - (1 / 3)) < 1e-3
    assert by_source["hotpotqa"]["em"] == 1.0
    assert by_source["musique"]["em"] == 0.0
    assert by_source["musique"]["max_turns_no_answer_rate"] == 0.5
    assert by_source["musique"]["tool_call_error_rate"] > 0.0

    table = format_metrics_table(by_source, title="Unit Test")
    assert "hotpotqa" in table and "musique" in table

    samples = select_sample_trajectories(episodes, num_success=1, num_fail=2)
    assert len(samples) == 3
    assert samples[0]["em"] == 1.0
    assert samples[1]["em"] == 0.0 and samples[2]["em"] == 0.0


def test_majority_voting_aggregation(tmp_path: Path) -> None:
    questions = [
        {"id": "q1", "source": "hotpotqa", "question": "Test maj", "answer": "1960", "answer_aliases": []},
    ]
    call_idx = {"n": 0}

    def mock_generate(prompts: list[str]) -> list[str]:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return ["<think>Sample 1</think><answer>1959</answer>"]
        if call_idx["n"] == 2:
            return ["<think>Sample 2</think><answer>The 1960</answer>"]
        return ["<think>Sample 3</think><answer>1960</answer>"]

    eps = run_batched_episodes(
        questions,
        env_factory=lambda: MultiTurnAgentEnv(wiki_search_fn=lambda q, k: "", max_turns=5),
        generate_fn=mock_generate,
        max_turns=5,
        batch_size=1,
        output_jsonl=tmp_path / "maj.jsonl",
        resume=False,
        split_name="val",
        mode="majority_voting",
        num_samples=3,
    )
    assert len(eps) == 1
    assert eps[0]["em"] == 1.0
    assert eps[0]["vote_counts"] == {"1959": 1, "1960": 2}


def test_resume_skips_completed_and_handles_corrupted_tail(tmp_path: Path) -> None:
    questions = [
        {"id": f"q{i}", "source": "hotpotqa", "question": f"Q{i}?", "answer": f"A{i}", "answer_aliases": []}
        for i in range(4)
    ]
    out_jsonl = tmp_path / "resume.jsonl"

    # Pre-populate q0 and q1 + 1 truncated corrupted line
    pre_rows = [
        {
            "question_id": "q0",
            "source": "hotpotqa",
            "split": "val",
            "mode": "zero_shot",
            "question": "Q0?",
            "gold_answer": "A0",
            "answer_aliases": [],
            "steps": [{"turn": 1, "action_kind": "answer", "answer": "A0", "format_valid": True}],
        },
        {
            "question_id": "q1",
            "source": "hotpotqa",
            "split": "val",
            "mode": "zero_shot",
            "question": "Q1?",
            "gold_answer": "A1",
            "answer_aliases": [],
            "steps": [{"turn": 1, "action_kind": "answer", "answer": "wrong", "format_valid": True}],
        },
    ]
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in pre_rows:
            f.write(json.dumps(r) + "\n")
        f.write('{"question_id": "q2", "corrupted_partial_line": \n')

    seen_prompts: list[str] = []

    def mock_generate(prompts: list[str]) -> list[str]:
        seen_prompts.extend(prompts)
        out = []
        for p in prompts:
            if "Q2?" in p:
                out.append("<think>ok</think><answer>A2</answer>")
            else:
                out.append("<think>ok</think><answer>A3</answer>")
        return out

    assert set(load_completed_episodes(out_jsonl).keys()) == {"q0", "q1"}

    eps = run_batched_episodes(
        questions,
        env_factory=lambda: MultiTurnAgentEnv(wiki_search_fn=lambda q, k: "", max_turns=5),
        generate_fn=mock_generate,
        max_turns=5,
        batch_size=2,
        output_jsonl=out_jsonl,
        resume=True,
        split_name="val",
        mode="zero_shot",
    )

    assert len(seen_prompts) == 2
    assert all("Q0?" not in p and "Q1?" not in p for p in seen_prompts)
    assert [ep["question_id"] for ep in eps] == ["q0", "q1", "q2", "q3"]
    assert compute_dataset_metrics(eps)["em"] == 0.75


def test_compute_scaling_curve_exact_combinatorial_estimator() -> None:
    from eval.analyze_results import compute_scaling_curve

    scored = [
        {
            "question_id": "q1",
            "source": "hotpotqa",
            "question": "Q1?",
            "gold_answer": "yes",
            "answer_aliases": [],
            "candidates": [
                {"answered": True, "predicted_answer": "no", "em": 0.0, "f1": 0.0, "prm_scores": {"min": 0.2, "mean": 0.2, "product": 0.2, "last": 0.2}},
                {"answered": True, "predicted_answer": "no", "em": 0.0, "f1": 0.0, "prm_scores": {"min": 0.3, "mean": 0.3, "product": 0.3, "last": 0.3}},
                {"answered": True, "predicted_answer": "yes", "em": 1.0, "f1": 1.0, "prm_scores": {"min": 0.9, "mean": 0.9, "product": 0.9, "last": 0.9}},
            ],
        }
    ]
    curve = compute_scaling_curve(scored, ks=(1, 2, 3))
    # k=1: average across 3 singletons -> 1/3
    assert abs(curve["prm_bon_last"]["1"]["overall"]["em"] - 0.3333) < 1e-3
    assert abs(curve["oracle_pass_at_n"]["1"]["overall"]["em"] - 0.3333) < 1e-3
    # k=2: PRM picks "yes" whenever it is in the pair (2 out of 3 pairs) -> 2/3
    assert abs(curve["prm_bon_last"]["2"]["overall"]["em"] - 0.6667) < 1e-3
    # k=3: PRM picks "yes" (1.0), whereas majority voting picks "no" (2 votes vs 1) -> 0.0
    assert curve["prm_bon_last"]["3"]["overall"]["em"] == 1.0
    assert curve["majority_voting"]["3"]["overall"]["em"] == 0.0
    assert curve["oracle_pass_at_n"]["3"]["overall"]["em"] == 1.0
