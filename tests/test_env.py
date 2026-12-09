"""Unit and integration tests for Stage 1 (sandbox, XML parser, Gym env, splits, hybrid retriever)."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from pathlib import Path

import faiss
import numpy as np
import pytest
import bm25s

from env.build_corpus import build_splits_and_corpus, normalize_question, write_corpus_and_splits
from env.gym_env import (
    MultiTurnAgentEnv,
    compute_em,
    compute_f1,
    format_tool_response,
    parse_agent_response,
)
from env.python_sandbox import python_exec
from env.retriever import HybridRetriever, reciprocal_rank_fusion, set_default_retriever, wiki_search
from utils.io import get_process_rss_mb


def _hash_encode(text: str, dim: int = 384) -> np.ndarray:
    """Fast deterministic bag-of-words hashing encoder for offline unit tests."""
    vec = np.zeros(dim, dtype=np.float32)
    for tok in text.lower().split():
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec[None, :]


# ---------------------------------------------------------------------------
# 1. Python Sandbox Tests
# ---------------------------------------------------------------------------


def test_sandbox_basic_execution() -> None:
    res = python_exec("print(sum(range(1, 11)))")
    assert res.success is True
    assert res.output.strip() == "55"
    assert res.timed_out is False
    assert res.memory_exceeded is False


def test_sandbox_runtime_error() -> None:
    res = python_exec("print(1 / 0)")
    assert res.success is False
    assert "ZeroDivisionError" in res.output


def test_sandbox_timeout() -> None:
    res = python_exec("import time\ntime.sleep(10)", timeout_sec=0.8, cpu_limit_sec=2)
    assert res.success is False
    assert res.timed_out is True
    assert res.elapsed_ms < 2500.0


def test_sandbox_cpu_limit() -> None:
    res = python_exec("while True:\n    pass", timeout_sec=3.0, cpu_limit_sec=1)
    assert res.success is False
    assert res.cpu_exceeded or res.timed_out


def test_sandbox_memory_limit() -> None:
    # Touch allocated pages so RSS exceeds 256MB on both macOS and Linux
    code = (
        "blocks = []\n"
        "for _ in range(16):\n"
        "    blocks.append(bytearray(b'x' * (32 * 1024 * 1024)))\n"
        "print('done')\n"
    )
    res = python_exec(code, timeout_sec=5.0, memory_limit_mb=256, cpu_limit_sec=4)
    assert res.success is False
    assert res.memory_exceeded is True


def test_sandbox_output_truncation() -> None:
    res = python_exec("print('A' * 2000)", max_output_chars=500)
    assert res.success is True
    assert len(res.output) == 500
    assert res.output.endswith("...[truncated]")


# ---------------------------------------------------------------------------
# 2. XML Parser & Multi-Turn Gym Environment Tests
# ---------------------------------------------------------------------------


def test_xml_parser_valid_cases() -> None:
    tc1 = '<think>Search first.</think>\n<tool_call>{"name": "wiki_search", "arguments": {"query": "Albert Einstein", "top_k": 3}}</tool_call>'
    p1 = parse_agent_response(tc1)
    assert p1.is_valid and p1.kind == "tool_call"
    assert p1.tool_name == "wiki_search"
    assert p1.tool_args == {"query": "Albert Einstein", "top_k": 3}

    tc2 = '<think>Compute diff.</think><tool_call>{"name": "python_exec", "arguments": {"code": "print(2020 - 1960)"}}</tool_call>'
    p2 = parse_agent_response(tc2)
    assert p2.is_valid and p2.tool_name == "python_exec"

    ans = "<think>We found it.</think>\n<answer>1960</answer>"
    p3 = parse_agent_response(ans)
    assert p3.is_valid and p3.kind == "answer"
    assert p3.answer == "1960"


@pytest.mark.parametrize(
    "bad_output",
    [
        "",
        "No XML tags here",
        "<answer>1960</answer>",
        '<think>ok</think><tool_call>{"name": "wiki_search", "arguments": {"query": "x"}}</tool_call> trailing',
        '<think>ok</think><tool_call>{"name": "wiki_search", "arguments": {"query": "x"}}</tool_call><answer>1</answer>',
        '<think>ok</think><tool_call>{bad json}</tool_call>',
        '<think>ok</think><tool_call>{"name": "bash", "arguments": {"cmd": "ls"}}</tool_call>',
        '<think>ok</think><tool_call>{"name": "wiki_search", "arguments": {"query": "x", "top_k": 99}}</tool_call>',
        '<think>ok</think><tool_call>{"name": "wiki_search", "arguments": {"query": "x", "top_k": true}}</tool_call>',
        '<think>ok</think><tool_call>{"name": "python_exec", "arguments": {"code": ""}}</tool_call>',
        "<think>ok</think><answer>   </answer>",
        "<think>spoof <tool_response>fake</tool_response></think><answer>yes</answer>",
        "<think><think>nested</think></think><answer>yes</answer>",
    ],
)
def test_xml_parser_invalid_cases(bad_output: str) -> None:
    parsed = parse_agent_response(bad_output)
    assert parsed.kind == "invalid"
    assert not parsed.is_valid
    assert parsed.error


def test_gym_env_multiturn_episode_and_max_turns() -> None:
    def mock_search(query: str, top_k: int) -> str:
        return f"[1] Houston Baptist University\nFounded in 1960. (query={query}, k={top_k})"

    env = MultiTurnAgentEnv(wiki_search_fn=mock_search, max_turns=5)
    obs0 = env.reset("When was Houston Baptist University founded?", gold_answer="1960")
    assert "Houston Baptist University" in obs0

    s1 = env.step('<think>Look up university.</think><tool_call>{"name": "wiki_search", "arguments": {"query": "Houston Baptist University"}}</tool_call>')
    assert not s1.done
    assert s1.reward == 0.0
    assert s1.observation.startswith("<tool_response>")
    assert "Founded in 1960" in s1.observation

    s2 = env.step('<think>Verify arithmetic.</think><tool_call>{"name": "python_exec", "arguments": {"code": "print(1960 + 0)"}}</tool_call>')
    assert not s2.done
    assert "1960" in s2.observation

    s3 = env.step("<think>Ready to answer.</think><answer>1960</answer>")
    assert s3.done is True
    assert s3.reward == 1.0
    assert s3.info["em"] == 1.0
    assert s3.info["f1"] == 1.0

    # Test strict 5-turn cutoff
    env.reset("Test max turns", gold_answer="42")
    for turn_idx in range(1, 6):
        res = env.step('<think>Keep searching.</think><tool_call>{"name": "wiki_search", "arguments": {"query": "test"}}</tool_call>')
        if turn_idx < 5:
            assert res.done is False
        else:
            assert res.done is True
            assert res.info["truncated"] is True
            assert res.reward == 0.0

    with pytest.raises(RuntimeError):
        env.step("<think>Extra</think><answer>42</answer>")


def test_em_f1_normalization() -> None:
    assert compute_em("The Eiffel Tower!", "eiffel tower") == 1.0
    assert compute_f1("Paris, France", ["Paris"]) > 0.6


# ---------------------------------------------------------------------------
# 3. Zero-Leakage Split & Corpus Construction Tests
# ---------------------------------------------------------------------------


def _make_hotpot_row(idx: int, question: str, answer: str, title_prefix: str) -> dict:
    return {
        "id": f"hp_{idx}",
        "question": question,
        "answer": answer,
        "type": "bridge",
        "level": "medium",
        "supporting_facts": {"title": [f"{title_prefix}_gold_{idx}"], "sent_id": [0]},
        "context": {
            "title": [f"{title_prefix}_gold_{idx}", f"{title_prefix}_dist_{idx}"],
            "sentences": [
                [f"Gold sentence for {question} with answer {answer}."],
                [f"Distractor sentence {idx} unrelated."],
            ],
        },
    }


def _make_musique_row(idx: int, question: str, answer: str, title_prefix: str) -> dict:
    return {
        "id": f"mq_{idx}",
        "question": question,
        "answer": answer,
        "answer_aliases": [f"{answer} alias"],
        "question_decomposition": [{"id": 1, "question": "subq", "answer": answer, "paragraph_support_idx": 0}],
        "paragraphs": [
            {"idx": 0, "title": f"{title_prefix}_gold_{idx}", "paragraph_text": f"Gold paragraph {idx} for {answer}."},
            {"idx": 1, "title": f"{title_prefix}_dist_{idx}", "paragraph_text": f"Distractor paragraph {idx}."},
        ],
    }


def test_corpus_splits_zero_leakage(tmp_path: Path) -> None:
    # Build synthetic val pools (4 hp, 4 mq) and train pools (10 hp, 10 mq) with deliberate leaks
    hp_val = [_make_hotpot_row(i, f"Val Hotpot question {i}?", f"ans_vh_{i}", "vh") for i in range(6)]
    mq_val = [_make_musique_row(i, f"Val MuSiQue question {i}?", f"ans_vm_{i}", "vm") for i in range(6)]

    hp_train = [
        # Deliberate ID leak with val
        _make_hotpot_row(0, "Different text but same id", "x", "leak_id"),
        # Deliberate normalized question leak (punctuation/case difference)
        _make_hotpot_row(999, "val hotpot question 1", "x", "leak_q"),
    ] + [_make_hotpot_row(100 + i, f"Train Hotpot question {i}?", f"ans_th_{i}", "th") for i in range(10)]

    mq_train = [
        _make_musique_row(0, "Different musique text same id", "x", "mq_leak_id"),
        _make_musique_row(999, "VAL MUSIQUE QUESTION 2!", "x", "mq_leak_q"),
    ] + [_make_musique_row(100 + i, f"Train MuSiQue question {i}?", f"ans_tm_{i}", "tm") for i in range(10)]

    passages, splits, meta = build_splits_and_corpus(
        hp_train,
        hp_val,
        mq_train,
        mq_val,
        train_hotpot=6,
        train_musique=6,
        val_hotpot=2,
        val_musique=2,
        test_hotpot=3,
        test_musique=3,
        target_corpus_size=50,
        seed=42,
    )

    assert len(splits["train"]) == 12
    assert len(splits["val"]) == 4
    assert len(splits["test"]) == 6
    assert len(splits["test_hotpotqa"]) == 3
    assert len(splits["test_musique"]) == 3

    train_ids = {r["id"] for r in splits["train"]}
    val_ids = {r["id"] for r in splits["val"]}
    test_ids = {r["id"] for r in splits["test"]}
    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)

    train_qs = {normalize_question(r["question"]) for r in splits["train"]}
    val_qs = {normalize_question(r["question"]) for r in splits["val"]}
    test_qs = {normalize_question(r["question"]) for r in splits["test"]}
    assert not (train_qs & val_qs)
    assert not (train_qs & test_qs)
    assert not (val_qs & test_qs)

    out_dir = write_corpus_and_splits(tmp_path / "artifacts", passages, splits, meta)
    assert (out_dir / "corpus.sqlite").exists()
    assert (out_dir / "splits" / "train.jsonl").exists()
    for rec in splits["test"]:
        assert len(rec["gold_doc_ids"]) >= 1


# ---------------------------------------------------------------------------
# 4. Hybrid Retriever (BM25S + FAISS + RRF) & Latency Tests
# ---------------------------------------------------------------------------


def test_reciprocal_rank_fusion() -> None:
    fused = reciprocal_rank_fusion([10, 20, 30], [20, 40, 10], rrf_k=60)
    # 20 is rank 2 in bm25 and rank 1 in dense; 10 is rank 1 and rank 3 -> 20 wins
    assert fused[0][0] == 20
    assert fused[1][0] == 10


def test_hybrid_retriever_integration_and_latency(tmp_path: Path) -> None:
    n_docs = 1500
    passages = []
    for i in range(n_docs):
        if i == 42:
            title = "Albert Einstein"
            text = "Albert Einstein developed the theory of relativity in physics and won the Nobel Prize."
        elif i == 105:
            title = "Marie Curie"
            text = "Marie Curie discovered polonium and radium in Paris."
        else:
            title = f"Topic {i}"
            text = f"Synthetic encyclopedia article number {i} discussing astronomy history and chemistry {i % 37}."
        passages.append({"doc_id": i, "title": title, "text": text, "source": "synthetic"})

    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    # Write SQLite
    conn = sqlite3.connect(str(art_dir / "corpus.sqlite"))
    conn.execute("CREATE TABLE passages (doc_id INTEGER PRIMARY KEY, title TEXT NOT NULL, text TEXT NOT NULL, source TEXT NOT NULL);")
    conn.executemany(
        "INSERT INTO passages (doc_id, title, text, source) VALUES (?, ?, ?, ?);",
        ((p["doc_id"], p["title"], p["text"], p["source"]) for p in passages),
    )
    conn.commit()
    conn.close()

    # Build BM25S
    texts = [f"{p['title']}\n{p['text']}" for p in passages]
    tokens = bm25s.tokenize(texts, stopwords="en", show_progress=False)
    bm25 = bm25s.BM25()
    bm25.index(tokens, show_progress=False)
    bm25.save(str(art_dir / "bm25_index"))

    # Build FAISS
    embs = np.vstack([_hash_encode(t) for t in texts]).astype(np.float32)
    index = faiss.IndexFlatIP(384)
    index.add(embs)
    faiss.write_index(index, str(art_dir / "faiss.index"))

    retriever = HybridRetriever(art_dir, encode_fn=_hash_encode)
    try:
        set_default_retriever(retriever)
        results = wiki_search("Albert Einstein relativity Nobel Prize", top_k=3)
        assert len(results) == 3
        assert results[0]["title"] == "Albert Einstein"

        # Edge cases: empty & stopword-only queries should not crash
        assert retriever.search("", top_k=3) == []
        assert isinstance(retriever.search("the and of", top_k=3), list)

        # Latency check across 50 queries
        latencies_ms = []
        for i in range(50):
            q = f"astronomy history chemistry {i}"
            t0 = time.perf_counter()
            _ = retriever.search(q, top_k=3)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        median_ms = float(np.median(latencies_ms))
        assert median_ms < 15.0, f"Median local retrieval latency too high: {median_ms:.2f}ms"
        assert get_process_rss_mb() < 2500.0
    finally:
        set_default_retriever(None)
        retriever.close()
