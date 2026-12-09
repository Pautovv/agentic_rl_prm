"""Corpus construction, zero-leakage train/val/test splitting, and resumable BM25+FAISS indexing."""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import re
import shutil
import sqlite3
import string
import time
from pathlib import Path
from typing import Any, Iterable

import bm25s
import faiss
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from utils.config import load_config, resolve_artifacts_dir
from utils.io import ensure_dir, sync_file_atomic, write_json_atomic, write_jsonl_atomic

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_question(question: str) -> str:
    """Normalize question text for cross-split deduplication and leakage checks."""
    lowered = question.lower().translate(_PUNCT_TABLE)
    return re.sub(r"\s+", " ", lowered).strip()


def passage_hash(title: str, text: str) -> str:
    """Compute deterministic SHA-1 hash for passage deduplication."""
    norm_title = " ".join(title.strip().lower().split())
    norm_text = " ".join(text.strip().lower().split())
    payload = f"{norm_title}\n{norm_text}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def _extract_hotpot_item(raw: dict[str, Any], split_hint: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Normalize one HotpotQA record and extract all context passages."""
    context = raw.get("context") or {}
    titles = context.get("title") or []
    sentences_list = context.get("sentences") or []
    supporting_titles = set((raw.get("supporting_facts") or {}).get("title") or [])

    passages: list[dict[str, Any]] = []
    gold_hashes: list[str] = []
    gold_titles: list[str] = []

    for title, sents in zip(titles, sentences_list):
        clean_title = str(title).strip()
        clean_text = " ".join(str(s).strip() for s in sents if str(s).strip()).strip()
        if not clean_text:
            continue
        ph = passage_hash(clean_title, clean_text)
        passages.append(
            {
                "hash": ph,
                "title": clean_title,
                "text": clean_text,
                "source": "hotpotqa",
            }
        )
        if clean_title in supporting_titles:
            gold_hashes.append(ph)
            if clean_title not in gold_titles:
                gold_titles.append(clean_title)

    record = {
        "id": f"hotpotqa_{raw['id']}",
        "raw_id": str(raw["id"]),
        "source": "hotpotqa",
        "origin_split": split_hint,
        "question": str(raw["question"]).strip(),
        "answer": str(raw["answer"]).strip(),
        "answer_aliases": [],
        "question_type": str(raw.get("type", "")),
        "level": str(raw.get("level", "")),
        "gold_titles": gold_titles,
        "_gold_hashes": gold_hashes,
    }
    return record, passages


def _extract_musique_item(raw: dict[str, Any], split_hint: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Normalize one MuSiQue record and extract all context passages."""
    paragraphs = raw.get("paragraphs") or []
    support_indices: set[int] = set()
    for step in raw.get("question_decomposition") or []:
        idx = step.get("paragraph_support_idx")
        if idx is not None:
            support_indices.add(int(idx))

    passages: list[dict[str, Any]] = []
    gold_hashes: list[str] = []
    gold_titles: list[str] = []

    for pos, para in enumerate(paragraphs):
        idx = int(para.get("idx", pos))
        clean_title = str(para.get("title", "")).strip()
        clean_text = str(para.get("paragraph_text", "")).strip()
        if not clean_text:
            continue
        ph = passage_hash(clean_title, clean_text)
        passages.append(
            {
                "hash": ph,
                "title": clean_title,
                "text": clean_text,
                "source": "musique",
            }
        )
        is_gold = bool(para.get("is_supporting")) or (idx in support_indices)
        if is_gold:
            gold_hashes.append(ph)
            if clean_title and clean_title not in gold_titles:
                gold_titles.append(clean_title)

    aliases = [str(a).strip() for a in (raw.get("answer_aliases") or []) if str(a).strip()]
    record = {
        "id": f"musique_{raw['id']}",
        "raw_id": str(raw["id"]),
        "source": "musique",
        "origin_split": split_hint,
        "question": str(raw["question"]).strip(),
        "answer": str(raw["answer"]).strip(),
        "answer_aliases": aliases,
        "question_type": "multihop",
        "level": "musique",
        "gold_titles": gold_titles,
        "_gold_hashes": gold_hashes,
    }
    return record, passages


def build_splits_and_corpus(
    hotpot_train: Iterable[dict[str, Any]],
    hotpot_val: Iterable[dict[str, Any]],
    musique_train: Iterable[dict[str, Any]],
    musique_val: Iterable[dict[str, Any]],
    *,
    train_hotpot: int = 3500,
    train_musique: int = 2500,
    val_hotpot: int = 150,
    val_musique: int = 150,
    test_hotpot: int = 500,
    test_musique: int = 500,
    target_corpus_size: int = 200000,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build strictly leak-free train/val/test splits and a deduplicated passage corpus."""
    rng = random.Random(seed)

    hp_val_list = list(hotpot_val)
    mq_val_list = list(musique_val)
    hp_train_list = list(hotpot_train)
    mq_train_list = list(musique_train)

    rng.shuffle(hp_val_list)
    rng.shuffle(mq_val_list)
    rng.shuffle(hp_train_list)
    rng.shuffle(mq_train_list)

    forbidden_ids: set[str] = set()
    forbidden_norm_q: set[str] = set()

    val_items: list[dict[str, Any]] = []
    test_hotpot_items: list[dict[str, Any]] = []
    test_musique_items: list[dict[str, Any]] = []
    train_items: list[dict[str, Any]] = []

    selected_passages_by_hash: dict[str, dict[str, Any]] = {}
    background_candidates: list[dict[str, Any]] = []

    def _register_passages(passages: list[dict[str, Any]]) -> None:
        for p in passages:
            selected_passages_by_hash.setdefault(p["hash"], p)

    def _sample_unique(
        rows: list[dict[str, Any]],
        extractor: Any,
        target_count: int,
        split_hint: str,
        collect_unused_for_bg: bool = False,
    ) -> list[dict[str, Any]]:
        chosen: list[dict[str, Any]] = []
        for raw in rows:
            if len(chosen) >= target_count:
                if collect_unused_for_bg:
                    _, bg_passages = extractor(raw, split_hint)
                    background_candidates.extend(bg_passages)
                continue
            rec, passages = extractor(raw, split_hint)
            norm_q = normalize_question(rec["question"])
            if not norm_q or rec["id"] in forbidden_ids or norm_q in forbidden_norm_q:
                continue
            forbidden_ids.add(rec["id"])
            forbidden_norm_q.add(norm_q)
            chosen.append(rec)
            _register_passages(passages)
        return chosen

    # 1. Sample val & test strictly from HF validation splits (disjoint)
    val_hp = _sample_unique(hp_val_list, _extract_hotpot_item, val_hotpot, "validation")
    val_mq = _sample_unique(mq_val_list, _extract_musique_item, val_musique, "validation")
    val_items = val_hp + val_mq

    # Remaining validation rows (after val) provide test_hotpot and test_musique
    used_val_ids = {r["id"] for r in val_items}
    hp_test_pool = [r for r in hp_val_list if f"hotpotqa_{r['id']}" not in used_val_ids]
    mq_test_pool = [r for r in mq_val_list if f"musique_{r['id']}" not in used_val_ids]
    test_hotpot_items = _sample_unique(hp_test_pool, _extract_hotpot_item, test_hotpot, "validation")
    test_musique_items = _sample_unique(mq_test_pool, _extract_musique_item, test_musique, "validation")
    test_items = test_hotpot_items + test_musique_items

    # 2. Sample train from HF train splits, skipping anything matching val/test ID or normalized question
    train_hp = _sample_unique(
        hp_train_list,
        _extract_hotpot_item,
        train_hotpot,
        "train",
        collect_unused_for_bg=True,
    )
    train_mq = _sample_unique(
        mq_train_list,
        _extract_musique_item,
        train_musique,
        "train",
        collect_unused_for_bg=True,
    )
    train_items = train_hp + train_mq
    rng.shuffle(train_items)

    # Leakage safety assertions
    train_q_set = {normalize_question(r["question"]) for r in train_items}
    val_q_set = {normalize_question(r["question"]) for r in val_items}
    test_q_set = {normalize_question(r["question"]) for r in test_items}
    assert not (train_q_set & val_q_set), "Question leakage detected between train and val!"
    assert not (train_q_set & test_q_set), "Question leakage detected between train and test!"
    assert not (val_q_set & test_q_set), "Question leakage detected between val and test!"

    train_id_set = {r["id"] for r in train_items}
    val_id_set = {r["id"] for r in val_items}
    test_id_set = {r["id"] for r in test_items}
    assert not (train_id_set & val_id_set), "ID leakage detected between train and val!"
    assert not (train_id_set & test_id_set), "ID leakage detected between train and test!"
    assert not (val_id_set & test_id_set), "ID leakage detected between val and test!"

    # 3. Fill remaining corpus capacity with deterministic background passages
    rng.shuffle(background_candidates)
    for bg in background_candidates:
        if len(selected_passages_by_hash) >= target_corpus_size:
            break
        selected_passages_by_hash.setdefault(bg["hash"], bg)

    # 4. Assign sequential integer doc_id (0..N-1) and map gold_doc_ids onto split items
    corpus_passages: list[dict[str, Any]] = []
    hash_to_doc_id: dict[str, int] = {}
    for doc_id, (ph, passage) in enumerate(selected_passages_by_hash.items()):
        hash_to_doc_id[ph] = doc_id
        corpus_passages.append(
            {
                "doc_id": doc_id,
                "title": passage["title"],
                "text": passage["text"],
                "source": passage["source"],
            }
        )

    for split_list in (train_items, val_items, test_hotpot_items, test_musique_items):
        for rec in split_list:
            gold_hashes = rec.pop("_gold_hashes", [])
            rec["gold_doc_ids"] = [hash_to_doc_id[h] for h in gold_hashes if h in hash_to_doc_id]

    splits = {
        "train": train_items,
        "val": val_items,
        "test": test_items,
        "test_hotpotqa": test_hotpot_items,
        "test_musique": test_musique_items,
    }
    meta = {
        "num_passages": len(corpus_passages),
        "splits": {k: len(v) for k, v in splits.items()},
        "train_hotpotqa": len(train_hp),
        "train_musique": len(train_mq),
        "val_hotpotqa": len(val_hp),
        "val_musique": len(val_mq),
        "test_hotpotqa": len(test_hotpot_items),
        "test_musique": len(test_musique_items),
        "seed": seed,
    }
    return corpus_passages, splits, meta


def write_corpus_and_splits(
    output_dir: str | Path,
    corpus_passages: list[dict[str, Any]],
    splits: dict[str, list[dict[str, Any]]],
    meta: dict[str, Any],
) -> Path:
    """Write corpus.sqlite, JSONL splits, and corpus_meta.json atomically."""
    out_dir = ensure_dir(output_dir)
    splits_dir = ensure_dir(out_dir / "splits")

    for split_name, rows in splits.items():
        write_jsonl_atomic(splits_dir / f"{split_name}.jsonl", rows)

    sqlite_tmp = out_dir / ".corpus.sqlite.tmp"
    sqlite_final = out_dir / "corpus.sqlite"
    if sqlite_tmp.exists():
        sqlite_tmp.unlink()

    conn = sqlite3.connect(str(sqlite_tmp))
    try:
        conn.execute("PRAGMA journal_mode=OFF;")
        conn.execute("PRAGMA synchronous=OFF;")
        conn.execute(
            """
            CREATE TABLE passages (
                doc_id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                source TEXT NOT NULL
            );
            """
        )
        conn.executemany(
            "INSERT INTO passages (doc_id, title, text, source) VALUES (?, ?, ?, ?);",
            ((p["doc_id"], p["title"], p["text"], p["source"]) for p in corpus_passages),
        )
        conn.commit()
    finally:
        conn.close()

    os.replace(sqlite_tmp, sqlite_final)
    write_json_atomic(out_dir / "corpus_meta.json", meta)
    return out_dir


def _load_hf_datasets(cfg: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
    """Download HotpotQA and MuSiQue datasets from HuggingFace Hub."""
    from datasets import load_dataset

    corpus_cfg = cfg["corpus"]
    token = os.environ.get("HF_TOKEN") or None

    hp_train = load_dataset(
        corpus_cfg["hotpotqa_dataset"],
        corpus_cfg["hotpotqa_config"],
        split="train",
        token=token,
    )
    hp_val = load_dataset(
        corpus_cfg["hotpotqa_dataset"],
        corpus_cfg["hotpotqa_config"],
        split="validation",
        token=token,
    )
    mq_train = load_dataset(
        corpus_cfg["musique_dataset"],
        corpus_cfg["musique_config"],
        split="train",
        token=token,
    )
    mq_val = load_dataset(
        corpus_cfg["musique_dataset"],
        corpus_cfg["musique_config"],
        split="validation",
        token=token,
    )
    return hp_train, hp_val, mq_train, mq_val


def _iter_corpus_texts(sqlite_path: Path, batch_size: int = 10000) -> Iterable[list[str]]:
    """Yield formatted passage strings (`title\\ntext`) in doc_id order."""
    conn = sqlite3.connect(str(sqlite_path))
    try:
        cur = conn.execute("SELECT title, text FROM passages ORDER BY doc_id ASC;")
        while True:
            rows = cur.fetchmany(batch_size)
            if not rows:
                break
            yield [f"{title}\n{text}".strip() for title, text in rows]
    finally:
        conn.close()


def _build_bm25_index(sqlite_path: Path, bm25_dir: Path) -> float:
    """Build and save BM25S sparse index from corpus.sqlite."""
    t0 = time.perf_counter()
    all_texts: list[str] = []
    for batch in _iter_corpus_texts(sqlite_path):
        all_texts.extend(batch)

    corpus_tokens = bm25s.tokenize(all_texts, stopwords="en", show_progress=True)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=True)
    ensure_dir(bm25_dir)
    retriever.save(str(bm25_dir))
    return time.perf_counter() - t0


def _build_dense_embeddings_sharded(
    sqlite_path: Path,
    shards_dir: Path,
    retriever_cfg: dict[str, Any],
    force: bool = False,
) -> tuple[float, int, int]:
    """Encode corpus passages into resumable sharded .npy files using BGE-small-en-v1.5."""
    t0 = time.perf_counter()
    ensure_dir(shards_dir)

    conn = sqlite3.connect(str(sqlite_path))
    try:
        total_docs = int(conn.execute("SELECT COUNT(*) FROM passages;").fetchone()[0])
    finally:
        conn.close()

    shard_size = int(retriever_cfg.get("embedding_shard_size", 20000))
    batch_size = int(retriever_cfg.get("embedding_batch_size", 512))
    max_seq_len = int(retriever_cfg.get("max_seq_len", 512))
    model_name = str(retriever_cfg["embedding_model"])
    dim = int(retriever_cfg.get("embedding_dim", 384))

    num_shards = (total_docs + shard_size - 1) // shard_size
    missing_shards = [
        idx
        for idx in range(num_shards)
        if force or not (shards_dir / f"shard_{idx:04d}.npy").exists()
    ]

    if not missing_shards:
        return time.perf_counter() - t0, total_docs, dim

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    token = os.environ.get("HF_TOKEN") or None

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
    try:
        model = AutoModel.from_pretrained(model_name, dtype=dtype, token=token)
    except TypeError:
        model = AutoModel.from_pretrained(model_name, torch_dtype=dtype, token=token)
    model.to(device)
    model.eval()

    conn = sqlite3.connect(str(sqlite_path))
    try:
        for shard_idx in missing_shards:
            start_id = shard_idx * shard_size
            end_id = min(total_docs, start_id + shard_size)
            rows = conn.execute(
                "SELECT title, text FROM passages WHERE doc_id >= ? AND doc_id < ? ORDER BY doc_id ASC;",
                (start_id, end_id),
            ).fetchall()
            texts = [f"{title}\n{text}".strip() for title, text in rows]

            shard_embs = np.empty((len(texts), dim), dtype=np.float32)
            with torch.inference_mode():
                for offset in tqdm(
                    range(0, len(texts), batch_size),
                    desc=f"Encoding shard {shard_idx + 1}/{num_shards}",
                    leave=False,
                ):
                    batch_texts = texts[offset : offset + batch_size]
                    encoded = tokenizer(
                        batch_texts,
                        padding=True,
                        truncation=True,
                        max_length=max_seq_len,
                        return_tensors="pt",
                    ).to(device)
                    out = model(**encoded)
                    cls_emb = out.last_hidden_state[:, 0]
                    norm_emb = torch.nn.functional.normalize(cls_emb.float(), p=2, dim=1)
                    shard_embs[offset : offset + len(batch_texts)] = norm_emb.cpu().numpy()

            tmp_shard = shards_dir / f".shard_{shard_idx:04d}.tmp.npy"
            final_shard = shards_dir / f"shard_{shard_idx:04d}.npy"
            np.save(tmp_shard, shard_embs)
            os.replace(tmp_shard, final_shard)
    finally:
        conn.close()

    return time.perf_counter() - t0, total_docs, dim


def _build_faiss_index_from_shards(
    shards_dir: Path,
    faiss_path: Path,
    total_docs: int,
    dim: int,
    retriever_cfg: dict[str, Any],
) -> float:
    """Assemble embedding shards and construct a FAISS HNSW/Flat index."""
    t0 = time.perf_counter()
    shard_files = sorted(shards_dir.glob("shard_*.npy"))
    embeddings = np.empty((total_docs, dim), dtype=np.float32)
    cursor = 0
    for sf in shard_files:
        arr = np.load(sf)
        n = arr.shape[0]
        embeddings[cursor : cursor + n] = arr
        cursor += n
    if cursor != total_docs:
        raise RuntimeError(f"Expected {total_docs} embeddings across shards, found {cursor}.")

    index_type = str(retriever_cfg.get("faiss_index_type", "hnsw")).lower()
    if index_type == "hnsw" and total_docs >= 2000:
        m = int(retriever_cfg.get("hnsw_m", 32))
        ef_c = int(retriever_cfg.get("hnsw_ef_construction", 128))
        ef_s = int(retriever_cfg.get("hnsw_ef_search", 64))
        index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = ef_c
        index.hnsw.efSearch = ef_s
    else:
        index = faiss.IndexFlatIP(dim)

    index.add(embeddings)
    tmp_faiss = faiss_path.with_suffix(".index.tmp")
    faiss.write_index(index, str(tmp_faiss))
    os.replace(tmp_faiss, faiss_path)
    return time.perf_counter() - t0


def build_index(cfg: dict[str, Any], artifacts_dir: str | Path, force: bool = False) -> dict[str, Any]:
    """Run resumable Stage 1 pipeline: corpus+splits -> BM25S -> sharded BGE embeddings -> FAISS."""
    out_dir = ensure_dir(artifacts_dir)
    checkpoints_dir = ensure_dir(out_dir / "checkpoints")
    corpus_done = checkpoints_dir / "corpus_built.done"
    bm25_done = checkpoints_dir / "bm25_built.done"
    faiss_done = checkpoints_dir / "faiss_built.done"

    # Stage A: Corpus & Splits
    t_corpus = 0.0
    if force or not corpus_done.exists() or not (out_dir / "corpus.sqlite").exists():
        t0 = time.perf_counter()
        hp_train, hp_val, mq_train, mq_val = _load_hf_datasets(cfg)
        splits_cfg = cfg["splits"]
        corpus_cfg = cfg["corpus"]
        corpus_passages, splits, meta = build_splits_and_corpus(
            hp_train,
            hp_val,
            mq_train,
            mq_val,
            train_hotpot=int(splits_cfg["train_hotpotqa"]),
            train_musique=int(splits_cfg["train_musique"]),
            val_hotpot=int(splits_cfg["val_hotpotqa"]),
            val_musique=int(splits_cfg["val_musique"]),
            test_hotpot=int(splits_cfg["test_hotpotqa"]),
            test_musique=int(splits_cfg["test_musique"]),
            target_corpus_size=int(corpus_cfg["target_corpus_size"]),
            seed=int(corpus_cfg["seed"]),
        )
        write_corpus_and_splits(out_dir, corpus_passages, splits, meta)
        corpus_done.write_text("ok\n", encoding="utf-8")
        t_corpus = time.perf_counter() - t0
        print(f"[Corpus] Built {meta['num_passages']} passages in {t_corpus:.2f}s. Splits: {meta['splits']}")
    else:
        print("[Corpus] Resuming: corpus.sqlite and splits already present.")

    sqlite_path = out_dir / "corpus.sqlite"

    # If Drive is mounted, stage heavy index builds on local SSD and sync back
    use_local_stage = str(out_dir).startswith("/content/drive")
    work_dir = ensure_dir("/content/tmp_index_build") if use_local_stage else out_dir
    if use_local_stage:
        local_sqlite = work_dir / "corpus.sqlite"
        if not local_sqlite.exists() or local_sqlite.stat().st_size != sqlite_path.stat().st_size:
            sync_file_atomic(sqlite_path, local_sqlite)
        sqlite_build_path = local_sqlite
    else:
        sqlite_build_path = sqlite_path

    # Stage B: BM25S Index
    t_bm25 = 0.0
    bm25_dir = out_dir / "bm25_index"
    if force or not bm25_done.exists() or not bm25_dir.exists():
        work_bm25 = work_dir / "bm25_index"
        if force and work_bm25.exists():
            shutil.rmtree(work_bm25)
        t_bm25 = _build_bm25_index(sqlite_build_path, work_bm25)
        if use_local_stage:
            ensure_dir(bm25_dir)
            for item in work_bm25.rglob("*"):
                if item.is_file():
                    sync_file_atomic(item, bm25_dir / item.relative_to(work_bm25))
        bm25_done.write_text("ok\n", encoding="utf-8")
        print(f"[BM25S] Built index in {t_bm25:.2f}s.")
    else:
        print("[BM25S] Resuming: bm25_index already present.")

    # Stage C: Sharded BGE Embeddings (each shard saved directly to artifacts_dir/emb_shards for resume)
    shards_dir = out_dir / "emb_shards"
    t_embed, total_docs, dim = _build_dense_embeddings_sharded(
        sqlite_build_path,
        shards_dir,
        cfg["retriever"],
        force=force,
    )
    print(f"[Embed] Dense embedding stage finished in {t_embed:.2f}s ({total_docs} docs, dim={dim}).")

    # Stage D: FAISS Index
    t_faiss = 0.0
    faiss_path = out_dir / "faiss.index"
    if force or not faiss_done.exists() or not faiss_path.exists():
        work_faiss = work_dir / "faiss.index"
        t_faiss = _build_faiss_index_from_shards(
            shards_dir,
            work_faiss,
            total_docs,
            dim,
            cfg["retriever"],
        )
        if use_local_stage:
            sync_file_atomic(work_faiss, faiss_path)
        faiss_done.write_text("ok\n", encoding="utf-8")
        print(f"[FAISS] Built index in {t_faiss:.2f}s -> {faiss_path}")
    else:
        print("[FAISS] Resuming: faiss.index already present.")

    stats = {
        "num_passages": total_docs,
        "embedding_dim": dim,
        "corpus_build_sec": round(t_corpus, 3),
        "bm25_build_sec": round(t_bm25, 3),
        "embedding_sec": round(t_embed, 3),
        "faiss_build_sec": round(t_faiss, 3),
        "total_index_sec": round(t_bm25 + t_embed + t_faiss, 3),
        "artifacts_dir": str(out_dir),
    }
    write_json_atomic(out_dir / "index_stats.json", stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free corpus and hybrid retrieval indices.")
    parser.add_argument("--config", type=str, default="configs/env.yaml", help="Path to env YAML config.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override artifacts output directory.")
    parser.add_argument("--build-index", action="store_true", help="Also build BM25S and FAISS indices.")
    parser.add_argument("--force", action="store_true", help="Rebuild existing stages from scratch.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    artifacts_dir = Path(args.output_dir) if args.output_dir else resolve_artifacts_dir(cfg)

    if args.build_index:
        stats = build_index(cfg, artifacts_dir, force=args.force)
        print("Index build complete:", stats)
    else:
        hp_train, hp_val, mq_train, mq_val = _load_hf_datasets(cfg)
        splits_cfg = cfg["splits"]
        corpus_cfg = cfg["corpus"]
        corpus_passages, splits, meta = build_splits_and_corpus(
            hp_train,
            hp_val,
            mq_train,
            mq_val,
            train_hotpot=int(splits_cfg["train_hotpotqa"]),
            train_musique=int(splits_cfg["train_musique"]),
            val_hotpot=int(splits_cfg["val_hotpotqa"]),
            val_musique=int(splits_cfg["val_musique"]),
            test_hotpot=int(splits_cfg["test_hotpotqa"]),
            test_musique=int(splits_cfg["test_musique"]),
            target_corpus_size=int(corpus_cfg["target_corpus_size"]),
            seed=int(corpus_cfg["seed"]),
        )
        write_corpus_and_splits(artifacts_dir, corpus_passages, splits, meta)
        print("Corpus & splits written:", meta)


if __name__ == "__main__":
    main()
