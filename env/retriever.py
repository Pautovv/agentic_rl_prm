"""Hybrid BM25S + FAISS retriever with Reciprocal Rank Fusion (RRF) and latency/RAM benchmarking."""

from __future__ import annotations

import argparse
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import bm25s
import faiss
import numpy as np

from utils.config import load_config, resolve_artifacts_dir
from utils.io import get_process_rss_mb, read_json, read_jsonl, sync_dir_to_local_cache, write_json_atomic


@dataclass
class SearchResult:
    """One retrieved passage with RRF and component scores."""

    doc_id: int
    title: str
    text: str
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "score": round(self.score, 6),
            "bm25_rank": self.bm25_rank,
            "dense_rank": self.dense_rank,
        }


class ONNXBGEQueryEncoder:
    """Low-RAM, fast CPU single-query encoder for BAAI/bge-small-en-v1.5 using ONNX Runtime."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
        max_seq_len: int = 512,
        cpu_threads: int | None = 4,
    ) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.model_name = model_name
        self.query_instruction = query_instruction
        self.max_seq_len = max_seq_len
        self.device = "cpu"
        self.backend = "onnx"
        token = os.environ.get("HF_TOKEN") or None

        model_path = hf_hub_download(repo_id=model_name, filename="onnx/model.onnx", token=token)
        tokenizer_path = hf_hub_download(repo_id=model_name, filename="tokenizer.json", token=token)

        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=max_seq_len)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if cpu_threads is not None and cpu_threads > 0:
            sess_opts.intra_op_num_threads = int(cpu_threads)
        sess_opts.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def encode(self, query: str) -> np.ndarray:
        """Encode a single query string into a normalized (1, D) float32 vector."""
        text = f"{self.query_instruction}{query}".strip()
        enc = self.tokenizer.encode(text)
        input_ids = np.asarray([enc.ids], dtype=np.int64)
        attention_mask = np.asarray([enc.attention_mask], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {}
        if "input_ids" in self.input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in self.input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in self.input_names:
            type_ids = enc.type_ids if enc.type_ids else [0] * len(enc.ids)
            feeds["token_type_ids"] = np.asarray([type_ids], dtype=np.int64)

        out = self.session.run(None, feeds)[0]
        cls_emb = out[:, 0, :] if out.ndim == 3 else out
        cls_emb = np.asarray(cls_emb, dtype=np.float32)
        norms = np.linalg.norm(cls_emb, axis=1, keepdims=True)
        norm_emb = cls_emb / np.maximum(norms, 1e-12)
        return np.ascontiguousarray(norm_emb, dtype=np.float32)


class BGEQueryEncoder:
    """PyTorch fallback single-query encoder for BAAI/bge-small-en-v1.5."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
        max_seq_len: int = 512,
        device: str | None = "cpu",
        cpu_threads: int | None = 4,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.max_seq_len = max_seq_len
        self.backend = "torch"
        if device is None or device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        if self.device == "cpu" and cpu_threads is not None and cpu_threads > 0:
            torch.set_num_threads(int(cpu_threads))
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        token = os.environ.get("HF_TOKEN") or None

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
        try:
            self.model = AutoModel.from_pretrained(model_name, dtype=self.dtype, token=token)
        except TypeError:
            self.model = AutoModel.from_pretrained(model_name, torch_dtype=self.dtype, token=token)
        self.model.to(self.device)
        self.model.eval()

    def encode(self, query: str) -> np.ndarray:
        """Encode a single query string into a normalized (1, D) float32 vector."""
        text = f"{self.query_instruction}{query}".strip()
        with self._torch.inference_mode():
            encoded = self.tokenizer(
                [text],
                padding=False,
                truncation=True,
                max_length=self.max_seq_len,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**encoded)
            cls_emb = out.last_hidden_state[:, 0]
            norm_emb = self._torch.nn.functional.normalize(cls_emb.float(), p=2, dim=1)
            return norm_emb.cpu().numpy().astype(np.float32, copy=False)


def reciprocal_rank_fusion(
    bm25_ids: list[int],
    dense_ids: list[int],
    *,
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
) -> list[tuple[int, float, int | None, int | None]]:
    """Fuse two ranked doc_id lists via Reciprocal Rank Fusion (1-indexed ranks)."""
    scores: dict[int, float] = {}
    bm25_ranks: dict[int, int] = {}
    dense_ranks: dict[int, int] = {}

    for rank, doc_id in enumerate(bm25_ids, start=1):
        if doc_id < 0 or doc_id in bm25_ranks:
            continue
        bm25_ranks[doc_id] = rank
        scores[doc_id] = scores.get(doc_id, 0.0) + bm25_weight / (rrf_k + rank)

    for rank, doc_id in enumerate(dense_ids, start=1):
        if doc_id < 0 or doc_id in dense_ranks:
            continue
        dense_ranks[doc_id] = rank
        scores[doc_id] = scores.get(doc_id, 0.0) + dense_weight / (rrf_k + rank)

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [
        (doc_id, score, bm25_ranks.get(doc_id), dense_ranks.get(doc_id))
        for doc_id, score in ranked
    ]


class HybridRetriever:
    """Hybrid BM25S + FAISS dense retriever backed by SQLite passage storage."""

    def __init__(
        self,
        index_dir: str | Path,
        *,
        encode_fn: Callable[[str], np.ndarray] | None = None,
        local_cache_dir: str | Path | None = None,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
        max_seq_len: int = 512,
        bm25_candidates: int = 50,
        dense_candidates: int = 50,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        hnsw_ef_search: int = 64,
        encoder_backend: str = "onnx",
        device: str | None = "cpu",
        cpu_threads: int | None = 4,
    ) -> None:
        src_dir = Path(index_dir)
        # Mirror Drive artifacts to local NVMe cache on Colab for <15ms latency
        if local_cache_dir is not None and str(src_dir).startswith("/content/drive"):
            active_dir = sync_dir_to_local_cache(
                src_dir,
                local_cache_dir,
                subdirs=("corpus.sqlite", "faiss.index", "bm25_index"),
            )
        else:
            active_dir = src_dir

        self.index_dir = active_dir
        self.bm25_candidates = bm25_candidates
        self.dense_candidates = dense_candidates
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

        self.bm25 = bm25s.BM25.load(str(active_dir / "bm25_index"), mmap=True, load_corpus=False)
        faiss_path = str(active_dir / "faiss.index")
        try:
            mmap_flags = faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY
            self.faiss_index = faiss.read_index(faiss_path, mmap_flags)
        except RuntimeError:
            self.faiss_index = faiss.read_index(faiss_path)
        if hasattr(self.faiss_index, "hnsw"):
            self.faiss_index.hnsw.efSearch = hnsw_ef_search
        self.num_docs = int(self.faiss_index.ntotal)

        sqlite_uri = f"file:{(active_dir / 'corpus.sqlite').resolve()}?mode=ro"
        self.conn = sqlite3.connect(sqlite_uri, uri=True, check_same_thread=False)

        if encode_fn is not None:
            self._encode_fn = encode_fn
            self.device = "custom"
            self.backend = "custom"
        else:
            encoder: Any = None
            if encoder_backend == "onnx" and device in (None, "cpu", "auto"):
                try:
                    encoder = ONNXBGEQueryEncoder(
                        model_name=embedding_model,
                        query_instruction=query_instruction,
                        max_seq_len=max_seq_len,
                        cpu_threads=cpu_threads,
                    )
                except ImportError:
                    encoder = None
            if encoder is None:
                encoder = BGEQueryEncoder(
                    model_name=embedding_model,
                    query_instruction=query_instruction,
                    max_seq_len=max_seq_len,
                    device=device,
                    cpu_threads=cpu_threads,
                )
            self._encode_fn = encoder.encode
            self.device = encoder.device
            self.backend = encoder.backend

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        index_dir: str | Path | None = None,
        encode_fn: Callable[[str], np.ndarray] | None = None,
    ) -> "HybridRetriever":
        art_dir = Path(index_dir) if index_dir else resolve_artifacts_dir(cfg)
        rcfg = cfg.get("retriever", {})
        return cls(
            index_dir=art_dir,
            encode_fn=encode_fn,
            local_cache_dir=cfg.get("local_cache_dir"),
            embedding_model=str(rcfg.get("embedding_model", "BAAI/bge-small-en-v1.5")),
            query_instruction=str(
                rcfg.get("query_instruction", "Represent this sentence for searching relevant passages: ")
            ),
            max_seq_len=int(rcfg.get("max_seq_len", 512)),
            bm25_candidates=int(rcfg.get("bm25_candidates", 50)),
            dense_candidates=int(rcfg.get("dense_candidates", 50)),
            rrf_k=int(rcfg.get("rrf_k", 60)),
            bm25_weight=float(rcfg.get("bm25_weight", 1.0)),
            dense_weight=float(rcfg.get("dense_weight", 1.0)),
            hnsw_ef_search=int(rcfg.get("hnsw_ef_search", 64)),
            encoder_backend=str(rcfg.get("encoder_backend", "onnx")),
            device=rcfg.get("device", "cpu"),
            cpu_threads=rcfg.get("cpu_threads", 4),
        )

    def close(self) -> None:
        self.conn.close()

    def _bm25_search(self, query: str) -> list[int]:
        if self.num_docs == 0 or not query.strip():
            return []
        tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        if not tokens.ids or not tokens.ids[0]:
            return []
        k = min(self.bm25_candidates, self.num_docs)
        doc_ids, _scores = self.bm25.retrieve(tokens, k=k, show_progress=False)
        return [int(x) for x in doc_ids[0] if int(x) >= 0]

    def _dense_search(self, query: str) -> list[int]:
        if self.num_docs == 0 or not query.strip():
            return []
        q_vec = self._encode_fn(query)
        if q_vec.ndim == 1:
            q_vec = q_vec[None, :]
        q_vec = np.ascontiguousarray(q_vec, dtype=np.float32)
        k = min(self.dense_candidates, self.num_docs)
        _scores, doc_ids = self.faiss_index.search(q_vec, k)
        return [int(x) for x in doc_ids[0] if int(x) >= 0]

    def _fetch_passages(self, doc_ids: list[int]) -> dict[int, tuple[str, str]]:
        if not doc_ids:
            return {}
        placeholders = ",".join("?" for _ in doc_ids)
        rows = self.conn.execute(
            f"SELECT doc_id, title, text FROM passages WHERE doc_id IN ({placeholders});",
            doc_ids,
        ).fetchall()
        return {int(did): (str(title), str(text)) for did, title, text in rows}

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        """Run hybrid BM25S + FAISS search fused with RRF and return top_k SearchResults."""
        if not isinstance(query, str) or not query.strip() or top_k <= 0 or self.num_docs == 0:
            return []

        bm25_ids = self._bm25_search(query)
        dense_ids = self._dense_search(query)
        fused = reciprocal_rank_fusion(
            bm25_ids,
            dense_ids,
            rrf_k=self.rrf_k,
            bm25_weight=self.bm25_weight,
            dense_weight=self.dense_weight,
        )[:top_k]

        top_ids = [item[0] for item in fused]
        passage_map = self._fetch_passages(top_ids)

        results: list[SearchResult] = []
        for doc_id, score, b_rank, d_rank in fused:
            if doc_id not in passage_map:
                continue
            title, text = passage_map[doc_id]
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    title=title,
                    text=text,
                    score=score,
                    bm25_rank=b_rank,
                    dense_rank=d_rank,
                )
            )
        return results

    def wiki_search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return search results as serializable dicts."""
        return [res.to_dict() for res in self.search(query, top_k=top_k)]

    @staticmethod
    def format_results(results: list[SearchResult]) -> str:
        """Format search results concisely for agent `<tool_response>` observation."""
        if not results:
            return "No relevant passages found."
        blocks = []
        for idx, res in enumerate(results, start=1):
            blocks.append(f"[{idx}] {res.title}\n{res.text}")
        return "\n\n".join(blocks)


_DEFAULT_RETRIEVER: HybridRetriever | None = None


def set_default_retriever(retriever: HybridRetriever | None) -> None:
    """Register a module-level HybridRetriever instance for wiki_search()."""
    global _DEFAULT_RETRIEVER
    _DEFAULT_RETRIEVER = retriever


def wiki_search(query: str, top_k: int = 3, retriever: HybridRetriever | None = None) -> list[dict[str, Any]]:
    """Top-level `wiki_search(query, top_k=3)` entrypoint."""
    active = retriever or _DEFAULT_RETRIEVER
    if active is None:
        raise RuntimeError("No HybridRetriever configured. Call set_default_retriever() or pass retriever=.")
    return active.wiki_search(query, top_k=top_k)


def benchmark_retriever(
    cfg: dict[str, Any],
    artifacts_dir: Path,
    num_queries: int = 200,
    top_k: int = 3,
    warmup: int = 10,
) -> dict[str, Any]:
    """Benchmark uncached wiki_search latency, Recall@3/Recall@10, and process RSS RAM."""
    retriever = HybridRetriever.from_config(cfg, index_dir=artifacts_dir)
    try:
        val_path = artifacts_dir / "splits" / "val.jsonl"
        val_rows = read_jsonl(val_path)
        queries_rows = val_rows[:num_queries]

        for row in val_rows[:warmup]:
            retriever.search(row["question"], top_k=top_k)

        sync_cuda = None
        if retriever.device == "cuda":
            import torch

            if torch.cuda.is_available():
                sync_cuda = torch.cuda.synchronize
                sync_cuda()

        latencies_ms: list[float] = []
        hits_at_3 = 0
        hits_at_10 = 0
        eval_recall_count = 0

        for row in queries_rows:
            q = row["question"]
            gold_titles = {t.strip().lower() for t in row.get("gold_titles", []) if t.strip()}

            t0 = time.perf_counter()
            res = retriever.search(q, top_k=top_k)
            if sync_cuda is not None:
                sync_cuda()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            if gold_titles:
                eval_recall_count += 1
                top3_titles = {r.title.strip().lower() for r in res[:3]}
                if top3_titles & gold_titles:
                    hits_at_3 += 1
                res10 = retriever.search(q, top_k=10)
                top10_titles = {r.title.strip().lower() for r in res10[:10]}
                if top10_titles & gold_titles:
                    hits_at_10 += 1

        rss_mb = get_process_rss_mb(include_children=True)
        arr = np.array(latencies_ms, dtype=np.float64)

        index_stats_path = artifacts_dir / "index_stats.json"
        index_stats = read_json(index_stats_path) if index_stats_path.exists() else {}
        corpus_meta_path = artifacts_dir / "corpus_meta.json"
        corpus_meta = read_json(corpus_meta_path) if corpus_meta_path.exists() else {}

        stats = {
            "num_queries": len(queries_rows),
            "top_k": top_k,
            "backend": retriever.backend,
            "device": retriever.device,
            "latency_mean_ms": round(float(np.mean(arr)), 3),
            "latency_p50_ms": round(float(np.percentile(arr, 50)), 3),
            "latency_p95_ms": round(float(np.percentile(arr, 95)), 3),
            "latency_p99_ms": round(float(np.percentile(arr, 99)), 3),
            "ram_rss_mb": round(rss_mb, 2),
            "ram_rss_gb": round(rss_mb / 1024.0, 4),
            "recall_at_3": round(hits_at_3 / max(eval_recall_count, 1), 4),
            "recall_at_10": round(hits_at_10 / max(eval_recall_count, 1), 4),
            "corpus_meta": corpus_meta,
            "index_stats": index_stats,
        }
        write_json_atomic(artifacts_dir / "benchmark_stats.json", stats)
        return stats
    finally:
        retriever.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid retriever CLI & benchmark.")
    parser.add_argument("--config", type=str, default="configs/env.yaml", help="Path to env YAML config.")
    parser.add_argument("--artifacts-dir", type=str, default=None, help="Override artifacts dir.")
    parser.add_argument("--benchmark", action="store_true", help="Run latency & RAM benchmark.")
    parser.add_argument("--num-queries", type=int, default=200, help="Number of benchmark queries.")
    parser.add_argument("--query", type=str, default=None, help="Run a single ad-hoc query.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of passages to return.")
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda", "auto"], help="Override query encoder device.")
    parser.add_argument("--backend", type=str, default=None, choices=["onnx", "torch"], help="Override query encoder backend.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg.setdefault("retriever", {})["device"] = args.device
    if args.backend is not None:
        cfg.setdefault("retriever", {})["encoder_backend"] = args.backend
    art_dir = Path(args.artifacts_dir) if args.artifacts_dir else resolve_artifacts_dir(cfg)

    if args.benchmark:
        stats = benchmark_retriever(cfg, art_dir, num_queries=args.num_queries, top_k=args.top_k)
        print("=== STAGE1_METRICS_BEGIN ===")
        import json

        print(json.dumps(stats, indent=2, ensure_ascii=False))
        print("=== STAGE1_METRICS_END ===")
    elif args.query:
        ret = HybridRetriever.from_config(cfg, index_dir=art_dir)
        try:
            print(ret.format_results(ret.search(args.query, top_k=args.top_k)))
        finally:
            ret.close()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
