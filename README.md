# Agentic RL (GRPO) + Process Reward Model (PRM) + Test-Time Compute Scaling

[![HF GRPO LoRA](https://img.shields.io/badge/%F0%9F%A4%97%20GRPO%20LoRA-qwen2.5--3b--agentic--grpo--lora-4F46E5)](https://huggingface.co/ptvnck/qwen2.5-3b-agentic-grpo-lora) [![HF Agentic PRM](https://img.shields.io/badge/%F0%9F%A4%97%20Agentic%20PRM-qwen2.5--3b--agentic--prm--lora-059669)](https://huggingface.co/ptvnck/qwen2.5-3b-agentic-prm-lora) [![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20MC%20Dataset-agentic--multihop--prm--mc-2563EB)](https://huggingface.co/datasets/ptvnck/agentic-multihop-prm-mc) [![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--3B--Instruct-6366F1)](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) [![PRM Test AUROC](https://img.shields.io/badge/PRM%20Test%20ROC--AUC-0.7802-0D9488)](#stage-4-monte-carlo-labeling--agentic-prm) [![Best-of-4](https://img.shields.io/badge/PRM%20BoN%404-%2B6.0%20pp%20EM%20vs%20Maj%404-16A34A)](#headline-results-matched-test-subset-q--200-100-hotpotqa--100-musique)

End-to-end multi-turn tool-using agent trained and scaled on `Qwen/Qwen2.5-3B-Instruct` for multi-hop open-domain QA (**HotpotQA** + **MuSiQue**) under consumer GPU budgets (Google Colab **NVIDIA L4 22 GB** & **NVIDIA T4 15 GB**).

The system combines:
1. A fast CPU-resident **Hybrid Retriever** (`BM25s` + `FAISS HNSW` with Reciprocal Rank Fusion over 200,000 Wikipedia passages, **10.5 ms** mean query latency) and an isolated **Python execution sandbox** inside a multi-turn `<think>` / `<tool_call>` / `<answer>` Gym environment.
2. **Multi-turn GRPO** (`rl/train_grpo.py`) with exact assistant-token loss masking, vLLM sleep-mode rollout generation, and conditional step-efficiency rewards.
3. A causal **Agentic Process Reward Model (PRM)** (`prm/model.py`, `prm/train_prm.py`) trained on Monte-Carlo rollout return estimates ($V_t$).
4. **Test-Time Compute Scaling** (`inference/best_of_n.py`, `inference/beam_search.py`) comparing Majority Voting against PRM-guided Best-of-$N$ across step-score aggregations (`min`, `mean`, `product`, `last`).

---

## Headline Results (Matched Test Subset, $Q = 200$: 100 HotpotQA + 100 MuSiQue)

| Method | Overall EM | Overall F1 | HotpotQA EM | HotpotQA F1 | MuSiQue EM | MuSiQue F1 | Syntax Err Ep |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot Greedy (`T=0.0`) | 0.2200 | 0.2879 | 0.3100 | 0.3838 | 0.1300 | 0.1921 | 22.0% |
| GRPO `step_00050` Greedy (`T=0.0`) | 0.2200 | 0.2915 | 0.3000 | 0.4084 | 0.1400 | 0.1746 | 15.5% |
| Single-Sample Avg (`T=0.7`) | 0.1737 | 0.2609 | 0.2325 | 0.3638 | 0.1150 | 0.1580 | 20.6% |
| Majority Voting @4 (`T=0.7`) | 0.2200 | 0.3080 | 0.2900 | 0.4195 | 0.1500 | 0.1965 | 15.5% |
| PRM Best-of-4 (`product`) | 0.2200 | 0.3137 | 0.3000 | 0.4471 | 0.1400 | 0.1802 | **5.0%** |
| PRM Best-of-4 (`min`) | 0.2300 | 0.3270 | 0.3000 | 0.4471 | 0.1600 | 0.2069 | 8.5% |
| PRM Best-of-4 (`mean`) | 0.2650 | 0.3595 | 0.3100 | 0.4531 | **0.2200** | 0.2659 | 11.5% |
| **PRM Best-of-4 (`last`)** | **0.2800** | **0.3789** | **0.3400** | **0.4887** | **0.2200** | **0.2691** | 11.0% |
| *Oracle Pass@4 (upper bound)* | *0.3450* | *0.4732* | *0.4300* | *0.6125* | *0.2600* | *0.3340* | *18.0%* |

Key takeaways:
- **PRM Best-of-4 (`last`)** lifts overall EM from **0.220 → 0.280 (+6.0 pp / +27.3% relative)** and F1 from **0.2915 → 0.3789 (+8.7 pp)** over GRPO-50 greedy, and beats Majority Voting@4 by **+6.0 pp EM / +7.1 pp F1**.
- On hard 2–4 hop **MuSiQue** questions, PRM Best-of-4 (`last`) reaches **0.220 EM** (**+7.0 pp** over Majority Voting@4, **+9.0 pp** over Zero-Shot greedy, recovering **84.6%** of the `0.260` Oracle Pass@4 ceiling).
- Across all **800** scored test trajectories, the PRM achieves **0.7802 ROC-AUC** (`last`) against binary EM and **+0.4476 Spearman correlation** with F1, separating correct rollouts (`mean = 0.4691`) from incorrect ones (`mean = 0.2399`) by nearly 2×.

---

## Architecture & Pipeline

```text
Stage 1 (env/)       200k Wiki Corpus (SQLite) -> BM25s + FAISS HNSW (BGE-small ONNX, CPU) + Python Sandbox
Stage 2 (eval/)      Zero-Shot Multi-Turn Baseline on Qwen/Qwen2.5-3B-Instruct (vLLM)
Stage 3 (rl/)        Custom Multi-Turn GRPO (vLLM Sleep Mode + QLoRA/LoRA + Exact Assistant Loss Masking)
Stage 4 (prm/)       Monte Carlo Rollouts (M=4) -> Causal Value-Head PRM (BCEWithLogitsLoss)
Stage 5 (inference/) Two-Phase Best-of-N & Sleep-Coordinated PRM Beam Search -> Stage 6 Analysis (eval/analyze_results.py)
```

### Stage 1: Environment & Hybrid Retriever
- **Corpus & Zero-Leakage Splits** (`env/build_corpus.py`, [configs/env.yaml](configs/env.yaml)): **200,000** passages (384-d `BAAI/bge-small-en-v1.5` embeddings, SQLite storage, `bm25s` + `FAISS` HNSW); stratified non-overlapping splits of **6,000 train** (3,500 HotpotQA / 2,500 MuSiQue), **300 val**, and **1,000 test** (500 HotpotQA / 500 MuSiQue).
- **Retriever Benchmark** (`200` queries, `top_k=3`, CPU ONNX Runtime, [results/summaries/retriever_benchmark_stats.json](results/summaries/retriever_benchmark_stats.json)):
  - **Mean latency:** `10.52 ms` (`p50 = 10.19 ms`, `p95 = 13.05 ms`, `p99 = 13.74 ms`)
  - **Process RSS:** `2.22 GB` (`2,276.86 MB`)
  - **Recall@3:** `85.5%` | **Recall@10:** `94.0%`
- **Multi-Turn Gym Protocol** (`env/gym_env.py`): enforces `<think>...</think>` followed by `<tool_call>...</tool_call>` (`wiki_search` or sandboxed `python_exec` with timeout/CPU/memory limits) or `<answer>...</answer>`, up to `max_turns = 5`.

---

## Stage 2 & 3: Zero-Shot Baseline & Multi-Turn GRPO (`Test N = 1,000`)

GRPO was trained for 120 steps (`G = 6` rollouts × `8` prompts/step, `lr = 1e-5`, `kl_coef = 0.04`, LoRA rank 32, `max_seq_len = 2560`) on an NVIDIA L4 (22 GB) using vLLM sleep mode between rollout generation and backward passes ([rl/train_grpo.py](rl/train_grpo.py)).

| Checkpoint (Full Test, $N=1,000$) | EM | F1 | HotpotQA EM | MuSiQue EM | Avg Turns | Syntax Err Ep | Max-Turns No-Ans |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot `Qwen2.5-3B-Instruct` | 0.2350 | 0.3141 | 0.3380 | 0.1320 | 3.419 | 19.1% | 22.8% |
| **GRPO `step_00050`** *(selected)* | **0.2430** | **0.3293** | **0.3420** | **0.1440** | **2.936** | **13.3%** | **8.5%** |
| GRPO `step_00075` | 0.2260 | 0.3118 | 0.3140 | 0.1380 | 2.900 | 17.6% | 13.0% |
| GRPO `step_00120` | 0.2020 | 0.2884 | 0.3020 | 0.1020 | 2.934 | 23.8% | 17.4% |

![GRPO Training Progression](results/figures/fig1_grpo_progression.png)

**Analysis:**
- At **step 50**, GRPO improves both accuracy (+0.8 pp EM, +1.52 pp F1) and agent behavior: **max-turns no-answer rate drops nearly 3×** (`22.8% → 8.5%`), episode syntax errors drop (`19.1% → 13.3%`), and average turns decrease (`3.42 → 2.94`).
- Beyond step 75, KL divergence rises sharply (`kl ≈ 0.14` at step 120), causing policy drift and tool-call syntax degradation (`23.8%` episode errors at step 120). Early checkpoint selection (`step_00050`) is essential.

---

## Stage 4: Monte-Carlo Labeling & Agentic PRM

- **Dataset** (`prm/collect_mc_data.py`, [results/summaries/prm_mc_dataset_stats.json](results/summaries/prm_mc_dataset_stats.json)): **250** stratified train trajectories (146 HotpotQA, 104 MuSiQue) expanded with $M = 4$ Monte-Carlo rollouts per intermediate step, yielding **639 labeled steps** (409 intermediate, 230 terminal; `v_t = 0`: 63.4%, `0 < v_t < 1`: 14.7%, `v_t = 1`: 21.9%).
- **Architecture & Training** (`prm/model.py`, `prm/train_prm.py`, [configs/prm.yaml](configs/prm.yaml)): `Qwen/Qwen2.5-3B-Instruct` backbone with LoRA (`r=16, alpha=32`) + float32 scalar `value_head` trained with `BCEWithLogitsLoss` strictly masked to causal step-end tokens.
- **Engineering & Convergence Fix**:
  - An initial run with `std=0.02` head initialization and `eff_batch=32` (only 24 optimizer steps over 3 epochs at `lr=5e-5`) underfit (`val_auroc=0.449`).
  - Reducing head init to `std=0.002`, lowering `eff_batch` to `8`, using dual learning rates (`1e-4` LoRA / `5e-4` value head) for 5 epochs (135 steps) with automatic `float16` + `GradScaler` fallback on NVIDIA T4 (`sm_75`) lifted validation AUROC from `0.466 → 0.6194` and Spearman from `-0.074 → +0.2399`.

| PRM Evaluation Setting | ROC-AUC (vs EM) | Spearman (vs EM) | Spearman (vs F1) | Mean Score (`EM=1` vs `EM=0`) |
|---|---:|---:|---:|---|
| Validation (`38` trajs / `95` steps, `best` @ step 108) | 0.6194 | +0.2399 | — | `val_loss=0.6078`, `brier=0.1773` |
| **Test Rollouts (`800` trajs, `last`)** | **0.7802** | **+0.3678** | **+0.4476** | **0.4691** vs **0.2399** |
| Test Rollouts (`800` trajs, `mean`) | 0.7605 | +0.3419 | +0.4294 | 0.4163 vs 0.2364 |
| Test Rollouts (`800` trajs, `min`) | 0.7296 | +0.3014 | +0.3853 | 0.3107 vs 0.1679 |
| Test Rollouts (`800` trajs, `product`) | 0.7231 | +0.2929 | +0.3796 | 0.1745 vs 0.0710 |

![PRM Diagnostics](results/figures/fig4_prm_diagnostics.png)

---

## Stage 5: Test-Time Compute Scaling & Analysis

Unbiased combinatorial scaling across $N \in \{1, 2, 3, 4\}$ (averaging over all $\binom{4}{N}$ subsets per question on the matched 200-question test subset, [results/final_report.json](results/final_report.json)):

| Method | $N=1$ EM / F1 | $N=2$ EM / F1 | $N=3$ EM / F1 | $N=4$ EM / F1 |
|---|---:|---:|---:|---:|
| Majority Voting | 0.1737 / 0.2609 | 0.1950 / 0.2823 | 0.2062 / 0.2938 | 0.2200 / 0.3080 |
| PRM Best-of-$N$ (`product`) | 0.1737 / 0.2609 | 0.2042 / 0.2960 | 0.2150 / 0.3081 | 0.2200 / 0.3137 |
| PRM Best-of-$N$ (`min`) | 0.1737 / 0.2609 | 0.2025 / 0.2961 | 0.2213 / 0.3165 | 0.2300 / 0.3270 |
| PRM Best-of-$N$ (`mean`) | 0.1737 / 0.2609 | 0.2167 / 0.3083 | 0.2437 / 0.3375 | 0.2650 / 0.3595 |
| **PRM Best-of-$N$ (`last`)** | 0.1737 / 0.2609 | **0.2242 / 0.3174** | **0.2550 / 0.3516** | **0.2800 / 0.3789** |
| *Oracle Pass@$N$* | *0.1737 / 0.2609* | *0.2550 / 0.3661* | *0.3075 / 0.4305* | *0.3450 / 0.4732* |

![Test-Time Scaling Curves](results/figures/fig2_test_time_scaling.png)

![HotpotQA vs MuSiQue Breakdown](results/figures/fig3_hotpotqa_vs_musique.png)

### Key Insights from Aggregation & Error Analysis
1. **Why `last` and `mean` outperform `min` and `product`:** On 2–4 hop MuSiQue questions, trajectories require more search turns (`avg_turns = 2.95` for `last` vs `2.55` for `product` on MuSiQue). Multiplicative (`product`) and worst-step (`min`) aggregations exponentially penalize longer trajectories—even when a later search recovers the missing bridge entity—causing `product` to select short 2-turn guesses (`0.140` vs `0.220` MuSiQue EM). Meanwhile, `last` evaluates the full accumulated evidence right at `<answer>` and achieves the strongest scaling slope (+10.6 pp EM from $N=1 \to 4$).
2. **`product` / `min` as format-safety filters:** PRM strongly penalizes malformed turns (`mean = 0.1319` vs `0.3181` for syntax-clean rollouts under `last`, and `0.0055` vs `0.1107` under `product`). Consequently, `prm_bon_product` reduces episode syntax errors from **20.6% → 5.0%** overall (**0.0%** on HotpotQA).
3. **Beam Search Status:** Step-level PRM-guided Beam Search (`inference/beam_search.py`, with `OffloadablePRMScorer` and vLLM `sleep_mode` coordination for 15 GB T4 / 22 GB L4) is implemented and unit-tested (`tests/test_inference.py`), but requires >12.7 GB host RAM (Colab High-RAM / L4) to keep slept vLLM weights and CPU-offloaded PRM weights resident simultaneously.

### Qualitative Case Studies (GRPO-50 & Majority Voting Fail → PRM Best-of-4 Succeeds)

- **Case 1 (`hotpotqa_5ab80e1455429916710eafd7`)** — *Question:* *"What part of the great power concerts such as the EU trio, the Nato Quint, the G7, and the G20, is Italy associated with?"*
  - Gold: `G20` | GRPO-50 Greedy: `G7, G20, NATO` (`EM=0`) | Majority Vote: `G7` (`EM=0`)
  - **PRM BoN (`last`):** `G20` (**`EM=1.0`**; PRM `last=0.4506` vs `0.2242` for `G7`, `0.4140` for `EU trio`, `0.3398` for `the least of the Great Powers`).
- **Case 2 (`hotpotqa_5a835b88554299123d8c2101`)** — *Question:* *"Arnold Richards was the former chair of what organization that is a member of the Center for Jewish History?"*
  - Gold: `YIVO` | GRPO-50 Greedy: `David N. Myers` (`EM=0`) | Majority Vote: `David N. Myers` (`EM=0`)
  - **PRM BoN (`last`):** `YIVO` (**`EM=1.0`**; PRM `last=0.2249` vs `0.0558` for `David N. Myers`, `0.0532` for `inconclusive`, `0.0792` for `none`).

---

## Repository Structure

```text
agentic_rl_prm/
├── configs/                 # env.yaml, grpo.yaml, prm.yaml, beam_search.yaml
├── env/                     # Stage 1: corpus builder, BM25s+FAISS retriever, Python sandbox, Gym env
├── eval/                    # Stage 2/6: vLLM eval runner, metrics, analyze_results.py
├── rl/                      # Stage 3: multi-turn GRPO trainer, vLLM sleep rollout engine, rewards
├── prm/                     # Stage 4: Monte Carlo rollout collector, PRM model & trainer
├── inference/               # Stage 5: two-phase Best-of-N & PRM-guided Beam Search
├── results/                 # Checked-in summary JSONs, final_report.json, and PNG figures
│   ├── figures/
│   └── summaries/
├── tests/                   # 64 CPU unit tests covering env, eval, rewards, loss mask, PRM, inference
└── utils/                   # Config & atomic I/O helpers
```

---

## Local Setup & Verification

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-local.txt
.venv/bin/pytest -v
```

Reproducing figures & analysis tables from checked-in summaries (or with full JSONL logs via `--jsonl-dir`):
```bash
.venv/bin/python -m eval.analyze_results --summaries-dir results/summaries --out-dir results
```
