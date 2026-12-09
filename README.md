# agentic_rl_prm

Multi-Turn Agentic RL (GRPO) + Agentic PRM + Test-Time Compute Scaling on `Qwen/Qwen2.5-3B-Instruct` for Google Colab A100 40GB.

## Structure
- `configs/` — YAML configs (`env.yaml`, `grpo.yaml`, `prm.yaml`, `beam_search.yaml`)
- `env/` — Stage 1 Gym environment: corpus builder (`build_corpus.py`), hybrid `bm25s` + `FAISS` retriever (`retriever.py`), isolated Python sandbox (`python_sandbox.py`), XML protocol parser & multi-turn environment (`gym_env.py`)
- `rl/` — Stage 2 GRPO training (vLLM + LoRA)
- `prm/` — Stage 3 Monte-Carlo step labeling & Process Reward Model training
- `inference/` — Stage 4 PRM-guided Beam Search & Best-of-N scaling
- `eval/` — Evaluation & comparison across compute budgets
- `notebooks/` — Google Colab A100 execution notebooks
- `tests/` — Local & CI unit tests

## Local Setup (macOS CPU-only)
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-local.txt
.venv/bin/pytest -v tests/test_env.py
```

## Google Colab A100 Execution (Stage 1)
All heavy artifacts (corpus, splits, `bm25s` index, sharded embeddings, `FAISS` index, checkpoints) are stored under `/content/drive/MyDrive/agentic_rl_prm/` with resume support.
```bash
python -m env.build_corpus --config configs/env.yaml --build-index
python -m env.retriever --config configs/env.yaml --benchmark --num-queries 200
```
