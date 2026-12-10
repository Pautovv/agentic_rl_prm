"""Final Stage 6 analysis, matched-subset evaluation, scaling curves, PRM diagnostics, and plots."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from eval.metrics import compute_metrics_by_source, summarize_episode
from inference.best_of_n import (
    select_majority_vote_candidate,
    select_oracle_candidate,
    select_prm_best_candidate,
)
from utils.io import ensure_dir, read_json, read_jsonl, write_json_atomic

PRM_VAL_EPOCH_HISTORY: list[dict[str, float]] = [
    {"epoch": 1, "step": 27, "val_loss": 0.620661, "val_auroc": 0.466418, "val_spearman": -0.073774, "val_brier": 0.189908},
    {"epoch": 2, "step": 54, "val_loss": 0.598680, "val_auroc": 0.506663, "val_spearman": 0.034814, "val_brier": 0.178929},
    {"epoch": 3, "step": 81, "val_loss": 0.834602, "val_auroc": 0.582623, "val_spearman": 0.170498, "val_brier": 0.278748},
    {"epoch": 4, "step": 108, "val_loss": 0.607781, "val_auroc": 0.619403, "val_spearman": 0.239851, "val_brier": 0.177296},
    {"epoch": 5, "step": 135, "val_loss": 0.623662, "val_auroc": 0.619403, "val_spearman": 0.234965, "val_brier": 0.177197},
]

SCALING_METHODS: tuple[str, ...] = (
    "majority_voting",
    "prm_bon_min",
    "prm_bon_mean",
    "prm_bon_product",
    "prm_bon_last",
    "oracle_pass_at_n",
)


def _select_candidate_for_method(sub_rec: dict[str, Any], method: str) -> dict[str, Any]:
    if method == "majority_voting":
        return select_majority_vote_candidate(sub_rec)
    if method == "oracle_pass_at_n":
        return select_oracle_candidate(sub_rec)
    if method.startswith("prm_bon_"):
        agg = method.removeprefix("prm_bon_")
        return select_prm_best_candidate(sub_rec, aggregation=agg)
    raise ValueError(f"Unsupported scaling method: {method!r}")


def compute_scaling_curve(
    scored_records: Sequence[dict[str, Any]],
    ks: Sequence[int] = (1, 2, 3, 4),
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Compute unbiased exact expected EM and F1 over all C(N, k) candidate subsets."""
    curve: dict[str, dict[str, dict[str, dict[str, float]]]] = {
        method: {} for method in SCALING_METHODS
    }

    for k in ks:
        k_int = int(k)
        k_key = str(k_int)
        for method in SCALING_METHODS:
            per_source_em: dict[str, list[float]] = defaultdict(list)
            per_source_f1: dict[str, list[float]] = defaultdict(list)

            for rec in scored_records:
                cands = list(rec.get("candidates") or [])
                if not cands:
                    continue
                eff_k = min(k_int, len(cands))
                combos = list(itertools.combinations(cands, eff_k))
                combo_ems: list[float] = []
                combo_f1s: list[float] = []
                for subset in combos:
                    sub_rec = dict(rec)
                    sub_rec["candidates"] = list(subset)
                    sub_rec["n_samples"] = len(subset)
                    ep = _select_candidate_for_method(sub_rec, method)
                    combo_ems.append(float(ep.get("em", 0.0)))
                    combo_f1s.append(float(ep.get("f1", 0.0)))

                mean_em = sum(combo_ems) / len(combo_ems)
                mean_f1 = sum(combo_f1s) / len(combo_f1s)
                src = str(rec.get("source", "unknown")).lower()
                per_source_em["overall"].append(mean_em)
                per_source_f1["overall"].append(mean_f1)
                per_source_em[src].append(mean_em)
                per_source_f1[src].append(mean_f1)

            k_out: dict[str, dict[str, float]] = {}
            for bucket in sorted(per_source_em):
                n_q = len(per_source_em[bucket])
                k_out[bucket] = {
                    "num_questions": n_q,
                    "em": round(sum(per_source_em[bucket]) / max(n_q, 1), 4),
                    "f1": round(sum(per_source_f1[bucket]) / max(n_q, 1), 4),
                }
            curve[method][k_key] = k_out

    return curve


def compute_matched_subset_metrics(
    episodes: Sequence[dict[str, Any]],
    target_qids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Compute metrics strictly over the ordered `target_qids` subset."""
    by_qid: dict[str, dict[str, Any]] = {}
    for ep in episodes:
        qid = str(ep.get("question_id") or ep.get("id") or "")
        if qid:
            by_qid[qid] = dict(ep)
    matched = [by_qid[qid] for qid in target_qids if qid in by_qid]
    return compute_metrics_by_source(matched)


def compute_prm_test_diagnostics(scored_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute trajectory-level PRM calibration & separation across all scored test rollouts."""
    aggs = ("last", "mean", "min", "product")
    scores_by_agg: dict[str, list[float]] = {a: [] for a in aggs}
    ems: list[float] = []
    f1s: list[float] = []
    syntax_clean: list[bool] = []

    for rec in scored_records:
        for cand in rec.get("candidates") or []:
            summ = summarize_episode(cand)
            prm_scores = cand.get("prm_scores") or {}
            if not prm_scores:
                continue
            for a in aggs:
                scores_by_agg[a].append(float(prm_scores.get(a, 0.0)))
            ems.append(float(summ.get("em", 0.0)))
            f1s.append(float(summ.get("f1", 0.0)))
            syntax_clean.append(not bool(summ.get("had_format_error", False)))

    em_arr = np.asarray(ems, dtype=np.float64)
    f1_arr = np.asarray(f1s, dtype=np.float64)
    y_bin = (em_arr >= 0.5).astype(np.int64)
    clean_arr = np.asarray(syntax_clean, dtype=bool)

    agg_metrics: dict[str, dict[str, float | None]] = {}
    for a in aggs:
        s_arr = np.asarray(scores_by_agg[a], dtype=np.float64)
        auroc: float | None = None
        if np.unique(y_bin).size >= 2:
            auroc = round(float(roc_auc_score(y_bin, s_arr)), 4)

        sp_em = 0.0
        sp_f1 = 0.0
        if s_arr.size >= 2 and np.std(s_arr) > 0.0:
            if np.std(em_arr) > 0.0:
                val = float(getattr(spearmanr(em_arr, s_arr), "statistic", spearmanr(em_arr, s_arr)[0]))
                sp_em = 0.0 if math.isnan(val) else round(val, 4)
            if np.std(f1_arr) > 0.0:
                val = float(getattr(spearmanr(f1_arr, s_arr), "statistic", spearmanr(f1_arr, s_arr)[0]))
                sp_f1 = 0.0 if math.isnan(val) else round(val, 4)

        pos_scores = s_arr[y_bin == 1]
        neg_scores = s_arr[y_bin == 0]
        clean_scores = s_arr[clean_arr]
        err_scores = s_arr[~clean_arr]

        agg_metrics[a] = {
            "auroc_vs_em": auroc,
            "spearman_vs_em": sp_em,
            "spearman_vs_f1": sp_f1,
            "mean_em1": round(float(np.mean(pos_scores)), 4) if pos_scores.size else None,
            "median_em1": round(float(np.median(pos_scores)), 4) if pos_scores.size else None,
            "mean_em0": round(float(np.mean(neg_scores)), 4) if neg_scores.size else None,
            "median_em0": round(float(np.median(neg_scores)), 4) if neg_scores.size else None,
            "mean_syntax_clean": round(float(np.mean(clean_scores)), 4) if clean_scores.size else None,
            "mean_syntax_error": round(float(np.mean(err_scores)), 4) if err_scores.size else None,
        }

    return {
        "num_trajectories": int(em_arr.size),
        "num_em1": int(np.sum(y_bin == 1)),
        "num_em0": int(np.sum(y_bin == 0)),
        "num_syntax_clean": int(np.sum(clean_arr)),
        "num_syntax_error": int(np.sum(~clean_arr)),
        "by_aggregation": agg_metrics,
        "last_scores_em1": [round(float(v), 6) for v in np.asarray(scores_by_agg["last"])[y_bin == 1]],
        "last_scores_em0": [round(float(v), 6) for v in np.asarray(scores_by_agg["last"])[y_bin == 0]],
    }


def extract_case_studies(
    scored_records: Sequence[dict[str, Any]],
    grpo_by_qid: dict[str, dict[str, Any]] | None = None,
    *,
    max_cases: int = 3,
) -> list[dict[str, Any]]:
    """Find clear examples where PRM BoN (`last`) gets EM=1 while Majority Voting (and greedy) get EM=0."""
    cases: list[dict[str, Any]] = []
    for rec in scored_records:
        qid = str(rec.get("question_id") or "")
        maj_ep = select_majority_vote_candidate(rec)
        prm_ep = select_prm_best_candidate(rec, aggregation="last")
        greedy_ep = (grpo_by_qid or {}).get(qid)

        if float(prm_ep.get("em", 0.0)) < 1.0 or float(maj_ep.get("em", 0.0)) > 0.0:
            continue
        if greedy_ep is not None and float(greedy_ep.get("em", 0.0)) > 0.0:
            continue

        all_last_scores = [
            round(float((c.get("prm_scores") or {}).get("last", 0.0)), 4)
            for c in (rec.get("candidates") or [])
        ]
        all_answers = [str(c.get("predicted_answer", "")) for c in (rec.get("candidates") or [])]
        cases.append(
            {
                "question_id": qid,
                "source": str(rec.get("source", "")),
                "question": str(rec.get("question", "")),
                "gold_answer": str(rec.get("gold_answer", "")),
                "grpo_greedy_answer": str(greedy_ep.get("predicted_answer", "")) if greedy_ep else None,
                "grpo_greedy_turns": int(greedy_ep.get("num_turns", 0)) if greedy_ep else None,
                "majority_vote_answer": str(maj_ep.get("predicted_answer", "")),
                "prm_last_answer": str(prm_ep.get("predicted_answer", "")),
                "prm_last_turns": int(prm_ep.get("num_turns", 0)),
                "prm_last_wiki_searches": int(prm_ep.get("num_wiki_search", 0)),
                "prm_selected_scores": dict(prm_ep.get("prm_scores") or {}),
                "candidate_answers": all_answers,
                "candidate_last_scores": all_last_scores,
            }
        )
        if len(cases) >= max_cases:
            break
    return cases


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "legend.framealpha": 0.92,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_grpo_progression(summaries: dict[str, Any], out_path: Path) -> None:
    """Figure 1: Full Test (N=1000) accuracy & behavioral progression across GRPO checkpoints."""
    _configure_plot_style()
    stages = [
        ("Zero-Shot", summaries["zero_shot_test"]["metrics"]),
        ("GRPO step 50", summaries["grpo_step_00050_test"]["metrics"]),
        ("GRPO step 75", summaries["grpo_step_00075_test"]["metrics"]),
        ("GRPO step 120", summaries["grpo_step_00120_test"]["metrics"]),
    ]
    labels = [s[0] for s in stages]
    x = np.arange(len(labels))

    overall_em = [s[1]["overall"]["em"] * 100 for s in stages]
    overall_f1 = [s[1]["overall"]["f1"] * 100 for s in stages]
    hotpot_em = [s[1]["hotpotqa"]["em"] * 100 for s in stages]
    musique_em = [s[1]["musique"]["em"] * 100 for s in stages]

    avg_turns = [s[1]["overall"]["avg_turns"] for s in stages]
    syn_ep = [s[1]["overall"]["syntax_error_episode_rate"] * 100 for s in stages]
    no_ans = [s[1]["overall"]["max_turns_no_answer_rate"] * 100 for s in stages]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)

    ax1.plot(x, overall_f1, marker="o", lw=2.3, color="#2563EB", label="Overall F1 (%)")
    ax1.plot(x, overall_em, marker="s", lw=2.3, color="#0F766E", label="Overall EM (%)")
    ax1.plot(x, hotpot_em, marker="^", lw=1.7, ls="--", color="#D97706", label="HotpotQA EM (%)")
    ax1.plot(x, musique_em, marker="D", lw=1.7, ls="--", color="#7C3AED", label="MuSiQue EM (%)")
    ax1.axvspan(0.75, 1.25, color="#ECFDF5", alpha=0.85, zorder=0)
    for idx, (em_v, f1_v) in enumerate(zip(overall_em, overall_f1)):
        ax1.annotate(f"{em_v:.1f}", (x[idx], em_v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#0F766E", fontweight="bold")
        ax1.annotate(f"{f1_v:.1f}", (x[idx], f1_v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#2563EB", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(5, 42)
    ax1.set_title("(a) Accuracy Across GRPO Training (Test N=1,000)")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right")

    width = 0.27
    b1 = ax2.bar(x - width / 2, syn_ep, width=width, color="#DC2626", alpha=0.85, label="Syntax Error Ep (%)")
    b2 = ax2.bar(x + width / 2, no_ans, width=width, color="#F59E0B", alpha=0.85, label="Max-Turns No-Ans (%)")
    ax2_t = ax2.twinx()
    ax2_t.spines["top"].set_visible(False)
    ax2_t.plot(x, avg_turns, marker="o", lw=2.2, color="#111827", label="Avg Turns (right axis)")
    ax2_t.set_ylabel("Average Turns", color="#111827")
    ax2_t.set_ylim(2.0, 4.0)

    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax2.annotate(f"{h:.1f}", (rect.get_x() + rect.get_width() / 2, h), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    for idx, t_v in enumerate(avg_turns):
        ax2_t.annotate(f"{t_v:.2f}", (x[idx], t_v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Rate (%)")
    ax2.set_ylim(0, 30)
    ax2.set_title("(b) Tool-Protocol Stability & Turn Efficiency")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_t.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.tight_layout(w_pad=2.5)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_test_time_scaling(
    scaling_curve: dict[str, Any],
    matched_metrics: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 2: Test-time compute scaling curves (N=1..4) on matched 200 test questions."""
    _configure_plot_style()
    ks = [1, 2, 3, 4]
    method_styles = [
        ("oracle_pass_at_n", "Oracle Pass@N", "#6B7280", "--", "^"),
        ("prm_bon_last", "PRM Best-of-N (last)", "#059669", "-", "o"),
        ("prm_bon_mean", "PRM Best-of-N (mean)", "#2563EB", "-", "s"),
        ("prm_bon_min", "PRM Best-of-N (min)", "#D97706", "-.", "D"),
        ("majority_voting", "Majority Voting @N", "#DC2626", ":", "v"),
    ]

    zs_overall = matched_metrics["zero_shot_greedy"]["overall"]
    grpo_overall = matched_metrics["grpo_step50_greedy"]["overall"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=200)
    for ax, metric_key, title, y_lim in [
        (ax1, "em", "(a) Exact Match vs. Sample Budget N (Q=200)", (15, 38)),
        (ax2, "f1", "(b) F1 Score vs. Sample Budget N (Q=200)", (24, 51)),
    ]:
        for m_key, m_label, color, ls, marker in method_styles:
            ys = [scaling_curve[m_key][str(k)]["overall"][metric_key] * 100 for k in ks]
            ax.plot(ks, ys, label=m_label, color=color, linestyle=ls, marker=marker, lw=2.2, markersize=6.5)
            ax.annotate(f"{ys[-1]:.1f}", (4.06, ys[-1]), va="center", fontsize=8.5, color=color, fontweight="bold")

        zs_v = zs_overall[metric_key] * 100
        grpo_v = grpo_overall[metric_key] * 100
        ax.axhline(grpo_v, color="#111827", linestyle="--", lw=1.3, alpha=0.75, label=f"GRPO-50 Greedy ({grpo_v:.1f}%)")
        ax.axhline(zs_v, color="#9CA3AF", linestyle=":", lw=1.3, alpha=0.9, label=f"Zero-Shot Greedy ({zs_v:.1f}%)")

        ax.set_xticks(ks)
        ax.set_xlim(0.85, 4.35)
        ax.set_ylim(*y_lim)
        ax.set_xlabel("Samples per Question (N)")
        ax.set_ylabel(f"{metric_key.upper()} (%)")
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.legend(loc="upper left", fontsize=8.3)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_hotpotqa_vs_musique(
    matched_metrics: dict[str, Any],
    bon_methods: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 3: Matched 200-question breakdown across HotpotQA vs MuSiQue."""
    _configure_plot_style()
    entries = [
        ("Zero-Shot\nGreedy", matched_metrics["zero_shot_greedy"], "#9CA3AF"),
        ("GRPO-50\nGreedy", matched_metrics["grpo_step50_greedy"], "#4B5563"),
        ("Single Sample\n(T=0.7)", bon_methods["single_sample_avg"], "#93C5FD"),
        ("Majority\nVoting @4", bon_methods["majority_voting"], "#F59E0B"),
        ("PRM BoN\n(mean)", bon_methods["prm_bon_mean"], "#2563EB"),
        ("PRM BoN\n(last)", bon_methods["prm_bon_last"], "#059669"),
        ("Oracle\nPass@4", bon_methods["oracle_pass_at_n"], "#D1D5DB"),
    ]
    labels = [e[0] for e in entries]
    x = np.arange(len(entries))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=200)
    for ax, metric_key, title, ylim in [
        (ax1, "em", "(a) Exact Match: HotpotQA vs. MuSiQue (Matched Q=200)", (0, 50)),
        (ax2, "f1", "(b) F1 Score: HotpotQA vs. MuSiQue (Matched Q=200)", (0, 68)),
    ]:
        hp_vals = [e[1]["hotpotqa"][metric_key] * 100 for e in entries]
        mq_vals = [e[1]["musique"][metric_key] * 100 for e in entries]
        b1 = ax.bar(x - width / 2, hp_vals, width=width, color="#2563EB", alpha=0.88, label="HotpotQA (2-hop, Q=100)")
        b2 = ax.bar(x + width / 2, mq_vals, width=width, color="#7C3AED", alpha=0.88, label="MuSiQue (2-4 hop, Q=100)")

        for rect in list(b1) + list(b2):
            h = rect.get_height()
            ax.annotate(f"{h:.1f}", (rect.get_x() + rect.get_width() / 2, h), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.6)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.3)
        ax.set_ylim(*ylim)
        ax.set_ylabel(f"{metric_key.upper()} (%)")
        ax.set_title(title)
        ax.grid(axis="y", linestyle=":", alpha=0.55)
        ax.legend(loc="upper left")

    fig.tight_layout(w_pad=2.3)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_prm_diagnostics(diagnostics: dict[str, Any], out_path: Path) -> None:
    """Figure 4: PRM validation progression across epochs & test-time score separation."""
    _configure_plot_style()
    epochs = [h["epoch"] for h in PRM_VAL_EPOCH_HISTORY]
    aurocs = [h["val_auroc"] for h in PRM_VAL_EPOCH_HISTORY]
    spearmans = [h["val_spearman"] for h in PRM_VAL_EPOCH_HISTORY]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)

    ax1.plot(epochs, aurocs, marker="o", lw=2.3, color="#2563EB", label="Val AUROC (best = 0.619)")
    ax1.plot(epochs, spearmans, marker="s", lw=2.3, color="#059669", label="Val Spearman (best = +0.240)")
    ax1.axhline(0.5, color="#9CA3AF", linestyle="--", lw=1.1, label="Random AUROC (0.50)")
    for ep, auc, sp in zip(epochs, aurocs, spearmans):
        ax1.annotate(f"{auc:.3f}", (ep, auc), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#2563EB", fontweight="bold")
        ax1.annotate(f"{sp:+.3f}", (ep, sp), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#059669", fontweight="bold")
    ax1.set_xticks(epochs)
    ax1.set_xlabel("Training Epoch (T4 float16, dual-LR)")
    ax1.set_ylabel("Validation Metric")
    ax1.set_ylim(-0.18, 0.72)
    ax1.set_title("(a) PRM Validation Convergence (250 MC Trajectories)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="lower right")

    s1 = np.asarray(diagnostics["last_scores_em1"], dtype=np.float64)
    s0 = np.asarray(diagnostics["last_scores_em0"], dtype=np.float64)
    bins = np.linspace(0.0, 1.0, 21)
    ax2.hist(s0, bins=bins, density=True, alpha=0.55, color="#DC2626", edgecolor="white", label=f"EM = 0 (n={len(s0)}, mean={s0.mean():.3f})")
    ax2.hist(s1, bins=bins, density=True, alpha=0.55, color="#059669", edgecolor="white", label=f"EM = 1 (n={len(s1)}, mean={s1.mean():.3f})")
    ax2.axvline(float(s0.mean()), color="#B91C1C", linestyle="--", lw=1.8)
    ax2.axvline(float(s1.mean()), color="#047857", linestyle="--", lw=1.8)

    last_diag = diagnostics["by_aggregation"]["last"]
    ax2.text(
        0.97,
        0.94,
        f"Test AUROC = {last_diag['auroc_vs_em']:.3f}\nSpearman (EM) = +{last_diag['spearman_vs_em']:.3f}\nSpearman (F1) = +{last_diag['spearman_vs_f1']:.3f}",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F9FAFB", "edgecolor": "#D1D5DB"},
    )
    ax2.set_xlabel("PRM Trajectory Score (`last` aggregation)")
    ax2.set_ylabel("Density")
    ax2.set_title("(b) Test-Time PRM Score Separation (800 Rollouts)")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="upper left")

    fig.tight_layout(w_pad=2.5)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_analysis(
    *,
    summaries_dir: str | Path,
    jsonl_dir: str | Path | None,
    out_dir: str | Path,
) -> dict[str, Any]:
    s_dir = Path(summaries_dir)
    o_dir = ensure_dir(out_dir)
    fig_dir = ensure_dir(o_dir / "figures")

    summaries = {
        "retriever_benchmark": read_json(s_dir / "retriever_benchmark_stats.json"),
        "zero_shot_val": read_json(s_dir / "zero_shot_3b_val_summary.json"),
        "zero_shot_test": read_json(s_dir / "zero_shot_3b_test_summary.json"),
        "grpo_train": read_json(s_dir / "grpo_train_run_summary.json"),
        "grpo_step_00050_test": read_json(s_dir / "grpo_3b_step_00050_test_summary.json"),
        "grpo_step_00075_test": read_json(s_dir / "grpo_3b_step_00075_test_summary.json"),
        "grpo_step_00120_test": read_json(s_dir / "grpo_3b_step_00120_test_summary.json"),
        "prm_mc_stats": read_json(s_dir / "prm_mc_dataset_stats.json"),
        "prm_train": read_json(s_dir / "prm_train_run_summary.json"),
        "best_of_4_test": read_json(s_dir / "best_of_4_step_00050_test_summary.json"),
    }

    report: dict[str, Any] = {
        "full_test_n1000": {
            "zero_shot": summaries["zero_shot_test"]["metrics"],
            "grpo_step_00050": summaries["grpo_step_00050_test"]["metrics"],
            "grpo_step_00075": summaries["grpo_step_00075_test"]["metrics"],
            "grpo_step_00120": summaries["grpo_step_00120_test"]["metrics"],
        },
        "retriever_benchmark": summaries["retriever_benchmark"],
        "prm_training": {
            "summary": summaries["prm_train"],
            "mc_stats": summaries["prm_mc_stats"],
            "val_epoch_history": PRM_VAL_EPOCH_HISTORY,
        },
        "stage5_best_of_4_summary": summaries["best_of_4_test"]["methods"],
    }

    plot_grpo_progression(summaries, fig_dir / "fig1_grpo_progression.png")

    if jsonl_dir is not None:
        j_dir = Path(jsonl_dir)
        scored_path = j_dir / "best_of_4_step_00050_test_scored.jsonl"
        zs_path = j_dir / "zero_shot_3b_test.jsonl"
        grpo50_path = j_dir / "grpo_3b_step_00050_test.jsonl"

        scored_records = read_jsonl(scored_path)
        target_qids = [str(r["question_id"]) for r in scored_records]
        zs_eps = read_jsonl(zs_path)
        grpo_eps = read_jsonl(grpo50_path)
        grpo_by_qid = {str(ep.get("question_id") or ep.get("id") or ""): ep for ep in grpo_eps}

        matched_metrics = {
            "num_questions": len(target_qids),
            "zero_shot_greedy": compute_matched_subset_metrics(zs_eps, target_qids),
            "grpo_step50_greedy": compute_matched_subset_metrics(grpo_eps, target_qids),
        }
        scaling_curve = compute_scaling_curve(scored_records, ks=(1, 2, 3, 4))
        prm_diagnostics = compute_prm_test_diagnostics(scored_records)
        case_studies = extract_case_studies(scored_records, grpo_by_qid=grpo_by_qid, max_cases=3)

        report["matched_test_n200"] = matched_metrics
        report["scaling_curve"] = scaling_curve
        report["prm_test_diagnostics"] = {
            k: v for k, v in prm_diagnostics.items() if k not in ("last_scores_em1", "last_scores_em0")
        }
        report["case_studies"] = case_studies

        plot_test_time_scaling(scaling_curve, matched_metrics, fig_dir / "fig2_test_time_scaling.png")
        plot_hotpotqa_vs_musique(
            matched_metrics,
            summaries["best_of_4_test"]["methods"],
            fig_dir / "fig3_hotpotqa_vs_musique.png",
        )
        plot_prm_diagnostics(prm_diagnostics, fig_dir / "fig4_prm_diagnostics.png")

    write_json_atomic(o_dir / "final_report.json", report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze Stage 1-5 artifacts and generate plots.")
    parser.add_argument("--summaries-dir", type=str, default="results/summaries")
    parser.add_argument("--jsonl-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="results")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    report = run_analysis(
        summaries_dir=args.summaries_dir,
        jsonl_dir=args.jsonl_dir,
        out_dir=args.out_dir,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "prm_training"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
