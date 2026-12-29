#!/usr/bin/env python3

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DIST_DIR = ROOT / "dist"
DIST_DIR.mkdir(parents=True, exist_ok=True)

RAID_CHAT_MODELS = {
    "gpt4",
    "chatgpt",
    "gpt3",
    "llama-chat",
    "mistral-chat",
    "cohere-chat",
    "mpt-chat",
}

ASCII_PHRASE_RE = re.compile(r"^[a-z][a-z\- ]{2,36}[a-z]$")

DOMAIN_STOPWORDS = {
    "abstract",
    "paper",
    "study",
    "research",
    "results",
    "method",
    "methods",
    "model",
    "models",
    "data",
    "dataset",
    "datasets",
    "system",
    "systems",
    "algorithm",
    "algorithms",
    "network",
    "networks",
    "neural",
    "learning",
    "training",
    "performance",
    "accuracy",
    "analysis",
    "approach",
    "approaches",
    "framework",
    "technique",
    "techniques",
    "problem",
    "problems",
    "solution",
    "solutions",
    "experiment",
    "experiments",
    "experimental",
    "evaluation",
    "proposed",
    "propose",
    "proposes",
    "present",
    "presents",
    "presented",
    "show",
    "shows",
    "shown",
    "demonstrate",
    "demonstrates",
    "demonstrated",
    "using",
    "based",
    "used",
    "use",
    "novel",
    "new",
    "existing",
    "previous",
    "different",
    "various",
    "several",
    "many",
    "multiple",
    "large",
    "small",
    "high",
    "low",
    "better",
    "best",
    "first",
    "second",
    "two",
    "three",
    "image",
    "images",
    "text",
    "language",
    "speech",
    "audio",
    "video",
    "graph",
    "graphs",
    "matrix",
    "vector",
    "feature",
    "features",
    "state",
    "time",
    "space",
    "energy",
    "power",
    "signal",
    "signals",
    "noise",
    "error",
    "errors",
    "loss",
    "cost",
    "rate",
    "speed",
    "scale",
    "size",
    "level",
    "number",
    "value",
    "values",
    "function",
    "functions",
    "process",
    "processing",
    "control",
    "design",
    "structure",
    "architecture",
    "layer",
    "layers",
    "node",
    "nodes",
    "edge",
    "edges",
    "point",
    "points",
    "region",
    "field",
    "fields",
    "domain",
    "domains",
    "task",
    "tasks",
    "application",
    "applications",
    "user",
    "users",
    "human",
    "humans",
    "patient",
    "patients",
    "clinical",
    "medical",
    "health",
    "disease",
    "cancer",
    "cell",
    "cells",
    "gene",
    "genes",
    "protein",
    "proteins",
    "quantum",
    "optical",
    "magnetic",
    "thermal",
    "mechanical",
    "chemical",
    "biological",
    "physical",
    "social",
    "economic",
    "financial",
    "security",
    "privacy",
    "attack",
    "attacks",
    "detection",
    "classification",
    "segmentation",
    "prediction",
    "estimation",
    "optimization",
    "generation",
    "recognition",
    "tracking",
    "clustering",
    "ieee",
    "arxiv",
    "github",
    "https",
    "http",
    "www",
    "com",
    "org",
    "computational",
    "modeling",
    "benchmark",
    "benchmarks",
    "simulation",
    "wireless",
    "sensor",
    "sensors",
    "robot",
    "robots",
    "vehicle",
    "vehicles",
    "cloud",
    "iot",
    "blockchain",
    "cyber",
    "smart",
    "mobile",
}

TOPIC_ARTIFACT_DENYLIST = {
    "computational modeling",
    "several benchmark datasets",
    "benchmark datasets",
    "publicly available datasets",
    "real-world datasets",
    "synthetic datasets",
    "image classification",
    "object detection",
    "natural language",
    "deep learning",
    "machine learning",
    "artificial intelligence",
    "computer vision",
    "reinforcement learning",
    "neural networks",
    "large language",
    "wireless sensor",
    "smart grid",
    "data privacy",
    "patient outcomes",
}


def load_cheat_jsonl(
    path: Path, label: int, source: str, limit: int | None = None
) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if limit and i >= limit:
                break
            obj = json.loads(line)
            text = (obj.get("abstract") or "").strip()
            if len(text) >= 120:
                rows.append(
                    {"text": text, "label": label, "source": source, "model": source}
                )
    return pd.DataFrame(rows)


def load_kobak_style_words(path: Path) -> set[str]:
    df = pd.read_csv(path)
    style = (
        df[df["type"] == "style"]["word"].dropna().astype(str).str.lower().str.strip()
    )
    return {w for w in style if ASCII_PHRASE_RE.match(w) and w not in DOMAIN_STOPWORDS}


def normalize_text(text: str) -> str:
    text = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    text = text.replace("\u2013", "-").replace("\u2014", " - ")
    text = re.sub(r"\s+", " ", text.lower()).strip()
    return text


def clause_ngram_analyzer(text: str) -> list[str]:
    out: list[str] = []
    for clause in re.split(r"[.!?;:,()\[\]{}\"\n]+", text):
        tokens = re.findall(r"[a-z][a-z\-']*[a-z]|[a-z]", clause)
        n = len(tokens)
        for i in range(n):
            out.append(tokens[i])
            if i + 1 < n:
                out.append(f"{tokens[i]} {tokens[i + 1]}")
            if i + 2 < n:
                out.append(f"{tokens[i]} {tokens[i + 1]} {tokens[i + 2]}")
            if i + 3 < n:
                out.append(
                    f"{tokens[i]} {tokens[i + 1]} {tokens[i + 2]} {tokens[i + 3]}"
                )
    return out


def build_datasets():
    raid = pd.read_parquet(DATA_DIR / "raid_abstracts_clean.parquet")
    raid["text"] = raid["generation"].astype(str).str.strip()
    raid = raid[raid["text"].str.len() >= 120].copy()

    raid_human = raid[raid["model"] == "human"].copy()
    raid_human["label"] = 0
    raid_human["source"] = "raid_human"

    raid_ai = raid[raid["model"].isin(RAID_CHAT_MODELS)].copy()
    raid_ai["label"] = 1
    raid_ai["source"] = "raid_ai"

    raid_ai_bal = pd.concat(
        [
            g.sample(n=min(len(g), 1500), random_state=42)
            for _, g in raid_ai.groupby("model")
        ],
        ignore_index=True,
    )

    cheat_human = load_cheat_jsonl(
        RAW_DIR / "ieee-init.jsonl", 0, "cheat_human", limit=None
    )
    cheat_gen = load_cheat_jsonl(
        RAW_DIR / "ieee-chatgpt-generation.jsonl", 1, "cheat_gen", limit=8000
    )
    cheat_polish = load_cheat_jsonl(
        RAW_DIR / "ieee-chatgpt-polish.jsonl", 1, "cheat_polish", limit=8000
    )

    def split_df(df: pd.DataFrame):
        tr, tmp = train_test_split(
            df, test_size=0.4, random_state=42, stratify=df["model"]
        )
        va, te = train_test_split(
            tmp, test_size=0.5, random_state=42, stratify=tmp["model"]
        )
        return tr, va, te

    rh_tr, rh_va, rh_te = split_df(raid_human[["text", "label", "source", "model"]])
    ra_tr, ra_va, ra_te = split_df(raid_ai_bal[["text", "label", "source", "model"]])
    ch_tr, ch_va, ch_te = split_df(cheat_human)
    cg_tr, cg_va, cg_te = split_df(cheat_gen)
    cp_tr, cp_va, cp_te = split_df(cheat_polish)

    train_df = pd.concat([rh_tr, ra_tr, ch_tr, cg_tr, cp_tr], ignore_index=True)
    val_df = pd.concat([rh_va, ra_va, ch_va, cg_va, cp_va], ignore_index=True)
    test_df = pd.concat([rh_te, ra_te, ch_te, cg_te, cp_te], ignore_index=True)

    for d in (train_df, val_df, test_df):
        d["norm"] = d["text"].map(normalize_text)

    return train_df, val_df, test_df


EXACT_SUGGESTIONS: dict[str, str] = {
    "delve": "examine",
    "delves": "examines",
    "delving": "examining",
    "delved": "examined",
    "tapestry": "mix",
    "intricacies": "details",
    "intricate": "complex",
    "underscores": "shows",
    "underscoring": "showing",
    "pivotal": "key",
    "meticulously": "carefully",
    "bolster": "support",
    "bolstering": "supporting",
    "fostering": "enabling",
    "spearheading": "leading",
    "unraveling": "explaining",
    "multifaceted": "varied",
    "commendable": "cut hype",
    "groundbreaking": "state gain",
    "ever-evolving": "changing",
    "testament": "evidence",
    "realm of": "area of",
    "shed light on": "explain",
    "sheds light on": "explains",
    "pave the way for": "enable",
    "paves the way for": "enables",
    "paving the way for": "enabling",
    "in the ever-evolving": "in changing",
    "plays a pivotal role": "is key",
    "play a pivotal role": "are key",
    "plays a crucial role": "is key",
    "play a crucial role": "are key",
    "it is worth noting that": "cut filler",
    "a nuanced understanding": "detail",
    "bridge the gap between": "connect",
    "bridging the gap between": "connecting",
    "important implications": "state effect",
    "significant implications": "state effect",
    "provides valuable insights": "shows",
    "providing insights": "showing",
    "potential to revolutionize": "state impact",
    "potential to significantly improve": "quantify",
    "a significant advancement": "quantify gain",
    "provides a comprehensive overview": "summarizes",
    "more accurate and efficient": "cite metrics",
    "proposed approach utilizes": "uses",
    "proposed method leverages": "uses",
}


def assign_suggestion(phrase: str) -> str:
    if phrase in EXACT_SUGGESTIONS:
        return EXACT_SUGGESTIONS[phrase]
    if any(
        k in phrase for k in ("implication", "impact", "revolutionize", "transform")
    ):
        return "state effect"
    if any(k in phrase for k in ("insight", "shed light", "elucidat", "unravel")):
        return "explain"
    if any(
        k in phrase
        for k in (
            "utilize",
            "utilizes",
            "utilizing",
            "leverage",
            "leverages",
            "leveraging",
            "employ",
        )
    ):
        return "use"
    if any(
        k in phrase
        for k in (
            "overall",
            "in conclusion",
            "in summary",
            "worth noting",
            "furthermore",
            "moreover",
        )
    ):
        return "cut filler"
    if any(
        k in phrase
        for k in ("highlight", "underscore", "emphasize", "demonstrate", "showcase")
    ):
        return "shows"
    if any(
        k in phrase
        for k in (
            "advancement",
            "improvement",
            "outperform",
            "superior",
            "accurate",
            "efficient",
            "promising",
        )
    ):
        return "quantify"
    if any(
        k in phrase
        for k in ("contribution", "contributes", "contribute", "valuable tool")
    ):
        return "be specific"
    if any(
        k in phrase for k in ("comprehensive", "overview", "holistic", "exhaustive")
    ):
        return "summarize"
    if any(
        k in phrase
        for k in ("pave", "foster", "bolster", "facilitate", "possibilities")
    ):
        return "enable"
    if any(
        k in phrase
        for k in ("crucial", "pivotal", "vital", "paramount", "indispensable")
    ):
        return "key"
    if any(
        k in phrase
        for k in ("various fields", "wide range", "numerous applications", "diverse")
    ):
        return "name fields"
    if any(k in phrase for k in ("delve", "explore", "investigates", "examines")):
        return "examine"
    if any(
        k in phrase for k in ("method involves", "approach involves", "method combines")
    ):
        return "describe steps"
    return "rephrase"


def is_valid_phrase(p: str) -> bool:
    if p in TOPIC_ARTIFACT_DENYLIST:
        return False
    if not ASCII_PHRASE_RE.match(p):
        return False
    if "  " in p or p.startswith("-") or p.endswith("-"):
        return False
    words = p.split()
    if len(words) == 1:
        if len(p) < 5 or p in DOMAIN_STOPWORDS:
            return False
    if len(words) > 4:
        return False
    if any(len(w) == 1 and w not in {"a"} for w in words):
        return False
    stop_only = {
        "in",
        "the",
        "of",
        "to",
        "and",
        "a",
        "for",
        "on",
        "with",
        "that",
        "this",
        "is",
        "are",
        "as",
        "by",
        "from",
        "at",
        "an",
        "be",
        "or",
        "it",
        "we",
        "our",
    }
    if all(w in stop_only for w in words):
        return False
    if (
        words[-1]
        in {
            "the",
            "a",
            "an",
            "of",
            "in",
            "to",
            "for",
            "with",
            "on",
            "by",
            "at",
            "this",
            "that",
            "these",
            "those",
            "and",
            "or",
            "as",
            "is",
            "are",
            "its",
            "their",
            "our",
            "more",
            "most",
            "very",
            "such",
            "also",
            "significant",
            "valuable",
            "promising",
            "comprehensive",
            "crucial",
            "various",
            "different",
            "existing",
            "proposed",
            "new",
        }
        and len(words) > 1
    ):
        return False
    if (
        words[0]
        in {
            "it",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "that",
            "which",
            "who",
            "and",
            "or",
            "but",
            "of",
            "to",
            "for",
            "by",
            "with",
            "up",
            "into",
            "onto",
            "from",
            "at",
            "as",
            "than",
            "show",
            "shows",
        }
        and len(words) > 1
    ):
        return False
    return "'" not in p


def eval_matrix(
    X_mat, col_indices: list[int], df: pd.DataFrame, min_hits: int = 1
) -> dict:
    if not col_indices:
        return {
            "n_phrases": 0,
            "overall_tpr": 0.0,
            "overall_fpr": 0.0,
            "by_source": {},
            "raid_by_model": {},
        }
    hits = np.asarray(X_mat[:, col_indices].sum(axis=1)).ravel()
    y = df["label"].values
    human_mask = y == 0
    ai_mask = y == 1
    fpr = float((hits[human_mask] >= min_hits).mean())
    tpr = float((hits[ai_mask] >= min_hits).mean())

    by_source = {}
    for src, grp in df.groupby("source"):
        pos = df.index.get_indexer(grp.index.values)
        by_source[src] = round(float((hits[pos] >= min_hits).mean()), 4)

    by_model = {}
    for mod, grp in df[df["source"] == "raid_ai"].groupby("model"):
        pos = df.index.get_indexer(grp.index.values)
        by_model[mod] = round(float((hits[pos] >= min_hits).mean()), 4)

    return {
        "n_phrases": len(col_indices),
        "min_hits": min_hits,
        "overall_tpr": round(tpr, 4),
        "overall_fpr": round(fpr, 4),
        "by_source": by_source,
        "raid_by_model": by_model,
    }


def main():
    print("Loading datasets...")
    train_df, val_df, test_df = build_datasets()
    kobak_words = load_kobak_style_words(RAW_DIR / "kobak_excess_words.csv")
    print(
        f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)} | Kobak style words: {len(kobak_words)}"
    )

    vec = CountVectorizer(
        analyzer=clause_ngram_analyzer,
        min_df=12,
        max_df=0.40,
        binary=True,
    )
    X_tr = vec.fit_transform(train_df["norm"])
    y_tr = train_df["label"].values
    vocab = np.array(vec.get_feature_names_out())

    human_mask = y_tr == 0
    ai_mask = y_tr == 1
    n_h = int(human_mask.sum())
    n_a = int(ai_mask.sum())

    h_counts = np.asarray(X_tr[human_mask].sum(axis=0)).ravel()
    a_counts = np.asarray(X_tr[ai_mask].sum(axis=0)).ravel()
    h_df = h_counts / n_h
    a_df = a_counts / n_a

    raid_ai_mask = (train_df["source"] == "raid_ai").values
    cheat_gen_mask = (train_df["source"] == "cheat_gen").values
    cheat_pol_mask = (train_df["source"] == "cheat_polish").values
    ra_counts = np.asarray(X_tr[raid_ai_mask].sum(axis=0)).ravel()
    cg_counts = np.asarray(X_tr[cheat_gen_mask].sum(axis=0)).ravel()
    cp_counts = np.asarray(X_tr[cheat_pol_mask].sum(axis=0)).ravel()

    alpha = 1.0
    p_a = (a_counts + alpha) / (n_a + 2 * alpha)
    p_h = (h_counts + alpha) / (n_h + 2 * alpha)
    log_odds = np.log(p_a / (1 - p_a)) - np.log(p_h / (1 - p_h))
    var = 1.0 / (a_counts + alpha) + 1.0 / (h_counts + alpha)
    z_score = log_odds / np.sqrt(var)

    nb = MultinomialNB(alpha=0.5)
    nb.fit(X_tr, y_tr)
    nb_llr = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]

    tfidf = TfidfVectorizer(
        vocabulary=vec.vocabulary_, analyzer=clause_ngram_analyzer, sublinear_tf=True
    )
    X_tr_tfidf = tfidf.fit_transform(train_df["norm"])
    l1 = LogisticRegression(
        l1_ratio=1.0,
        solver="liblinear",
        C=4.0,
        class_weight={0: 3.0, 1: 1.0},
        max_iter=300,
        random_state=42,
    )
    l1.fit(X_tr_tfidf, y_tr)
    l1_coef = l1.coef_.ravel()

    X_va = vec.transform(val_df["norm"]).tocsc()
    X_te = vec.transform(test_df["norm"]).tocsc()

    valid_mask = np.array([is_valid_phrase(p) for p in vocab])
    lift = (a_df + 1e-6) / (h_df + 1e-5)
    in_kobak = np.array([p in kobak_words for p in vocab])
    cross_corpus = (
        (ra_counts >= 3).astype(int)
        + (cg_counts >= 3).astype(int)
        + (cp_counts >= 3).astype(int)
    ) >= 2

    cand_idx = np.where(
        valid_mask
        & (a_counts >= 12)
        & (h_df <= 0.0012)
        & (lift >= 10.0)
        & (cross_corpus | in_kobak)
    )[0]
    print(f"Filtered high-precision candidates: {len(cand_idx)}")

    comparisons = {}
    for name, scores in [
        ("log_odds_z", z_score),
        ("naive_bayes_llr", nb_llr),
        ("l1_logreg", l1_coef),
    ]:
        top_idx = [
            int(i)
            for i in cand_idx[np.argsort(scores[cand_idx])[::-1][:300]]
            if scores[i] > 0
        ]
        comparisons[name] = eval_matrix(X_va, top_idx, val_df, min_hits=1)
        print(
            f"[VAL {name}] n={len(top_idx)} TPR={comparisons[name]['overall_tpr']:.4f} FPR={comparisons[name]['overall_fpr']:.4f}"
        )

    X_tr_csc = X_tr.tocsc()
    y_va = val_df["label"].values
    va_h_mask = y_va == 0
    va_a_mask = y_va == 1

    va_h_counts = np.asarray(X_va[va_h_mask].sum(axis=0)).ravel()
    va_a_counts = np.asarray(X_va[va_a_mask].sum(axis=0)).ravel()

    strict_cands = []
    for idx in cand_idx:
        if va_h_counts[idx] == 0 and va_a_counts[idx] >= 4:
            strict_cands.append(idx)
    print(f"Strict val-verified candidates: {len(strict_cands)}")

    tr_ai_covered = np.zeros(len(train_df), dtype=bool)
    tr_h_flagged = np.zeros(len(train_df), dtype=bool)
    max_tr_h_flags = int(0.010 * n_h)

    cand_ai_docs = {}
    cand_h_docs = {}
    for idx in strict_cands:
        col = X_tr_csc.getcol(idx).indices
        cand_ai_docs[idx] = col[ai_mask[col]]
        cand_h_docs[idx] = col[human_mask[col]]

    selected = []
    selected_indices: list[int] = []
    selected_phrases: list[str] = []
    remaining = set(strict_cands)

    MAX_PHRASES = 375
    while len(selected) < MAX_PHRASES and remaining:
        best_idx = None
        best_score = -1.0
        best_gain = 0
        best_fp_add = 0

        for idx in list(remaining):
            ai_docs = cand_ai_docs[idx]
            gain = int((~tr_ai_covered[ai_docs]).sum())
            if gain < 3:
                remaining.discard(idx)
                continue
            h_docs = cand_h_docs[idx]
            fp_add = int((~tr_h_flagged[h_docs]).sum())
            if tr_h_flagged.sum() + fp_add > max_tr_h_flags:
                continue

            kobak_bonus = 1.35 if in_kobak[idx] else 1.0
            cross_bonus = (
                1.25
                if (ra_counts[idx] >= 4 and (cg_counts[idx] + cp_counts[idx]) >= 4)
                else 1.0
            )
            score = (gain * kobak_bonus * cross_bonus) / (fp_add * 10.0 + 1.0)
            if score > best_score:
                best_score = score
                best_idx = idx
                best_gain = gain
                best_fp_add = fp_add

        if best_idx is None:
            break

        p = str(vocab[best_idx])
        padded = f" {p} "
        if any(f" {sp} " in padded for sp in selected_phrases):
            remaining.discard(best_idx)
            continue

        remaining.discard(best_idx)
        tr_ai_covered[cand_ai_docs[best_idx]] = True
        tr_h_flagged[cand_h_docs[best_idx]] = True

        tier = (
            1
            if (
                h_counts[best_idx] == 0
                or (in_kobak[best_idx] and lift[best_idx] >= 30.0)
            )
            else 2
        )
        selected.append(
            {
                "phrase": p,
                "tier": tier,
                "suggestion": assign_suggestion(p),
                "ai_count": int(a_counts[best_idx]),
                "human_count": int(h_counts[best_idx]),
                "lift": round(float(lift[best_idx]), 2),
                "log_odds_z": round(float(z_score[best_idx]), 2),
                "l1_coef": round(float(l1_coef[best_idx]), 3),
                "in_kobak": bool(in_kobak[best_idx]),
                "marginal_gain": best_gain,
                "marginal_fp": best_fp_add,
            }
        )
        selected_indices.append(int(best_idx))
        selected_phrases.append(p)

    print("\n--- Pareto Curve on TEST (by K phrases) ---")
    for k in [100, 150, 200, 250, 300, 350, len(selected_indices)]:
        if k <= len(selected_indices):
            r = eval_matrix(X_te, selected_indices[:k], test_df, min_hits=1)
            print(
                f"  K={k:>3}: TEST TPR={r['overall_tpr']:.4f} | TEST FPR={r['overall_fpr']:.4f} | raid_ai={r['by_source'].get('raid_ai')} cheat_gen={r['by_source'].get('cheat_gen')} cheat_pol={r['by_source'].get('cheat_polish')}"
            )

    print(
        f"\nSelected {len(selected)} phrases (Tier 1: {sum(1 for x in selected if x['tier'] == 1)}, Tier 2: {sum(1 for x in selected if x['tier'] == 2)})"
    )

    val_res = eval_matrix(X_va, selected_indices, val_df, min_hits=1)
    test_res_1 = eval_matrix(X_te, selected_indices, test_df, min_hits=1)
    test_res_2 = eval_matrix(X_te, selected_indices, test_df, min_hits=2)

    print("\n=== HELD-OUT TEST RESULTS (Greedy Submodular) ===")
    print(
        f"1+ flag: TPR={test_res_1['overall_tpr']:.4f}, FPR={test_res_1['overall_fpr']:.4f}"
    )
    print("  By source:", test_res_1["by_source"])
    print("  RAID by model:", test_res_1["raid_by_model"])
    print(
        f"2+ flags: TPR={test_res_2['overall_tpr']:.4f}, FPR={test_res_2['overall_fpr']:.4f}"
    )
    print("  By source:", test_res_2["by_source"])

    from itertools import product

    templates = [
        (
            ["study", "paper", "work", "research", "article"],
            ["highlights", "underscores", "reveals", "emphasizes", "showcases"],
            [
                "the importance",
                "the significance",
                "the potential",
                "the effectiveness",
            ],
        ),
        (
            [
                "provide",
                "provides",
                "providing",
                "offer",
                "offers",
                "offering",
                "yield",
                "yields",
            ],
            ["valuable", "crucial", "deeper", "meaningful", "actionable"],
            ["insights"],
        ),
        (
            ["play", "plays", "playing"],
            ["a pivotal", "a crucial", "a vital", "a central"],
            ["role"],
        ),
        (["pave", "paves", "paving"], ["the way for"]),
        (["shed", "sheds", "shedding"], ["light on"]),
        (["bridge", "bridges", "bridging"], ["the gap between"]),
        (
            ["potential to"],
            ["revolutionize", "transform", "significantly improve", "greatly enhance"],
        ),
        (
            [
                "proposed method",
                "proposed approach",
                "proposed framework",
                "our method",
                "our approach",
                "our framework",
            ],
            ["leverages", "utilizes", "harnesses"],
        ),
        (
            ["presents", "provides", "offers"],
            ["a comprehensive"],
            ["overview", "review", "evaluation", "framework", "study"],
        ),
        (["delve", "delves", "delving", "delved"], ["into"]),
        (
            ["contributes", "contribute", "contributing"],
            ["to the advancement", "to the field", "to the development", "to a deeper"],
        ),
        (
            ["open", "opens", "opening"],
            ["up new"],
            ["possibilities", "avenues", "opportunities"],
        ),
        (
            ["in the"],
            ["ever-evolving", "rapidly evolving"],
            ["landscape", "field", "realm", "era"],
        ),
        (["overall this"], ["study", "paper", "work", "research"]),
        (["important", "significant", "profound", "far-reaching"], ["implications"]),
    ]

    all_human_texts = pd.concat(
        [
            train_df[train_df["label"] == 0]["norm"],
            val_df[val_df["label"] == 0]["norm"],
        ],
        ignore_index=True,
    )
    all_ai_texts = pd.concat(
        [
            train_df[train_df["label"] == 1]["norm"],
            val_df[val_df["label"] == 1]["norm"],
        ],
        ignore_index=True,
    )

    existing_set = set(selected_phrases)
    template_cands = []
    for slots in templates:
        for combo in product(*slots):
            phrase = " ".join(combo)
            if phrase in existing_set:
                continue
            if any(f" {sp} " in f" {phrase} " for sp in selected_phrases):
                continue
            template_cands.append(phrase)

    added_templates = 0
    if template_cands:
        t_vec = CountVectorizer(
            analyzer=clause_ngram_analyzer, vocabulary=template_cands, binary=True
        )
        Xt_h = np.asarray(t_vec.transform(all_human_texts).sum(axis=0)).ravel()
        Xt_a = np.asarray(t_vec.transform(all_ai_texts).sum(axis=0)).ravel()
        for i, phrase in enumerate(template_cands):
            if Xt_h[i] == 0 and Xt_a[i] >= 2:
                selected.append(
                    {
                        "phrase": phrase,
                        "tier": 1,
                        "suggestion": assign_suggestion(phrase),
                        "ai_count": int(Xt_a[i]),
                        "human_count": 0,
                        "lift": 999.0,
                        "log_odds_z": 0.0,
                        "l1_coef": 0.0,
                        "in_kobak": False,
                        "marginal_gain": 0,
                        "marginal_fp": 0,
                    }
                )
                selected_phrases.append(phrase)
                existing_set.add(phrase)
                added_templates += 1
    print(f"Added {added_templates} zero-FP expanded template phrases")

    curated_kobak_modern = [
        "delve",
        "delves",
        "delving",
        "delved",
        "tapestry",
        "intricacies",
        "underscores",
        "underscoring",
        "pivotal",
        "meticulously",
        "bolster",
        "bolstering",
        "fostering",
        "spearheading",
        "unraveling",
        "multifaceted",
        "commendable",
        "groundbreaking",
        "ever-evolving",
        "testament",
        "realm of",
        "a nuanced understanding",
    ]
    max_modern_h = 2
    added_modern = 0
    for phrase in curated_kobak_modern:
        if phrase in existing_set:
            continue
        if any(f" {sp} " in f" {phrase} " for sp in selected_phrases):
            continue
        pat = re.compile(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])")
        h_hits = sum(1 for t in all_human_texts if pat.search(t))
        if h_hits <= max_modern_h:
            selected.append(
                {
                    "phrase": phrase,
                    "tier": 1 if h_hits == 0 else 2,
                    "suggestion": assign_suggestion(phrase),
                    "ai_count": 0,
                    "human_count": int(h_hits),
                    "lift": 999.0,
                    "log_odds_z": 0.0,
                    "l1_coef": 0.0,
                    "in_kobak": True,
                    "marginal_gain": 0,
                    "marginal_fp": 0,
                }
            )
            selected_phrases.append(phrase)
            existing_set.add(phrase)
            added_modern += 1
    print(
        f"Added {added_modern} verified Kobak/modern academic excess indicators (<=2 human hits in 13.7k)"
    )

    SOFT_WORD_CANDIDATES: dict[str, str] = {
        "utilize": "use",
        "utilizes": "uses",
        "utilizing": "using",
        "utilized": "used",
        "leverage": "use",
        "leverages": "uses",
        "leveraging": "using",
        "leveraged": "used",
        "facilitate": "enable",
        "facilitates": "enables",
        "facilitating": "enabling",
        "enhance": "improve",
        "enhances": "improves",
        "enhancing": "improving",
        "enhanced": "improved",
        "foster": "enable",
        "fosters": "enables",
        "underscore": "show",
        "underscored": "showed",
        "bolstered": "supported",
        "streamline": "simplify",
        "streamlines": "simplifies",
        "streamlining": "simplifying",
        "harness": "use",
        "harnesses": "uses",
        "harnessing": "using",
        "elucidate": "explain",
        "elucidates": "explains",
        "elucidating": "explaining",
        "crucial": "key",
        "vital": "key",
        "paramount": "key",
        "comprehensive": "full",
        "intricate": "complex",
        "nuanced": "subtle",
        "robust": "strong",
        "seamless": "smooth",
        "seamlessly": "smoothly",
        "noteworthy": "notable",
        "remarkable": "strong",
        "notably": "cut filler",
        "furthermore": "also",
        "moreover": "also",
        "additionally": "also",
        "subsequently": "then",
        "consequently": "thus",
        "ultimately": "cut filler",
        "endeavor": "effort",
        "paradigm": "model",
        "holistic": "broad",
        "transformative": "major",
        "innovative": "new",
        "promising": "quantify",
        "significant": "quantify",
        "significantly": "quantify",
        "effectively": "cut filler",
        "efficiently": "quantify",
        "valuable": "useful",
        "insights": "findings",
        "implications": "effects",
        "showcasing": "showing",
        "demonstrating": "showing",
        "highlighting": "showing",
        "landscape": "field",
        "realm": "area",
        "synergy": "fit",
    }

    word_vec = CountVectorizer(
        token_pattern=r"\b[a-z]+\b",
        vocabulary=list(SOFT_WORD_CANDIDATES.keys()),
        binary=True,
    )
    Xw_tr = word_vec.transform(train_df["norm"]).toarray()
    Xw_va = word_vec.transform(val_df["norm"]).toarray()
    Xw_te = word_vec.transform(test_df["norm"]).toarray()
    w_names = list(SOFT_WORD_CANDIDATES.keys())

    w_h_rate = Xw_tr[human_mask].mean(axis=0)
    w_a_rate = Xw_tr[ai_mask].mean(axis=0)
    w_p_rate = Xw_tr[cheat_pol_mask].mean(axis=0)
    w_lift = (w_a_rate + 1e-4) / (w_h_rate + 1e-4)

    va_h_mask_s = val_df["label"].values == 0
    va_a_mask_s = val_df["label"].values == 1

    chosen_w_idx: list[int] = []
    eligible_w = [
        i
        for i, w in enumerate(w_names)
        if w not in existing_set and w_lift[i] >= 2.2 and w_h_rate[i] <= 0.04
    ]
    eligible_w.sort(key=lambda i: w_lift[i] * (w_a_rate[i] + w_p_rate[i]), reverse=True)
    for i in eligible_w:
        trial = chosen_w_idx + [i]
        va_pair_fpr = float((Xw_va[va_h_mask_s][:, trial].sum(axis=1) >= 2).mean())
        if va_pair_fpr <= 0.012:
            chosen_w_idx.append(i)
        if len(chosen_w_idx) >= 42:
            break

    soft_words = [
        {
            "word": w_names[i],
            "suggestion": SOFT_WORD_CANDIDATES[w_names[i]],
            "ai_rate": round(float(w_a_rate[i]), 4),
            "polish_rate": round(float(w_p_rate[i]), 4),
            "human_rate": round(float(w_h_rate[i]), 4),
            "lift": round(float(w_lift[i]), 2),
        }
        for i in chosen_w_idx
    ]
    te_h_mask = test_df["label"].values == 0
    te_a_mask = test_df["label"].values == 1
    te_pair_fpr = (
        float((Xw_te[te_h_mask][:, chosen_w_idx].sum(axis=1) >= 2).mean())
        if chosen_w_idx
        else 0.0
    )
    te_pair_tpr = (
        float((Xw_te[te_a_mask][:, chosen_w_idx].sum(axis=1) >= 2).mean())
        if chosen_w_idx
        else 0.0
    )
    te_pol_mask = (test_df["source"] == "cheat_polish").values
    te_pair_pol = (
        float((Xw_te[te_pol_mask][:, chosen_w_idx].sum(axis=1) >= 2).mean())
        if chosen_w_idx
        else 0.0
    )
    print(
        f"Selected {len(soft_words)} soft-pair words: TEST pair-only TPR={te_pair_tpr:.2%}, polish TPR={te_pair_pol:.2%}, human FPR={te_pair_fpr:.2%}"
    )

    with open(DIST_DIR / "soft_words.json", "w", encoding="utf-8") as fh:
        json.dump(soft_words, fh, indent=2)

    with open(DIST_DIR / "phrases.json", "w", encoding="utf-8") as fh:
        json.dump(selected, fh, indent=2)

    report = {
        "datasets": {
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "sources": train_df["source"].value_counts().to_dict(),
        },
        "method_comparison_val": comparisons,
        "selected_greedy_val": val_res,
        "selected_greedy_test_1hit": test_res_1,
        "selected_greedy_test_2hit": test_res_2,
        "top_30_phrases": selected[:30],
    }
    with open(DIST_DIR / "benchmark_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print("\nTop 25 selected phrases:")
    for item in selected[:25]:
        print(
            f"  [T{item['tier']}] {item['phrase']:<32} ai={item['ai_count']:>4} hum={item['human_count']:>2} lift={item['lift']:>6.1f} kobak={item['in_kobak']}"
        )


if __name__ == "__main__":
    main()
