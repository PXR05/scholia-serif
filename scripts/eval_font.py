#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from train_phrases import build_datasets

DIST_DIR = ROOT / "dist"
FONT_PATH = DIST_DIR / "ScholiaSerif.ttf"


def shape_batch(texts: list[str]) -> tuple[list[int], list[int], float]:
    cleaned = [t.replace("\r", " ").replace("\n", " ") for t in texts]
    payload = "\n".join(cleaned) + "\n"

    t0 = time.perf_counter()
    proc = subprocess.run(
        ["hb-shape", "--no-positions", "--no-clusters", str(FONT_PATH)],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    elapsed = time.perf_counter() - t0

    t1_spans_list: list[int] = []
    t2_spans_list: list[int] = []

    for line in proc.stdout.splitlines():
        line = line.strip()
        if not (line.startswith("[") and line.endswith("]")):
            t1_spans_list.append(0)
            t2_spans_list.append(0)
            continue
        glyphs = line[1:-1].split("|") if len(line) > 2 else []
        t1_spans = 0
        t2_spans = 0
        prev = 0
        for g in glyphs:
            if g.endswith(".t1"):
                cur = 1
            elif g.endswith(".t2"):
                cur = 2
            else:
                cur = 0
            if cur == 1 and prev != 1:
                t1_spans += 1
            elif cur == 2 and prev != 2:
                t2_spans += 1
            prev = cur
        t1_spans_list.append(t1_spans)
        t2_spans_list.append(t2_spans)

    return t1_spans_list, t2_spans_list, elapsed


def main():
    if not FONT_PATH.exists():
        raise FileNotFoundError(
            f"Font not found: {FONT_PATH}. Run scripts/build_font.py first."
        )

    _, _, test_df = build_datasets()
    print(
        f"Running real HarfBuzz (hb-shape) on {len(test_df)} held-out test abstracts..."
    )

    all_t1, all_t2 = [], []
    total_sec = 0.0
    texts = test_df["text"].tolist()
    batch_size = 1000
    for start in range(0, len(texts), batch_size):
        t1, t2, sec = shape_batch(texts[start : start + batch_size])
        all_t1.extend(t1)
        all_t2.extend(t2)
        total_sec += sec

    t1_arr = np.array(all_t1, dtype=np.int32)
    t2_arr = np.array(all_t2, dtype=np.int32)
    tot_arr = t1_arr + t2_arr

    y = test_df["label"].values
    human_mask = y == 0
    ai_mask = y == 1

    def summarize(arr: np.ndarray, min_hits: int) -> dict:
        by_src = {}
        for src, grp in test_df.groupby("source"):
            pos = test_df.index.get_indexer(grp.index.values)
            by_src[src] = round(float((arr[pos] >= min_hits).mean()), 4)
        by_mod = {}
        for mod, grp in test_df[test_df["source"] == "raid_ai"].groupby("model"):
            pos = test_df.index.get_indexer(grp.index.values)
            by_mod[mod] = round(float((arr[pos] >= min_hits).mean()), 4)
        gen_mask = test_df["source"].isin(["raid_ai", "cheat_gen"]).values
        return {
            "overall_tpr": round(float((arr[ai_mask] >= min_hits).mean()), 4),
            "ai_generated_tpr": round(float((arr[gen_mask] >= min_hits).mean()), 4),
            "overall_fpr": round(float((arr[human_mask] >= min_hits).mean()), 4),
            "by_source": by_src,
            "raid_by_model": by_mod,
        }

    res_1 = summarize(tot_arr, 1)
    res_2 = summarize(tot_arr, 2)
    res_t1_only = summarize(t1_arr, 1)

    total_words = sum(len(t.split()) for t in texts)
    ms_per_abstract = (total_sec / len(texts)) * 1000.0
    words_per_sec = total_words / total_sec

    print(f"\n=== REAL HARFBUZZ EVALUATION ({len(test_df)} held-out abstracts) ===")
    print(
        f"Shaping speed: {ms_per_abstract:.3f} ms/abstract ({words_per_sec:,.0f} words/sec)"
    )
    print(
        f"1+ flag (T1+T2): AI-Generated TPR={res_1['ai_generated_tpr']:.2%} | All-AI TPR={res_1['overall_tpr']:.2%} | Human FPR={res_1['overall_fpr']:.2%}"
    )
    print(f"  By source:     {res_1['by_source']}")
    print(f"  RAID by model: {res_1['raid_by_model']}")
    print(
        f"1+ flag (T1 red only): AI-Generated TPR={res_t1_only['ai_generated_tpr']:.2%} | Human FPR={res_t1_only['overall_fpr']:.2%}"
    )
    print(
        f"2+ flags (T1+T2): AI-Generated TPR={res_2['ai_generated_tpr']:.2%} | All-AI TPR={res_2['overall_tpr']:.2%} | Human FPR={res_2['overall_fpr']:.2%}"
    )

    report_path = DIST_DIR / "benchmark_report.json"
    report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.exists()
        else {}
    )
    report["harfbuzz_verified"] = {
        "n_test_abstracts": len(test_df),
        "ttf_bytes": FONT_PATH.stat().st_size,
        "woff2_bytes": (DIST_DIR / "ScholiaSerif.woff2").stat().st_size,
        "ms_per_abstract": round(ms_per_abstract, 3),
        "words_per_sec": round(words_per_sec),
        "min_1_flag_all": res_1,
        "min_1_flag_tier1_only": res_t1_only,
        "min_2_flags_all": res_2,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Updated {report_path}")


if __name__ == "__main__":
    main()
