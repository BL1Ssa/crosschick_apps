"""Buat file split training/evaluasi CrossChick v1.0 → dataset/splits/<nama>.json.

Split (CLAUDE.md §8, penjelasan_metode/training_explanation.md):
- lodo_<sumber>  : leave-one-dataset-out — test = 1 sumber utuh, train = 2 sumber lain (3 fold).
- loso_<sampel>  : leave-one-sample-out untuk head waktu — test = 1 sampel MD_CQE (A–E, potongan fisik berbeda),
                   train = semua foto lain (5 fold).
- final          : train = semua foto (model untuk aplikasi; diuji eksternal lewat uji lapangan).
- random_leak    : HANYA pembanding "efek leakage" — split acak per foto 80/20, berstrata sumber × kelas.
Assert: tidak ada image_id di train & test; LODO tidak memuat sumber uji di train; LOSO tidak memuat sampel uji.

    python training/splits.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DATASET_DIR, SPLITS_DIR  # noqa: E402
from data_manifest import TIME_SOURCE, fail, load_records  # noqa: E402

RANDOM_TEST_FRAC = 0.20
SEED = 42


def summarize(recs: list[dict]) -> dict:
    return {
        "n": len(recs),
        "per_source_class": {f"{s}|{c}": n for (s, c), n in
                             sorted(Counter((r["source_key"], r["freshness_class"]) for r in recs).items())},
        "n_time_targets": sum(r["time_mask"] for r in recs),
        "sessions": sorted({r["session_id"] for r in recs}),
    }


def make(name: str, kind: str, desc: str, train: list[dict], test: list[dict]) -> dict:
    tr, te = {r["image_id"] for r in train}, {r["image_id"] for r in test}
    if tr & te:
        fail(f"{name}: {len(tr & te)} image_id ada di train dan test")
    return {"name": name, "kind": kind, "description": desc,
            "train": sorted(tr), "test": sorted(te),
            "train_summary": summarize(train), "test_summary": summarize(test)}


def build(recs: list[dict]) -> list[dict]:
    out = []
    sources = sorted({r["source_key"] for r in recs})
    for src in sources:
        test = [r for r in recs if r["source_key"] == src]
        train = [r for r in recs if r["source_key"] != src]
        assert not any(r["source_key"] == src for r in train)
        out.append(make(f"lodo_{src}", "lodo", f"Leave-one-dataset-out: test = {src} utuh", train, test))

    samples = sorted({r["sample_id"] for r in recs if r["source_key"] == TIME_SOURCE})
    for s in samples:
        test = [r for r in recs if r["source_key"] == TIME_SOURCE and r["sample_id"] == s]
        train = [r for r in recs if not (r["source_key"] == TIME_SOURCE and r["sample_id"] == s)]
        assert not any(r["source_key"] == TIME_SOURCE and r["sample_id"] == s for r in train)
        out.append(make(f"loso_{s}", "loso",
                        f"Leave-one-sample-out head waktu: test = sampel {s} {TIME_SOURCE}", train, test))

    out.append(make("final", "final", "Semua foto untuk model aplikasi (tes eksternal = uji lapangan)", recs, []))

    rng = random.Random(SEED)
    test = []
    for key in sorted({(r["source_key"], r["class_idx"]) for r in recs}):
        stratum = sorted((r for r in recs if (r["source_key"], r["class_idx"]) == key), key=lambda r: r["image_id"])
        test += rng.sample(stratum, round(len(stratum) * RANDOM_TEST_FRAC))
    tid = {r["image_id"] for r in test}
    out.append(make("random_leak", "random",
                    "PEMBANDING SAJA: split acak per foto 80/20 (foto dari sesi/potongan yang sama bisa di "
                    "train & test) untuk mengukur efek leakage", [r for r in recs if r["image_id"] not in tid], test))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", default=str(DATASET_DIR))
    ap.add_argument("--out-dir", default=str(SPLITS_DIR))
    args = ap.parse_args()
    recs = load_records(args.dataset_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for sp in build(recs):
        (out / f"{sp['name']}.json").write_text(json.dumps(sp, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{sp['name']:<22} train {sp['train_summary']['n']:>5} | test {sp['test_summary']['n']:>4} | "
              f"target waktu di train {sp['train_summary']['n_time_targets']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
