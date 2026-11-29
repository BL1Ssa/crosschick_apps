"""Evaluasi model CrossChick v1.0 (Keras run atau .tflite) pada split manifest.

Metrik (CLAUDE.md §8):
- Kelas  : accuracy, balanced accuracy, precision/recall/F1 per kelas & macro, confusion matrix,
           false-fresh rate (tidak_segar → diprediksi segar; metrik keselamatan utama), ECE (15 bin).
- Waktu  : (hanya foto bertarget waktu) MAE & RMSE jam, Spearman per sampel, MAE persen, % dalam ±5/±8 poin,
           kesesuaian head (t̂ > onset_h ⇔ prediksi tidak_segar).
Mode gambar: roi | full | bg_only (lihat data_manifest.py).

    python training/evaluate.py --run-dir training/runs/E1_lodo/lodo_MD_CBR_2026 --split lodo_MD_CBR_2026
    python training/evaluate.py --tflite training/runs/final/final/export/freshness_mnv4s_r224_fp16.tflite \
        --split lodo_MD_CBR_2026 --modes roi,full
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from config import CLASS_NAMES, DATASET_DIR, ONSET_H, OUTPUT_CLASS, OUTPUT_TIME, SPLITS_DIR  # noqa: E402

ECE_BINS = 15


# =================================================================================================
# Split & prediksi
# =================================================================================================
def load_split(name_or_path: str) -> dict:
    p = Path(name_or_path)
    if not p.suffix:
        p = SPLITS_DIR / f"{name_or_path}.json"
    if not p.exists():
        raise SystemExit(f"GAGAL: file split tidak ditemukan: {p} (jalankan training/splits.py)")
    return json.loads(p.read_text(encoding="utf-8"))


def select(recs: list[dict], ids: list[str]) -> list[dict]:
    idx = {r["image_id"]: r for r in recs}
    missing = [i for i in ids if i not in idx]
    if missing:
        raise SystemExit(f"GAGAL: {len(missing)} image_id split tidak ada di manifest (mis. {missing[0]})")
    return [idx[i] for i in ids]


def predict_keras(model, recs: list[dict], mode: str, batch_size: int = 64):
    import data_manifest as dm
    ds = dm.make_dataset(recs, mode=mode, batch_size=batch_size).map(lambda x, y, w: x)
    out = model.predict(ds, verbose=0)
    return np.asarray(out[OUTPUT_CLASS], np.float64), np.asarray(out[OUTPUT_TIME], np.float64).reshape(-1)


def predict_tflite(tflite_path: str, recs: list[dict], mode: str):
    import data_manifest as dm
    from export_tflite import tflite_predict
    images = dm.eval_images(recs, mode)
    out = tflite_predict(Path(tflite_path).read_bytes(), images)
    return out[OUTPUT_CLASS].astype(np.float64), out[OUTPUT_TIME].reshape(-1).astype(np.float64)


# =================================================================================================
# Metrik
# =================================================================================================
def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, bins: int = ECE_BINS) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if sel.any():
            ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(ece)


def classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
    y_pred = probs.argmax(1)
    labels = list(range(len(CLASS_NAMES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    spoiled = CLASS_NAMES.index("tidak_segar")
    fresh = CLASS_NAMES.index("segar")
    n_spoiled = cm[spoiled].sum()
    n_fresh = cm[fresh].sum()
    has_both = len(set(y_true.tolist())) > 1
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_pred == y_true).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if has_both else None,
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()), "macro_f1": float(f.mean()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(CLASS_NAMES)},
        "confusion_matrix": cm.tolist(),  # baris = label benar, kolom = prediksi (urutan CLASS_NAMES)
        "false_fresh_rate": float(cm[spoiled, fresh] / n_spoiled) if n_spoiled else None,
        "false_spoiled_rate": float(cm[fresh, spoiled] / n_fresh) if n_fresh else None,
        "ece": expected_calibration_error(probs.max(1), (y_pred == y_true).astype(np.float64)),
        "mean_confidence": float(probs.max(1).mean()),
    }


def pct_from_hours(t: np.ndarray, onset: float = ONSET_H) -> np.ndarray:
    """Persentase kesegaran = 100·clip(1 − t/onset_h, 0, 1) — rumus FreshnessScorer (CLAUDE.md §7.6)."""
    return 100.0 * np.clip(1.0 - t / onset, 0.0, 1.0)


def time_metrics(recs: list[dict], t_hat: np.ndarray, y_pred: np.ndarray) -> dict | None:
    from scipy.stats import spearmanr
    m = np.array([r["time_mask"] == 1 for r in recs])
    if not m.any():
        return None
    t_true = np.array([r["storage_h"] for r in recs])[m]
    th = t_hat[m]
    err = th - t_true
    pct_err = pct_from_hours(th) - pct_from_hours(t_true)
    rem_true = np.maximum(0.0, ONSET_H - t_true)
    rem_hat = np.maximum(0.0, ONSET_H - th)
    per_sample = {}
    samples = np.array([r["sample_id"] for r in recs])[m]
    for s in sorted(set(samples.tolist())):
        sel = samples == s
        rho = spearmanr(t_true[sel], th[sel]).statistic if sel.sum() > 2 else float("nan")
        per_sample[s] = {"n": int(sel.sum()), "mae_h": float(np.abs(err[sel]).mean()), "spearman": float(rho)}
    spoiled = CLASS_NAMES.index("tidak_segar")
    return {
        "n": int(m.sum()),
        "mae_h": float(np.abs(err).mean()),
        "rmse_h": float(np.sqrt((err ** 2).mean())),
        "bias_h": float(err.mean()),
        "spearman": float(spearmanr(t_true, th).statistic),
        "per_sample": per_sample,
        "pct_mae": float(np.abs(pct_err).mean()),
        "pct_within_5": float((np.abs(pct_err) <= 5).mean()),
        "pct_within_8": float((np.abs(pct_err) <= 8).mean()),
        "remaining_h_mae": float(np.abs(rem_hat - rem_true).mean()),
        "head_consistency": float(((th > ONSET_H) == (y_pred[m] == spoiled)).mean()),
    }


def compute_metrics(recs: list[dict], probs: np.ndarray, t_hat: np.ndarray) -> dict:
    y_true = np.array([r["class_idx"] for r in recs])
    out = {"overall": classification_metrics(y_true, probs), "per_source": {}}
    for src in sorted({r["source_key"] for r in recs}):
        sel = np.array([r["source_key"] == src for r in recs])
        out["per_source"][src] = classification_metrics(y_true[sel], probs[sel])
    out["time"] = time_metrics(recs, t_hat, probs.argmax(1))
    return out


def write_predictions(path: Path, recs: list[dict], probs: np.ndarray, t_hat: np.ndarray, mode: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image_id", "source_key", "session_id", "sample_id", "true_class", "pred_class",
                    "p_tidak_segar", "storage_h_true", "storage_h_pred", "pct_pred", "mode"])
        for r, p, t in zip(recs, probs, t_hat):
            w.writerow([r["image_id"], r["source_key"], r["session_id"], r["sample_id"], r["freshness_class"],
                        CLASS_NAMES[int(p.argmax())], f"{p[CLASS_NAMES.index('tidak_segar')]:.5f}",
                        f"{r['storage_h']:.4f}" if r["time_mask"] else "", f"{t:.4f}",
                        f"{pct_from_hours(np.array([t]))[0]:.2f}", mode])


def evaluate_and_save(model, recs: list[dict], modes: list[str], out_dir: Path, tag: str = "test",
                      tflite_path: str | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in modes:
        if tflite_path:
            probs, t_hat = predict_tflite(tflite_path, recs, mode)
        else:
            probs, t_hat = predict_keras(model, recs, mode)
        met = compute_metrics(recs, probs, t_hat)
        met["mode"] = mode
        results[mode] = met
        (out_dir / f"metrics_{tag}_{mode}.json").write_text(json.dumps(met, indent=1), encoding="utf-8")
        write_predictions(out_dir / f"predictions_{tag}_{mode}.csv", recs, probs, t_hat, mode)
        o = met["overall"]
        line = (f"[{tag}/{mode}] n={o['n']} acc={o['accuracy']:.4f} macroF1={o['macro_f1']:.4f} "
                f"false-fresh={o['false_fresh_rate'] if o['false_fresh_rate'] is None else round(o['false_fresh_rate'], 4)} "
                f"ECE={o['ece']:.4f}")
        if met["time"]:
            line += f" | MAE={met['time']['mae_h']:.2f} j, Spearman={met['time']['spearman']:.3f}"
        print(line, flush=True)
    return results


# =================================================================================================
# CLI
# =================================================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", help="folder run berisi model.weights.h5 + training_meta.json")
    ap.add_argument("--tflite", help="file .tflite (alternatif --run-dir)")
    ap.add_argument("--split", required=True)
    ap.add_argument("--subset", choices=["test", "train"], default="test")
    ap.add_argument("--modes", default="roi,full,bg_only")
    ap.add_argument("--dataset-dir", default=str(DATASET_DIR))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--backend", default="auto")
    args = ap.parse_args()
    if not (args.run_dir or args.tflite):
        raise SystemExit("GAGAL: isi --run-dir atau --tflite")

    import keras_backend
    keras_backend.use("tensorflow" if args.tflite else args.backend)
    import data_manifest as dm

    split = load_split(args.split)
    recs = select(dm.load_records(args.dataset_dir), split[args.subset])
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    model = None
    if args.run_dir:
        from mobilenetv4 import build_freshness_model
        meta = json.loads((Path(args.run_dir) / "training_meta.json").read_text(encoding="utf-8"))
        model, _ = build_freshness_model(dropout=meta["args"]["dropout"])
        model.load_weights(Path(args.run_dir) / "model.weights.h5")
    out_dir = Path(args.out_dir) if args.out_dir else (
        Path(args.tflite).parent / f"eval_{split['name']}" if args.tflite else Path(args.run_dir) / "eval")
    evaluate_and_save(model, recs, modes, out_dir, tag=args.subset, tflite_path=args.tflite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
