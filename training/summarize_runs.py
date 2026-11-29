"""Ringkas hasil eksperimen CrossChick → tabel (CSV + Markdown) dan grafik untuk dokumen training.

    python training/summarize_runs.py --fig-dir penjelasan_metode/figures

Membaca training/runs/<exp>/<split>/{metrics_test_<mode>.json, predictions_test_<mode>.csv, training_meta.json}.
Grafik mengikuti palet referensi (biru #257de0, oranye #f47230, aqua #00b894, kuning #f2a600; tervalidasi
CVD); semua angka di grafik juga tersedia dalam tabel `summary.md`.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from config import CLASS_NAMES, ONSET_H, RUNS_DIR  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
MAIN_KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "false_fresh_rate", "false_spoiled_rate", "ece"]
TIME_KEYS = ["mae_h", "rmse_h", "bias_h", "spearman", "pct_mae", "pct_within_5", "pct_within_8",
             "remaining_h_mae", "head_consistency"]


def load_runs(runs_root: Path) -> list[dict]:
    rows = []
    for meta_p in sorted(runs_root.glob("*/*/training_meta.json")):
        run = meta_p.parent
        if run.parent.name.startswith("_"):
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        for mp in sorted(run.glob("metrics_test_*.json")):
            m = json.loads(mp.read_text(encoding="utf-8"))
            # Head waktu hanya bermakna bila split latih punya target waktu (fold lodo_MD_CQE_2023 tidak punya:
            # head t̂ tidak dilatih, jadi metriknya tidak dilaporkan).
            time_trained = meta.get("n_train_time_targets", 0) > 0
            row = {"exp": run.parent.name, "split": run.name, "mode": m["mode"], "run": run,
                   "train_mode": meta["args"]["train_mode"], "n_train": meta["n_train"],
                   "minutes": round(sum(meta["timings_s"].values()) / 60, 1), "time_trained": time_trained}
            row.update({k: m["overall"].get(k) for k in MAIN_KEYS})
            row["n"] = m["overall"]["n"]
            row["cm"] = m["overall"]["confusion_matrix"]
            if m.get("time") and time_trained:
                row.update({f"t_{k}": m["time"][k] for k in TIME_KEYS})
            rows.append(row)
    return rows


def pooled(rows: list[dict]) -> dict:
    """Metrik gabungan dari prediksi semua fold (bukan rerata per fold)."""
    import evaluate as ev
    y, probs, t_true, t_hat = [], [], [], []
    for r in rows:
        with open(r["run"] / f"predictions_test_{r['mode']}.csv", encoding="utf-8") as f:
            for p in csv.DictReader(f):
                y.append(CLASS_NAMES.index(p["true_class"]))
                pt = float(p["p_tidak_segar"])
                probs.append([1 - pt, pt])
                if p["storage_h_true"] and r["time_trained"]:
                    t_true.append(float(p["storage_h_true"]))
                    t_hat.append(float(p["storage_h_pred"]))
    out = ev.classification_metrics(np.array(y), np.array(probs))
    if t_true:
        tt, th = np.array(t_true), np.array(t_hat)
        out["t_mae_h"] = float(np.abs(th - tt).mean())
        out["t_pct_mae"] = float(np.abs(ev.pct_from_hours(th) - ev.pct_from_hours(tt)).mean())
        out["t_n"] = len(tt)
    return out


def fmt(v, pct=False, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v * 100:.1f}%" if pct else f"{v:.{nd}f}"


def write_tables(rows: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["exp", "split", "mode", "train_mode", "n_train", "n", "minutes"] + MAIN_KEYS + [f"t_{k}" for k in TIME_KEYS]
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    L = ["# Ringkasan eksperimen CrossChick v1.0", ""]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["exp"], r["mode"])].append(r)
    L += ["## Per fold", "",
          "| Eksperimen | Split | Mode uji | n | Akurasi | Bal. acc | Macro-F1 | False-fresh | False-spoiled | ECE | MAE t̂ (j) | Spearman | MAE % |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["exp"], r["mode"], r["split"])):
        L.append(f"| {r['exp']} | {r['split']} | {r['mode']} | {r['n']} | {fmt(r['accuracy'], True)} | "
                 f"{fmt(r['balanced_accuracy'], True)} | {fmt(r['macro_f1'])} | {fmt(r['false_fresh_rate'], True)} | "
                 f"{fmt(r['false_spoiled_rate'], True)} | {fmt(r['ece'])} | {fmt(r.get('t_mae_h'), nd=2)} | "
                 f"{fmt(r.get('t_spearman'))} | {fmt(r.get('t_pct_mae'), nd=1)} |")
    L += ["", "## Gabungan semua fold (prediksi digabung)", "",
          "| Eksperimen | Mode uji | n | Akurasi | Macro-F1 | False-fresh | ECE | MAE t̂ (j) | MAE % |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (exp, mode), rs in sorted(groups.items()):
        p = pooled(rs)
        L.append(f"| {exp} | {mode} | {p['n']} | {fmt(p['accuracy'], True)} | {fmt(p['macro_f1'])} | "
                 f"{fmt(p['false_fresh_rate'], True)} | {fmt(p['ece'])} | {fmt(p.get('t_mae_h'), nd=2)} | "
                 f"{fmt(p.get('t_pct_mae'), nd=1)} |")
    (out_dir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# =================================================================================================
# Grafik
# =================================================================================================
def _style(plt):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "legend.frameon": False, "legend.labelcolor": INK2,
    })


def fig_confusion(rows: list[dict], exp: str, mode: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    _style(plt)
    rs = sorted([r for r in rows if r["exp"] == exp and r["mode"] == mode], key=lambda r: r["split"])
    if not rs:
        return
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ)
    fig, axes = plt.subplots(1, len(rs), figsize=(3.6 * len(rs), 3.4), squeeze=False)
    for ax, r in zip(axes[0], rs):
        cm = np.array(r["cm"], dtype=float)
        frac = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(frac, cmap=cmap, vmin=0, vmax=1)
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ink = "#ffffff" if frac[i, j] > 0.55 else INK
                ax.text(j, i, f"{int(cm[i, j])}\n{frac[i, j] * 100:.0f}%", ha="center", va="center", color=ink)
        ax.set_xticks([0, 1], ["segar", "tidak segar"])
        ax.set_yticks([0, 1], ["segar", "tidak segar"])
        ax.set_xlabel("prediksi")
        ax.set_ylabel("label")
        ax.set_title(r["split"].replace("lodo_", "uji: ").replace("loso_", "uji sampel "))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_ablation(rows: list[dict], variants: list[tuple[str, str, str]], path: Path) -> None:
    """Batang berkelompok per sumber uji; dua metrik = dua panel (bukan dua sumbu)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    splits = sorted({r["split"] for r in rows if r["split"].startswith("lodo_")})
    present = [(e, m, lab) for e, m, lab in variants if any(r["exp"] == e and r["mode"] == m for r in rows)]
    if not splits or not present:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    width = 0.8 / len(present)
    for ax, key, title in [(axes[0], "macro_f1", "Macro-F1 (lebih tinggi lebih baik)"),
                           (axes[1], "false_fresh_rate", "False-fresh rate (lebih rendah lebih aman)")]:
        for k, (e, m, lab) in enumerate(present):
            vals = []
            for s in splits:
                hit = [r for r in rows if r["exp"] == e and r["mode"] == m and r["split"] == s]
                vals.append(hit[0][key] if hit and hit[0][key] is not None else np.nan)
            xs = np.arange(len(splits)) + (k - (len(present) - 1) / 2) * width
            bars = ax.bar(xs, vals, width * 0.92, color=SERIES[k], label=lab)
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=8, color=INK)
        ax.set_xticks(range(len(splits)), [s.replace("lodo_", "uji: ") for s in splits])
        ax.set_ylim(0, 1.1)
        ax.set_title(title)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.12), ncol=len(present))
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_time(rows: list[dict], exp: str, path: Path) -> None:
    """Small multiples t̂ vs t per sampel uji (LOSO); satu warna per panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    rs = sorted([r for r in rows if r["exp"] == exp and r["mode"] == "roi"], key=lambda r: r["split"])
    if not rs:
        return
    fig, axes = plt.subplots(1, len(rs), figsize=(3.0 * len(rs), 3.3), sharex=True, sharey=True, squeeze=False)
    lim = 16
    for ax, r in zip(axes[0], rs):
        tt, th = [], []
        with open(r["run"] / "predictions_test_roi.csv", encoding="utf-8") as f:
            for p in csv.DictReader(f):
                if p["storage_h_true"]:
                    tt.append(float(p["storage_h_true"]))
                    th.append(float(p["storage_h_pred"]))
        ax.plot([0, lim], [0, lim], color=AXIS, lw=1, ls="--")
        ax.axhline(ONSET_H, color=GRID, lw=1)
        ax.axvline(ONSET_H, color=GRID, lw=1)
        ax.scatter(tt, th, s=14, color=SERIES[0], edgecolor="#ffffff", linewidth=0.5)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title(f"{r['split'].replace('loso_', 'sampel ')} · MAE {r.get('t_mae_h', float('nan')):.2f} j")
        ax.set_xlabel("lama simpan sebenarnya (jam)")
    axes[0][0].set_ylabel("prediksi t̂ (jam)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    ap.add_argument("--fig-dir", default=None)
    args = ap.parse_args()
    runs = Path(args.runs_dir)
    rows = load_runs(runs)
    if not rows:
        raise SystemExit("GAGAL: belum ada hasil run")
    write_tables(rows, runs / "summary")
    print((runs / "summary" / "summary.md").read_text(encoding="utf-8"))
    if args.fig_dir:
        fd = Path(args.fig_dir)
        fd.mkdir(parents=True, exist_ok=True)
        fig_confusion(rows, "E1_lodo", "roi", fd / "fig_lodo_confusion_roi.png")
        fig_ablation(rows, [("E1_lodo", "roi", "Train ROI · uji ROI (utama)"),
                            ("E1_lodo", "full", "Train ROI · uji full-frame"),
                            ("A1_full_lodo", "full", "Train full-frame · uji full-frame"),
                            ("E1_lodo", "bg_only", "Uji latar saja (daging ditutup)")],
                     fd / "fig_lodo_ablation.png")
        fig_time(rows, "E2_loso", fd / "fig_loso_time.png")
        fig_confusion(rows, "E2_loso", "roi", fd / "fig_loso_confusion_roi.png")
        print(f"Grafik disimpan di {fd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
