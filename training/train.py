"""Training MobileNetV4-Conv-Small multi-task CrossChick v1.0.

Metode & alasan lengkap: penjelasan_metode/training_explanation.md. Ringkas:
- Data dari manifest (training/splits.py), crop ROI + augmentasi online (training/data_manifest.py).
- Model 2 output: `freshness_class` (softmax segar/tidak_segar) + `storage_h` (t̂ jam, hanya dilatih dari MD_CQE).
- Bobot ImageNet timm (training/convert_timm_weights.py). Fase 1: head saja (backbone beku). Fase 2: fine-tune,
  BatchNorm tetap beku. AdamW + cosine (warmup), label smoothing 0,1, Huber δ=1 jam, dropout 0,3,
  EMA bobot hanya di fase 2. **Epoch tetap**, tanpa early stopping dan tanpa memilih checkpoint dari data uji.
- Backend default: Keras + PyTorch CUDA (GPU). Export TFLite memakai backend TensorFlow (export_tflite.py).
- `--aug-profile market` (eksperimen A2): augmentasi tambahan untuk memutus jalan pintas latar & meniru cahaya pasar.

    python training/train.py --split lodo_MD_CBR_2026 --exp E1_lodo
    python training/train.py --split lodo_MD_CBR_2026 --exp A2_market_lodo --aug-profile market
    python training/train.py --split final --exp final
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def parse_args():
    from config import DATASET_DIR, PRETRAINED_WEIGHTS, RUNS_DIR
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", required=True, help="nama split di dataset/splits/ (mis. lodo_MD_CBR_2026, final)")
    p.add_argument("--exp", required=True, help="nama eksperimen; output ke training/runs/<exp>/<split>/")
    p.add_argument("--dataset-dir", default=str(DATASET_DIR))
    p.add_argument("--runs-dir", default=str(RUNS_DIR))
    p.add_argument("--pretrained-weights", default=str(PRETRAINED_WEIGHTS))
    p.add_argument("--backend", default="auto", help="auto | torch | tensorflow")
    p.add_argument("--train-mode", choices=["train", "train_full"], default="train",
                   help="train = crop di dalam ROI; train_full = ablation tanpa ROI")
    p.add_argument("--aug-profile", choices=["base", "market"], default="base",
                   help="base = augmentasi dokumen preprocessing §6; market = A2: + ganti latar lintas kelas, "
                        "simulasi cahaya pasar (WB/tint/eksposur/bayangan), blur & noise (butuh build_backgrounds.py)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs-head", type=int, default=5)
    p.add_argument("--epochs-finetune", type=int, default=30)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-finetune", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--time-loss-weight", type=float, default=0.5)
    p.add_argument("--huber-delta", type=float, default=1.0)
    p.add_argument("--ema-momentum", type=float, default=0.998)
    p.add_argument("--eval-modes", default="roi,full,bg_only")
    p.add_argument("--limit", type=int, default=0, help="uji coba: pakai N foto train/test pertama saja")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import keras_backend
    backend = keras_backend.use(args.backend)

    import numpy as np
    import keras

    import config
    import data_manifest as dm
    import evaluate as ev
    from mobilenetv4 import build_freshness_model

    keras.utils.set_random_seed(args.seed)
    device = keras_backend.device_info(backend)
    print(f"Backend Keras: {backend} | {device}", flush=True)

    split = ev.load_split(args.split)
    recs = dm.load_records(args.dataset_dir)
    train_recs = ev.select(recs, split["train"])
    test_recs = ev.select(recs, split["test"])
    if args.limit:
        rng = np.random.default_rng(args.seed)
        train_recs = [train_recs[i] for i in sorted(rng.choice(len(train_recs), min(args.limit, len(train_recs)),
                                                                replace=False))]
        test_recs = test_recs[:args.limit]
    run_dir = Path(args.runs_dir) / args.exp / split["name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    class_w = dm.class_sample_weights(train_recs)
    time_w = dm.time_sample_weights(train_recs)
    n_time = int(sum(r["time_mask"] for r in train_recs))
    print(f"Split {split['name']}: train {len(train_recs)} (target waktu {n_time}) | test {len(test_recs)}",
          flush=True)
    train_ds = dm.make_dataset(train_recs, mode=args.train_mode, batch_size=args.batch_size, shuffle=True,
                               seed=args.seed, class_w=class_w, time_w=time_w, aug_profile=args.aug_profile)
    n_bg = len(dm.train_background_paths(train_recs)) if args.aug_profile == "market" else 0
    steps = int(np.ceil(len(train_recs) / args.batch_size))

    model, backbone = build_freshness_model(dropout=args.dropout)
    weights = Path(args.pretrained_weights)
    if not weights.exists():
        raise SystemExit(f"GAGAL: bobot ImageNet tidak ditemukan: {weights} (jalankan convert_timm_weights.py)")
    backbone.load_weights(weights)

    def schedule(lr, epochs):
        total = max(1, epochs * steps)
        warm = min(total // 2, args.warmup_epochs * steps)
        return keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=lr * 0.01, decay_steps=max(1, total - warm), alpha=0.01,
            warmup_target=lr, warmup_steps=warm)

    def compile_phase(lr, epochs, use_ema):
        opt = keras.optimizers.AdamW(learning_rate=schedule(lr, epochs), weight_decay=args.weight_decay,
                                     use_ema=use_ema, ema_momentum=args.ema_momentum)
        model.compile(
            optimizer=opt,
            loss={config.OUTPUT_CLASS: keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
                  config.OUTPUT_TIME: keras.losses.Huber(delta=args.huber_delta)},
            loss_weights={config.OUTPUT_CLASS: 1.0, config.OUTPUT_TIME: args.time_loss_weight},
            metrics={config.OUTPUT_CLASS: [keras.metrics.CategoricalAccuracy(name="acc")]},
            weighted_metrics={config.OUTPUT_TIME: [keras.metrics.MeanAbsoluteError(name="mae_h")]},
        )

    histories, timings = [], {}
    # ---- Fase 1: head saja (backbone beku). Tanpa EMA: EMA Keras tidak ber-warmup, ±350 langkah terlalu sedikit.
    if args.epochs_head > 0:
        backbone.trainable = False
        compile_phase(args.lr_head, args.epochs_head, use_ema=False)
        print("\n=== Fase 1: head (backbone beku) ===", flush=True)
        t0 = time.time()
        h = model.fit(train_ds, epochs=args.epochs_head, verbose=2,
                      callbacks=[keras.callbacks.CSVLogger(str(run_dir / "history_head.csv"))])
        timings["head_s"] = round(time.time() - t0, 1)
        histories.append(("head", h.history))

    # ---- Fase 2: fine-tune seluruh backbone, BatchNorm tetap beku (mode inferensi), EMA bobot.
    backbone.trainable = True
    for layer in backbone.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
    compile_phase(args.lr_finetune, args.epochs_finetune, use_ema=True)
    print("\n=== Fase 2: fine-tune (BN beku, EMA) ===", flush=True)
    t0 = time.time()
    h = model.fit(train_ds, epochs=args.epochs_finetune, verbose=2,
                  callbacks=[keras.callbacks.CSVLogger(str(run_dir / "history_finetune.csv"))])
    timings["finetune_s"] = round(time.time() - t0, 1)
    histories.append(("finetune", h.history))

    # ---- Simpan (bobot = rata-rata EMA, sudah ditulis Keras di akhir fit) ----
    model.save_weights(run_dir / "model.weights.h5")
    (run_dir / config.LABELS_FILENAME).write_text("\n".join(config.CLASS_NAMES) + "\n", encoding="utf-8")

    # Input & output acuan untuk verifikasi silang backend torch → TFLite saat export.
    ref_recs = (test_recs or train_recs)[:8]
    ref_x = dm.eval_images(ref_recs, "roi")
    ref_out = model.predict(ref_x, verbose=0)
    np.savez_compressed(run_dir / "ref_predictions.npz", images=ref_x,
                        image_ids=np.array([r["image_id"] for r in ref_recs]),
                        probs=np.asarray(ref_out[config.OUTPUT_CLASS]), storage_h=np.asarray(ref_out[config.OUTPUT_TIME]))

    plot_history(histories, run_dir)
    meta = {
        "model": config.MODEL_NAME, "outputs": [config.OUTPUT_CLASS, config.OUTPUT_TIME],
        "class_names": list(config.CLASS_NAMES), "onset_h": config.ONSET_H,
        "split": split["name"], "exp": args.exp, "args": vars(args),
        "n_train": len(train_recs), "n_test": len(test_recs), "n_train_time_targets": n_time,
        "steps_per_epoch": steps, "timings_s": timings, "device": device, "backend": backend,
        "versions": versions(), "pretrained_weights": str(weights),
        "class_weight_range": [float(class_w.min()), float(class_w.max())],
        "aug_profile": args.aug_profile, "n_background_patches": n_bg,
    }
    (run_dir / "training_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    if test_recs:
        modes = [m.strip() for m in args.eval_modes.split(",") if m.strip()]
        ev.evaluate_and_save(model, test_recs, modes, run_dir, tag="test")
    print(f"\nSelesai: {run_dir}", flush=True)
    return 0


def plot_history(histories, run_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    merged: dict[str, list] = {}
    boundary = None
    for phase, hist in histories:
        if phase == "finetune":
            boundary = len(merged.get("loss", []))
        for k, v in hist.items():
            merged.setdefault(k, []).extend(v)
    keys = [("loss", "loss total"), ("freshness_class_acc", "akurasi kelas (train)"),
            ("storage_h_mae_h", "MAE t̂ (jam, train)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (k, title) in zip(axes, keys):
        if k in merged:
            ax.plot(range(1, len(merged[k]) + 1), merged[k])
        if boundary:
            ax.axvline(boundary + 0.5, color="gray", ls="--", lw=1)
        ax.set_title(title)
        ax.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(run_dir / "training_curves.png", dpi=110)
    plt.close(fig)


def versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("keras", "tensorflow", "torch", "numpy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    return out


if __name__ == "__main__":
    sys.exit(main())
