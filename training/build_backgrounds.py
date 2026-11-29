"""Bank latar untuk augmentasi penggantian latar (eksperimen A2, profil augmentasi "market").

    training/.venv/Scripts/python.exe training/build_backgrounds.py

Dari setiap foto `dataset/interim/img1024/` diambil hingga 2 potongan persegi yang **tidak menyentuh daging**
(masker preprocessing diperlebar 24 px), sisi = 1/3 sisi terpendek foto, lalu disimpan 256×256 (JPEG q92) di
`dataset/interim/backgrounds/`. Daftar ditulis ke `dataset/manifest_backgrounds.csv`.

Saat training, latar dipilih acak **tanpa melihat kelas** dan hanya dari foto split latih (tidak bocor ke sumber uji),
sehingga warna/noda alas tidak lagi berkorelasi dengan label (Xiao dkk., 2021). Idempoten: seed per foto tetap.
Metode & alasan: penjelasan_metode/training_explanation.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
PATCH_OUT = 256          # ukuran simpan (px)
SIDE_FRAC = 1 / 3        # sisi potongan = 1/3 sisi terpendek foto (±256 px pada foto 1024×768)
MEAT_MARGIN = 24         # px; potongan tidak boleh berjarak < 24 px dari piksel daging
MAX_PER_IMAGE = 2
TRIES = 400
MAX_IOU = 0.3            # dua potongan dari foto yang sama tidak boleh banyak tumpang tindih
JPEG_QUALITY = 92


def _iou(a, b) -> float:
    ax, ay, s = a
    bx, by, _ = b
    ix = max(0, min(ax + s, bx + s) - max(ax, bx))
    iy = max(0, min(ay + s, by + s) - max(ay, by))
    inter = ix * iy
    return inter / (2 * s * s - inter)


def extract(job):
    image_id, img_path, mask_path, out_dir = job
    img = Image.open(img_path).convert("RGB")
    mask = np.asarray(Image.open(mask_path)) > 0
    h, w = mask.shape
    if img.size != (w, h):
        return image_id, [], f"ukuran masker {w}x{h} ≠ foto {img.size}"
    near_meat = ndimage.distance_transform_edt(~mask) <= MEAT_MARGIN
    integral = np.pad(near_meat.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    side = int(round(min(h, w) * SIDE_FRAC))
    seed = int(hashlib.sha256(image_id.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    chosen = []
    for _ in range(TRIES):
        x = int(rng.integers(0, w - side + 1))
        y = int(rng.integers(0, h - side + 1))
        hits = integral[y + side, x + side] - integral[y, x + side] - integral[y + side, x] + integral[y, x]
        if hits == 0 and all(_iou((x, y, side), c) < MAX_IOU for c in chosen):
            chosen.append((x, y, side))
            if len(chosen) == MAX_PER_IMAGE:
                break
    rows = []
    for k, (x, y, s) in enumerate(chosen):
        name = f"{image_id}_{k}.jpg"
        img.crop((x, y, x + s, y + s)).resize((PATCH_OUT, PATCH_OUT), Image.LANCZOS).save(
            out_dir / name, quality=JPEG_QUALITY, subsampling=0)
        rows.append({"bg_id": f"{image_id}_{k}", "image_id": image_id, "x": x, "y": y, "side": s,
                     "path": f"interim/backgrounds/{name}"})
    return image_id, rows, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", default=str(REPO / "dataset"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ds = Path(args.dataset_dir)
    out_dir = ds / "interim" / "backgrounds"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(ds / "manifest_labels.csv", encoding="utf-8") as f:
        labels = {r["image_id"]: r for r in csv.DictReader(f)}
    with open(ds / "manifest_preprocess.csv", encoding="utf-8") as f:
        prep = list(csv.DictReader(f))
    jobs = [(p["image_id"], ds / p["img1024_path"], ds / p["mask_path"], out_dir) for p in prep]

    with Pool(args.workers) as pool:
        results = pool.map(extract, jobs, chunksize=16)

    rows, empty, errors = [], [], []
    for image_id, rs, err in results:
        if err:
            errors.append(f"{image_id}: {err}")
        elif not rs:
            empty.append(image_id)
        for r in rs:
            lab = labels[image_id]
            r.update({"source_key": lab["source_key"], "freshness_class": lab["freshness_class"]})
            rows.append(r)
    if errors:
        raise SystemExit("GAGAL:\n" + "\n".join(errors[:20]))
    rows.sort(key=lambda r: r["bg_id"])
    cols = ["bg_id", "image_id", "source_key", "freshness_class", "x", "y", "side", "path"]
    with open(ds / "manifest_backgrounds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    # Lembar QC: 48 potongan acak (seed 0)
    rng = np.random.default_rng(0)
    pick = [rows[i] for i in sorted(rng.choice(len(rows), min(48, len(rows)), replace=False))]
    t = 128
    sheet = Image.new("RGB", (8 * (t + 4) + 4, 6 * (t + 4) + 4), "white")
    for k, r in enumerate(pick):
        sheet.paste(Image.open(ds / r["path"]).resize((t, t)), (4 + (k % 8) * (t + 4), 4 + (k // 8) * (t + 4)))
    (ds / "interim" / "qc").mkdir(parents=True, exist_ok=True)
    sheet.save(ds / "interim" / "qc" / "backgrounds_sample.jpg", quality=90)

    per = Counter((r["source_key"], r["freshness_class"]) for r in rows)
    print(f"Potongan latar: {len(rows)} dari {len(prep)} foto | foto tanpa potongan: {len(empty)}")
    for k in sorted(per):
        print(f"  {k[0]:12s} {k[1]:12s} {per[k]}")
    print(f"Manifest: {ds / 'manifest_backgrounds.csv'} | QC: {ds / 'interim' / 'qc' / 'backgrounds_sample.jpg'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
