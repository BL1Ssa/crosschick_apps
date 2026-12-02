"""Bangun bank NEGATIF gerbang `is_chicken` dari unduhan Tahap A (2 Des 2026).

    training/.venv/Scripts/python.exe training/build_negatives.py

Masukan (dibuat scripts/fetch_negative_datasets.py, read-only):
    dataset/raw_neg/openimages/selection.csv + download_log.csv + <split>/<ImageID>.jpg
    dataset/raw_neg/MD_LOCBEEF/test/**            (foto daging sapi, CC BY 4.0)
    dataset/manifest_backgrounds.csv              (latar India yang sudah ada; tidak disalin)
Keluaran:
    dataset/negatives/openimages/<kategori>/<ImageID>_<kategori>.jpg   256×256, JPEG q92 4:4:4
    dataset/negatives/MD_LOCBEEF/<folder>/<nama>.jpg                   256×256, center-crop persegi
    dataset/manifest_negatives.csv                                     1 baris per crop (+ provenance & lisensi)
    dataset/negatives/qc/<kategori>.jpg                                lembar QC visual
    dataset/negatives/negatives_report.md                              ringkasan jumlah & alasan dibuang

Aturan crop Open Images (dicek visual 2 Des 2026): koordinat kotak relatif terhadap gambar MENTAH di bucket.
Kotak dilebarkan PAD (10%/sisi), dipersegikan, digeser agar tetap di dalam gambar, dipotong, LALU diputar sesuai
kolom `Rotation` (derajat berlawanan jarum jam) agar tegak. Gambar dengan EXIF Orientation ≠ 1 dibuang (konvensi
koordinat tidak pasti). Kotak dengan sisi terpanjang < MIN_BOX_PX dibuang.
LOCBEEF: EXIF transpose (sama dengan ImageUtils.loadBitmap) → center-crop persegi LOCBEEF_CENTER_FRAC sisi pendek.
Idempoten: nama file & urutan deterministik. Hanya contoh negatif; tidak dipakai untuk label kesegaran.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

REPO = Path(__file__).resolve().parents[1]
OUT_PX = 256
JPEG_QUALITY = 92
PAD = 0.10           # pelebaran kotak per sisi
MIN_BOX_PX = 64      # sisi terpanjang kotak (px gambar mentah) minimal
# LOCBEEF: daging kecil di tengah piring styrofoam putih di atas meja kayu (QC 2 Des 2026). Crop penuh akan
# mengajari gerbang jalan pintas "piring putih/meja kayu = bukan ayam"; crop tengah 45% sisi pendek membuat
# daging memenuhi kotak seperti kotak panduan aplikasi dan membuang cap tanggal di sudut.
LOCBEEF_CENTER_FRAC = 0.45
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ROTATE = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_270}
FIELDS = ["neg_id", "source_key", "category", "category_group", "path", "sha256", "group_id",
          "origin_split", "origin_image_id", "origin_path", "box_rel", "rotation",
          "license", "author", "attribution_url", "exclude", "exclude_reason"]


def sha256_bytes_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_jpeg(img: Image.Image, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, "JPEG", quality=JPEG_QUALITY, subsampling=0)


def square_box(x0: float, y0: float, x1: float, y1: float, w: int, h: int) -> tuple[int, int, int] | None:
    bw, bh = x1 - x0, y1 - y0
    if max(bw, bh) < MIN_BOX_PX:
        return None
    side = min(max(bw, bh) * (1 + 2 * PAD), w, h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x = min(max(cx - side / 2, 0), w - side)
    y = min(max(cy - side / 2, 0), h - side)
    return round(x), round(y), max(1, round(side))


def build_openimages(ds: Path) -> list[dict]:
    oi = ds / "raw_neg" / "openimages"
    sel_path, log_path = oi / "selection.csv", oi / "download_log.csv"
    if not sel_path.exists() or not log_path.exists():
        print("  [Open Images] selection.csv/download_log.csv belum ada — dilewati", flush=True)
        return []
    ok = {(r["split"], r["image_id"]) for r in csv.DictReader(open(log_path, encoding="utf-8"))
          if not r["download_status"].startswith("FAIL")}
    rows = []
    sel = list(csv.DictReader(open(sel_path, encoding="utf-8")))
    for i, r in enumerate(sel, 1):
        key = (r["split"], r["image_id"])
        src = oi / r["split"] / f"{r['image_id']}.jpg"
        out_rel = Path("negatives") / "openimages" / r["category"] / f"{r['image_id']}_{r['category']}.jpg"
        box_rel = f"{r['xmin']},{r['ymin']},{r['xmax']},{r['ymax']}"
        row = {
            "neg_id": f"OI_{r['image_id']}_{r['category']}", "source_key": "OPENIMAGES_V7",
            "category": r["category"], "category_group": r["category_group"], "path": out_rel.as_posix(),
            "sha256": "", "group_id": f"OI:{r['image_id']}", "origin_split": r["split"],
            "origin_image_id": r["image_id"], "origin_path": src.relative_to(ds).as_posix(), "box_rel": box_rel,
            "rotation": r["rotation"], "license": r["license"], "author": r["author"],
            "attribution_url": r["original_landing_url"], "exclude": 0, "exclude_reason": "",
        }
        rows.append(row)
        if key not in ok or not src.exists():
            row.update(exclude=1, exclude_reason="gagal_unduh")
            continue
        try:
            with Image.open(src) as im:
                orient = im.getexif().get(274, 1)
                if orient not in (0, 1):
                    row.update(exclude=1, exclude_reason=f"exif_orientation_{orient}")
                    continue
                im = im.convert("RGB")
                w, h = im.size
                sq = square_box(float(r["xmin"]) * w, float(r["ymin"]) * h,
                                float(r["xmax"]) * w, float(r["ymax"]) * h, w, h)
                if sq is None:
                    row.update(exclude=1, exclude_reason="kotak_terlalu_kecil")
                    continue
                x, y, s = sq
                crop = im.crop((x, y, x + s, y + s))
        except Exception as e:  # noqa: BLE001 — dicatat, tidak menghentikan proses
            row.update(exclude=1, exclude_reason=f"gagal_decode: {type(e).__name__}")
            continue
        rot = int(round(float(r["rotation"] or 0))) % 360
        if rot in ROTATE:
            crop = crop.transpose(ROTATE[rot])
        save_jpeg(crop.resize((OUT_PX, OUT_PX), Image.Resampling.LANCZOS), ds / out_rel)
        row["sha256"] = sha256_bytes_of(ds / out_rel)
        if i % 1000 == 0:
            print(f"  [Open Images] {i}/{len(sel)}", flush=True)
    return rows


def build_locbeef(ds: Path) -> list[dict]:
    src_root = ds / "raw_neg" / "MD_LOCBEEF" / "test"
    if not src_root.exists():
        print("  [LOCBEEF] folder test/ belum ada — dilewati", flush=True)
        return []
    files = sorted(p for p in src_root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)
    rows = []
    for i, p in enumerate(files, 1):
        rel = p.relative_to(src_root)
        folder = "_".join(rel.parent.parts) or "root"
        hid = hashlib.sha1(rel.as_posix().encode("utf-8")).hexdigest()[:12]
        out_rel = Path("negatives") / "MD_LOCBEEF" / folder / f"{p.stem}_{hid}.jpg"
        row = {
            "neg_id": f"LOCBEEF_{hid}", "source_key": "MD_LOCBEEF", "category": "beef",
            "category_group": "daging_lain", "path": out_rel.as_posix(), "sha256": "",
            "group_id": f"LOCBEEF:{folder}/{p.stem}", "origin_split": folder, "origin_image_id": p.stem,
            "origin_path": p.relative_to(ds).as_posix(), "box_rel": "", "rotation": "",
            "license": "CC BY 4.0", "author": "LOCBEEF (Mendeley Data, DOI 10.17632/7b67ynzr6k.1)",
            "attribution_url": "https://doi.org/10.17632/7b67ynzr6k.1", "exclude": 0, "exclude_reason": "",
        }
        rows.append(row)
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                w, h = im.size
                s = max(1, round(min(w, h) * LOCBEEF_CENTER_FRAC))
                crop = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        except Exception as e:  # noqa: BLE001
            row.update(exclude=1, exclude_reason=f"gagal_decode: {type(e).__name__}")
            continue
        row["box_rel"] = f"center_frac={LOCBEEF_CENTER_FRAC}"
        save_jpeg(crop.resize((OUT_PX, OUT_PX), Image.Resampling.LANCZOS), ds / out_rel)
        row["sha256"] = sha256_bytes_of(ds / out_rel)
        if i % 500 == 0:
            print(f"  [LOCBEEF] {i}/{len(files)}", flush=True)
    return rows


def build_india_backgrounds(ds: Path) -> list[dict]:
    path = ds / "manifest_backgrounds.csv"
    if not path.exists():
        return []
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        p = ds / r["path"]
        rows.append({
            "neg_id": f"BG_{r['bg_id']}", "source_key": "INDIA_BG", "category": "latar_india",
            "category_group": "latar", "path": r["path"], "sha256": sha256_bytes_of(p) if p.exists() else "",
            "group_id": f"BG:{r['image_id']}", "origin_split": r["source_key"], "origin_image_id": r["image_id"],
            "origin_path": r["path"], "box_rel": f"{r['x']},{r['y']},{r['side']}", "rotation": "",
            "license": "CC BY 4.0", "author": r["source_key"], "attribution_url": "lihat dataset/sources.csv",
            "exclude": 0 if p.exists() else 1, "exclude_reason": "" if p.exists() else "file_tidak_ada",
        })
    return rows


def mark_duplicates(rows: list[dict]) -> int:
    seen, n = {}, 0
    for r in rows:
        if r["exclude"] or not r["sha256"]:
            continue
        if r["sha256"] in seen:
            r.update(exclude=1, exclude_reason=f"duplikat_sha256:{seen[r['sha256']]}")
            n += 1
        else:
            seen[r["sha256"]] = r["neg_id"]
    return n


def qc_sheets(ds: Path, rows: list[dict], per_sheet: int = 48, tile: int = 128) -> None:
    qc_dir = ds / "negatives" / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    by_cat = defaultdict(list)
    for r in rows:
        if not r["exclude"] and r["source_key"] != "INDIA_BG":
            by_cat[r["category"]].append(r)
    cols = 8
    for cat, rs in sorted(by_cat.items()):
        sample = random.Random(0).sample(rs, min(per_sheet, len(rs)))
        nrows = (len(sample) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile, nrows * (tile + 14)), "white")
        d = ImageDraw.Draw(sheet)
        for k, r in enumerate(sample):
            with Image.open(ds / r["path"]) as im:
                sheet.paste(im.convert("RGB").resize((tile, tile)), ((k % cols) * tile, (k // cols) * (tile + 14)))
            d.text(((k % cols) * tile + 2, (k // cols) * (tile + 14) + tile), r["origin_image_id"][:16], fill=(0, 0, 0))
        sheet.save(qc_dir / f"{cat}.jpg", quality=88)


def write_report(ds: Path, rows: list[dict]) -> None:
    used = [r for r in rows if not r["exclude"]]
    by = Counter((r["source_key"], r["category_group"], r["category"]) for r in used)
    reasons = Counter((r["source_key"], r["exclude_reason"].split(":")[0]) for r in rows if r["exclude"])
    lines = ["# Bank negatif gerbang `is_chicken`", "",
             "Dibuat oleh `training/build_negatives.py` dari unduhan `scripts/fetch_negative_datasets.py`.",
             "Hanya contoh negatif (bukan label kesegaran). Atribusi per gambar ada di `dataset/manifest_negatives.csv`",
             "(Open Images: CC BY 2.0 per gambar, anotasi CC BY 4.0; LOCBEEF dan latar India: CC BY 4.0).", "",
             f"Total dipakai: **{len(used)}** crop · dibuang: {len(rows) - len(used)}", "",
             "| Sumber | Kelompok | Kategori | Jumlah |", "|---|---|---|---|"]
    lines += [f"| {s} | {g} | {c} | {n} |" for (s, g, c), n in sorted(by.items())]
    lines += ["", "| Sumber | Alasan dibuang | Jumlah |", "|---|---|---|"]
    lines += [f"| {s} | {why} | {n} |" for (s, why), n in sorted(reasons.items())] or ["| - | - | 0 |"]
    lines += ["", "Catatan: `group_id` = gambar asal (Open Images), file asal (LOCBEEF — pengelompokan sesi belum",
              "diketahui), atau foto asal (latar India). Pakai untuk split berkelompok di Tahap B.", ""]
    (ds / "negatives").mkdir(parents=True, exist_ok=True)
    (ds / "negatives" / "negatives_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", default=str(REPO / "dataset"))
    args = ap.parse_args()
    ds = Path(args.dataset_dir)

    rows = build_openimages(ds) + build_locbeef(ds) + build_india_backgrounds(ds)
    if not rows:
        print("Tidak ada data negatif untuk diproses.", flush=True)
        return 1
    n_dup = mark_duplicates(rows)
    with open(ds / "manifest_negatives.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    qc_sheets(ds, rows)
    write_report(ds, rows)
    used = sum(not r["exclude"] for r in rows)
    print(f"SELESAI: {used} crop dipakai, {len(rows) - used} dibuang (duplikat {n_dup}). "
          f"Lihat dataset/negatives/negatives_report.md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
