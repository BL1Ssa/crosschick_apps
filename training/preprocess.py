"""Image preprocessing offline CrossChick v1.0 (penjelasan_metode/01_image_preprocessing.md §5).

Input : dataset/manifest_labels.csv (hanya baris exclude=0), gambar di dataset/raw/ (TIDAK diubah)
Output: dataset/interim/img1024/<image_id>.jpg   §5.1 EXIF transpose + §5.3 sisi terpanjang 1024 (LANCZOS, JPEG q95 4:4:4)
        dataset/interim/mask/<image_id>.png      §5.4 masker daging 1-bit (ukuran = img1024)
        dataset/interim/qc/qc_<sumber>_<kelas>_NN.jpg  lembar kontak QC (sampel ≥10% per sumber × kelas)
        dataset/interim/phash_pairs.csv          §5.2 pasangan hampir identik LINTAS grup (untuk cek manual)
        dataset/manifest_preprocess.csv          1 baris per foto: path, ROI, kualitas, pHash
        dataset/preprocess_report.md

ROI disimpan sebagai koordinat (x, y, sisi) di ruang img1024 — crop dilakukan online saat training.
Tidak memakai OpenCV (tidak ada di .venv): GrabCut diganti morfologi + aturan komponen + QC manual.

Pemakaian (dari root repo, memakai .venv training):
    training/.venv/Scripts/python.exe -I training/preprocess.py [--workers 8] [--limit N] [--force]
Idempoten: statistik dihitung dari JPEG yang sudah disimpan, sehingga run ulang menghasilkan nilai yang sama.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage
from scipy.fft import dct

REPO_ROOT = Path(__file__).resolve().parents[1]

LONG_SIDE = 1024           # = ImageUtils.loadBitmap(maxSide = 1024)
JPEG_QUALITY = 95
ROI_MARGIN = 0.12          # margin tiap sisi, relatif terhadap sisi kotak pembatas
MIN_COMPONENT_FRAC = 0.01  # komponen < 1% bingkai dianggap noda/bintik
BORDER_STRIP_FRAC = 0.40   # komponen yang menempel ≥40% panjang satu sisi tepi = latar (meja/tepi alas)
# Hue (skala PIL 0–255) yang tidak mungkin daging: noda air biru-ungu di kertas MD_CQE terukur H≈158–169,
# sedangkan daging ketiga sumber H 0–25 dan 240–255. Tanpa gerbang ini, noda (lebih jenuh dari daging segar
# yang pucat) terbaca sebagai daging dan masker terbalik (temuan QC 27 Nov 2026).
HUE_EXCLUDE = (130, 200)
BRIGHT_LEVEL, DARK_LEVEL = 250, 5
EXPOSURE_FLAG_PCT = 5.0    # % piksel ROI terlalu terang/gelap untuk ditandai
BLUR_FLAG_PERCENTILE = 2.0 # blur: persentil terbawah per sumber ditandai untuk cek manual
PHASH_REPORT_MAX = 10      # pasangan lintas grup dengan Hamming ≤ ini dicatat
PHASH_REVIEW_MAX = 6       # ≤ ini = kandidat duplikat yang wajib dicek manual
QC_FRACTION = 0.10
QC_SEED = 42
QC_GRID = 4                # 4×4 thumbnail per lembar
QC_THUMB = 256


def fail(msg: str) -> None:
    raise SystemExit(f"GAGAL: {msg}")


# ---------------------------------------------------------------------------------------------
# Per-gambar (dijalankan di worker)
# ---------------------------------------------------------------------------------------------
def make_img1024(raw_path: Path, out_path: Path, force: bool) -> None:
    if out_path.exists() and not force:
        return
    with Image.open(raw_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        s = LONG_SIDE / max(w, h)
        if s < 1:
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)
        tmp = out_path.with_name(out_path.name + ".tmp")
        im.save(tmp, "JPEG", quality=JPEG_QUALITY, subsampling=0, optimize=False)
        tmp.replace(out_path)


def otsu_threshold(values: np.ndarray) -> int:
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    omega = np.cumsum(hist) / total
    mu = np.cumsum(hist * np.arange(256)) / total
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    sigma_b = np.nan_to_num(sigma_b)
    return int(np.argmax(sigma_b))


def meat_mask(rgb: Image.Image) -> tuple[np.ndarray, int, int, str]:
    """Masker daging: gerbang hue + ambang Otsu pada saturasi HSV + morfologi + aturan komponen.

    Return (mask bool HxW, jumlah komponen dipakai, ambang saturasi, metode).
    """
    hsv = np.asarray(rgb.convert("HSV"))
    hue, sat = hsv[..., 0], hsv[..., 1].copy()
    sat[(hue >= HUE_EXCLUDE[0]) & (hue <= HUE_EXCLUDE[1])] = 0
    thr = otsu_threshold(sat)
    m = sat > thr
    st = ndimage.generate_binary_structure(2, 1)
    m = ndimage.binary_opening(m, structure=st, iterations=2)
    m = ndimage.binary_closing(m, structure=st, iterations=3)
    m = ndimage.binary_fill_holes(m)

    lab, n = ndimage.label(m)
    if n == 0:
        return np.zeros_like(m), 0, thr, "fallback_center"
    h, w = m.shape
    idx = np.arange(1, n + 1)
    areas = ndimage.sum(np.ones_like(lab), lab, idx)
    keep = []
    for i, a in zip(idx, areas):
        if a < MIN_COMPONENT_FRAC * h * w:
            continue
        comp = lab == i
        # Komponen yang menempel di tepi sepanjang ≥40% sisi = latar (mis. tepi meja kayu), bukan daging.
        edge_cover = max(comp[0, :].mean(), comp[-1, :].mean(), comp[:, 0].mean(), comp[:, -1].mean())
        if edge_cover >= BORDER_STRIP_FRAC:
            continue
        keep.append(i)
    if not keep:
        # Tidak ada komponen lolos aturan: pakai komponen terbesar (ditandai untuk QC).
        keep = [int(idx[np.argmax(areas)])]
        method = "largest_component"
    else:
        method = "otsu_saturation"
    mask = np.isin(lab, keep)
    return mask, len(keep), thr, method


def square_roi(mask: np.ndarray) -> tuple[int, int, int]:
    """Kotak persegi berisi semua komponen + margin, digeser agar tetap di dalam gambar."""
    h, w = mask.shape
    if not mask.any():
        side = min(h, w)
        return (w - side) // 2, (h - side) // 2, side
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = int(round(max(x1 - x0, y1 - y0) * (1 + 2 * ROI_MARGIN)))
    side = min(max(side, 32), min(h, w))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x = int(round(cx - side / 2))
    y = int(round(cy - side / 2))
    x = min(max(x, 0), w - side)
    y = min(max(y, 0), h - side)
    return x, y, side


def phash64(gray: Image.Image) -> int:
    """pHash 64-bit (DCT 32×32, 8×8 frekuensi rendah, ambang median) — setara imagehash.phash."""
    px = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    d = dct(dct(px, axis=0, norm=None), axis=1, norm=None)[:8, :8]
    bits = (d > np.median(d)).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def process_one(task: dict) -> dict:
    ds = Path(task["dataset_dir"])
    img_path = ds / "interim" / "img1024" / f"{task['image_id']}.jpg"
    mask_path = ds / "interim" / "mask" / f"{task['image_id']}.png"
    make_img1024(ds / task["local_path"], img_path, task["force"])

    # Semua statistik dihitung dari JPEG yang tersimpan -> deterministik antar run.
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
    w, h = rgb.size
    mask, ncomp, thr, method = meat_mask(rgb)
    # Masker selalu ditulis ulang (murah & deterministik) agar tidak pernah basi saat aturan masker berubah.
    Image.fromarray(mask.astype(np.uint8) * 255).convert("1").save(mask_path, optimize=True)
    x, y, side = square_roi(mask)

    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    roi_gray = gray[y:y + side, x:x + side]
    lap = ndimage.laplace(roi_gray)
    roi_mask = mask[y:y + side, x:x + side]
    return {
        "image_id": task["image_id"],
        "img1024_path": img_path.relative_to(ds).as_posix(),
        "mask_path": mask_path.relative_to(ds).as_posix(),
        "width1024": w, "height1024": h,
        "roi_x": x, "roi_y": y, "roi_side": side,
        "roi_method": method,
        "n_components": ncomp,
        "sat_threshold": thr,
        "mask_frac_image": round(float(mask.mean()), 4),
        "roi_meat_frac": round(float(roi_mask.mean()), 4),
        "blur_var_roi": round(float(lap.var()), 2),
        "pct_bright_roi": round(float((roi_gray >= BRIGHT_LEVEL).mean() * 100), 2),
        "pct_dark_roi": round(float((roi_gray <= DARK_LEVEL).mean() * 100), 2),
        "phash": f"{phash64(rgb.convert('L')):016x}",
    }


# ---------------------------------------------------------------------------------------------
# Agregasi (proses utama)
# ---------------------------------------------------------------------------------------------
def hamming_pairs(rows: list[dict]) -> list[tuple[int, int, int]]:
    """Semua pasangan lintas group_id dengan jarak Hamming ≤ PHASH_REPORT_MAX."""
    hashes = np.array([int(r["phash"], 16) for r in rows], dtype=np.uint64)
    bytes_ = hashes.view(np.uint8).reshape(-1, 8)
    bits = np.unpackbits(bytes_, axis=1)  # N×64
    groups = np.array([r["group_id"] for r in rows])
    out = []
    for i in range(len(rows)):
        d = (bits[i + 1:] != bits[i]).sum(axis=1)
        js = np.nonzero(d <= PHASH_REPORT_MAX)[0] + i + 1
        for j in js:
            if groups[i] != groups[j]:
                out.append((i, int(j), int(d[j - i - 1])))
    return out


def qc_sheets(rows: list[dict], ds: Path) -> dict[str, bool]:
    """Lembar kontak QC: sampel acak ≥10% per sumber × kelas; latar di luar masker digelapkan, kotak ROI kuning."""
    qc_dir = ds / "interim" / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    for old in qc_dir.glob("qc_*.jpg"):
        old.unlink()
    rng = random.Random(QC_SEED)
    strata: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        strata[(r["source_key"], r["freshness_class"])].append(r)
    sampled = {}
    for (src, cls), items in sorted(strata.items()):
        items = sorted(items, key=lambda r: r["image_id"])
        k = max(1, int(np.ceil(len(items) * QC_FRACTION)))
        pick = rng.sample(items, k)
        # Selalu ikutkan semua foto yang memakai metode cadangan.
        pick += [r for r in items if r["roi_method"] != "otsu_saturation" and r not in pick]
        for r in pick:
            sampled[r["image_id"]] = True
        per_sheet = QC_GRID * QC_GRID
        for s in range(0, len(pick), per_sheet):
            sheet = Image.new("RGB", (QC_GRID * QC_THUMB, QC_GRID * QC_THUMB), (40, 40, 40))
            for k_i, r in enumerate(pick[s:s + per_sheet]):
                with Image.open(ds / r["img1024_path"]) as im:
                    rgb = im.convert("RGB")
                with Image.open(ds / r["mask_path"]) as mm:
                    mask = mm.convert("L")
                dim = Image.blend(rgb, Image.new("RGB", rgb.size, (0, 0, 0)), 0.65)
                vis = Image.composite(rgb, dim, mask)
                dr = ImageDraw.Draw(vis)
                x, y, sd = int(r["roi_x"]), int(r["roi_y"]), int(r["roi_side"])
                dr.rectangle([x, y, x + sd - 1, y + sd - 1], outline=(255, 230, 0), width=6)
                vis.thumbnail((QC_THUMB, QC_THUMB))
                tile = Image.new("RGB", (QC_THUMB, QC_THUMB), (40, 40, 40))
                tile.paste(vis, ((QC_THUMB - vis.width) // 2, (QC_THUMB - vis.height) // 2))
                ImageDraw.Draw(tile).text((4, 4), f"{r['image_id'][-12:]} {r['roi_method'][:5]}", fill=(255, 255, 255))
                sheet.paste(tile, ((k_i % QC_GRID) * QC_THUMB, (k_i // QC_GRID) * QC_THUMB))
            sheet.save(qc_dir / f"qc_{src}_{cls}_{s // per_sheet + 1:02d}.jpg", quality=88)
    return sampled


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", default=str(REPO_ROOT / "dataset"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="hanya N foto pertama (uji coba)")
    ap.add_argument("--force", action="store_true", help="buat ulang img1024 meski sudah ada (masker selalu dibuat ulang)")
    args = ap.parse_args()

    ds = Path(args.dataset_dir)
    lab_csv = ds / "manifest_labels.csv"
    if not lab_csv.exists():
        fail(f"{lab_csv} tidak ditemukan — jalankan training/build_labels.py dulu.")
    with open(lab_csv, encoding="utf-8") as f:
        labels = [r for r in csv.DictReader(f) if r["exclude"] == "0"]
    labels.sort(key=lambda r: r["image_id"])
    if args.limit:
        labels = labels[:args.limit]
    for sub in ("img1024", "mask"):
        (ds / "interim" / sub).mkdir(parents=True, exist_ok=True)

    tasks = [{"dataset_dir": str(ds), "image_id": r["image_id"], "local_path": r["local_path"],
              "force": args.force} for r in labels]
    print(f"Memproses {len(tasks)} foto dengan {args.workers} worker ...", flush=True)
    results = {}
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(process_one, tasks, chunksize=4), 1):
            results[res["image_id"]] = res
            if i % 200 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}", flush=True)

    rows = []
    for r in labels:
        rows.append({"image_id": r["image_id"], "source_key": r["source_key"],
                     "freshness_class": r["freshness_class"], "group_id": r["group_id"],
                     **{k: v for k, v in results[r["image_id"]].items() if k != "image_id"}})

    # Penanda kualitas (§5.5): ditandai, tidak dibuang.
    blur_thr = {}
    for src in sorted({r["source_key"] for r in rows}):
        vals = [r["blur_var_roi"] for r in rows if r["source_key"] == src]
        blur_thr[src] = float(np.percentile(vals, BLUR_FLAG_PERCENTILE))
    for r in rows:
        flags = []
        if r["blur_var_roi"] <= blur_thr[r["source_key"]]:
            flags.append("blur_cek")
        if r["pct_bright_roi"] > EXPOSURE_FLAG_PCT:
            flags.append("terang_cek")
        if r["pct_dark_roi"] > EXPOSURE_FLAG_PCT:
            flags.append("gelap_cek")
        if r["roi_method"] != "otsu_saturation":
            flags.append("roi_cek")
        r["quality_flag"] = "|".join(flags)

    # Deduplikasi hampir identik lintas grup (§5.2).
    pairs = hamming_pairs(rows)
    with open(ds / "interim" / "phash_pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["hamming", "perlu_cek", "image_id_a", "group_a", "class_a", "image_id_b", "group_b", "class_b"])
        for i, j, d in sorted(pairs, key=lambda t: (t[2], rows[t[0]]["image_id"], rows[t[1]]["image_id"])):
            a, b = rows[i], rows[j]
            w.writerow([d, int(d <= PHASH_REVIEW_MAX), a["image_id"], a["group_id"], a["freshness_class"],
                        b["image_id"], b["group_id"], b["freshness_class"]])
    review = Counter()
    for i, j, d in pairs:
        if d <= PHASH_REVIEW_MAX:
            review[rows[i]["image_id"]] += 1
            review[rows[j]["image_id"]] += 1
    for r in rows:
        r["phash_review"] = int(review[r["image_id"]] > 0)

    sampled = qc_sheets(rows, ds)
    for r in rows:
        r["qc_sampled"] = int(sampled.get(r["image_id"], False))

    cols = ["image_id", "source_key", "freshness_class", "group_id", "img1024_path", "mask_path", "width1024",
            "height1024", "roi_x", "roi_y", "roi_side", "roi_method", "n_components", "sat_threshold",
            "mask_frac_image", "roi_meat_frac", "blur_var_roi", "pct_bright_roi", "pct_dark_roi", "phash",
            "phash_review", "quality_flag", "qc_sampled"]
    out_csv = ds / "manifest_preprocess.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    write_report(ds / "preprocess_report.md", rows, pairs, blur_thr)
    print(f"OK: {len(rows)} baris -> {out_csv}")
    return 0


def write_report(path: Path, rows, pairs, blur_thr) -> None:
    L: list[str] = []
    add = L.append
    add("# Laporan Preprocessing CrossChick v1.0")
    add("")
    add("Dibuat oleh `training/preprocess.py` (metode: `penjelasan_metode/01_image_preprocessing.md` §5). "
        "Gambar di `raw/` tidak diubah.")
    add("")
    add(f"Parameter: sisi terpanjang {LONG_SIDE} px (LANCZOS, JPEG q{JPEG_QUALITY} 4:4:4) · margin ROI {ROI_MARGIN:.0%} · "
        f"komponen minimum {MIN_COMPONENT_FRAC:.0%} bingkai · komponen tepi ≥ {BORDER_STRIP_FRAC:.0%} sisi dibuang · "
        f"hue {HUE_EXCLUDE[0]}–{HUE_EXCLUDE[1]} (biru–ungu, skala 0–255) dikeluarkan sebelum Otsu · "
        f"pHash dicatat bila Hamming ≤ {PHASH_REPORT_MAX}, wajib cek bila ≤ {PHASH_REVIEW_MAX}.")
    add("")
    add("## 1. Ringkasan per sumber")
    add("")
    add("| Sumber | Foto | ROI otsu | ROI cadangan | Daging/bingkai (median) | Daging/ROI (median) | Sisi ROI px (median) | Ditandai kualitas | QC sampel |")
    add("|---|---|---|---|---|---|---|---|---|")
    for src in sorted({r["source_key"] for r in rows}):
        s = [r for r in rows if r["source_key"] == src]
        ok = sum(r["roi_method"] == "otsu_saturation" for r in s)
        med = lambda k: float(np.median([float(r[k]) for r in s]))  # noqa: E731
        add(f"| `{src}` | {len(s)} | {ok} | {len(s) - ok} | {med('mask_frac_image'):.2f} | {med('roi_meat_frac'):.2f} | "
            f"{med('roi_side'):.0f} | {sum(bool(r['quality_flag']) for r in s)} | {sum(r['qc_sampled'] for r in s)} |")
    add("")
    add("## 2. Penanda kualitas (ditandai, tidak dibuang)")
    add("")
    flags = Counter(f for r in rows for f in r["quality_flag"].split("|") if f)
    add("| Penanda | Jumlah | Aturan |")
    add("|---|---|---|")
    add(f"| `blur_cek` | {flags['blur_cek']} | variance of Laplacian ROI ≤ persentil {BLUR_FLAG_PERCENTILE:g} per sumber "
        f"({', '.join(f'{k}: {v:.1f}' for k, v in blur_thr.items())}) |")
    add(f"| `terang_cek` | {flags['terang_cek']} | > {EXPOSURE_FLAG_PCT:g}% piksel ROI ≥ {BRIGHT_LEVEL} |")
    add(f"| `gelap_cek` | {flags['gelap_cek']} | > {EXPOSURE_FLAG_PCT:g}% piksel ROI ≤ {DARK_LEVEL} |")
    add(f"| `roi_cek` | {flags['roi_cek']} | ROI memakai metode cadangan |")
    add("")
    add("## 3. Hampir identik lintas grup (pHash)")
    add("")
    review = [p for p in pairs if p[2] <= PHASH_REVIEW_MAX]
    hist = Counter(p[2] for p in pairs)
    add(f"Pasangan lintas grup dengan Hamming ≤ {PHASH_REPORT_MAX}: **{len(pairs)}**; "
        f"wajib cek manual (≤ {PHASH_REVIEW_MAX}): **{len(review)}**. Daftar lengkap: `interim/phash_pairs.csv`.")
    add("")
    add("| Hamming | " + " | ".join(str(d) for d in range(PHASH_REPORT_MAX + 1)) + " |")
    add("|---|" + "---|" * (PHASH_REPORT_MAX + 1))
    add("| Pasangan | " + " | ".join(str(hist.get(d, 0)) for d in range(PHASH_REPORT_MAX + 1)) + " |")
    cross_class = sum(1 for i, j, d in review if rows[i]["freshness_class"] != rows[j]["freshness_class"])
    add("")
    add(f"Dari kandidat wajib cek, **{cross_class}** pasangan berbeda kelas (paling berisiko bila foto yang sama).")
    add("")
    add("## 4. Kontrol kualitas manual")
    add("")
    add("Lembar kontak di `interim/qc/`: latar di luar masker digelapkan, kotak ROI berwarna kuning. Periksa: "
        "(a) kotak memuat seluruh daging, (b) noda/meja tidak ikut masuk masker, (c) daging gelap/pucat tidak hilang "
        "dari masker. Foto bermasalah → koreksi kotak manual sebelum training.")
    add("")
    path.write_text("\n".join(L), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
