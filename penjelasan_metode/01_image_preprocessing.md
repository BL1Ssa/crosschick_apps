# Metode Image Preprocessing — CrossChick v1.0

> **Untuk:** tim pengembang dan dosen pembimbing (bahan BAB 3 Metodologi).
> **Versi:** 2 — 27 November 2026.
> **Status:** tahap offline (§5) **sudah diterapkan** di `training/preprocess.py`. Semua usulan §8 disetujui tim
> (27 Nov). Hasil dan penyesuaian implementasi ada di §10. Data mentah di `dataset/raw/` tidak pernah diubah.

---

## 1. Tujuan dan prinsip

Preprocessing menyiapkan foto supaya model MobileNetV4-Conv-Small (input 224×224) belajar dari **kondisi daging**,
bukan dari hal lain di dalam foto. Ada empat prinsip yang dipegang:

1. **Train = serve.** Setiap langkah yang mengubah piksel saat training harus punya padanan yang identik di aplikasi
   (Kotlin + C++). Kalau tidak, akurasi yang dilaporkan tidak berlaku di HP pengguna.
2. **Warna adalah sinyal.** Perubahan warna daging (pucat, keabuan, kekuningan, kehijauan) adalah ciri utama
   penurunan kesegaran. Langkah yang mengubah warna tidak dipakai.
3. **Data mentah tidak diubah.** Semua hasil disimpan terpisah (`dataset/interim/`) dan dicatat di manifest, sehingga
   seluruh proses dapat diulang dari awal.
4. **Cegah kebocoran dan jalan pintas.** Foto yang sama atau sangat mirip tidak boleh berada di data latih dan data uji
   sekaligus. Model juga tidak boleh menebak kelas dari latar foto.

## 2. Data masukan

| Sumber | Isi | Kamera (EXIF) | Ukuran asli | Foto dipakai* | Catatan penting |
|---|---|---|---|---|---|
| `MD_CQE_2023` | potongan daging, 5 sampel, deret waktu 14,5 jam | vivo 1917 | 4000×3000 | 659 | 20 foto sudah di-crop oleh pembuat dataset |
| `MD_CBR_2026` | dada fillet tanpa kulit | Samsung SM-M025F | 4160×3120 | 1.000 | kelas sama dengan hari pemotretan |
| `MD_CGB_2025` | sayap (hingga 4 potong per foto) | moto g85 5G | 4096×3072 (7 foto HDR 6560×3690) | 999 | 993 foto mode burst |

\* Setelah 42 duplikat identik dibuang (`dataset/manifest_labels.csv`, kolom `exclude`).

Temuan dari inspeksi data yang menentukan desain preprocessing:

- **Orientasi EXIF bervariasi** (nilai 1, 3, 6, 8) di ketiga sumber. Contoh: 484 foto `MD_CBR` tersimpan terbalik 180°.
- **Daging hanya mengisi ±20–35% bingkai**, sisanya kertas alas.
- **Latar berbeda menurut kelas atau waktu.** Noda di kertas `MD_CQE` bertambah seiring waktu. Foto Bad `MD_CBR`
  memperlihatkan tepi meja kayu. Kertas pada foto Bad `MD_CGB` penuh noda lama. Kondisi ini membuka risiko
  *shortcut learning*: model menebak kelas dari latar, bukan dari daging (Geirhos dkk., 2020).
- **White balance berbeda** antar HP dan antar sesi pemotretan.
- **Tidak ada foto yang diambil dengan Samsung A31**, HP uji aplikasi ini.

## 3. Alur di aplikasi yang harus ditiru

```
Foto pengguna (JPEG)
 → ImageUtils.loadBitmap (Kotlin): ImageDecoder menerapkan orientasi EXIF, sisi terpanjang ≤ 1024 px
 → CropResize (C++): center-crop persegi 1:1 → resize bilinear (half-pixel) ke 224×224
 → Model: Rescaling(1/255) + Normalization ImageNet (di dalam model) → MobileNetV4-Conv-S
```

Akibatnya, pipeline training harus melewati tahap yang sama: **orientasi EXIF → ≤ 1024 px → crop persegi → bilinear
224**. Foto 12 MP tidak diperkecil langsung ke 224, karena aplikasi tidak pernah menerima foto 12 MP.

## 4. Rujukan: resep resmi MobileNetV4-Conv-S

| Item | Paper (Qin dkk., 2024; Lampiran C & Tabel 10) | Checkpoint timm yang dipakai (`mobilenetv4_conv_small.e2400_r224_in1k`) |
|---|---|---|
| Resolusi | 224 | train 224, test 256 |
| Crop | *Inception crop* (random resized crop) | `crop_pct` 0,875 (test 0,95), center |
| Interpolasi | tidak disebutkan | bicubic |
| Normalisasi | tidak disebutkan | mean (0,485; 0,456; 0,406), std (0,229; 0,224; 0,225) |
| Augmentasi | flip horizontal + RandAugment (p = 0,5; 2 operasi; magnitude 9; tanpa Cutout). Mixup/CutMix **tidak** dipakai untuk Conv-S. Intensitas augmentasi disesuaikan dengan ukuran model | tidak dipublikasikan rinci |
| Optimasi | AdamW, lr 0,002, batch 4096, weight decay 0,01, warmup 5 epoch + cosine, label smoothing 0,1, dropout 0,3, stochastic depth 0, EMA 0,9999 | — |
| Akurasi ImageNet top-1 | 73,8% (75,5% dengan distilasi) | 73,76% (224), 74,62% (256) |

Catatan: Tabel 10 paper mencantumkan 9.600 epoch dan β1 = 0,6 untuk Conv-S, berbeda dengan kolom model lain (500
epoch, β1 = 0,9). Angka ini kemungkinan salah ketik dan tidak dipakai sebagai acuan.

**Adaptasi untuk penelitian ini.** Resep di atas dirancang untuk melatih model dari nol di ImageNet (±1,28 juta citra,
1.000 kelas). Penelitian ini melakukan *fine-tuning* pada ±2.650 citra dengan 2 kelas dan warna sebagai sinyal utama.
Karena itu:

- **Normalisasi ImageNet dipertahankan**, karena sama dengan statistik bobot pretrained. Normalisasi ini sudah ada di
  dalam model.
- **Resolusi 224 dipertahankan**, karena sama dengan kontrak input aplikasi. Resolusi 256 menambah akurasi ImageNet
  0,86 poin, tetapi butuh ±1,3× komputasi dan tidak sesuai kontrak input.
- **Augmentasi diringankan dan operasi warna dikeluarkan** (§6).
- **Mixup/CutMix tetap tidak dipakai**, sama dengan paper untuk Conv-S.
- **Interpolasi bilinear**, bukan bicubic, karena mengikuti C++ `CropResize`. Bobot pretrained beradaptasi saat
  fine-tuning.

## 5. Tahap offline (dijalankan sekali)

Input tahap ini adalah `dataset/manifest_labels.csv`: hanya baris dengan `exclude = 0`, dan `group_id` dipakai untuk
split. Hasil seperti koordinat ROI, penanda kualitas, dan pHash ditulis ke manifest preprocessing terpisah yang
digabung lewat `image_id`.

### 5.1 Koreksi orientasi EXIF — **WAJIB**

- **Apa:** piksel diputar/dicerminkan sesuai tag Orientation, lalu tag dihapus (Pillow `ImageOps.exif_transpose`).
- **Mengapa:** decoder TensorFlow (`tf.io.decode_jpeg`) tidak membaca tag Orientation, sedangkan aplikasi menerapkannya.
  Tanpa langkah ini, sebagian foto dilatih dalam posisi miring atau terbalik, sementara di aplikasi posisinya tegak.
- **Catatan:** 20 foto `MD_CQE` (folder `03.00 PM`) memiliki tag Orientation = 0 (tidak valid) dan diperlakukan sebagai
  tanpa rotasi.

### 5.2 Deduplikasi — **WAJIB**, sebelum pembagian data

- **Identik (SHA-256):** 42 salinan sudah ditandai `exclude = 1` di `manifest_labels.csv`.
- **Hampir identik (pHash 64-bit):** dihitung pada gambar 1024 px. Pasangan **lintas grup** dengan jarak Hamming kecil
  diperiksa manual. Ambang ditetapkan setelah melihat distribusi jarak, misalnya ≤ 6. Bila ternyata foto yang sama,
  salah satunya dibuang. Pasangan di dalam grup yang sama tidak dibuang karena split per grup sudah mencegah kebocoran.
  Bobot sampelnya diatur di §5.6.
- **Dasar:** Bramantyo dkk. (2026) membuang 4.907 dari 11.163 citra (43,95%) dengan pHash sebelum pembagian data.

### 5.3 Pengecilan ke 1024 px — **WAJIB**

- **Apa:** sisi terpanjang diperkecil menjadi 1024 px dengan filter antialias (Pillow LANCZOS), lalu disimpan sebagai
  JPEG kualitas 95 di `dataset/interim/img1024/`.
- **Mengapa:** meniru `ImageUtils.loadBitmap` di aplikasi, sekaligus mempercepat pembacaan data saat training.
- **Verifikasi train = serve:** tensor 224×224 dari pipeline Python dibandingkan dengan keluaran C++ `CropResize`
  (CLI `classify_image`) pada minimal 20 foto yang sama, dan selisih pikselnya dilaporkan. Filter pengecilan di
  `ImageDecoder` Android tidak didokumentasikan rinci, jadi perbandingan juga dilakukan dengan foto yang diproses di HP.

### 5.4 ROI persegi di sekitar daging — **DISARANKAN (prioritas tinggi)**

- **Apa:** membuat masker daging, lalu kotak persegi yang memuat semua potongan daging ditambah margin. Hasilnya
  disimpan sebagai **koordinat** (x, y, sisi) di manifest, **bukan** sebagai gambar baru.
- **Cara** (pada gambar 1024 px):
  1. Ubah ke ruang warna HSV. Daging lebih jenuh (saturasi tinggi) daripada kertas putih atau abu-abu.
  2. **Gerbang hue:** piksel berwarna biru–ungu (hue 130–200 pada skala 0–255) diberi saturasi 0, karena tidak mungkin
     daging. Rentang ini ditetapkan dari pengukuran: noda air di kertas `MD_CQE` ber-hue 158–169, sedangkan daging
     ketiga sumber ber-hue 0–25 dan 240–255 (§10).
  3. Tentukan ambang saturasi dengan metode Otsu (Otsu, 1979) untuk mendapat masker biner, lalu bersihkan bintik
     dengan operasi morfologi (*opening/closing*) dan isi lubang.
  4. Simpan komponen terhubung dengan luas ≥ 1% bingkai. Noda darah kecil di kertas tersaring oleh syarat luas ini.
     Komponen yang menempel di tepi sepanjang ≥ 40% satu sisi dianggap latar (mis. tepi meja) dan dibuang.
  5. Kotak persegi = kotak pembatas gabungan semua komponen, diperbesar margin 12%, lalu digeser agar tetap berada di
     dalam gambar. Sisi kotak dibatasi sisi pendek gambar.
  6. GrabCut (Rother dkk., 2004) disiapkan sebagai penghalus bila masker meragukan. Dalam implementasi **tidak
     dipakai**, karena hasil langkah 1–5 sudah lolos QC dan OpenCV tidak tersedia di lingkungan training.
- **Kontrol kualitas:** lembar kontak (thumbnail + kotak) diperiksa manual untuk minimal 10% foto, terstratifikasi per
  sumber × kelas. Sebagai pembanding, Bramantyo dkk. (2026) memeriksa ±11% masker. Foto yang gagal diberi kotak manual.
- **Mengapa:** (a) bila daging hanya ±20–35% bingkai, detail teksturnya hilang setelah diperkecil ke 224 px;
  (b) porsi latar, yang berbeda per kelas, berkurang sehingga risiko *shortcut* menurun.
- **Padanan di aplikasi (agar train = serve):** **overlay panduan foto** berbentuk kotak persegi dengan instruksi
  "isi kotak dengan daging". Center-crop di C++ lalu menghasilkan framing yang mirip dengan ROI saat training. Panduan
  foto sudah termasuk lingkup v1.0 (CLAUDE.md §9).
- **Risiko:** noda darah yang besar (terutama di `MD_CGB`) dapat terdeteksi sebagai daging. Kasus ini ditangkap saat
  kontrol kualitas. Foto berisi beberapa potong (`MD_CGB`) menghasilkan kotak yang lebih besar.

### 5.5 Penanda kualitas foto — **DISARANKAN**

- **Blur:** *variance of Laplacian* pada citra grayscale 1024 px (Pech-Pacheco dkk., 2000).
- **Eksposur:** persentase piksel ≥ 250 (terlalu terang) dan ≤ 5 (terlalu gelap).
- Foto hanya **ditandai**, tidak dibuang otomatis. Foto pada persentil terendah diperiksa manual. Ambang yang sama
  dipakai untuk *quality gate* di aplikasi (lingkup v1.0: "gelap/buram"), sehingga standar foto di training dan di
  aplikasi sama.

### 5.6 Penyeimbangan per sumber — **WAJIB**

- Bobot sampel diatur supaya total bobot setiap kombinasi **sumber × kelas** sama. Di dalam satu sumber, foto dari
  grup besar (misalnya burst berisi ±100 foto) diberi bobot lebih kecil agar satu adegan tidak mendominasi.
- **Mengapa:** tanpa penyeimbangan, model dapat belajar mengenali **asal dataset**, bukan kesegaran. Liu & He (2025)
  menunjukkan model dapat menebak asal gambar dari tiga dataset dengan akurasi 84,7%, padahal tebakan acak 33,3%.

### 5.7 Tanpa koreksi warna — **DEFAULT**

- Tidak ada koreksi white balance, gray-world, histogram equalization, maupun CLAHE.
- **Mengapa:** warna adalah sinyal. Koreksi berbasis kertas putih juga tidak dapat dilakukan di aplikasi, karena alas
  daging milik pengguna beragam. Perbedaan warna antar HP diuji lewat eksperimen ablation (§7).

## 6. Tahap online (augmentasi saat training, hanya untuk data latih)

| Operasi | Parameter | Dasar |
|---|---|---|
| Random-resized crop **di dalam kotak ROI** | skala area 0,5–1,0, rasio sisi 0,9–1,1, lalu bilinear ke 224 | *Inception crop* (Szegedy dkk., 2015) seperti di paper MNv4, tetapi rentang skalanya dipersempit karena objek kecil. Perbedaan ukuran objek antara train dan test menurunkan akurasi (Touvron dkk., 2019) |
| Flip horizontal dan vertikal | p = 0,5 masing-masing | flip horizontal ada di paper; flip vertikal sah karena daging difoto dari atas |
| Rotasi | ±15° | kode sekarang `RandomRotation(0.1)` = ±36° → dikecilkan |
| Translasi | ±10% | sudah ada di `training/dataset.py` |
| Brightness / contrast | ±8% / ±10% | sudah ada; mensimulasikan perbedaan eksposur, bukan perubahan warna |
| RandAugment terbatas | 2 operasi, p = 0,5, magnitude rendah; hanya Rotate, ShearX/Y, TranslateX/Y, Brightness, Contrast, Identity | Cubuk dkk. (2020); paper MNv4 memakai p = 0,5, 2 operasi untuk Conv-S |

**Dikeluarkan:** operasi Color, Solarize, Posterize, Equalize, AutoContrast, Invert, dan Cutout, karena mengubah warna
atau menutup bagian daging. Mixup (Zhang dkk., 2018) dan CutMix (Yun dkk., 2019) juga dikeluarkan karena mencampur warna
dua foto sekaligus target waktunya. Daftar operasi di atas diimplementasikan secara eksplisit, bukan memakai lapisan
RandAugment bawaan, agar operasi warna pasti tidak ikut.

**Catatan untuk tahap training** (dibahas rinci di dokumen training):

- Label smoothing 0,1 mengikuti paper. Karena label smoothing memengaruhi kalibrasi probabilitas (Müller dkk., 2019),
  ECE diukur dan *temperature scaling* diterapkan bila perlu (Guo dkk., 2017).
- Dropout 0,3 mengikuti paper (kode sekarang 0,2).
- EMA bobot memakai decay 0,999. Nilai 0,9999 di paper dirancang untuk ratusan ribu langkah, sedangkan fine-tuning di
  sini hanya ±3–4 ribu langkah.
- BatchNorm tetap dibekukan saat fine-tuning, sesuai kode yang sudah ada.

## 7. Validasi metode preprocessing (bahan BAB 4)

1. **Konsistensi train = serve** (§5.3): selisih tensor Python vs C++ pada foto yang sama.
2. **Uji "latar saja":** bagian daging pada foto uji ditutup warna abu-abu berdasarkan masker, lalu diprediksi. Bila
   akurasinya jauh di atas tebakan acak (50%), berarti model memakai latar (*shortcut*). Uji ini dilakukan per sumber.
3. **Ablation** (satu faktor diubah, faktor lain dan split tetap sama):
   - ROI vs full-frame;
   - *jitter* gain white balance per kanal ±6% vs tanpa, untuk mensimulasikan perbedaan HP/AWB;
   - penggantian latar vs tanpa: daging dipotong dengan masker lalu ditempel ke foto alas kosong (nampan, piring,
     talenan, plastik) yang difoto tim dengan A31;
   - RandAugment terbatas vs augmentasi dasar.
4. **Metrik penentu:** *false-fresh rate* (tidak segar yang diprediksi segar) dan macro-F1 pada evaluasi
   leave-one-dataset-out. Untuk head waktu, MAE dalam jam pada evaluasi leave-one-sample-out `MD_CQE`.

## 8. Keputusan yang perlu diambil tim

| # | Keputusan | Usulan |
|---|---|---|
| 1 | Pakai ROI (§5.4)? | **Ya**, bersama overlay panduan foto di aplikasi |
| 2 | Pakai penanda kualitas (§5.5)? | **Ya**, hanya ditandai lalu diperiksa manual |
| 3 | `MD_CGB_2025` (burst) dipakai? | **Ya** dengan bobot per grup; hasil dilaporkan dengan dan tanpa `MD_CGB` |
| 4 | Ablation mana yang dijalankan (waktu sampai 15 Des)? | Urutan prioritas: uji latar saja (wajib) → ROI vs full-frame → jitter WB → penggantian latar |
| 5 | Memotret alas kosong dengan A31? | Hanya bila ablation penggantian latar dijalankan |

## 9. Keterbatasan

- Label kelas berasal dari pembuat dataset dan **tidak divalidasi dengan uji laboratorium**. Waktu simpan dihitung
  sejak foto pertama, bukan sejak ayam dipotong, dan suhu ruangnya tidak diketahui.
- Ketiga sumber berasal dari satu kelompok peneliti di India dan difoto dengan tiga HP yang berbeda dari HP uji (A31).
- ROI otomatis dapat keliru pada foto bernoda darah, sementara kontrol kualitas manual hanya mencakup sampel.
- Panduan foto di aplikasi bergantung pada kepatuhan pengguna.
- **Atribusi CC BY 4.0:** gambar dari ketiga sumber diubah (orientasi, ukuran, crop). Hal ini wajib disebutkan bersama
  sitasi dataset di skripsi dan README.

## 10. Implementasi dan hasil (27 November 2026)

Script: `training/preprocess.py` (numpy, scipy, Pillow). Hasil: `dataset/manifest_preprocess.csv`,
`dataset/preprocess_report.md`, `dataset/interim/{img1024,mask,qc}/`. Catatan QC: `dataset/interim/qc/QC_NOTES.md`.

| Langkah | Hasil |
|---|---|
| EXIF + 1024 px | 2.658 foto; JPEG q95 4:4:4 (±516 MB) |
| Masker & ROI | 2.658/2.658 memakai metode utama (tanpa cadangan). Median sisi ROI: MD_CBR 605, MD_CGB 768, MD_CQE 646 px. Median porsi daging dalam ROI 0,31–0,39 |
| Penanda kualitas | `blur_cek` 54, `terang_cek` 1, `gelap_cek` 0 (ditandai, tidak dibuang) |
| pHash lintas grup | 33 kandidat (Hamming ≤ 6) diperiksa visual: **tidak ada duplikat**, 0 dibuang |

**Penyesuaian dari rencana, beserta alasannya:**

1. **Gerbang hue ditambahkan** (§5.4 langkah 2). Pada putaran pertama, masker `MD_CQE` kelas segar terbalik di banyak
   foto: noda air biru-ungu di kertas lebih jenuh daripada daging segar yang pucat, sehingga noda terbaca sebagai
   daging. Setelah gerbang hue, masker benar pada pemeriksaan ulang.
2. **Unit split di dalam sumber = sesi pemotretan.** Pemeriksaan pasangan pHash menunjukkan potongan daging yang sama
   difoto ulang di beberapa klaster waktu (`MD_CBR`) dan beberapa burst (`MD_CGB`). Klaster/burst tidak independen,
   sehingga split di dalam sumber memakai sesi (jeda > 10 menit): `MD_CBR` 3 sesi, `MD_CGB` 4 sesi. Karena sesi
   `MD_CBR` identik dengan kelas, evaluasi utama tetap leave-one-dataset-out, dan head waktu dievaluasi
   leave-one-sample-out pada `MD_CQE` (sampel A–E = potongan fisik berbeda). Klaster/burst tetap dipakai untuk
   pembobotan sampel (§5.6).
3. **pHash kurang diskriminatif** untuk foto berkomposisi seragam (kertas putih + objek di tengah): ada 1.990 pasangan
   lintas grup ber-Hamming ≤ 10, padahal pada pemeriksaan visual tidak satu pun yang merupakan duplikat. Penyaring
   duplikat utama tetap SHA-256 (42 dibuang), sedangkan pHash berfungsi sebagai alat bantu pemeriksaan manual.

## Referensi

- Bramantyo, H. A., Faridi, M. A., Chen, R., Harris, C., & Sun, Y. (2026). *Deep Learning-Based Meat Freshness
  Detection with Segmentation and OOD-Aware Classification*. arXiv:2603.00368.
- Cubuk, E. D., Zoph, B., Shlens, J., & Le, Q. V. (2020). RandAugment: Practical automated data augmentation with a
  reduced search space. *CVPR Workshops*.
- Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020). Shortcut
  learning in deep neural networks. *Nature Machine Intelligence*, 2, 665–673.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
- Liu, Z., & He, K. (2025). A decade's battle on dataset bias: Are we there yet? *ICLR*. arXiv:2403.08632.
- Müller, R., Kornblith, S., & Hinton, G. (2019). When does label smoothing help? *NeurIPS*.
- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and
  Cybernetics*, 9(1), 62–66.
- Pech-Pacheco, J. L., Cristóbal, G., Chamorro-Martínez, J., & Fernández-Valdivia, J. (2000). Diatom autofocusing in
  brightfield microscopy: A comparative study. *ICPR*.
- Qin, D., dkk. (2024). MobileNetV4: Universal models for the mobile ecosystem. *ECCV*. arXiv:2404.10518.
- Rother, C., Kolmogorov, V., & Blake, A. (2004). "GrabCut": Interactive foreground extraction using iterated graph
  cuts. *ACM Transactions on Graphics (SIGGRAPH)*, 23(3), 309–314.
- Szegedy, C., dkk. (2015). Going deeper with convolutions. *CVPR*.
- Touvron, H., Vedaldi, A., Douze, M., & Jégou, H. (2019). Fixing the train-test resolution discrepancy. *NeurIPS*.
- Wightman, R. *PyTorch Image Models (timm)* — checkpoint `timm/mobilenetv4_conv_small.e2400_r224_in1k`, Hugging Face.
- Yun, S., Han, D., Oh, S. J., Chun, S., Choe, J., & Yoo, Y. (2019). CutMix: Regularization strategy to train strong
  classifiers with localizable features. *ICCV*.
- Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). mixup: Beyond empirical risk minimization. *ICLR*.

**Dataset:**

- Sarkar, T., Choudhury, T., Bansal, N., & Madan, R. (2023). *Dataset for Chicken Quality Evaluation* (Versi 1).
  Mendeley Data. https://doi.org/10.17632/7bbph66tn9.1
- Islam, S. T., & Sarkar, T. (2026). *Good and bad classification of chicken breast (Gallus gallus domesticus)*
  (Versi 1). Mendeley Data. https://doi.org/10.17632/myp3sd2zkh.1
- Guchhait, A., & Sarkar, T. (2025). *Good and Bad classification of chicken (Gallus gallus domesticus)* (Versi 1).
  Mendeley Data. https://doi.org/10.17632/f9fpcn3rfp.1
