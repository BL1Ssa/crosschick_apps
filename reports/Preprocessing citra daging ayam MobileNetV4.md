# Gerbang terlatih dan foto A31 menyelamatkan CrossChick

Masalah utama CrossChick ada pada **data, bukan pada preprocessing**. Model belum pernah melihat tangan, meja, kardus, atau ayam pasar Indonesia yang difoto dengan Samsung A31, dan rumus warna atau olah gambar apa pun tidak bisa menambahkan informasi yang memang tidak ada. Untuk menolak benda bukan ayam, aturan warna HSV cukup menjadi saringan awal. Keputusan "ini ayam mentah atau bukan" diserahkan ke **kepala gerbang kecil** yang menempel pada fitur MobileNetV4 yang sudah ada dan dilatih dengan contoh negatif (metode *Outlier Exposure*), ditambah pemeriksaan jarak **kNN** ke foto ayam yang sudah dikenal. Untuk kestabilan, sebagian besar loncatan berasal dari tiga hal yang bisa diperbaiki di aplikasi tanpa melatih ulang: rumus tampilan yang membuat **1 jam tebakan t̂ = 10 poin persen**, halaman hasil yang menilai **satu frame saja**, dan kamera yang **tidak mengunci exposure dan white balance**. Ayam beku-cair memang di luar data latih dan tepi yang menguning tidak bisa dibaca sebagai tanda busuk. Meski begitu, setelah berjam-jam di suhu ruang, skor rendah (41–65%) justru lebih masuk akal daripada 80–100%. Target akurasi 86–90% **hanya realistis bila protokol ujinya disebut**. Di dalam satu sumber target itu sudah tercapai (90,9–100%). Lintas sumber angkanya masih jauh (18–66%), dan trik training hanya menambah ±2–4 poin. Untuk foto A31 di pasar, target baru masuk akal setelah foto A31 dua kelas dipakai menyetel model lalu diuji pada potongan lain. Membuktikan batas bawah 86–87% secara statistik butuh ±150 sampel independen dengan akurasi teramati 92%, dan jumlah itu tidak bisa dikumpulkan dari 1 ekor ayam dalam 2 minggu. Langkah pertama dilakukan hari ini juga: mulai memotret ayam (dari segar sampai tidak segar) dan benda bukan ayam dengan A31, karena semua perbaikan lain bergantung pada foto itu.

## Aturan warna gagal karena tidak pernah melihat tangan atau meja

### Menyetel ulang ambang HSV tidak akan menolong

Pemeriksa "bukan daging" saat ini menghitung bagian piksel di kotak yang warnanya masuk rentang daging (hue 0–50° atau ≥ 320°, S ≥ 0,14, V ≥ 0,10). Hasil diblokir bila bagian itu di bawah **0,40**. Skrip `training/calibrate_quality_gate.py` memilih ambang S dan V dengan **Youden J**, yaitu ambang yang memberi selisih terbesar antara "benar terdeteksi" dan "salah terdeteksi". Acuannya adalah masker preprocessing, padahal masker itu sendiri dibuat oleh aturan warna (gerbang hue + Otsu) pada foto India. Akibatnya, "kunci jawaban" untuk menyetel ambang tidak memuat satu pun piksel kulit tangan, kayu, kardus, atau daging lain. Contoh negatifnya hanya latar foto India. Youden J memang memilih ambang terbaik, tetapi hanya untuk data yang diberikan kepadanya. Kulit manusia, kayu, kardus, dan daging sapi juga berada di rentang hue yang sama dengan ayam mentah, sehingga tidak ada ambang warna per piksel yang mampu memisahkannya. (Ini penalaran dari cara kerja aturan, bukan hasil ukur.) Ambang 0,40 pun sudah terjepit dari dua sisi. Keyboard pada uji A31 punya fraksi 0,384, hanya 0,016 di bawah ambang. Sebaliknya, median fraksi foto latih India hanya 0,37 karena difoto dari jauh, jadi menaikkan ambang lagi akan menolak ayam asli.

Di sisi model, keyakinan softmax tidak bisa dipakai sebagai penolak. Model hanya mengenal dua kelas dan wajib memilih salah satunya, sehingga mouse mendapat 94–95% "segar". Studi kesegaran daging yang paling mirip memakai MobileNetV3-Small dengan 4 kelas. Pada model itu, keyakinan tertinggi (MSP) masih meloloskan **24% gambar bukan daging yang mudah**, seperti nampan kosong, talenan, dan latar saja, bila 95% gambar daging harus diterima. Skor *energy* menurunkannya ke 13% dan ODIN ke 11% ([Bramantyo dkk., 2026](https://arxiv.org/html/2603.00368v1)). CrossChick hanya punya 2 kelas dan dilatih dengan *label smoothing* 0,1, jadi rentang keyakinannya lebih sempit lagi. Benda yang harus ditolaknya (kulit, daging lain) juga jauh lebih mirip ayam daripada nampan kosong.

### Kepala "ayam atau bukan" di atas fitur yang sudah ada

Cara dengan bukti paling kuat untuk membuat model kecil berani berkata "ini bukan bagian saya" adalah **Outlier Exposure (OE)**. Model dilatih ulang sebentar dengan tambahan gambar "bukan kelas mana pun", dan untuk gambar itu model diarahkan menjawab ragu. Pada CIFAR-10, OE menurunkan **FPR95** (persen gambar asing yang lolos) dari **34,9% menjadi 9,5%**, dan pada Tiny ImageNet dari 66,3% menjadi 14,0%. Hasil itu dicapai dengan 10 epoch fine-tuning saja, sementara galat klasifikasi hanya naik dari 5,16% ke 5,27% ([Hendrycks dkk., 2019](https://ar5iv.labs.arxiv.org/html/1812.04606)). Studi yang sama menunjukkan bahwa **ragam kategori lebih penting daripada jumlah gambar**. Menambah kelas negatif dari 10 ke 30 menaikkan AUPR dari 78,5% ke 85,1%, tetapi dari 30 ke 50 kelas hanya naik ke 85,3%. Negatif buatan seperti noise acak tidak berguna untuk gambar nyata. Batasannya jelas: data negatif terutama menolong bila benda asing saat uji mirip dengan negatif saat latih ([OpenOOD v1.5](https://arxiv.org/html/2306.09301)). Kondisi ini cocok untuk CrossChick karena kategori kegagalannya sudah diketahui, yaitu tangan, badan, meja, keyboard, mouse, kardus, kayu, dan daging lain.

Bentuk yang paling hemat adalah **kepala gerbang** bernama `is_chicken`. Bentuknya lapisan Dense kecil, dengan output sigmoid atau 3 pilihan (ayam / daging lain / bukan daging), di atas embedding 1.280 dimensi yang sudah dihitung MobileNetV4 (`HEAD_CHANNELS = 1280` di `training/mobilenetv4.py`). Backbone dibekukan, jadi tidak ada CNN kedua yang dijalankan dan biaya tambahannya hampir nol. Output `freshness_class` dan `storage_h` juga tetap identik bit per bit, sehingga `calibration.json` dan hasil 42 foto pasar tetap sah. Perubahan kodenya terbatas: signature `serve` mendapat satu output bernama baru, enum `Out` di `freshness_jni.cpp` diselaraskan dengan `FreshnessNative.kt`, dan kode status baru di `FreshnessScorer` ditaruh di akhir enum sesuai aturan proyek.

Dua alternatif lain lebih berisiko sebelum 15 Desember. Menambah kelas ketiga ke `freshness_class` mengubah kontrak output dan memaksa validasi ulang kesegaran. Model gerbang terpisah menambah 6–20 ms per frame di HP yang lebih baru. Contohnya EfficientNet-Lite0 int8 butuh 10,08 ms di Pixel 6 ([MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/image_classifier)) dan MobileNetV3-Small 6,36 ms di Galaxy A55 ([Bramantyo dkk., 2026](https://arxiv.org/html/2603.00368v1)). Angka untuk A31 belum ada.

Lapis kedua adalah **kNN** (*k-nearest neighbors*). Embedding foto baru dinormalkan lalu dibandingkan dengan embedding foto ayam yang disimpan di assets. Bila kemiripan dengan tetangga ke-k terlalu rendah, foto ditolak sebagai "tidak dikenali". Pada data kecil seperti CIFAR-10, kNN adalah metode terbaik untuk benda asing yang mirip di antara metode yang tidak perlu melatih ulang (AUROC **90,64**). Mahalanobis jauh tertinggal, misalnya hanya 55,44 pada ImageNet ([OpenOOD v1.5](https://arxiv.org/html/2306.09301)). Ambang kNN dipilih hanya dari foto ayam: 95% foto ayam harus lolos. Bank yang berisi 1% data latih sudah memberi hasil serupa dengan bank penuh ([Sun dkk., 2022](https://ar5iv.labs.arxiv.org/html/2204.06507)). Untuk ±2.658 vektor 1.280 dimensi, hitungannya sekitar 3,4 juta perkalian per frame, kecil dibanding CNN (perkiraan, belum diukur di A31).

Ada satu jebakan khusus CrossChick. Uji lintas sumber gagal, jadi ayam lokal yang difoto A31 bisa tampak "asing" bagi bank yang hanya berisi foto India. Karena itu **embedding ayam A31 wajib dimasukkan ke bank**, dan langkah ini tidak butuh label kesegaran. kNN hanya mengukur "mirip ayam yang dikenal" dan tidak bisa disetel untuk menolak kulit atau sapi. Jadi kNN melengkapi kepala gerbang, bukan menggantikannya.

| Opsi | Cara kerja singkat | Biaya di HP | Penilaian |
|---|---|---|---|
| Aturan HSV (sekarang) | fraksi piksel berwarna daging | ±0 ms | pertahankan sebagai saringan awal, jangan jadi pemutus |
| MSP / energy | keyakinan atau logit model 2 kelas | 0 ms | lemah; energy butuh output logit baru; hanya pembanding di BAB 4 |
| ODIN | mengganggu input memakai gradien | butuh *backward pass* | tidak praktis di TFLite |
| **Kepala gerbang + OE** | Dense kecil di embedding 1.280-d, dilatih dengan negatif | ≈0 ms | **pilihan utama** |
| **kNN embedding** | jarak ke bank embedding ayam (India + A31) | ±3,4 juta kali-tambah | **lapis kedua** |
| Model gerbang terpisah | MobileNetV3-S / EfficientNet-Lite0 | 6–20 ms (HP baru) | cadangan bila kepala gerbang gagal |
| Segmentasi dulu | MediaPipe multiclass (ada kelas kulit) | 218 ms CPU Pixel 6 | terlalu lambat, tanpa kelas makanan |
| MobileCLIP zero-shot | mencocokkan gambar dengan teks | belum ada versi Android | lisensi hanya riset, tidak boleh di Play |

Dua baris terakhir bersumber dari [MediaPipe Image Segmenter](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter), yang mencatat 217,76 ms di CPU dan tidak punya satu pun kelas makanan. Sumber kedua adalah lisensi model MobileCLIP, yang membatasi pemakaian "exclusively for Research Purposes" dan melarang "use in any commercial product or service" ([Apple ML Research Model TOU](https://raw.githubusercontent.com/apple/ml-mobileclip/main/LICENSE_MODELS)).

### Contoh negatif berlisensi aman sudah tersedia

**Open Images V7** adalah sumber negatif terbesar yang lisensinya jelas. Anotasinya berlisensi CC BY 4.0 dan gambarnya "listed as" CC BY 2.0, tetapi lisensi tiap gambar tetap perlu dicek ([Open Images V7](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)). Kelas kotaknya mencakup hampir semua kegagalan CrossChick: Human hand, Human arm, Human body, Human face, Table, Countertop, Cutting board, Computer keyboard, Computer mouse, Box, Plate, Fish, Seafood, dan Shrimp. Namun **tidak ada kelas Meat, Pork, Beef, Cardboard, atau Wood** ([daftar kelas OIDv7](https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv)). Setiap kotak sebaiknya dipotong persegi seperti kotak panduan, karena gerbang hanya melihat isi kotak, bukan foto utuh yang ramai.

Untuk daging lain, tersedia LOCBEEF, yaitu sapi Aceh berlisensi CC BY 4.0 dengan ±3.268 gambar ([Mendeley](https://data.mendeley.com/public-api/datasets/7b67ynzr6k)), set sapi kecil berisi 120 gambar CC BY 4.0 ([Mendeley](https://data.mendeley.com/public-api/datasets/wvhkpppddp)), dan MeatScan, yaitu 11.000 foto sapi dari Ghana berlisensi CC BY 4.0 dalam satu berkas .rar 25,4 GB ([Zenodo](https://zenodo.org/records/16764338)).

Dua sumber lain perlu hati-hati. FoodClass (85.012 gambar, CC BY 4.0) tidak menyebut asal gambarnya. Sebelum dipakai, FoodClass wajib dicek duplikatnya (SHA-256/pHash) terhadap 2.700 file yang ada, agar foto uji tidak bocor ke training ([Mendeley](https://data.mendeley.com/datasets/5fjkkv5xgt/2)). HaGRID (foto tangan) memakai varian lisensi CC BY-SA 4.0, sehingga tidak aman untuk aplikasi di Play ([GitHub HaGRID](https://github.com/hukenovs/hagrid)). Kardus, kayu, nampan plastik, baki stainless, daun pisang, koran, tahu, tempe, ikan, dan ayam matang tetap harus difoto sendiri dengan A31. Benda-benda ini tidak ada di sumber publik yang lisensinya bersih.

Sebagai perkiraan perencanaan (bukan angka tervalidasi), bahan berikut sudah cukup untuk kepala gerbang: sekitar 30 kategori × 50–150 crop Open Images (2.000–5.000 gambar), semua foto sapi CC BY 4.0, dan 300–800 frame negatif A31. Augmentasi untuk gerbang cukup kecerahan, kontras, white balance ringan, blur, dan JPEG. Jangan menggeser hue atau saturasi, karena warna adalah petunjuk sah untuk membedakan kulit dari ayam mentah.

Evaluasi gerbang memakai dua angka utama. **AUROC** mengukur seberapa baik skor memisahkan ayam dan bukan ayam (1,0 = sempurna). **FPR95** adalah persen benda bukan ayam yang lolos saat 95% foto ayam diterima. Di samping keduanya, laporkan tingkat penolakan per kategori dengan selang Wilson 95%, tingkat ayam yang salah ditolak (dipisah antara foto India dan A31), dan rincian per kondisi cahaya.

Tabel perbandingan untuk BAB 4 cukup berisi HSV saja, MSP, energy, kNN, gerbang, dan gerbang + kNN. Semuanya diuji pada sesi foto A31 yang tidak dipakai saat melatih. Benda yang sangat mirip, seperti daging babi, daging sapi, dan potongan berkulit, tidak bisa dijamin tertolak, karena kemajuan riset paling lambat justru pada kasus yang mirip ([OpenOOD v1.5](https://arxiv.org/html/2306.09301)). Keterbatasan ini harus ditulis terus terang, dan pesan penolakan sebaiknya berbunyi "Objek tidak dikenali sebagai daging ayam mentah". Studi daging terdekat hanya menguji nampan kosong dan talenan sebagai benda asing ([Bramantyo dkk., 2026](https://arxiv.org/html/2603.00368v1)). Menguji tangan, badan, dan daging lain yang difoto dengan HP sendiri sudah menjadi kontribusi skripsi yang nyata.

## Satu jam tebakan bernilai sepuluh poin persen

### Tiga sumber loncatan: rumus tampilan, satu frame, dan kamera yang tidak dikunci

Persen yang tampil dihitung dengan rumus `100 · clip(1 − t̂ / 10,01, 0, 1)`. Rentangnya t̂ ± 2 jam (`uncertainty_h` 2,0 di `calibration.json`). Akibatnya **setiap selisih 1 jam pada t̂ menggeser persen ±10 poin**, dan rentang yang tampil selebar 40 poin sebelum terpotong. Pada kondisi terbaik, yaitu uji potongan baru di dalam MD_CQE, rata-rata galat t̂ sudah 0,72–1,23 jam, setara 7–12 poin persen.

Laporan pengguna menunjukkan 80–100% lalu 41–65% pada waktu yang sama, ±6 jam setelah mencair. Titik tengahnya bergeser dari sekitar 90% ke sekitar 53%, atau **±3,7 jam t̂ dalam hitungan menit**. Pergeseran itu tiga kali galat terbaik, padahal dagingnya tidak berubah.

Pemeriksaan kode pada 1 Desember menemukan dua penyebab di aplikasi. Pertama, `ResultViewModel` menilai **satu foto saja, sekali**; EMA α 0,3 dan hysteresis 0,60/0,40 di `LabelSmoother` hanya dipakai untuk chip live, tidak untuk halaman hasil. Kedua, kode Android **tidak memanggil `FocusMeteringAction` sama sekali**, sehingga exposure dan white balance terus menyesuaikan diri dengan isi bingkai.

Cahaya sangat berpengaruh pada warna ayam. Satu studi memotret dada ayam tanpa kulit dengan satu HP di bawah lampu bersuhu warna berbeda. Dari 2500 K ke 8500 K, **b\* turun dari 52,72 ke 8,19 dan a\* dari 34,43 ke 12,10**. Beda 500 K saja (6000 vs 6500 K) sudah memberi ΔE 4,71, perbedaan yang terlihat mata ([Güngören & Güngören, 2026](https://www.mdpi.com/2304-8158/15/15/2602)). White balance yang salah menurunkan akurasi top-1 CNN di ImageNet sekitar 10 poin ([Afifi & Brown, 2019](https://ar5iv.labs.arxiv.org/html/1912.06960)). Pengklasifikasi gambar juga kehilangan median 10–16 poin akurasi hanya karena berpindah ke frame video tetangga yang hampir sama ([Shankar dkk., 2019](https://arxiv.org/abs/1906.02168)). Jadi loncatan antar-pindaian wajar terjadi. Loncatan itu harus diredam lewat rekayasa dan tidak akan hilang sendiri.

**Perbaikan pertama: kunci kamera dan ambil median banyak frame.** Langkah ini tidak memerlukan training ulang. Secara bawaan, CameraX membuat satu titik metering mengatur AF, AE, **dan** AWB sekaligus. Prinsip proyek adalah AE diarahkan ke daging dan AWB diambil dari seluruh adegan, jadi titik di tengah kotak harus memakai `FLAG_AF | FLAG_AE` saja ([CameraX FocusMeteringAction](https://developer.android.com/reference/androidx/camera/core/FocusMeteringAction)). Setelah label stabil ±0,5–1 detik, aplikasi mengirim aksi kedua dengan `setLockingMode(FLAG_AE | FLAG_AWB)` dan `disableAutoCancel()`, karena secara bawaan kunci lepas otomatis setelah 5 detik. Di bawah kunci itu aplikasi mengumpulkan 8–15 frame, mengambil **median** p(tidak segar) dan median t̂, lalu memotret foto diam dengan kunci yang sama. Kunci dilepas dengan `cancelFocusAndMetering()` saat pengguna pindah ke potongan lain.

Dokumentasi menyebut region yang tidak didukung kamera akan diabaikan tanpa pesan. Karena itu dukungan A31 (SM-A315G) harus dicek dengan `dumpsys media.camera`. Langkah ini rekomendasi berdasarkan cara kerja kamera. Seberapa besar loncatan berkurang belum pernah diukur, jadi tim harus mengukurnya sendiri.

Merata-ratakan beberapa potongan yang sedikit digeser, ditambah versi cermin, di dalam kotak juga aman karena tidak mengubah warna. Rata-ratakan probabilitasnya, jangan memakai voting. Augmentasi saat uji (TTA) bisa membalik sebagian tebakan yang tadinya benar ([Shanmugam dkk., 2021](https://arxiv.org/abs/2011.11156)).

**Perbaikan kedua: tampilan.** Rentang tetap ±2 jam sebaiknya diganti rentang yang lebih jujur, yaitu yang terbesar antara galat t̂ hasil uji lapangan dan sebaran t̂ antar frame atau antar potongan. Persen sebaiknya ditampilkan dalam beberapa tingkat kasar, misalnya "jauh dari batas", "mendekati batas", dan "lewat batas". Alasannya, t̂ hanya dipelajari dari 5 potong daging dalam 1 hari dengan suhu yang tidak diketahui. Bila sebaran antar frame besar, aplikasi menampilkan "Tidak pasti", bukan angka.

Keyakinan juga bisa dikalibrasi dengan *temperature scaling*, yaitu membagi logit dengan satu angka. Cara ini bekerja baik pada data sejenis, tetapi menjadi terlalu yakin saat datanya bergeser ([Ovadia dkk., 2019](https://arxiv.org/abs/1906.02530); [Tomani dkk., 2021](https://arxiv.org/abs/2012.10988)). Karena itu kalibrasinya hanya boleh disetel pada foto A31, bukan foto India.

### Ayam beku-cair memang di luar pengalaman model

Proses beku-cair sudah mengubah warna tanpa ada pembusukan. Setelah 6 siklus beku-cair, dada ayam berubah dari L\* 50,18 ke 51,23, a\* dari 3,55 ke 2,78, dan b\* dari 11,02 ke 13,51, disertai drip loss +61% ([Ali dkk., 2016](https://scielo.br/j/rbca/a/GJTvjfzgV7nCmbKCJybpvLD/?lang=en)). Studi lain dari kelompok yang sama justru melaporkan b\* turun ([Ali dkk., 2015](https://repository.ias.ac.in/130365)).

Tepi yang menguning setelah dicairkan bisa punya tiga penyebab. Penyebab pertama adalah pengeringan permukaan, yang oleh BfR digambarkan sebagai bercak pucat seperti jerami ([BfR](https://www.bfr.bund.de/cm/349/selected-faqs-on-poultry-meat.pdf)). Penyebab kedua adalah oksidasi lemak. Penyebab ketiga adalah pigmen lutein dari pakan di lemak dan kulit ([studi xanthophyll](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10623028/)). Tidak ada sumber yang mendukung pembacaan tepi kuning sebagai tanda busuk.

Pada ayam mentah, **bau berubah lebih dulu daripada warna**. Bau berkorelasi kuat dengan jumlah bakteri (r > 0,8), sedangkan warna terukur alat tidak berkorelasi, kecuali L\* kulit. L\* daging juga tidak berubah nyata selama hari 1–7 penyimpanan dingin ([Katiyo dkk., 2020](https://repository.up.ac.za/bitstream/handle/2263/81917/Katiyo_Sensory_2020.pdf?sequence=1)).

Waktunya pun tidak mendukung skor tinggi. BfR menyebut pembusukan permukaan bisa dimulai setelah **4–6 jam di suhu ruang** ([BfR](https://www.bfr.bund.de/cm/349/selected-faqs-on-poultry-meat.pdf)). USDA membatasi makanan mudah rusak di luar kulkas paling lama **2 jam, atau 1 jam di atas 32 °C** ([USDA FSIS](https://www.fsis.usda.gov/news-events/news-press-releases/usda-urges-consumers-keep-clear-danger-zone-summer)). Batas USDA ini adalah batas keamanan dari bakteri penyakit, bukan batas busuk. Ayam pengguna sudah cair pukul 13.00, lalu berada ±6 jam lagi di suhu ruang. Bila mengikuti laporan bahwa ayam keluar freezer pukul 10.00, totalnya ±9 jam. Skor 41–65% sejalan dengan lamanya waktu itu, sedangkan 80–100% justru skor yang tidak masuk akal.

Untuk kasus ini, aplikasi sebaiknya menambahkan peringatan atau pertanyaan "Apakah ayam ini dari freezer?", menulis "sisa jam" sebagai perkiraan **mutu yang tampak, bukan keamanan**, dan memakai kalimat "tidak tampak tanda busuk" alih-alih "segar".

### Olah warna yang aman, dan yang justru merusak sinyal

Di sisi training, bukti terkuat ada pada **augmentasi cahaya**, bukan koreksi saat uji. Pada gambar dengan white balance salah, melatih dengan variasi white balance yang realistis menaikkan akurasi 9,2–14,4 poin. Melatih pada gambar yang sudah dikoreksi hanya menambah 1,4–2,8 poin ([Afifi & Brown, 2019](https://ar5iv.labs.arxiv.org/html/1912.06960)). Untuk CrossChick, bentuk augmentasi yang aman memakai pergeseran **von Kries**, yaitu R, G, B seluruh bingkai dikalikan faktor per kanal yang sama untuk semua piksel (sebaiknya di ruang linear) dalam rentang lampu wajar sekitar 3500–7000 K. Pergeseran itu dilengkapi matriks warna kecil yang dekat dengan matriks identitas, serta kompresi ulang JPEG kualitas 50–90 untuk meniru foto WhatsApp. Ketiganya diterapkan **setelah** latar ditukar, agar daging dan latar bergeser bersama. Augmentasi ini berbeda dari jitter hue/saturasi yang dilarang proyek, karena hubungan warna daging dengan latarnya tetap terjaga. Warna di sini adalah label, bukan gangguan, jadi manfaatnya akan lebih kecil daripada angka ImageNet. Rentang pergeserannya juga harus tetap lebih kecil dari perubahan warna segar → busuk. Awasi false-fresh pada setiap percobaan.

| Peringkat | Langkah | Tempat | Usaha | Catatan |
|---|---|---|---|---|
| 1 | Metering AE di kotak, kunci AE+AWB, median 8–15 frame | Aplikasi | 1–2 hari | tanpa retrain; cek dukungan A31 |
| 2 | Augmentasi cahaya von Kries + matriks warna kecil + JPEG 50–90 | Training | 1–2 hari + retrain | awasi false-fresh |
| 3 | Kartu abu-abu di sudut foto uji lapangan (di luar kotak) | Protokol | < 1 hari | mengukur cahaya per foto, bukan input model |
| 4 | Shades-of-gray dari "cincin" latar di luar daging | Python + C++ | 2–3 hari | hanya sebagai ablation; latar berkorelasi dengan kelas |
| 5 | Masker daging + isi abu-abu, atau rata-rata patch daging | Python + C++ | 3–5 hari | setelah v1.0 |
| Hindari | CLAHE per kanal, input Lab/HSV, gray-world pada crop penuh daging, WB manual tetap | — | — | merusak sinyal warna atau menciptakan pergeseran baru |

Daftar "hindari" di tabel itu punya alasan berdasarkan bukti dan cara kerja metodenya. RGB tetap input terbaik untuk CNN berbobot ImageNet ([Mishkin dkk., 2016](https://arxiv.org/pdf/1606.02228)), dan input Lab tidak menghapus pergeseran b\* akibat lampu. Gray-world menganggap rata-rata bingkai berwarna abu-abu, padahal daging mengisi sebagian besar kotak, sehingga koreksinya ikut "menetralkan" warna daging yang justru menjadi sinyal. CLAHE atau equalization per kanal RGB mengubah perbandingan R:G:B, artinya mengubah hue dan kroma. Koreksi dengan kartu warna memang memberi lonjakan terbesar pada dada ayam mentah (**80,05% → 95,66%**) ([Zou dkk., 2024](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_proquest_journals_2957647921)), tetapi data latih tidak memuat kartu, jadi di v1.0 kartu hanya dipakai dalam protokol uji lapangan. Shades-of-gray dari cincin latar juga berisiko: warna latar saja sudah menebak kelas 71–100% pada LODO, sehingga menormalkan foto berdasarkan latarnya akan memindahkan perbedaan latar itu ke warna daging.

## Target 86–90% hanya bermakna jika cara mengujinya disebut

### Angka 90-an di paper lahir dari split acak

CrossChick sudah punya tiga angka dengan protokol berbeda:

| Protokol | Akurasi |
|---|---|
| Split acak per foto (bocor) | **99,6%** |
| Uji potongan baru di dalam MD_CQE (LOSO) | **90,9–100%** |
| Uji sumber baru (LODO) | **18–66%** |

Hasil 36/42 = 86% pada foto pasar adalah **sensitivitas pada daging segar saja**, bukan akurasi. Model yang selalu menjawab "segar" akan mendapat 100% pada set ini, dan false-fresh (daging busuk dinilai segar) sama sekali tidak terukur.

Paper pembanding melaporkan angka tinggi dengan protokol yang setara split acak. Biabanian dkk. mendapat 94,3% dengan VGG19 dan 92,82% dengan MobileNet. Potongan dada yang sama difoto sebagai segar, beku-cair, dan busuk dalam satu photo box. Penulisnya sendiri menyebut hasil itu "may not generalize" karena berasal dari satu rumah potong dan satu kamera, tanpa validasi eksternal ([Biabanian dkk., 2026](https://jwpr.science-line.com/attachments/article/88/JWPR16(1)31-41,2026.pdf)). Studi daging merah mencapai 99,3–99,8% dengan split acak 80/20 ([Elangovan dkk., 2024](https://mdpi.com/2076-3417/14/14/5979)).

Di bidang lain, jarak antara uji acak dan uji sumber baru sudah terukur. Model penyakit daun dengan akurasi ±99% turun ke **31,4%** pada foto dari sumber lain ([Mohanty dkk., 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5032846)). Model yang hanya melihat 8 piksel latar PlantVillage tetap mencapai 49,0%, padahal tebakan acak hanya 2,6% ([Noyan, 2022](https://arxiv.org/abs/2206.04374)). Foto yang hampir kembar di data uji juga menggelembungkan akurasi 9–14% relatif ([Barz & Denzler, 2019](https://arxiv.org/abs/1902.00423)).

### Trik training menambah beberapa poin, data lokal menambah puluhan

Pada DomainBed, uji standar untuk generalisasi ke sumber baru, training biasa (ERM) sudah setara atau lebih baik daripada sebagian besar metode khusus ([Gulrajani & Lopez-Paz, 2021](https://arxiv.org/abs/2007.01434)). Tambahan yang paling andal datang dari rata-rata bobot. SWA menambah 2,3 poin, dan SWAD menaikkan akurasi dari 64,2 ke 66,9 (+3,6). Sebaliknya, MixStyle justru turun ke 60,3 ([Cha dkk., 2021](https://ar5iv.labs.arxiv.org/html/2102.08604)). LP-FT (latih kepala dulu, baru fine-tune pelan) unggul ±10% di luar sumber dibanding fine-tune penuh ([Kumar dkk., 2022](https://arxiv.org/abs/2202.10054)). Resep `train.py` (kepala dulu, BatchNorm beku, EMA bobot 0,998) sudah menerapkan sebagian besar ide ini.

Bukti terdekat untuk data kecil lintas sumber berasal dari tiga dataset daun padi. Di sana augmentasi kuat hanya menambah +0,070 F1. Probe linear DINOv2 pun ikut runtuh lintas dataset, sehingga penyebabnya adalah perbedaan kondisi pengambilan foto, bukan arsitektur. AdaBN (menyesuaikan statistik BatchNorm ke data baru) malah merugikan ([Paul, 2026](https://arxiv.org/abs/2609.31709)). Jarak 20–60 poin antara uji dalam sumber dan LODO tidak akan tertutup oleh trik training.

Bagi CrossChick masalahnya lebih dalam lagi. Arah perubahan b\* dari segar ke busuk berlawanan antar sumber, dan literatur pangan memang tidak menemukan arah b\* yang konsisten untuk ayam ([Katiyo dkk., 2020](https://repository.up.ac.za/bitstream/handle/2263/81917/Katiyo_Sensory_2020.pdf?sequence=1)).

Yang terbukti menutup celah besar adalah sedikit data berlabel dari domain sasaran. Dengan 10 gambar per penyakit dari ladang baru, F1 naik 11,1–29,3 poin ([Kudo dkk., 2024](https://arxiv.org/html/2412.18859v1)). Pada daun stroberi, 5 gambar per kelas sudah memberi macro-F1 0,940 dan 10 gambar memberi 0,988, hampir menyamai 0,994 dengan seluruh data sasaran ([SmartBerry-DA](https://www.researchsquare.com/article/rs-10938933)). Untuk pergeseran akibat alat pengambil gambar, menyetel lapisan awal saja mengalahkan fine-tune penuh; Camelyon17, misalnya, naik dari 92,3 ke 95,6 ([Lee dkk., 2023](https://ar5iv.labs.arxiv.org/html/2210.11466)). Melatih ulang lapisan terakhir pada set kecil yang seimbang cukup beberapa menit di satu GPU ([Kirichenko dkk., 2022](https://arxiv.org/abs/2204.02937)).

Jalur realistis untuk CrossChick adalah memotret beberapa potong daging dengan A31 dalam dua kelas, lalu menyetel lapisan terakhir atau blok pertama. Ujinya memakai *leave-one-piece-out*: potongan yang diuji tidak pernah dipakai melatih. Jalur ini mengubah aturan §7.5 yang menyatakan data lapangan "tidak pernah dipakai untuk training". Jadi perlu persetujuan dosen, yang hingga kini **[BELUM DIKONFIRMASI]** (§13). Tanpa persetujuan itu, data A31 hanya menjadi data uji, dan target 86–90% di HP hampir pasti tidak tercapai.

### Berapa foto yang dibutuhkan untuk membuktikan 86%

Uji dengan sampel kecil menghasilkan galat yang lebar, sekitar ±10% untuk 100 sampel, dan galat baku antar-fold meremehkan lebar itu ([Varoquaux, 2018](https://arxiv.org/abs/1706.07581)). Tabel berikut berisi selang Wilson 95% yang dihitung untuk laporan ini, dengan anggapan tiap sampel independen:

| Sampel independen | Akurasi teramati | Selang 95% (Wilson) |
|---|---|---|
| 42 | 86% (36/42) | 72–93% |
| 60 | 90% | 80–95% |
| 100 | 92% | 85,0–95,9% |
| 150 | 92% | 86,5–95,4% |

Foto dari potongan yang sama saling berkorelasi. Karena itu "sampel independen" lebih dekat ke jumlah potongan × titik waktu yang berjauhan daripada jumlah foto. Selangnya harus dihitung dengan *cluster bootstrap* per potongan. Satu ekor ayam dalam 36 jam tidak akan menghasilkan 150 unit independen.

Rumusan target yang bisa dipertahankan di sidang adalah: "balanced accuracy dan false-fresh rate pada uji lapangan A31 dua kelas, leave-one-piece-out, dengan selang kepercayaan 95%". Angka ini dilaporkan berdampingan dengan LOSO dan LODO. Angka titiknya ditulis apa adanya, begitu pula batas bawah selangnya. Pada protokol LOSO target sudah tercapai. Pada LODO target tidak tercapai, dan itu sendiri sebuah temuan. Pada A31, target adalah hipotesis yang diuji, bukan janji.

## Rencana 14 hari: kamera A31 dulu, kode menyusul

Semua perbaikan di atas bergantung pada foto A31. Ayam butuh ±36 jam untuk berubah dari segar ke tidak segar, jadi pemotretan harus dimulai lebih dulu sementara pekerjaan kode berjalan paralel. Pembagian peran yang disarankan: Orang A di lapangan, Orang B di Android/C++, dan Orang C di training dan evaluasi.

Perubahan ini memperbaiki fitur yang sudah ada ("bukan daging" dan stabilitas hasil), jadi tidak melanggar scope freeze v1.0. Semua perubahan aplikasi sebaiknya digabung dalam satu pembaruan closed test (versionCode 2, kunci upload yang sama). Model tetap fp16, karena int8 masih merusak output `storage_h`.

Alur akhir yang disarankan:

```
Kamera A31: metering AF+AE di kotak (AWB global) → label stabil → kunci AE+AWB
 → 8–15 frame terkunci → crop kotak 224 (+ geser kecil & cermin)
 → MobileNetV4 fp16 → freshness_class, storage_h, is_chicken, embedding 1280-d
 → [1] fraksi HSV ≥ ambang longgar?             tidak → "Bukan daging"
 → [2] is_chicken ≥ τ_g (kepala gerbang OE)?     tidak → "Tidak dikenali sebagai daging ayam mentah"
 → [3] kemiripan kNN ≥ λ (bank India + A31)?     tidak → "Tidak dikenali"
 → [4] median p & t̂ semua frame; sebaran besar?  ya → "Tidak pasti"
 → aturan FreshnessScorer lama → kelas + tingkat persen kasar + peringatan ayam beku
```

| Prioritas | Tanggal | Orang | Pekerjaan | Hasil |
|---|---|---|---|---|
| **P0** | 1–3 Des | A | Beli ayam pasar (dada, paha, sayap; bila sempat, ekor kedua dari pedagang atau hari lain). Foto dengan A31 lewat alur kamera aplikasi tiap jam sampai ±36 jam. Catat jam beli, suhu, dan kelembapan. Pasang kartu abu-abu di sudut luar kotak. Tim menilai sensori tiap sesi. Sisipkan uji ulang: 10–20 jepretan dalam 1 menit, diulang 10–30 menit kemudian. | `dataset/field_test/` + `labels.csv` dua kelas, data kestabilan |
| **P0** | 1–3 Des | A + B | Foto negatif dengan A31: ≥ 15 kategori (tangan, lengan, wajah, baju, meja kayu/plastik/stainless, talenan, kardus, koran, daun pisang, keyboard, mouse, HP, tahu, tempe, ikan, sapi, ayam matang), ≥ 3 cahaya, ≥ 3 sesi. Tambahkan foto ayam A31 dari sesi terpisah untuk bank kNN dan contoh positif gerbang. | `field_negatives/` dengan kolom sesi |
| **P0** | 1–2 Des | C | Harness evaluasi: balanced accuracy, false-fresh, ECE, AUROC/FPR95, flip rate, cluster bootstrap. Skrip crop Open Images dan unduh LOCBEEF dengan manifest lisensi (gaya `fetch_public_datasets.py`). | skrip + manifest |
| **P1** | 2–5 Des | B | Aplikasi: metering AF+AE, kunci AE+AWB, median 8–15 frame untuk halaman hasil, rentang dari sebaran, tingkat persen kasar, "Tidak pasti" bila sebaran besar, peringatan ayam beku. | APK uji internal |
| **P1** | 3–6 Des | C + B | Kepala gerbang pada embedding beku. Output `embedding` (dan `logits` untuk pembanding) di signature `serve`. Bank kNN. Urutan cek baru di `FreshnessScorer`. Sinkronkan enum `Out` ⇄ `FreshnessNative.kt`. Simpan ambang τ_g dan λ di `calibration.json`. | model fp16 + APK |
| **P2** | 5–8 Des | C | Training: bobot 1/ukuran sesi dan kelas seimbang per sumber, augmentasi cahaya + JPEG, rata-rata bobot 3 seed. Bila dosen setuju, setel lapisan akhir/blok awal dengan foto A31 (leave-one-piece-out). | tabel ablation |
| **P2** | 8–10 Des | semua | Evaluasi pada sesi A31 yang tidak dipakai melatih. Pilih ambang (95% ayam lolos, atau false-accept kulit ≤ 5%). Baseline CIELAB. Tabel BAB 4 dengan selang kepercayaan. | angka final |
| **P3** | 10–12 Des | B | Bekukan model, perbarui `MODEL_VERSION`, cek hasil C++ = Python, build versionCode 2. | rilis closed test |
| — | 10–14 Des | A + C | Tulis BAB 4–5 dan keterbatasan, kirim ke dosen. | ACC 15 Des |

Bila waktu hanya cukup untuk satu minggu, kerjakan empat hal saja, berurutan: foto A31 dua kelas ditambah foto negatif, kunci AE/AWB dengan median frame dan tampilan persen kasar, kepala gerbang pada embedding beku, lalu evaluasi jujur dengan selang kepercayaan. Pekerjaan P2 (augmentasi, rata-rata bobot) hanya menjanjikan beberapa poin, jadi aman dipindah ke bagian keterbatasan atau saran.

Beberapa hal tidak perlu dikerjakan sama sekali. MixStyle, RandConv, dan Fourier amplitude mixing mengacak warna yang justru menjadi sinyal. GroupDRO dan IRM hasilnya di bawah ERM di DomainBed, dan AdaBN merugikan pada uji lintas sumber terdekat. Distilasi dari model besar butuh ribuan epoch agar berhasil pada data kecil ([Beyer dkk., 2022](https://ar5iv.labs.arxiv.org/html/2106.05237)). MobileCLIP di aplikasi, segmentasi, dan model int8 juga dilewati.

Ada satu langkah murah yang bisa dilakukan hari ini: mengirim email ke penulis Biabanian dkk. (satu-satunya data ayam dengan kelas beku-cair, tersedia "upon reasonable request") ([JWPR](https://jwpr.science-line.com/attachments/article/88/JWPR16(1)31-41,2026.pdf)) dan ke Nugroho & Ujianto (276 foto ayam Indonesia; Zenodo hanya memuat PDF artikelnya) ([Zenodo](https://zenodo.org/records/23998646)). Datanya jangan diandalkan untuk tenggat ini.

## Paper MobileNetV4: arsitektur efisien, bukan jawaban untuk pergeseran domain

*Bagian ini ditambahkan 2 Desember 2026 setelah membaca paper resmi MobileNetV4 ([Qin dkk., 2024](https://arxiv.org/abs/2404.10518)).*

Paper MobileNetV4 membahas cara membuat model yang cepat di banyak jenis perangkat keras. Isinya meliputi blok *Universal Inverted Bottleneck* (UIB), *Mobile MQA*, pencarian arsitektur otomatis (NAS), analisis *roofline*, dan resep distilasi. Semua akurasinya diukur di ImageNet-1K val, yang sejenis dengan data latihnya, dan di COCO. Paper ini tidak menguji penolakan benda asing, koreksi warna atau cahaya, fine-tuning dengan data kecil, maupun uji lintas sumber. Karena itu paper ini tidak mengubah rekomendasi di laporan ini, tetapi menguatkan beberapa keputusan.

| Temuan paper | Akibatnya bagi CrossChick |
|---|---|
| Resep Conv-S (Tabel 10): AdamW, label smoothing 0,1, dropout 0,3, EMA, RandAugment p 0,5, tanpa Mixup/CutMix, stochastic depth 0 | Resep `train.py` sudah sejalan (AdamW, label smoothing 0,1, dropout 0,3, EMA). Operasi warna RandAugment memang dibuang karena warna adalah sinyal. Tidak ada pengungkit baru. |
| Distilasi (Tabel 9): Conv-S 73,8% → 75,5% | Butuh guru EfficientNet-L2 (480 juta parameter), data JFT, ribuan epoch, dan 128 TPU. Kenaikannya +1,7 poin di ImageNet, bukan untuk uji lintas sumber. Tidak layak sebelum 15 Desember. |
| Model lebih besar (Tabel 6): Conv-M 79,9% vs Conv-S 73,8%; CPU Pixel 6 INT8 11,4 ms vs 2,4 ms | Akurasi dalam satu sumber sudah 90,9–100%, jadi masalahnya bukan kapasitas. Conv-S dipertahankan. |
| Bagian akhir Conv-S (Tabel 11): conv 1×1 → 960 → AvgPool → conv 1×1 → 1.280 → 1.000 kelas | Embedding 1.280-d untuk kepala gerbang dan kNN adalah keluaran lapisan ini. Lapisan 960-d bisa menjadi pembanding ablation. |
| Analisis roofline (Gbr. 3): lapisan FC murah pada CPU (ridge point rendah) | Kepala gerbang berupa Dense kecil menambah waktu yang dapat diabaikan di CPU A31. |
| Metode benchmark (Lampiran B): TFLite + XNNPACK, CPU di inti tercepat, ±1.000 run, diulang 5 kali, dilaporkan median dari rata-rata | Dipakai untuk benchmark A31 di BAB 4. Angka CPU paper memakai INT8, sedangkan aplikasi memakai fp16, jadi 2,4 ms tidak boleh diklaim sebagai kecepatan CrossChick. |

Ada satu koreksi soal asal bobot. Kartu model timm menyatakan bobot `mobilenetv4_conv_small.e2400_r224_in1k` *"Trained on ImageNet-1k by Ross Wightman"* dengan *"hyper-parameters inspired by the MobileNet-V4 paper"*, dan *"Official weights for Tensorflow models are unreleased"* ([kartu model timm](https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k)). Akurasinya 73,756% top-1 pada 224 px (74,616% pada 256 px), dengan 3,8 juta parameter dan lisensi Apache-2.0. Nama `e2400` menunjukkan 2.400 epoch, sedangkan resep Conv-S di paper memakai 9.600 epoch. Jadi bobot yang dipakai CrossChick adalah hasil reimplementasi timm, bukan bobot resmi Google; paper sendiri berterima kasih kepada Ross Wightman atas reimplementasi itu. Docstring `training/convert_timm_weights.py` yang sebelumnya menyebut "checkpoint resmi Google" sudah diperbaiki pada 2 Desember 2026. Penulisan di BAB 3 yang tepat adalah: arsitektur MobileNetV4-Conv-Small ([Qin dkk., 2024](https://arxiv.org/abs/2404.10518)), bobot ImageNet-1K dari timm hasil pelatihan Wightman (Apache-2.0), top-1 73,76% pada 224 px.

## Kesimpulan

Pertanyaan "preprocessing apa yang harus dipakai" punya jawaban yang lebih sempit dari dugaan. Pengungkit terbesar ada di dua ujung alur, bukan di tengahnya: di kamera, sebelum gambar tercipta (kunci AE/AWB), dan di keluaran, setelah model bekerja (median frame, rentang jujur, hak untuk berkata "tidak pasti"). Hampir semua olah gambar di antara keduanya berisiko menghapus warna yang menjadi dasar label. Satu set foto A31 sekaligus mengisi empat kebutuhan: contoh negatif dan positif untuk gerbang, isi bank kNN, kalibrasi `onset_h` dan lebar rentang, serta uji eksternal. Karena itu memotret dengan A31 adalah pekerjaan dengan imbal hasil terbesar per jam, jauh di atas eksperimen GPU mana pun.

Bagi skripsi, temuan ini mengubah apa yang layak diklaim. Kontribusi yang paling kuat bukan angka 90%, melainkan tiga hal yang tidak dilakukan paper pembanding. Pertama, mengukur secara terbuka jarak antara split acak (99,6%) dan sumber baru (18–66%). Kedua, menguji penolakan benda bukan ayam yang difoto dengan HP sendiri per kategori (tangan, kulit, daging lain). Ketiga, melaporkan kestabilan pindaian berulang sebagai metrik. Batas keamanan USDA (1–2 jam) habis jauh sebelum tanda busuk terlihat. Karena itu aplikasi yang jujur menyatakan diri sebagai penilai **tampilan** daging, bukan penjamin keamanan, dan posisi itu paling mudah dipertahankan di depan penguji.
