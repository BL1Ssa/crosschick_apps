# Non-meat rejection / OOD gating for an on-device raw-chicken freshness classifier (CrossChick, Galaxy A31, LiteRT 2.17.1)

Research date: 1 Dec 2026. Researcher notes for the report writer. Project facts (A31, MobileNetV4-Conv-Small 2-head model, HSV gate at 0.40, mouse 94-95% "fresh", keyboard 78%) come from the assignment brief and `CLAUDE.md`. They were not re-verified. Every external claim below has a source link. Items marked **Inference** are my reasoning and are not sourced claims.

---

## Q1. Option A: a dedicated gate classifier, or an extra "not chicken / not meat" class (outlier exposure). Which negative data, which licenses, how many negatives?

### Takeaway
Training with explicit negatives (Outlier Exposure, OE) is the best-evidenced way to make a small classifier reject inputs it would otherwise label confidently. Its gains are large only when the training negatives resemble the negatives seen at test time. CrossChick already knows its failure categories (hands, bodies, tables, keyboards, mice, cardboard, wood, other meat), so a gate trained on those categories is the strongest 1-week option. Usable license-clean negatives exist: Open Images (CC BY 2.0 images, CC BY 4.0 annotations), two CC BY 4.0 beef datasets on Mendeley, and the team's own A31 photos.

### Cited Findings
**Outlier Exposure evidence (Hendrycks, Mazeika, Dietterich, ICLR 2019)**
- OE fine-tunes a classifier with normal cross-entropy on in-distribution data plus a term that pushes predictions on auxiliary outliers toward the uniform distribution. The weight is λ = 0.5 for vision, chosen so accuracy is barely affected. — [OE paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/1812.04606); [arXiv abstract](https://arxiv.org/abs/1812.04606)
- Table 1, MSP baseline → MSP+OE, averaged over 10 runs (FPR95 / AUROC): SVHN 6.3 → 0.1 / 98.0 → 100.0; CIFAR-10 34.9 → 9.5 / 89.3 → 97.8; CIFAR-100 62.7 → 38.5 / 73.1 → 87.9; Tiny ImageNet 66.3 → 14.0 / 64.9 → 92.2; Places365 63.5 → 28.2 / 66.5 → 90.6. — [OE paper](https://ar5iv.labs.arxiv.org/html/1812.04606)
- Fine-tuning an already-trained model works: Wide ResNets were fine-tuned with OE for 10 epochs, and a pretrained ResNet-18 (Places365) for 5 epochs at LR 1e-4. CIFAR-10 error rose only from 5.16% to 5.27%. Training from scratch with OE did better (CIFAR-10 FPR95 6.15% vs 9.50% when fine-tuned). — [OE paper](https://ar5iv.labs.arxiv.org/html/1812.04606)
- On diversity versus size: a CIFAR-10 model exposed to 10, 30 and 50 CIFAR-100 outlier classes reached average AUPR 78.5%, 85.1% and 85.3%, with little gain past about 30 classes. Using only 50,000 images of the 80M Tiny Images pool caused "negligible degradation." Synthetic outliers such as Gaussian noise did not generalize to complex inputs. — [OE paper](https://ar5iv.labs.arxiv.org/html/1812.04606)
- "Exposing Outlier Exposure" (2022) reports state-of-the-art anomaly detection with "just a small collection of Outlier Exposure data." Its title refers to few, one and zero outlier images. — [arXiv 2205.11474](https://arxiv.org/abs/2205.11474v2) (seen through a search summary; full text not read)
- diverseMix: training with a less diverse outlier set (10 classes) "enables partial OOD detection, but overfits auxiliary outliers." A 1,000-class set detected better. — [arXiv 2411.14049](https://arxiv.org/html/2411.14049v1)
- POEM argues that OE-style methods may not be the best fit when the auxiliary outliers are limited or very different from the ID data. — [POEM, arXiv 2206.13687](https://arxiv.org/pdf/2206.13687) (search summary only)
- OpenOOD v1.5 says outlier data "is helpful mainly when the test OOD samples are similar to the training ones." For far-OOD, outlier training "does not seem to be beneficial," and "training methods in general do not outperform post-hoc ones on ImageNet-200/1K." OE gave the best near-OOD AUROC on CIFAR-100 (88.30), where its outliers resembled the test OOD set. — [OpenOOD v1.5](https://arxiv.org/html/2306.09301)

**Food / non-food binary gating (closest published analogue)**
- Food-5K contains 2,500 food and 2,500 non-food images. A pretrained GoogLeNet reached 99.2% food/non-food accuracy (Singla et al., MADiMa 2016). — [EPFL Food-5K page](https://epfl.ch/labs/mmspg/downloads/food-image-datasets); [MADiMa 2016 paper](https://infoscience.epfl.ch/record/221610/files/madima2016_food_recognition.pdf?version=1) (numbers taken from a search summary; protocol not checked). Food-5K license: not found.

**Negative data sources and licenses**
- **Open Images V7:** "The annotations are licensed by Google LLC under CC BY 4.0 license. The images are listed as having a CC BY 2.0 license." It has about 9M images, 600 boxable classes and 20,638 image-level classes. — [Open Images V7 facts](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)
- Open Images boxable classes that match CrossChick's failure modes (with MIDs): Human hand /m/0k65p, Human body /m/02p0tk3, Human arm /m/0dzf4, Human face /m/0dzct, Person /m/01g317, Table /m/04bcr3, Kitchen & dining room table /m/0h8n5zk, Countertop /m/0b3fp9, Cutting board /m/02pdsw, Computer keyboard /m/01m2v, Computer mouse /m/020lf, Box /m/025dyy, Plate /m/050gv4, Food /m/02wbm, Fish /m/0ch_cf, Seafood /m/06nwz, Shrimp /m/0ll1f78, Squid, Crab, Bread, Vegetable, Fruit, Hamburger, Hot dog, Pizza, Sushi, and others. **There are no boxable classes "Meat", "Pork", "Beef", "Sausage", "Cardboard" or "Wood".** "Chicken" /m/09b5t exists, but it is the bird class, so it is not raw meat. — [OIDv7 boxable class list](https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv)
- **Other raw meat (near-OOD negatives):** LOCBEEF (Aceh beef, fresh/rotten; Mendeley DOI 10.17632/7b67ynzr6k.1; **CC BY 4.0**; 3,268 images stated, while train 2,228 + test 980 = 3,208; published 30 Nov 2022). — [Mendeley API: LOCBEEF](https://data.mendeley.com/public-api/datasets/7b67ynzr6k); [dataset page](https://data.mendeley.com/datasets/7b67ynzr6k/1)
- "Images of fresh and non-fresh beef meat samples" (DOI 10.17632/wvhkpppddp.1, **CC BY 4.0**): only 120 images (60 raw + 60 processed), 30 pieces in 3 cuts, black acrylic booth. — [Mendeley API: wvhkpppddp](https://data.mendeley.com/public-api/datasets/wvhkpppddp)
- Other candidates whose license was **not** verified: MeatScan (11,000 raw cow-meat images, Data in Brief 2025) — [PMC12546412](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12546412/); FoodClass (85,012 fruit/vegetable/meat/fish images gathered from public repositories, Mendeley 5fjkkv5xgt v2) — [Mendeley](https://data.mendeley.com/datasets/5fjkkv5xgt/2).
- **Hands:** HaGRID's GitHub calls its license "a variant of" CC BY-SA 4.0. The HaGRIDv2 paper describes non-commercial research use. Treat it as **not safe** for a model shipped on Play. — [HaGRID repo](https://github.com/hukenovs/hagrid); [HaGRIDv2 paper](https://arxiv.org/pdf/2412.01508)
- **Food segmentation data:** FoodSeg103 is listed as Apache 2.0 on its Hugging Face card. Third-party mirrors list "Other," and its images come from Recipe1M. — [HF FoodSeg103 card](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103/blob/main/README.md); [project page](https://xiongweiwu.github.io/foodseg103.html)

**Latency of small standalone gate models (not measured on the A31)**
- MediaPipe EfficientNet-Lite0 at 224×224 (ImageNet-1K) on a Pixel 6: 23.52 ms CPU fp32, **10.08 ms CPU int8**, 18.90 ms GPU. EfficientNet-Lite2 at 260×260: 44.17 ms fp32 and 19.43 ms int8. — [MediaPipe Image Classifier](https://developers.google.com/edge/mediapipe/solutions/vision/image_classifier)
- MobileNetV3-Small fp32 TFLite on a Samsung Galaxy A55 (Android 16, TFLite benchmark APK): **6.36 ms**. EfficientNet-B0: 17.21 ms. — [Bramantyo et al., arXiv 2603.00368](https://arxiv.org/html/2603.00368v1)

### Inferences
- **The Youden-J color rule cannot fix this, however the thresholds are tuned.** Per `CLAUDE.md` §7.7, the reference masks used to tune the HSV pixel thresholds were themselves made by a color rule (hue gate + Otsu saturation) on the 3 India datasets. The "negative" pixels in that tuning were those datasets' backgrounds, not skin, wood, cardboard or other meat. Youden J picks the best cut-off for the data it is given, and that data contains none of the field failure categories. Raw chicken, skin, wood and beef also overlap in hue (0-50°), so no threshold on pixel color alone can separate them. The fix is to give the decision data that contains the failure categories. A different threshold rule will not help.
- **Three ways to build Option A, in order of fit for CrossChick:**
  1. **A-head (recommended):** add a third output `is_chicken` (sigmoid, or a 3-way chicken / other-meat / non-meat softmax) on the **existing frozen backbone embedding**. It needs no second CNN pass, so the extra latency is about zero. With the backbone frozen, `freshness_class` and `storage_h` stay bit-identical, so the calibration in `calibration.json` and the 42-photo market results stay valid. It needs one more named output in the `serve` signature plus a JNI/`Out` enum update (both must stay in sync, `CLAUDE.md` §4).
  2. **A-class:** add a third class to `freshness_class` and retrain with OE-style negatives. Negatives get `time_target_mask = 0`, which the training code already supports. This changes the output contract (`[1,3]`, `labels.txt`, `FreshnessScorer` status codes) and requires re-validating freshness accuracy and calibration, which is more risk before 15 Dec.
  3. **A-model:** a separate small gate network (MobileNetV3-Small or EfficientNet-Lite0). It costs roughly 6-20 ms on newer phones (above), likely more on the A31's Cortex-A75/A55 (unmeasured), and adds a second model to maintain. Use it only if A-head underperforms.
- **How many negatives:** OE used tens of thousands of outlier images, while "Exposing OE" and the class-count ablation suggest that diversity, not volume, is what matters. A plausible 1-week target is about 30+ categories × 50-150 images each from Open Images (≈2,000-5,000 crops), plus all CC BY 4.0 beef images, plus about 300-800 frames of A31 field negatives, all split by session or object. This is a planning estimate. No source gives a validated count for this task.
- **Use crops, not whole Open Images photos.** Cropping each Open Images box to a square, like the app's guide box, makes negatives look like what the gate actually sees: a hand or keyboard filling the guide box. Whole cluttered scenes are less useful because the guide-box crop never shows them.
- **Cardboard and wood have no Open Images box class.** Those, plus local-market surfaces (plastic tubs, stainless trays, banana leaves, newspaper) and tofu, tempeh, fish and cooked chicken, should be photographed with the A31. These are also the hardest near-OOD cases.
- **Keep the gate's color information.** Do not add hue or saturation augmentation to the gate's positive class, because color is a real cue for skin versus raw chicken. Use brightness, contrast, white-balance and colour-temperature shifts only for lighting robustness. The same rule applies to the freshness model (`CLAUDE.md` §7.4).
- **Licensing:** Open Images CC BY 2.0/4.0 and Mendeley CC BY 4.0 are compatible with an Apache-2.0 app if attribution is given (README and an "About" screen). ImageNet images are commonly described as non-commercial research-only, which was not verified this session, so Open Images is the safer negative pool.

### Gaps
- No study found measuring OE on a **2-class, small, fine-grained food dataset** with near-OOD such as skin or other meat. All OE numbers above are CIFAR, SVHN, Tiny ImageNet or Places365.
- ImageNet terms of access and COCO terms of use could not be retrieved (the COCO site renders its terms via JavaScript). Licenses for Food-5K, Food-101, MeatScan and FoodClass were not verified.
- No public CC-licensed **pork** or **fish fillet** raw-meat image set was confirmed this session.
- MediaPipe Model Maker documentation (supported base models, images per class, license) was not retrieved; the fetched page covered only the inference task.
- No A31 (Helio P65) latency numbers were found for any of these models.

---

## Q2. Option B: post-hoc OOD scores from the existing network (MSP, max logit, energy, ODIN, Mahalanobis, kNN, ViM, ReAct). Which work for small fine-tuned CNNs, near versus far OOD? How are thresholds chosen and run in C++?

### Takeaway
Logit- and softmax-based scores (MSP, max logit, energy, ODIN) are weakest on small 2-class models, and the field result of a mouse at 94-95% "fresh" confirms MSP already fails here. Feature-space distance, especially **kNN on L2-normalized penultimate embeddings**, is the strongest post-hoc family on small datasets. It is cheap to run in C++ and needs no retraining, only a new embedding output. It is a useful second safeguard, but it inherits the training set's domain gap: legitimate Indonesian A31 chicken photos may look "OOD" unless they are added to the reference bank.

### Cited Findings
- **OpenOOD v1.5, ImageNet-1K (ResNet-50), AUROC near-OOD / far-OOD:** ASH 78.17 / 95.74; ReAct 77.38 / 93.67; RMDS 76.99 / 86.38; KLM 76.64 / 87.60; MLS (max logit) 76.46 / 89.57; MSP 76.02 / 85.23; EBO (energy) 75.89 / 89.47; ODIN 74.75 / 89.47; ViM 72.08 / 92.68; KNN 71.10 / 90.18; **MDS (Mahalanobis) 55.44 / 74.25**. — [OpenOOD v1.5](https://arxiv.org/html/2306.09301)
- **OpenOOD v1.5, CIFAR-10 (ResNet-18), the small-data regime closer to CrossChick:** **KNN 90.64 / 92.96** (best post-hoc near-OOD); ViM 88.68 / 93.48; RMDS 89.80 / 92.20; MSP 88.03 / 90.73; EBO 87.58 / 91.21; ASH 75.27 / 78.49. Training methods RotPred (92.68 / 96.62) and LogitNorm (92.33 / 96.74) beat the best post-processors by about 2-3 points. — [OpenOOD v1.5](https://arxiv.org/html/2306.09301)
- OpenOOD notes that "there is no single method that consistently outperforms others across benchmarks." ReAct and ASH "are extremely powerful on ImageNet but less competitive on CIFAR," and KNN's small-data advantage does not carry to large datasets. Progress on near-OOD "is slower than that on far-OOD." MDS is weak on CIFAR-100 (58.69 / 69.39) and ImageNet-200 (61.93 / 74.72). — [OpenOOD v1.5](https://arxiv.org/html/2306.09301)
- **kNN (Sun et al., ICML 2022) procedure:** take penultimate-layer features (not a projection head), **L2-normalize** them, and score each input by the negative Euclidean distance to its k-th nearest training embedding. The threshold λ is set so **95% of ID data is accepted (TPR95), without using OOD data**. k = 50 for CIFAR-10, 200 for CIFAR-100, 1000 for ImageNet. Keeping **1% of training data performs similarly** to the full set. — [kNN paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2204.06507)
- kNN results: on CIFAR-10 with cross-entropy training, kNN averages 29.15% FPR95 versus 37.94% for Mahalanobis. With supervised-contrastive training, kNN+ reaches 11.07% versus 16.52% for SSD+. On ImageNet, kNN+ averages 38.47% FPR95 and 90.91 AUROC, versus 63.24% for SSD+ (−24.77 points). Per-image cost is about 10.47 ms with the full bank and 7.04 ms at 1% sampling (Faiss `IndexFlatL2`), versus about 35.83 ms for Mahalanobis. The authors note learned embeddings fail a multivariate-normality test and that Mahalanobis needs a covariance inverse that can be numerically unstable. — [kNN paper](https://ar5iv.labs.arxiv.org/html/2204.06507); [abstract](https://arxiv.org/abs/2204.06507)
- **Energy score (Liu et al., NeurIPS 2020):** on a CIFAR-10 WideResNet it "reduces the average FPR (at TPR 95%) by 18.03% compared to the softmax confidence score." The paper also proposes energy as a trainable objective. — [arXiv 2010.03759](https://arxiv.org/abs/2010.03759)
- **Closest domain evidence:** in a meat-freshness study (4 in-distribution classes), OOD was 800 held-out "No Result" images (empty trays, cutting boards, background-only frames). AUROC / FPR95 for **MobileNetV3-Small**: MSP 0.971 / 0.240; Energy 0.978 / 0.131; ODIN 0.985 / 0.106. For **EfficientNet-B0**: MSP 0.952 / 0.206; Energy 0.982 / 0.083; ODIN 0.977 / 0.103. The deployed rule was abstain if max softmax < τ = 0.5, which the authors call "a simple baseline (not an optimum)." — [Bramantyo et al., arXiv 2603.00368](https://arxiv.org/html/2603.00368v1)

### Inferences
- **Why MSP and energy are weak here.** The head has only 2 classes and was trained with label smoothing 0.1 (`CLAUDE.md` §12). Softmax output is squeezed into a narrow range, and a 2-logit vector carries little information about "how unfamiliar" an input is. The mouse at 94-95% shows MSP fails on far-OOD for this model. Even in the paper above (4 classes, OOD = trays and boards), MSP still let through 13-24% of OOD at 95% TPR.
- **Energy and max logit need raw logits.** The model currently exports softmax. Energy (−T·logsumexp(z/T)) cannot be recovered from softmax probabilities, so a `logits` output would have to be added to the `serve` signature. Expected gain is small with 2 classes. It is cheap to add and to report as a baseline in BAB 4, but it should not be the main gate.
- **ODIN is impractical on device.** It needs an input-gradient perturbation, meaning a backward pass, which a plain TFLite/XNNPACK inference graph does not provide. Its temperature-scaling part alone is just a scaled softmax.
- **ReAct and ASH** require clipping or pruning activations inside the graph before the final dense layer. This is doable at export time, but OpenOOD shows them weak on CIFAR-scale data, so they are a low priority.
- **Mahalanobis** with a 1,280-d feature (verify the width in `training/mobilenetv4.py`) and about 2,658 training images gives an ill-conditioned covariance. It would need shrinkage or PCA, and OpenOOD and the kNN paper both rank it below kNN. A low priority.
- **kNN in C++ (recommended Option B):**
  - Add an `embedding` output (global-pooled penultimate features) to the export.
  - Offline, store L2-normalized embeddings of the chicken training images in assets. Use either all about 2,658 (≈2,658 × 1,280 × 2 bytes ≈ 6.8 MB as fp16, or about 13.6 MB fp32) or a subsample or k-means centroids, which the kNN paper says is enough.
  - On device: normalize the frame's embedding, then brute-force the dot products. Distance² = 2 − 2·cos for unit vectors. The cost is about 3.4M multiply-adds per frame, small next to the CNN itself (not measured on the A31).
  - Take the k-th largest similarity (try k ≈ 10-50, scaled to bank size) and compare it with a threshold λ.
- **Threshold choice:** set λ at TPR95 on a **held-out chicken set that includes A31 photos** (the 42 market photos in `dataset/gambar_dari_wa/` plus the planned field test), not just the India data. Then report FPR at that λ on the negative test set. Consider two thresholds: an accept threshold and a band below it that shows "Tidak yakin, coba dekatkan / perbaiki cahaya."
- **Domain-shift risk specific to CrossChick:** leave-one-dataset-out (LODO) between the three India sources already failed (`CLAUDE.md` §8.1). That means a photo from an unseen source can land far from all training embeddings. A kNN bank built only from India images may therefore **reject real local chicken**, or the threshold gets so loose it accepts skin. Adding local A31 chicken embeddings to the bank, which is allowed because it uses no freshness labels, is likely essential. Report this as a limitation.
- kNN only measures "like the training chicken." It does not use negatives, so it cannot be tuned to push away near-OOD such as beef or skin. Pairing it with the gate head (Q1) covers both: the gate handles known negatives, kNN handles unknown ones.

### Gaps
- No published comparison of post-hoc OOD methods on **binary** classifiers or on **MobileNetV4**.
- No evidence found on how well kNN or energy separate raw chicken from **human skin** or **raw pork** specifically. These must be measured on the project's own field negative set.
- Mahalanobis (Lee et al. 2018) original paper numbers were not retrieved; OpenOOD figures are used instead.

---

## Q3. Option C: segment or detect the meat region first (two-stage). Models, datasets, licenses, mid-range Android latency.

### Takeaway
Segmentation helps with clutter, meaning it focuses the classifier on the meat, but it does not by itself decide "is this chicken." It needs labeled masks, adds 30-200+ ms per frame on CPU, and no off-the-shelf mobile segmenter has a meat or food class. For a 1-week deadline it is a long-term option, not the gate.

### Cited Findings
- **MediaPipe Image Segmenter models** (Pixel 6, full pipeline, CPU / GPU): SelfieSegmenter 256×256 (background/person) 33.46 / 35.15 ms; HairSegmenter 57.90 / 52.14 ms; **SelfieMulticlass 256×256** (background, hair, **body-skin, face-skin**, clothes, other) **217.76 / 71.24 ms**; DeepLab-V3 257×257 123.93 / 103.30 ms. **No model has a food category.** License terms are not stated on the page; model cards are linked. — [MediaPipe Image Segmenter](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter)
- MobileNetV3 abstract: MobileNetV3-Large with an **LR-ASPP** decoder is "~30% faster than MobileNetV2 R-ASPP at similar accuracy" on Cityscapes. MobileNetV3-Large is about 3.2% more accurate and 15% faster than V2 on ImageNet. — [arXiv 1905.02244](https://arxiv.org/abs/1905.02244)
- **Two-stage meat pipeline (Bramantyo et al. 2026):** a U-Net with a ResNet-34 encoder (384×384) trained on **GrabCut pseudo-masks** (589 masks hand-reviewed, about 11%) reached IoU 0.749 and Dice 0.819 on held-out ID data. The metrics measure agreement with the pseudo-labels, not experts. Segmentation was used to remove tray and background clutter. OOD rejection was done separately by MSP/energy/ODIN abstention. — [arXiv 2603.00368](https://arxiv.org/html/2603.00368v1)
- FoodSeg103: 103 food-ingredient classes, Apache 2.0 per the HF card (conflicting third-party listings), images from Recipe1M. — [HF card](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103/blob/main/README.md); [project page](https://xiongweiwu.github.io/foodseg103.html)

### Inferences
- **What the skin classes are good for.** MediaPipe SelfieMulticlass does label body-skin and face-skin, so in principle it could veto "skin." At 218 ms CPU on a Pixel 6 it is far too slow for 10 fps live on an A31, and it is trained on selfies, not close-up hands over a cutting board. It is only plausible for the single-photo path, and it is unverified for this use.
- **A custom segmenter would copy the color rule's blind spot.** Its masks would come from `preprocess.py`'s HSV/Otsu masks, so it would learn the same color confusion unless trained with negative images that have empty masks. This is the same data requirement as Option A, at more engineering cost.
- **Detection (per-piece boxes) belongs to v2.0** (`CLAUDE.md` §9, §11). The Apache-2.0 routes listed in `CLAUDE.md` (MediaPipe Model Maker, TF Model Garden) were not re-verified this session, and Ultralytics remains AGPL-3.0 per the brief.
- A cheap partial version: the guide box already does a crude crop. Keep the HSV fraction as a pre-filter (it is effectively free) and let the learned gate (Q1) make the semantic decision.

### Gaps
- No measured latency for LR-ASPP or DeepLab models on the Helio P65/A31.
- Whether FoodSeg103 has a raw-chicken-like class and how its images are licensed upstream (Recipe1M) was not verified.
- Licenses of MediaPipe segmenter weights (model cards) were not opened.

---

## Q4. Option D: zero-shot / open-vocabulary on device (MobileCLIP, TinyCLIP, etc.)

### Takeaway
MobileCLIP is fast and accurate, but its weights are **research-only (Apple ML Research Model TOU) and cannot be shipped in a Play Store app**. TinyCLIP's weight license is unstated. There is no published Android/LiteRT latency for either, and no evidence that zero-shot CLIP separates "raw chicken" from "skin" or "raw pork." Not viable as the shipped gate within one week. It could at most serve as an offline tool for curating negatives, subject to its license.

### Cited Findings
- MobileCLIP / MobileCLIP2 sizes (image + text params, latency ms on an unnamed device, zero-shot IN-1k): MobileCLIP-S0 11.4M + 42.4M, 1.5 + 1.6 ms, 67.8%; MobileCLIP2-S0 11.4M + 63.4M, 1.5 + 3.3 ms, 71.5%; MobileCLIP2-S2 35.7M + 63.4M, 3.6 + 3.3 ms, 77.2%; MobileCLIP2-B 86.3M + 63.4M, 10.4 + 3.3 ms, 79.4%. The only device named on the page is iPhone 12 Pro Max. Code is **MIT**; models use the **"Apple ML Research Model TOU"**; data is CC-BY-NC-ND. No Android, TFLite or ONNX export is documented (only an iOS app). — [apple/ml-mobileclip](https://github.com/apple/ml-mobileclip)
- The model TOU grants use "exclusively for Research Purposes," defined to exclude "any commercial exploitation, product development or use in any commercial product or service." Model Derivatives "will be limited to Research Purposes as well." — [LICENSE_MODELS](https://raw.githubusercontent.com/apple/ml-mobileclip/main/LICENSE_MODELS)
- TinyCLIP variants (image/text params, IN-1K Acc@1): ViT-8M/16 + Text-3M 41.1%; ViT-22M/32 + Text-10M 53.7%; ViT-39M/16 + Text-19M 63.5%; ViT-63M/32 + Text-31M up to 64.5%. Trained on LAION-400M and YFCC-15M. **The weight license is not stated** (weights are hosted in a separate model-zoo repo), and no mobile export is mentioned. — [wkcn/TinyCLIP](https://github.com/wkcn/TinyCLIP)
- No published MobileCLIP latency on Android via TFLite/LiteRT was found. LiteRT's new GPU path is reported as about 1.4× faster than the legacy TFLite GPU delegate on average. — [Google Developers Blog: LiteRT](https://developers.googleblog.com/en/litert-the-universal-framework-for-on-device-ai/); [LiteRT Android docs](https://developers.google.com/edge/litert/android)

### Inferences
- Even with a permissive license, zero-shot CLIP prompts like "a photo of raw chicken meat" versus "a photo of a human hand / raw pork / wooden table" are near-OOD, fine-grained decisions. OpenOOD v1.5 evaluates CLIP and DINOv2 only at ImageNet scale; no source here shows reliability on skin versus chicken. Porting to LiteRT (PyTorch → TFLite conversion of ViT/MobileOne blocks) plus building a text-embedding table is likely more than 1 week, with uncertain payoff.
- A license-clean alternative to "zero-shot" is the frozen ImageNet backbone already inside the app. The MobileNetV4 embedding plus a few hundred labeled negatives (Option A-head) is effectively few-shot and needs no new model.
- Using a research-licensed CLIP **offline** only to filter or rank Open Images negatives for thesis research is arguably within "Research Purposes." Whether a gate trained on CLIP-filtered data counts as a "Model Derivative" is unclear. Avoid it, or ask the supervisor.

### Gaps
- No Android benchmark for MobileCLIP or TinyCLIP was found. TinyCLIP's weight license is unknown, and OpenCLIP weight licenses were not checked.
- No evaluation was found of zero-shot CLIP on raw-meat versus skin/wood discrimination.

---

## Q5. Most practical combination for a 1-week thesis timeline, and how to evaluate it

### Takeaway
Recommended stack, in order of decision:
1. Keep the HSV meat-fraction rule as a free pre-filter, possibly loosened.
2. **Add a learned gate head (`is_chicken`, or chicken / other-meat / not-meat) on the frozen MobileNetV4 embedding**, trained with OE-style negatives from Open Images crops, CC BY 4.0 beef, and A31 field negatives.
3. **Add kNN embedding distance** to a bank of chicken embeddings that includes local A31 chicken, as an "unknown-unknown" check.
4. Keep the existing `LabelSmoother` hysteresis for live mode.

Evaluate with AUROC, FPR at 95% TPR, and per-category rejection rates on an A31 negative test set split by session, under several lighting conditions. Report it honestly as a limitation that near-OOD (other raw meat, skin) cannot be guaranteed.

### Cited Findings
- Training with relevant negatives cut CIFAR-10 FPR95 from 34.9% to 9.5% after only 10 fine-tuning epochs. Its benefit concentrates on OOD similar to the training outliers. — [OE paper](https://ar5iv.labs.arxiv.org/html/1812.04606); [OpenOOD v1.5](https://arxiv.org/html/2306.09301)
- kNN is the best post-hoc near-OOD method on the small-data CIFAR-10 benchmark (AUROC 90.64). Its threshold is chosen at TPR95 on ID data only, and a 1% bank suffices. — [OpenOOD v1.5](https://arxiv.org/html/2306.09301); [kNN paper](https://ar5iv.labs.arxiv.org/html/2204.06507)
- Standard OOD metrics are AUROC, AUPR, and FPR at 95% TPR. The meat-freshness reference reports all three per scorer and sweeps the abstention threshold τ over 0.2-0.8 on the ID set. — [arXiv 2603.00368](https://arxiv.org/html/2603.00368v1); [OpenOOD v1.5](https://arxiv.org/html/2306.09301)
- Full-spectrum OOD, which adds covariate shift such as lighting, is harder: most methods drop by more than 10 AUROC points on ImageNet-1K near-OOD. — [OpenOOD v1.5](https://arxiv.org/html/2306.09301)

### Inferences
**Proposed 1-week plan (effort estimates are mine, unvalidated):**
| Day | Work | Output |
|---|---|---|
| 1 | Photograph A31 negatives through the app's capture path (≥15 categories: own hands/arms/faces/clothes, wood/plastic/steel tables, cutting boards, cardboard, keyboard, mouse, phone, paper, tofu/tempeh, fish, beef, pork if available, cooked chicken, chicken skin-on pieces as positives). Use ≥3 sessions and ≥3 lightings (daylight, warm bulb, cool LED/dim). Also take more A31 raw-chicken positives. | `field_negatives/` with a session column |
| 1-2 | Script to pull Open Images V7 crops for ~25-30 boxable classes (hand, arm, body, face, person, table, kitchen table, countertop, cutting board, keyboard, mouse, box, plate, food, fish, seafood, shrimp, bread, vegetable, fruit, hamburger, pizza, sushi…). Square-crop each box like the guide box. Add LOCBEEF + wvhkpppddp beef (CC BY 4.0). Record provenance and license in a manifest, like `fetch_public_datasets.py`. | ≈2-5k negatives + manifest |
| 2-3 | Train the gate head on frozen embeddings with chicken (all 2,658 + A31 positives) versus negatives. Use a group split by session or source. Augment with brightness, contrast, white balance, blur and JPEG; no hue shift. Optionally a light fine-tune of the last blocks with an OE uniform-target loss if the head alone is insufficient, re-checking freshness metrics. | Gate AUROC/FPR95 |
| 3-4 | Export a `serve` signature with extra outputs `is_chicken` (+ `embedding`, + `logits` for baselines). C++ `FreshnessScorer`: new status order is (1) HSV pre-filter → (2) gate p < τ_g → "Bukan daging ayam" → (3) kNN sim < λ → "Tidak dikenali" → existing rules. Sync JNI `Out` enum and `FreshnessNative.kt`. Put thresholds in `calibration.json`. | App build |
| 5 | Evaluation on the held-out A31 test sessions; choose thresholds; write up BAB 4 tables. | Metrics + CIs |

- **Threshold policy:** pick τ_g and λ on a validation split at TPR = 95% on chicken (A31 + India). Then report the false-accept rate per negative category on the **separate test sessions**. For a safety-oriented gate, an alternative is to fix a maximum false-accept rate (for example ≤5% on hands/skin) and report the resulting chicken TPR.
- **Metrics to report:** AUROC, AUPR-In/Out, FPR at 95% TPR, per-category rejection rate with Wilson 95% CI, chicken-rejection rate (false rejects) broken down by India versus A31 source, and per-lighting breakdown. Also report the existing HSV rule alone, MSP, energy, kNN, gate, and gate+kNN as ablations. This gives the thesis a defensible comparison table.
- **Live mode:** require N consecutive accepted frames before showing a freshness label; `LabelSmoother` already provides EMA and hysteresis. This lowers flicker-induced false accepts. Measure per-frame and per-session rates separately.
- **Honest limitation:** other raw meats (pork, beef) and skin-on pieces are near-OOD. Even published OOD methods progress slowest on near-OOD, so the app should phrase rejection as "Objek tidak dikenali sebagai daging ayam mentah" and keep the existing disclaimer. Raw pork in particular will need explicit negatives, and that data source is not yet identified (Q1 gap).

### Gaps
- No source gives expected FPR95 for skin, wood or other meat versus raw chicken. Only the team's A31 negative test set can give it.
- A31 latency of the extra head and kNN is not measured. An extra head plus brute-force kNN over a few thousand 1,280-d vectors should be small relative to the CNN, but this is unverified.

---

## Q6. How do published food-freshness / meat-quality mobile apps or papers handle non-food inputs?

### Takeaway
Most published meat-freshness classifiers are closed-set and do not handle non-meat inputs at all. The closest exception (Bramantyo et al., arXiv 2026) uses segmentation plus MSP/energy/ODIN abstention with a curated 800-image "No Result" set, a fixed τ = 0.5 threshold, and no evaluation of diverse non-meat scenes such as hands or bodies. A consumer app (MeatScan) disclaims itself as "educational and reference purposes only." No shipping app was found with validated non-meat rejection.

### Cited Findings
- Bramantyo et al. (2026): segmentation (U-Net ResNet-34) → closed-set 4-class classifier → abstention "No Result" if max softmax < τ = 0.5. OOD evaluation used 800 held-out images of empty trays, cutting boards and background-only frames, with ID test N = 843. The authors note the No Result set "is a curated proxy for semantic OOD," was "not used as a training class," and that non-meat diversity beyond those 800 images was not evaluated. The tool is described as "a visual screening tool," not a substitute for microbiological testing. The data are beef/red meat, not chicken. — [arXiv 2603.00368](https://arxiv.org/html/2603.00368v1)
- MeatScan 2025 (iOS app) is described as an image-based freshness classifier intended "for educational and reference purposes only." — [App Store listing](https://apps.apple.com/us/app/-/id6748911837) (via search summary)
- Food/non-food binary classification exists as a research task (Food-5K, 99.2% with GoogLeNet) and is used as a first-stage filter in dietary-assessment pipelines. — [EPFL Food-5K](https://epfl.ch/labs/mmspg/downloads/food-image-datasets); [MADiMa 2016](https://infoscience.epfl.ch/record/221610/files/madima2016_food_recognition.pdf?version=1)
- Prasetya et al. (SEMNAS INOTEK 2025) used a "none" class in a YOLOv8n chicken model (per `CLAUDE.md` §8.1). This was not re-verified this session.

### Inferences
- CrossChick can go beyond the published comparison papers by (a) training with explicit negatives that include **human skin, hands and bodies** and **other raw meat**, which Bramantyo et al. did not, and (b) reporting per-category false-accept rates on phone-captured negatives. This is a concrete, defensible thesis contribution for BAB 4 even if near-OOD remains imperfect.
- Bramantyo's MobileNetV3-Small MSP FPR95 of 0.240 on **easy** OOD (empty trays, boards) suggests that MSP alone would perform worse on CrossChick's harder negatives (skin, other meat). This supports a learned gate.

### Gaps
- No peer-reviewed chicken-specific freshness paper with an evaluated non-meat rejection mechanism was found.
- Commercial apps' internal rejection methods are not documented publicly.
