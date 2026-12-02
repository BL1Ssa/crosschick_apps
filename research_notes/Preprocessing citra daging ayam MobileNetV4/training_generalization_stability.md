# Training recipes for cross-source generalization and stable predictions (MobileNetV4-Conv-Small, raw chicken freshness)

Scope note: evidence below is from papers/abstracts fetched on 1 Dec 2026 (arXiv API abstracts, ar5iv full text for SWAD, surgical fine-tuning and patient-distillation), plus search-result snippets where full text was blocked (marked "snippet"). Pre-2019 work is labelled "older". Project facts (LODO 18-66%, 42-photo field test, etc.) come from the assignment and are not re-cited. "Inference" = my reasoning, not a published result.

## 1. Fine-tuning strategy for small data with a pretrained lightweight CNN (LP-FT, LLRD, freezing, WiSE-FT, SWA/EMA, regularization, mixup/cutmix, distillation)

### Takeaway
The best-supported cheap levers are (a) keeping pretrained features from being distorted (LP-FT: linear-probe first, then fine-tune gently), (b) weight averaging (EMA/SWA/SWAD, ensembles of averaged models), and (c) when a little target-domain data exists, tuning only the layer block that matches the shift type (early block for input-level/camera-colour shifts, last layer for spurious-correlation shifts). Knowledge distillation from a big teacher works on small datasets only with very long schedules (thousands of epochs) and identical teacher/student views, so it is a poor fit for a 1-week window.

### Cited Findings
- LP-FT: on 10 distribution-shift datasets, full fine-tuning obtained "on average 2% higher accuracy ID but 7% lower accuracy OOD than linear probing"; LP-FT (linear probe, then full fine-tune) was "1% better ID, 10% better OOD than full fine-tuning" (Kumar et al., ICLR 2022 oral). — [Kumar et al. 2022](https://arxiv.org/abs/2202.10054)
- WiSE-FT (interpolating weights of the zero-shot and fine-tuned model) "improves accuracy under distribution shift by 4 to 6 percentage points (pp) over prior work" while "increasing ImageNet accuracy by 1.6 pp" (CLIP models, CVPR 2022). — [Wortsman et al. 2022](https://arxiv.org/abs/2109.01903)
- Model soups: averaging weights of models fine-tuned with different hyperparameters often improves accuracy and robustness with no extra inference cost (paraphrase of abstract). — [Wortsman et al. 2022, model soups](https://arxiv.org/abs/2203.05482)
- Surgical fine-tuning (ICLR 2023): for input-level shifts (image corruptions) tuning only the first block beats full fine-tuning "by almost 3% on average" on CIFAR-10-C; middle block is best for feature-level shifts (Living-17, Entity-30); last layer is best for output-level/spurious shifts (Waterbirds, CelebA). Table 4: CIFAR-C full FT 79.9 vs best surgical 82.8; CelebA 82.2 vs 86.2; Waterbirds 88.0 vs 89.9. Camelyon17 (hospital/scanner shift, i.e. acquisition shift) behaved like an input-level shift: CLIP ViT-B/16 OOD 92.3 tuning all vs 95.6 tuning only the embedding layer. Target sets: 1,000 images (CIFAR-10-C), 5,000 (ImageNet-C), and few-shot down to one image per class in a figure. — [Lee et al. 2023 (ar5iv full text)](https://ar5iv.labs.arxiv.org/html/2210.11466)
- Last-layer retraining on a small, group-balanced held-out set "can match or outperform state-of-the-art approaches on spurious correlation benchmarks" "after only minutes of training on a single GPU" (DFR). — [Kirichenko et al. 2022](https://arxiv.org/abs/2204.02937)
- SWA (older, 2018): averaging weights along the SGD trajectory "leads to better generalization than conventional training". — [Izmailov et al. 2018](https://arxiv.org/abs/1803.05407)
- SWAD (dense SWA for domain generalization, ResNet-50, DomainBed): averages weights every iteration inside a window chosen from validation loss; avg OOD accuracy ERM 64.2 (reproduced) -> ERM+SWA (constant LR) 65.6 (+2.3) -> ERM+SWAD 66.9 (+3.6); CORAL+SWAD 67.3. Abstract: "+1.6% averagely on out-of-domain accuracy" over prior SOTA. — [Cha et al. 2021, NeurIPS](https://ar5iv.labs.arxiv.org/html/2102.08604)
- Ensemble of Averages (EoA): ensembling moving-average models from independent runs gains about 4% over vanilla ERM with ResNet-50 on DomainBed (abstract, paraphrased by fetch tool). — [Arpit et al. 2021](https://arxiv.org/abs/2110.10832)
- EMA of weights: abstract states "EMA models not only generalize better but also exhibit improved" robustness/consistency/calibration properties and that EMA "is a simple yet effective plug-in". — [Morales-Brotons et al. 2024](https://arxiv.org/abs/2411.18704)
- Label smoothing "improves model calibration" (Müller et al. 2019); the same abstract reports that a teacher trained with label smoothing makes distillation into a student much less effective. — [Müller et al. 2019](https://arxiv.org/abs/1906.02629)
- Mixup: "DNNs trained with mixup are significantly better calibrated" (2019). — [Thulasidasan et al. 2019](https://arxiv.org/abs/1905.11001). In DomainBed, inter-domain mixup (I-Mixup) averaged 63.4 vs ERM 63.3, i.e. no OOD gain; plain Mixup on PACS 84.8 vs ERM 84.2-85.5. — [SWAD Table 2/3](https://ar5iv.labs.arxiv.org/html/2102.08604)
- Distillation on small datasets ("patient and consistent", ResNet-50 student, BiT-R152x2 teacher): Flowers102 student 77.51% at 1,000 epochs, 92.83% at 10,000, 96.93% at 1,000,000 (teacher 97.82%); Pets 82.75% at 300 epochs -> 90.98% at 10,000 (teacher 91.03%). A fixed (precomputed) teacher "leads to strong overfitting" on small datasets; teacher and student must see the same crops ("consistent"), optionally expanded with mixup ("function matching"). Out-of-domain distillation images "still work to some extent, though results get worse". — [Beyer et al. 2022 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2106.05237)
- MobileNetV4-Conv-Small (timm `e2400_r224_in1k`): 3.8M params, 0.2 GMACs, 73.756% top-1 at 224 (74.616% at 256 test res); the card gives no epochs/dropout/drop-path details beyond "hyper-parameters inspired by the MobileNet-V4 paper with timm enhancements". — [timm model card](https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k); architecture paper — [Qin et al. 2024](https://arxiv.org/abs/2404.10518)
- Regularization matters for worst-group generalization: group DRO "with 10-40 percentage point improvements" on worst groups only when combined with strong regularization; "regularization is important for worst-group generalization in the overparameterized regime". — [Sagawa et al. 2020](https://arxiv.org/abs/1911.08731)

### Inferences
- The project's current "head first, then fine-tune, BN frozen" is already an LP-FT variant. The LP-FT evidence implies the FT phase should use a small LR and the head should be converged before unfreezing; a cheap add-on is WiSE-FT-style interpolation between the LP checkpoint (pretrained backbone + trained head) and the FT checkpoint, sweeping alpha in {0, 0.25, 0.5, 0.75, 1} on LODO folds. WiSE-FT was validated on zero-shot CLIP, not ImageNet CNNs, so this is an extrapolation to test, not a guaranteed gain.
- Weight averaging (SWA/SWAD-style averaging over the last part of training, or uniform soup of 3-5 seeds/hyperparameters) costs no inference time and is the best-evidenced "free" OOD gain (+2-4 pp on DomainBed). Logit ensembles (EoA) cost N x inference on the phone; a weight soup does not, but soups need runs starting from the same pretrained init.
- Surgical fine-tuning maps directly onto the camera/phone shift: when local A31 photos with both classes exist, try (i) last-layer only and (ii) first stem+block only (BN still frozen) and compare to full fine-tuning under leave-one-piece-out. Without target data, the LP-FT logic says keep early layers close to ImageNet weights (low LR or frozen).
- Mixup/CutMix for colour-based labels (opinion): mixup interpolates pixel colours and labels linearly, which roughly matches a monotone colour-to-freshness relation, but it also blends backgrounds/sources and complicates the masked regression head (t-hat targets must be mixed only where both masks are 1). CutMix pastes spoiled patches into fresh meat with area-proportional labels; freshness is a whole-piece property, so this creates label noise. Calibration benefit of mixup is documented; OOD benefit in DomainBed is ~0.
- Label smoothing 0.1 shrinks max probabilities; the app's confidence thresholds (0.80/0.65) were set on that scale, so changing LS changes threshold meaning. If a large teacher is ever trained for distillation, train it without LS (Müller et al.).
- Distillation is unlikely to pay off in 1 week: the documented gains needed 10^3-10^4 epochs with the teacher run online on every augmented view, and the teacher would be trained on the same biased sources. Its plausible niche is "function matching" on unlabeled local market photos (target-domain images without labels), which the Beyer results say is better than distilling on unrelated images; this is untested for this task.

### Gaps
- No fetched evidence quantifies layer-wise LR decay, dropout, or stochastic depth specifically for small-data cross-domain transfer of mobile CNNs; recommendations on these remain opinion.
- No paper found that tests LP-FT/WiSE-FT/SWAD on MobileNet-class models or on food images; all numbers are ResNet-50/CLIP on DomainBed/WILDS-type benchmarks.
- MobileNetV4 timm training recipe (dropout, drop-path, EMA values) not stated on the model card; the MobileNetV4 paper appendix was not read.

## 2. Cheap domain-generalization techniques: evidence on small data, and safety when colour is the label signal

### Takeaway
Under rigorous evaluation (DomainBed), plain ERM is as good as or better than most DG algorithms (MixStyle, GroupDRO, IRM, MMD all averaged below ERM); the reliable gains come from weight averaging, augmentation that preserves the label signal, and data balancing. Style/colour-randomizing methods (MixStyle, RandConv, Fourier amplitude mixing) work by perturbing exactly the low-level colour/texture statistics that carry the freshness signal, so they are unsafe here unless restricted to the background.

### Cited Findings
- DomainBed (7 datasets, 9 algorithms, 3 model-selection criteria): "empirical risk minimization shows state-of-the-art performance across all datasets". — [Gulrajani & Lopez-Paz 2021](https://arxiv.org/abs/2007.01434)
- DomainBed averages (ResNet-50, OOD accuracy, 5 datasets): ERM 63.3 (DomainBed) / 64.2 (reproduced); MixStyle 60.3; GroupDRO 60.7; IRM 61.6; CORAL 64.5; SagNet 64.2; I-Mixup 63.4; MMD 58.8; SWAD 66.9. MixStyle dropped to 60.4 on OfficeHome and 34.0 on DomainNet vs ERM 66.5/40.9. — [Cha et al. 2021, Table 2](https://ar5iv.labs.arxiv.org/html/2102.08604)
- MixStyle (ICLR 2021) mixes instance-level feature statistics across training domains; the abstract reports effectiveness "on a wide range of tasks" but no numbers. — [Zhou et al. 2021](https://arxiv.org/abs/2104.02008)
- RandConv (ICLR 2021): random convolutions as data augmentation "greatly improved" robustness and "outperforms state-of-art methods by a large margin" (abstract, digits/PACS-type benchmarks). — [Xu et al. 2021](https://arxiv.org/abs/2007.13003)
- Fourier-based DG (FACT, CVPR 2021 oral): mixes amplitude spectra between images; abstract gives no numbers. — [Xu et al. 2021](https://arxiv.org/abs/2105.11120)
- "A fine-grained analysis on distribution shift" (>85K models): "the best methods are not consistent over different datasets and shifts". — [Wiles et al. 2022](https://arxiv.org/abs/2110.11328)
- Simple class/group balancing (subsampling/reweighting) "achieve[s] state-of-the-art-accuracy, while being faster to train" on worst-group benchmarks. — [Idrissi et al. 2022](https://arxiv.org/abs/2110.14503)
- Background augmentations: "~+1-2% gains on ImageNet" and "up to 4.2%" in limited-label settings (self-supervised pretraining context). — [Ryali et al. 2021](https://arxiv.org/abs/2103.12719)
- Closest small-data analogue (preprint, 2026): 3 Bangladeshi rice-leaf datasets (5,419 images), cross-dataset transfer; strong augmentation gave mean cross-dataset macro-F1 +0.070 (Wilcoxon p < 0.001; 15/18 transfer pairs positive); background/non-leaf removal by segmentation gave +0.066 (p = 0.062, not significant); adaptive BatchNorm (AdaBN) "uniformly harms transfer", with harm correlating with source-target label-prior divergence (Spearman rho = 0.621). — [Paul 2026, arXiv 2609.31709](https://arxiv.org/abs/2609.31709)
- AugMix (mixing chains of label-preserving ops plus a consistency loss) improves robustness and uncertainty, in some cases closing more than half the gap to the best possible performance (abstract paraphrase). — [Hendrycks et al. 2020](https://arxiv.org/abs/1912.02781)

### Inferences
- Colour safety classification (inference from how each method works):
  - Unsafe as-is: RandConv (a random 3x3 conv over 3 input channels mixes RGB channels, i.e. changes hue/saturation), Fourier amplitude mixing (the DC/low-frequency amplitude per channel encodes mean colour, so swapping it transfers another image's colour), MixStyle in early layers (swaps per-channel mean/std of features, i.e. colour/style statistics). These randomize exactly the signal that separates fresh from spoiled.
  - Conditionally safe: apply any style/colour randomization only to background pixels using the existing meat mask (A2 "market" background swap is this idea); MixStyle only in late stages is less colour-destructive but DomainBed shows no gain to justify it.
  - Safe: geometric (crop/scale/rotation/flip), blur/defocus, sensor noise, JPEG recompression, mild global exposure/gamma applied equally to all channels, shadow/vignetting. The rice study's significant +0.07 F1 came from "strong augmentation" of this general kind.
  - Tension to report honestly: real phone-to-phone shift includes white-balance and colour-processing differences (per-channel gains). Forbidding hue/saturation augmentation protects the signal but leaves this shift unmodelled; the only clean fix is target-phone data (Section 6) or a calibration step, not augmentation.
- GroupDRO/IRM are not worth GPU time here: they underperform ERM on DomainBed, and with every group in two sources containing one class, "worst-group" is ill-defined (groups = classes). Balanced sampling over (source x class x session) plus de-duplication weights is the cheap, evidenced version.
- Keep BatchNorm frozen; do not adapt BN statistics on target/field images (AdaBN harmed transfer in the closest analogue, and the project's field data are single-class, the exact label-prior divergence that predicted harm).
- Background masking/cut-paste: evidence says it reduces background dependence (project A2 confirmed) but does not by itself fix cross-source shift (rice segmentation +0.066, n.s.; project A2 LODO 25-66%). Treat it as necessary hygiene, not as the accuracy fix.

### Gaps
- No small-data, lightweight-CNN evaluation of MixStyle/RandConv/Fourier DG on food or meat images found.
- Full-text numbers for MixStyle (PACS ResNet-18) and RandConv were not retrieved; only the DomainBed reproduction of MixStyle (worse than ERM) is cited.

## 3. Frozen foundation features (DINOv2/v3, CLIP, MobileCLIP) + small head as a baseline

### Takeaway
Evidence is mixed: one agricultural segmentation study shows DINOv2 backbones retaining far more performance under device/site shift, but the closest small-data classification analogue (rice leaf disease, cross-dataset) found a frozen DINOv2 linear probe collapsed just like CNNs, pointing to acquisition-condition shift that no backbone removes. Worth running as a 1-day diagnostic baseline, not as the expected fix; on-device cost is higher than MobileNetV4-Conv-Small.

### Cited Findings
- DINOv2 produces features "strong in both the linear and finetuning settings"; a 1B-parameter ViT is distilled into smaller models that surpass OpenCLIP on most image- and pixel-level benchmarks (abstract). — [Oquab et al. 2023](https://arxiv.org/abs/2304.07193)
- Rice leaf disease (2026 preprint): the DINOv2 linear-probe control shows "equivalent cross-dataset collapse to CNNs", which the author takes as ruling out architecture bias and pointing "to acquisition-condition shift". Search snippet (not confirmed in the abstract page) reported mean F1 0.721 in-dataset vs 0.451 cross-dataset for the probe, with the CNN baseline at 0.436 cross-dataset. Grad-CAM did not distinguish correct from incorrect cross-domain predictions (p = 0.462). — [Paul 2026](https://arxiv.org/abs/2609.31709)
- Herbicide-trial agricultural segmentation across Germany/Spain/US (preprint, snippet): DINOv2 backbones kept far more performance under shift (moderate shift F1 0.77 vs 0.24; extreme aerial shift 0.44 vs 0.14 for the comparison model). Segmentation, not classification, and much larger data. — [Picon et al., arXiv 2508.07514](https://arxiv.org/html/2508.07514v2)
- MobileCLIP-S2 is "2.3x faster while more accurate compared to previous best CLIP model based on ViT-B/16" (mobile image-text models). — [Vasu et al. 2024](https://arxiv.org/abs/2311.17049)
- Last-layer retraining (a frozen-feature + head approach) is enough to remove spurious-correlation reliance when retrained on a small balanced set. — [Kirichenko et al. 2022](https://arxiv.org/abs/2204.02937)

### Inferences
- In this project, cross-source failure is driven by (1) background/class confounding and (2) inconsistent meat appearance between sources (wing vs breast, opposite colour-shift direction). A stronger generic backbone can help (1) only if the head is not allowed to use background, and cannot fix (2), because the labels themselves are tied to source-specific appearance. The rice result is consistent with this.
- Recommended use: frozen DINOv2 ViT-S/14 (or MobileCLIP image encoder) embeddings on the meat ROI + logistic regression, evaluated with the same LODO folds. If it also gives ~20-60% LODO, that is strong thesis evidence that the ceiling is set by the data, not by MobileNetV4. Embeddings can also serve as an OOD "not meat" detector (distance to training embeddings), which the project lists as a future plan.
- Mobile feasibility (opinion): a ViT-S-class encoder is several times the compute of MobileNetV4-Conv-Small (0.2 GMACs); for the app, a foundation model is more realistic as a teacher or diagnostic than as the shipped model within 2 weeks.

### Gaps
- No study found that tests frozen DINOv2/CLIP linear probes on meat/fish/food freshness under cross-device or cross-dataset shift.
- DINOv2 ViT-S/14 parameter/latency figures on a Helio P65-class phone were not retrieved.
- DINOv3 evidence not searched (time budget).

## 4. Heavily duplicated/burst data, source-class confounding, and detecting shortcut learning

### Takeaway
Near-duplicates across train/test inflate accuracy and must be removed or grouped before splitting; with class confounded by source/session/day, a model will learn the confound (shortcut), and backgrounds alone can carry most of the label. Quantitative probes (background-only, meat-only, background-swap, simple colour-statistics baselines per source) are more trustworthy than Grad-CAM, which failed to separate correct from incorrect cross-domain predictions in the closest analogue.

### Cited Findings
- 3.3% (CIFAR-10) and 10% (CIFAR-100) of test images have near-duplicates in the training set; on a duplicate-free test set there is "a significant drop in classification accuracy of between 9% and 14% relative to the original performance". — [Barz & Denzler 2019](https://arxiv.org/abs/1902.00423)
- Shortcut learning framework: "many of deep learning's problems can be seen as different symptoms of the same underlying problem: shortcut learning". — [Geirhos et al. 2020](https://arxiv.org/abs/2004.07780)
- Background reliance: models can be fooled "up to 87.5% of the time with adversarially chosen backgrounds"; "more accurate models tend to depend on backgrounds less". — [Xiao et al. 2020](https://arxiv.org/abs/2006.09994)
- PlantVillage bias: a model trained "using only 8 pixels from the PlantVillage image backgrounds" "achieved 49.0% accuracy on the held-out test set, well above the random guessing accuracy of 2.6%". — [Noyan 2022](https://arxiv.org/abs/2206.04374)
- Older (2016): the PlantVillage model with ~99% held-out accuracy reached 31.4% on images from other online sources taken under different conditions. — [Mohanty et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5032846) (figure confirmed by [Noyan 2022](https://arxiv.org/abs/2206.04374) as "99% to 31%")
- Grad-CAM did not distinguish correct from incorrect cross-domain predictions (p = 0.462) in a cross-dataset plant study. — [Paul 2026](https://arxiv.org/abs/2609.31709)
- Group balancing by simple subsampling/reweighting is competitive with complex robust-training methods. — [Idrissi et al. 2022](https://arxiv.org/abs/2110.14503)

### Inferences
- Weighting: give each independent unit (session/burst/meat piece) equal total weight, e.g. per-image weight = 1 / (images in its session), then balance classes within source. This prevents the 993-image burst source from dominating and matches the "unit = group" rule already in the project.
- Model selection must also be group-aware: choosing epochs/augmentations on a random-image validation split re-introduces leakage. Use leave-one-source-out or session-level validation for early stopping/SWAD windows.
- Shortcut test battery to report in the thesis (cheap, all on existing data): (1) background-only model (already done, 71-100%); (2) meat-only masked input; (3) background swap (done for A2); (4) a 2-4 feature CIELAB meat-mean colour baseline per source, to show whether the colour direction of "spoiled" is consistent across sources (the project found it is not); (5) "same piece repeated" probe: predictions for one physical piece across its photos should be constant within a time point.
- Grad-CAM can stay as an illustration but should not be the evidence that the model "looks at the meat".

### Gaps
- No food-specific study found that quantifies leakage inflation from burst photos; the CIFAR duplicate result and the project's own random-split 99.6% vs LODO 18-66% are the available evidence.

## 5. Prediction stability at inference (TTA, multi-crop, temporal smoothing, abstention, temperature scaling, conformal)

### Takeaway
CNN outputs are known to flip under tiny translations and between neighbouring video frames (median accuracy drops of 10-16 points), so frame-to-frame instability is expected and must be engineered against: average probabilities over several crops of the meat region and over time (EMA), and output "uncertain" when the averaged margin is small. Temperature scaling fixes in-distribution calibration but becomes over-confident under domain shift, so abstention thresholds must be tuned on held-out sources/field data, and conformal guarantees do not hold under shift without extra assumptions.

### Cited Findings
- On naturally perturbed neighbouring video frames, image classifiers "show a median classification accuracy drop of 16 and 10" on two datasets (ImageNet-Vid-Robust, YTBB-Robust). — [Shankar et al. 2019](https://arxiv.org/abs/1906.02168)
- CNNs are not invariant to small image transformations because "architectures ignore the classical sampling theorem"; data augmentation provides "only a partial solution at best" (older, 2018/2019 JMLR). — [Azulay & Weiss 2019](https://arxiv.org/abs/1805.12177)
- Anti-aliased downsampling improves ImageNet accuracy and robustness/consistency to shifts across architectures (abstract paraphrase). — [Zhang 2019](https://arxiv.org/abs/1904.11486)
- TTA can turn many correct predictions into incorrect ones even when net accuracy improves; learned aggregation gives consistent gains over simple averaging. — [Shanmugam et al. 2021](https://arxiv.org/abs/2011.11156)
- Temperature scaling, "a single-parameter variant of Platt Scaling", is "surprisingly effective" for in-distribution calibration (older, 2017). — [Guo et al. 2017](https://arxiv.org/abs/1706.04599)
- Under dataset shift, "traditional post-hoc calibration does indeed fall short"; methods that marginalize over models (ensembles) give "surprisingly strong results". — [Ovadia et al. 2019](https://arxiv.org/abs/1906.02530)
- "existing post-hoc calibration methods yield highly over-confident predictions under domain shift"; applying perturbations to the validation set before calibrating helps. — [Tomani et al. 2021](https://arxiv.org/abs/2012.10988)
- Many sophisticated ensembling techniques are equivalent to an ensemble of only a few independently trained networks (in-domain uncertainty). — [Ashukha et al. 2020](https://arxiv.org/abs/2002.06470)
- Selective classification: on ImageNet, 2% top-5 error guaranteed with 99.9% probability while keeping almost 60% coverage (older, 2017). — [Geifman & El-Yaniv 2017](https://arxiv.org/abs/1705.08500)
- Conformal prediction produces sets "guaranteed to contain the ground truth with a user-specified probability, such as 90%" under exchangeability. — [Angelopoulos & Bates 2021](https://arxiv.org/abs/2107.07511); extension "beyond the case of exchangeable data" (covariate shift via likelihood-ratio weighting). — [Tibshirani et al. 2019](https://arxiv.org/abs/1904.06019)
- EMA-of-weights models are reported to have improved prediction consistency and calibration (abstract). — [Morales-Brotons et al. 2024](https://arxiv.org/abs/2411.18704); mixup improves calibration. — [Thulasidasan et al. 2019](https://arxiv.org/abs/1905.11001); label smoothing improves calibration. — [Müller et al. 2019](https://arxiv.org/abs/1906.02629)

### Inferences
- Concrete stack for the app (opinion, ordered by cost):
  1. Multi-crop averaging inside the guide box: e.g. 5 crops (centre + 4 shifted/scaled by ~10%) plus horizontal flip, average softmax (not argmax voting). Flip/geometric TTA does not touch colour, so it is safe. On the live path this costs 5-10x inference per decision; alternatively spread crops across consecutive frames (one crop per frame, cycling) so latency per frame stays the same.
  2. Temporal EMA on probabilities across frames plus hysteresis (the app's `LabelSmoother` already does this for the chip); apply the same idea to the captured photo by averaging the last N live-frame probabilities with the capture result.
  3. Abstain ("tidak pasti") when the averaged margin or the spread across crops is large; choose the threshold on held-out sources/field data to hit a target false-fresh rate, report the coverage.
  4. Temperature scaling fitted on a held-out source or field set (not on the training source), with the Tomani perturbed-validation trick; report ECE before/after, and state that calibration on public sources does not transfer to market photos.
  5. Conformal sets with 2 classes reduce to "output both = uncertain"; useful as a principled abstention rule, but the coverage guarantee holds only if calibration data are exchangeable with deployment data, i.e. calibrate on local A31 photos.
- The reported "thawed chicken 80-100% then 41-65%" pattern can come from real appearance change (thaw drip, surface water, temperature) as well as model instability; separate the two with a repeated-capture protocol: same piece, same position, 10-20 captures within 1 minute, measure SD of p(segar) and flip rate, then repeat after 10-30 minutes. Only within-minute variance is model instability.
- Stability metrics to report: flip rate between consecutive captures, SD of p(segar) per piece, percentage of captures that are abstained, and ECE/false-fresh after abstention.

### Gaps
- No quantitative study found that measures how much multi-crop TTA or temporal smoothing reduces flip rate for a mobile classifier; magnitude must be measured in the project.
- No food-freshness paper found that reports calibration (ECE) or abstention under external validation.

## 6. Realistic accuracy and honest measurement

### Takeaway
Published food/agri image models routinely report 90-99% on random or internal splits, while external/cross-source tests drop sharply (plant disease ~99% -> 31%; rice cross-dataset F1 0.72 -> ~0.45; one chicken study 91.5% internal vs 89.0% external). Small labelled target-domain sets (5-10 images per class per domain in plant studies) recover much of the gap. With only public Indian data from one group, 86-90% balanced accuracy on local market photos is not something the evidence supports; it becomes plausible only with local, target-phone labelled data covering both classes, and must be measured on a both-class, group-held-out field set with confidence intervals.

### Cited Findings
- Systematic review (Kang 2025, J Food Sci; snippet, primary study not identified): a chicken freshness model reached 91.50% on a self-built high-quality dataset and 89.00% on an external validation dataset. — [Kang 2025](https://ift.onlinelibrary.wiley.com/doi/full/10.1111/1750-3841.70535)
- Chicken meat cuts with pre-trained models (Electronics 2026, snippet): single smartphone camera, one controlled lab setup; authors state external validation across diverse sensor hardware and industrial environments remains future work. — [Electronics 2026](https://doi.org/10.3390/electronics15214976)
- Smartphone colorimetric multi-meat freshness (2026, snippet): authors state further validation across meat batches, smartphone devices, lighting conditions and deployment environments is required. — [PMC13704372](https://pmc.ncbi.nlm.nih.gov/articles/PMC13704372)
- Meat freshness with segmentation and OOD-aware classification: EfficientNet-B0 98.10% on in-distribution test data; search results did not show any cross-device evaluation. — [Bramantyo et al. 2026](https://arxiv.org/abs/2603.00368)
- Fish-eye freshness (FFE public dataset, snippet): deep models reported at 63% and 77%; a hybrid method 85.99%. — [arXiv 2510.17145](https://arxiv.org/html/2510.17145v1)
- Plant disease, 10 target images per disease: F1 gains of 11.1-29.3 points over no target data, and +8.5 points on average over fine-tuning with the same target images (FMDA; ~223k leaf images from 20 fields; snippet). — [Kudo et al. 2024](https://arxiv.org/html/2412.18859v1); related TMPS with 10 target samples per disease — [arXiv 2510.12909](https://arxiv.org/html/2510.12909v1)
- Strawberry leaves (MobileViTv2-0.5, preprint, snippet): macro-F1 0.940 with 5 labelled target images per class and 0.988 with 10, vs 0.994 with the full labelled target set. — [SmartBerry-DA](https://www.researchsquare.com/article/rs-10938933)
- Lab-to-field cross-domain few-shot crop disease: 63.95% (1-shot) / 80.13% (5-shot). — [Yang et al. 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11688362/)
- Small test sets "inherently lead to large error bars, eg ±10% for 100 samples", and "the standard error across folds strongly underestimates them". — [Varoquaux 2018](https://arxiv.org/abs/1706.07581)
- Rice leaf cross-dataset (2026 preprint): strong augmentation recovered only +0.070 macro-F1 of the cross-dataset loss. — [Paul 2026](https://arxiv.org/abs/2609.31709)
- Plant disease (older, 2016): ~99% held-out -> 31.4% on other-source images. — [Mohanty et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5032846)

### Inferences
- The current field number (36/42 = 86% "segar") is sensitivity on fresh meat only, not accuracy: a model that always says "segar" would score 100%. It cannot support any claim about false-fresh rate or balanced accuracy.
- Sample size (my calculation, Wilson 95% interval, treating images as independent): an observed 92% needs about n = 150 to get a lower bound of ~86.5%; n = 100 gives ~85.0%; n = 42 at 86% gives ~72-93% (as already computed in the project). Because photos of one piece are correlated, the effective n is closer to the number of pieces x time points; use a cluster (piece-level) bootstrap. Practically, an "86-87% lower bound" claim needs on the order of 100+ independent pieces/time points per class, which a 1-week field test cannot deliver; the thesis should report the point estimate with a wide CI and state the lower bound honestly.
- Minimum local data that would make 86-90% plausible (inference from the few-shot DA evidence, not a guarantee): both classes photographed with the A31 in the app's capture flow, at least ~10 independent pieces per class from several purchase days/vendors (5-10 per class was where plant studies recovered most of the gap), with the 36-hour time series providing within-piece fresh -> spoiled transitions under the same background/light (which removes the background-class confound). Use it either for evaluation only (clean external test) or for last-layer / first-block fine-tuning with leave-one-piece-out; if used for training, the external test must come from different pieces and days.
- Reporting template for the thesis: (1) random-split result labelled "leaky, for comparison only"; (2) LOSO within MD_CQE; (3) LODO per held-out source with balanced accuracy, false-fresh rate, macro-F1, ECE and cluster-bootstrap 95% CIs; (4) external A31 field test with both classes, same metrics plus coverage at the abstention threshold; (5) stability metrics (Section 5); (6) colour-baseline and frozen-DINOv2 baselines on the same folds to show where the ceiling is.

### Gaps
- The primary chicken study behind the 91.5%/89.0% figures was not identified (review full text blocked, HTTP 403).
- The Scientific Reports chicken-breast study (Jian et al. 2025, YOLOv8n-based, DOI 10.1038/s41598-025-13576-1) could not be read (login redirect); its split and mobile-device result are unknown.
- A search snippet attributed "92.82% accuracy ... 98.37% external validation" to a 2026 chicken-breast paper; source and meaning unclear, not used.
- No meat/fish freshness study found with leave-one-device-out or leave-one-batch-out validation; this absence is itself a finding for the BAB 2 critique.

## 7. Prioritized 1-week experiment plan (ablations and metrics)

### Takeaway
Spend the week on cheap, evidence-backed changes evaluated with group-aware folds, and on getting a both-class A31 test set; skip MixStyle/RandConv/Fourier/IRM/GroupDRO and big-teacher distillation. Expected gains on LODO from training tricks alone are a few points (DomainBed-scale +2-4 pp), not the 20-60 point gap; the gap closes only with target-domain data.

### Cited Findings
- Weight averaging gives +2.3 (SWA) to +3.6 (SWAD) pp average OOD on DomainBed; ERM is otherwise a strong baseline. — [Cha et al. 2021](https://ar5iv.labs.arxiv.org/html/2102.08604); [Gulrajani & Lopez-Paz 2021](https://arxiv.org/abs/2007.01434)
- LP-FT: +10% OOD vs full fine-tuning on average across 10 shift datasets. — [Kumar et al. 2022](https://arxiv.org/abs/2202.10054)
- Surgical fine-tuning on small target data beats full fine-tuning for input-level shifts. — [Lee et al. 2023](https://ar5iv.labs.arxiv.org/html/2210.11466)
- Last-layer retraining on small balanced data takes minutes and fixes spurious-correlation reliance. — [Kirichenko et al. 2022](https://arxiv.org/abs/2204.02937)
- Strong label-preserving augmentation: +0.070 cross-dataset macro-F1 in the closest small-data analogue. — [Paul 2026](https://arxiv.org/abs/2609.31709)
- 5-10 labelled target images per class recover most cross-domain loss in plant-disease studies. — [Kudo et al. 2024](https://arxiv.org/html/2412.18859v1); [SmartBerry-DA](https://www.researchsquare.com/article/rs-10938933)

### Inferences
Ranked by expected benefit per GPU-hour (opinion grounded in the findings above):

| Rank | Change | Why | Cost |
|---|---|---|---|
| 1 | Both-class A31 field set (time series 0-36 h, several pieces) as external test; optionally last-layer / first-block fine-tune with leave-one-piece-out | Only lever with evidence of closing large cross-domain gaps | Field work + minutes of GPU |
| 2 | Group-aware weighting (1 / session size) + class balance per source; group-aware model selection | Removes burst dominance and leakage in model selection | Trivial |
| 3 | Weight averaging: SWA/SWAD-style average over the last 20-30% of FT + uniform soup of 3 seeds | +2-4 pp OOD on DomainBed, zero inference cost | ~3 runs per fold |
| 4 | LP-FT hygiene (converged head, low FT LR) + WiSE-style interpolation LP<->FT, alpha sweep | +OOD in LP-FT/WiSE-FT papers | Free (post-hoc interpolation) |
| 5 | Colour-safe strong augmentation: scale/crop/rotate, blur, noise, JPEG, equal-channel exposure/gamma, background-only randomization | +0.07 F1 analogue; keeps signal | 1 run per fold |
| 6 | Inference stack: multi-crop + flip averaging, temporal EMA, margin-based abstention, temperature scaling on held-out data | Reduces flip-flopping; honest uncertainty | No training |
| 7 | Diagnostics: frozen DINOv2/MobileCLIP linear probe; CIELAB colour baseline; meat-only vs background-only | Shows the ceiling is data-limited | ~1 day |
| Skip | MixStyle, RandConv, Fourier amplitude mix, GroupDRO, IRM, MMD, big-teacher KD, AdaBN | Below ERM in DomainBed, colour-destructive, or needs 10^3+ epochs | - |

Suggested schedule:
- Day 1: evaluation harness: LODO + LOSO folds, cluster-bootstrap CIs, balanced accuracy, false-fresh rate, macro-F1, ECE(15 bins), coverage at abstention threshold; repeated-capture stability protocol on the app (flip rate, SD of p(segar)).
- Day 2: rank 2 + 3 (weighting, averaging, 3 seeds) on all LODO folds; compare to current A2.
- Day 3: rank 4 + 5 ablations (one factor at a time; keep BN frozen, no hue/saturation ops).
- Day 4: rank 7 diagnostics (frozen DINOv2/MobileCLIP probe, colour baseline) for the thesis narrative.
- Day 5: A31 field data (both classes) -> external test; if the thesis plan allows, last-layer vs first-block fine-tune with leave-one-piece-out.
- Day 6: rank 6 inference stack measured on repeated captures and field set; set abstention threshold for a target false-fresh rate on held-out data.
- Day 7: freeze final model (fp16), export, re-run field evaluation through the C++ path, write results with CIs.

Primary metrics: balanced accuracy and false-fresh rate (safety) per held-out source and on the field set, each with cluster-bootstrap 95% CI; secondary: macro-F1, ECE, coverage-at-threshold, flip rate across repeated captures; for t-hat: MAE (h), Spearman per piece.

### Gaps
- No direct evidence on how many GPU-hours each run takes for MobileNetV4-Conv-Small on ~2.7k images on an RTX 4050 Laptop; the schedule assumes runs of minutes to an hour, which should be checked against the project's own logs.
- Expected gain sizes are transferred from ResNet-50/ImageNet-scale DG benchmarks and plant-disease studies; their size on this chicken task is unknown until measured.
