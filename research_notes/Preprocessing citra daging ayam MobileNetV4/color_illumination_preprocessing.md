# Color & Illumination Preprocessing for Smartphone Raw-Chicken Freshness CNNs (MobileNetV4-Conv-Small, 224x224)

Scope note: research done 1 Dec 2026. Project facts (pipeline, LODO 18-66%, background correlation, opposite b* direction across sources, 42 market photos, thawed-chicken report) are taken from the assignment and were not re-verified. "Inference" = reasoning by the researcher, not a cited result. Older (pre-2015) work is labelled "classic".

## Q1. Computational color constancy (gray-world, shades-of-gray, max-RGB, gray-edge, FFCC/FC4/learned AWB): cost on mobile, effect on downstream classification, when WB destroys the color signal, background-only or reference-based illuminant estimation

### Takeaway
The only controlled evidence found on raw food shows that color normalization helps CNN features modestly (about +5 accuracy points with Retinex) when both illuminant color and light direction vary, and that simple gray-world/gray-edge effects on other features are mixed (they can help or hurt). For DNN classifiers in general, Afifi & Brown (ICCV 2019) found that training with realistic white-balance (WB) error augmentation beats WB-correcting the training set and roughly ties test-time WB correction. So test-time color constancy is a cheap but risky add-on, not the main lever. No study was found that measures gray-world on meat-dominated frames; the risk that it erases the meat's color signal follows from how the method works (inference) and must be tested.

### Cited Findings
- Incorrect in-camera WB lowers ImageNet top-1 accuracy by about 10 points for common CNNs (AlexNet -11.2, VGG-16 -10.4, VGG-19 -10.2, GoogLeNet -10.7, ResNet-50 -11.1, ResNet-101 -10.9 points); on real in-camera WB errors (their "Cat-2" set) the drop is about 6 points (AlexNet 0.792 -> 0.734; SmallNet 0.467 -> 0.404) — [Afifi & Brown, ICCV 2019 (arXiv 1912.06960)](https://ar5iv.labs.arxiv.org/html/1912.06960)
- In the same paper, training on WB-*corrected* images gave only small gains on test images with synthetic WB errors (+1.4 to +2.8 points), whereas their WB *augmentation* gave +9.2 to +14.4 points (e.g., AlexNet CIFAR-100: 0.526 original -> 0.543 WB-corrected training -> 0.670 WB-augmented training) — [Afifi & Brown 2019](https://ar5iv.labs.arxiv.org/html/1912.06960)
- When test images were WB-corrected with a pre-processing step (WB-sRGB), the WB-corrected-train-and-test model and the WB-augmented model were about equal (SmallNet 0.492 vs 0.484; AlexNet 0.784 vs 0.787). The authors note correction must run on every test image, augmentation does not — [Afifi & Brown 2019](https://ar5iv.labs.arxiv.org/html/1912.06960)
- RawFooT (68 raw-food classes, 46 lighting conditions incl. 12 daylight CCTs 4000-9500 K and 6 LED CCTs 2700-6500 K): with VGG-VeryDeep-16 features, color normalization raised average accuracy from 70.81% to 75.33% (temperature OR direction change) and from 63.64% to 68.96% (temperature AND direction change), best with Retinex (Frankle-McCann) — [Cusano, Napoletano, Schettini, "Evaluating color texture descriptors under large variations of controlled lighting conditions" (arXiv 1508.01108)](https://ar5iv.arxiv.org/html/1508.01108)
- RawFooT, hand-crafted features: Gray World raised LBP-RGB accuracy under daylight CCT change (72.40 -> 77.88%) but lowered it under LED CCT change (48.39 -> 47.09%; Gray-Edge 44.01%); for the LCC descriptor Gray-Edge lowered accuracy (88.78 -> 82.16%). Grayscale features often beat RGB features when illuminant color changes (LBP-L 70.77% vs LBP-RGB 48.39% under LED CCT change) — [Cusano et al. (arXiv 1508.01108)](https://ar5iv.arxiv.org/html/1508.01108)
- Fast Fourier Color Constancy (FFCC) reports a 13-20% reduction in angular error vs the prior state of the art and a 250-3000x speedup, running at about 700 frames per second on a mobile device — [Barron & Tsai, CVPR 2017 (arXiv 1611.07596)](https://arxiv.org/abs/1611.07596)
- A 2025 extension (Integral FFCC, multi-illuminant) reports 5.8 ms per 64x48 preview image on CPU — [Integral Fast Fourier Color Constancy (arXiv 2502.03494)](https://ar5iv.labs.arxiv.org/html/2502.03494)
- No study was found that directly measures gray-world preprocessing on food-classification CNN accuracy — [search result summary; RawFooT is the closest](https://ar5iv.arxiv.org/html/1508.01108)

### Inferences
- **Why WB can destroy the signal (inference from how the algorithms work):** gray-world / shades-of-gray / max-RGB estimate the illuminant from image statistics, assuming the scene averages to gray (or the brightest patch is white). If pink/red/yellow meat fills most of the frame (CrossChick crops 70% of the short side around the meat), the estimate tracks the *meat's* color. The correction then pushes the meat toward neutral, so a yellower (spoiled) or redder (fresh/bloody) piece is partly "corrected away". This matches the project's own design note (meter AE on meat, keep AWB from the whole scene). Severity grows with meat fraction; the gray-world family is the worst case, gray-edge is somewhat less tied to surface color (unverified here).
- **Background-only estimation is the only form that fits the project's logic:** estimate the illuminant (gray-world or shades-of-gray, p around 4-6) only from pixels *outside* the meat mask (the "ring" between the meat and the image edge), clamp the per-channel gains (e.g., to 0.7-1.4), and fall back to "no correction" when too few background pixels exist or the background is strongly colored. This is a few passes over ~50k pixels — expected well under 1 ms in C++ on a 224x224 or 1024 image (estimate, not measured). It is identical in Python and C++ if both use the same mask, same linearization choice, and same clamping.
- **Project-specific risk of background-only WB (inference):** the training sources have class-correlated backgrounds (background color alone predicts class at 71-100%). Normalizing each image by its background will transfer that background difference into the *meat* color (e.g., if spoiled samples sit on a bluish surface, correction makes those meats yellower). The model could learn a new, dataset-specific meat-color shortcut. This must be checked with LODO before adoption.
- Learned AWB (FFCC, FC4, C4) is generally trained per camera sensor on raw/linear data; the training images here are processed sRGB JPEGs from 3 unknown pipelines plus WhatsApp-recompressed photos, so a learned method is unlikely to be portable within 1 week (inference; FFCC per-camera training requirement not re-verified this session).
- Afifi & Brown's numbers come from generic object recognition where color is a nuisance; for freshness, color is the label. Their augmentation result therefore transfers only for *scene-wide* illuminant shifts, not for shifts that mimic spoilage. Expect smaller gains than +9-14 points.

### Gaps
- No study found that measures any color-constancy method on meat/chicken freshness CNN accuracy, nor on images where the object fills most of the frame.
- No verified runtime for FC4/C4 on mobile CPU was retrieved this session.
- No study found on background-ring-only illuminant estimation for food imaging.

## Q2. Reference-target calibration (white/gray card, ColorChecker, 3x3 or polynomial color-correction matrix) in smartphone food/meat studies: accuracy (ΔE) and consumer usability

### Takeaway
A reference card in frame plus a polynomial/3x3 color correction gives the best color fidelity (meat-specific camera systems reach ΔE*ab below about 2.2; smartphone systems about 2-5) and, in one raw-chicken-breast CNN study, raised accuracy from 80.05% to 95.66%. But CrossChick's training data has no card, so a card cannot be used for the model input in v1.0; its best near-term use is in the field-test protocol to measure the lighting.

### Cited Findings
- Raw chicken breast storage-time classification with CNNs: color correction to suppress lighting/camera color discrepancy improved the best model from 80.05% to 95.66% — [Zou, Kageyama, Yuan, "Color Change Analysis of Raw Chicken Breast over Different Timestamps Using CNNs", IEEJ Trans. Electr. Electron. Eng., Apr 2024 (catalog record; abstract-level numbers only)](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_proquest_journals_2957647921)
- A smartphone method for chicken meat quality places a pre-defined color card beside the meat, localizes the card in the image, and corrects color before evaluation; the authors describe color as one of the most significant freshness indicators — [IEEE Access 2020, "A Novel Chicken Meat Quality Evaluation Method Based on Color Card Localization and Color Correction" (DOAJ record; full text not retrieved)](https://doaj.org/article/7c85045ea6f24816bc75f5691c990a04)
- Classic (pre-2015) meat example: a calibrated laboratory vision system for pre-sliced ham reached mean modelling error below 2.2 ΔE*ab with a polynomial transform, versus 8.8 ± 4.2 ΔE*ab with a simple sRGB transform — [Colour calibration of a laboratory computer vision system for quality evaluation of pre-sliced hams, Meat Science (PubMed 22063973)](https://pubmed.ncbi.nlm.nih.gov/22063973/)
- Smartphone + ColorChecker (veterinary skin, lab setting): ΔE 1.8-6.6 (CIE76) and 1.1-4.5 (CIE94) — [Accuracy of an Affordable Smartphone-Based Teledermoscopy System for Color Measurements in Canine Skin (PMC7662536)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7662536/)
- Smartphone colorimetry review: a ΔE above 20 between spectrophotometer and smartphone was reduced to ΔE < 5 after calibration processing; 8-bit RGB limits sensitivity to about ΔE 1.5 in the worst case — [Smartphone-Enabled Colorimetry (PMC10304433)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10304433/)
- Poultry note: one study judged the colorimeter unrepresentative for lighter poultry (chicken, turkey) and found computer vision represented poultry color better (Spearman correlation; paywalled) — [British Food Journal, doi 10.1108/bfj-06-2018-0376](https://doi.org/10.1108/bfj-06-2018-0376)
- Pocket colorimeters (Nix, Spectro 1) vs Minolta on pork: high reliability but different absolute values; Bland-Altman used for agreement — [A Comparison of Fresh Pork Colour Measurements by Using Four Commercial Handheld Devices (PMC8618554)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8618554/)

### Inferences
- A card only helps if *training* images were captured/corrected with the same card. None of the three Mendeley sources has a card, so card-based correction at inference would create a train/serve mismatch. It fits v2.0 (if new primary data is collected with a card), not the 15 Dec deadline.
- **Cheap, high-value use now:** put a neutral gray/white card (or a ColorChecker) in a corner of every field-test photo, *outside* the guide box. It does not change the model input, but it lets the team measure the illuminant per photo afterwards (e.g., report gray-card chromaticity vs prediction errors) and later evaluate card-based correction offline.
- Consumer usability: asking users to carry a card is a strong barrier for a consumer app for color-blind users; best treated as an optional "calibration mode", not a requirement (opinion; no usability study found).

### Gaps
- No smartphone-vs-colorimeter ΔE validation specific to raw chicken was found.
- Method details of the Zou 2024 correction (card-based or algorithmic) and per-model numbers were not retrieved (paywalled).
- No consumer usability study of in-frame color cards for food apps was found.

## Q3. Color-space transforms as input or extra features (CIELAB, HSV, rg-chromaticity, log-chroma, comprehensive normalization, illumination-invariant images)

### Takeaway
Illuminant color temperature alone moves chicken-breast CIELAB values far more than typical colorimeter cut-offs (b* from 52.7 to 8.2 between 2500 K and 8500 K; ΔE 4.7 even between 6000 K and 6500 K). Converting the CNN input to Lab/HSV does not remove that shift and breaks the ImageNet RGB pretraining; RGB stays the best CNN input. Color-space features are best used in the required CIELAB baseline model and in diagnostics, not as the CNN input.

### Cited Findings
- 13 CCTs (2500-8500 K) on skinless chicken breast (17 samples) and skin-on drumstick (17), one smartphone (Xiaomi/POCO), high-CRI LED chamber: breast L* 60.21 -> 69.63, a* 34.43 -> 12.10, b* 52.72 -> 8.19, C* 63.00 -> 14.74 from 2500 K to 8500 K; ΔE*ab vs 6500 K = 42.86 at 2500 K, 4.71 at 6000 K, 9.09 at 8500 K (breast) — [Güngören & Güngören, "Correlated Color Temperature Affects Image-Based Color Analysis of Chicken Breast and Drumstick", Foods 15(15):2602, 2026](https://www.mdpi.com/2304-8158/15/15/2602)
- Same study: L* moved across common pale/normal/dark cut-offs (e.g., <56, 56-62, >62), so uncontrolled lighting can change quality classes; the authors recommend controlling and reporting CCT, warn that a nominal 6500 K LED is not D65, and recommend a color target for verification. A ColorChecker was used only for setup, not for a CCM — [Güngören & Güngören 2026](https://www.mdpi.com/2304-8158/15/15/2602)
- Systematic ImageNet evaluation of CNN design choices found RGB to be the most suitable input color space; removing color reduced accuracy — [Mishkin et al., "Systematic evaluation of CNN advances on the ImageNet" (arXiv 1606.02228)](https://arxiv.org/pdf/1606.02228)
- Image-derived L* can differ from colorimeter L*, so the two should not be treated as interchangeable — [search summary pointing to PMC7477213](https://pmc.ncbi.nlm.nih.gov/articles/PMC7477213/table/T2) (secondary, not opened)

### Inferences
- The project's observation that the b* direction of change (fresh vs spoiled, after WB) is *opposite* between sources is consistent with the Güngören data: b* is the coordinate most sensitive to illuminant CCT (44.5-unit range), so a fixed color-space transform cannot recover a consistent "spoilage direction" when the capture illuminant/pipeline differs per source. Lab input would not fix this; only illuminant control/estimation or illuminant-invariant training can.
- Chromaticity (r = R/(R+G+B), g = G/(R+G+B)) removes brightness only, not illuminant color; log-chroma differences cancel a diagonal (von Kries) illuminant only if a reference surface is available in the same image. Both are better as inputs to the required CIELAB/ridge baseline and to diagnostics (e.g., plot meat a*/b* vs background a*/b* per source) than as CNN input (inference).
- If an extra color channel is wanted, keep RGB for the pretrained stem and add features in a small side head (e.g., meat-mask mean a*, b*, hue) — but this adds Python/C++ parity work and is not supported by direct evidence (speculation).

### Gaps
- No chicken study found that quantifies storage-related ΔE (fresh vs spoiled at room temperature) alongside illuminant-related ΔE in the same setup; this comparison would show whether illumination noise exceeds the spoilage signal.
- No meat/fish freshness CNN paper found that compares RGB vs Lab vs chromaticity input under cross-camera testing.

## Q4. Contrast/exposure normalization (CLAHE, histogram equalization, Retinex MSR/MSRCR, gamma): effect on color fidelity and CNN generalization

### Takeaway
Evidence is thin and mostly from tasks where color is a nuisance. Retinex gave about +5 points for CNN features on raw-food images under combined light-color and direction change, but freshness depends on absolute lightness and chroma (L* and C* change with spoilage and with lighting), so per-channel CLAHE/equalization/MSRCR can remove real signal. Do not use per-RGB-channel equalization; if tested, apply only to the L channel and only as an ablation.

### Cited Findings
- Retinex (Frankle-McCann) gave the best gain for CNN features on RawFooT: 63.64% -> 68.96% under combined CCT and direction change — [Cusano et al. (arXiv 1508.01108)](https://ar5iv.arxiv.org/html/1508.01108)
- L* of chicken breast moves about 9.4 units across CCT and crosses pale/normal/dark cut-offs, i.e., lightness is both a lighting nuisance and a quality signal — [Güngören & Güngören 2026](https://www.mdpi.com/2304-8158/15/15/2602)
- Searches found studies reporting CLAHE gains on non-food tasks (e.g., cervical cytology), but no study that isolates CLAHE's effect on color-dependent classes — [Contrast Enhancement or Noise Reduction? (arXiv 2610.11086)](https://arxiv.org/pdf/2610.11086)

### Inferences
- Per-channel histogram equalization/CLAHE in RGB changes the ratios between R, G and B, i.e., changes hue and chroma — the exact cue the model uses. MSRCR also re-maps color. These should be avoided as default steps.
- Exposure is better handled at capture (AE metered on the meat, see Q6) and in training (brightness/contrast jitter; the project already uses augmentation without hue/saturation). A mild global gamma/brightness normalization (e.g., scale so the meat-mask median V hits a fixed value) is cheap and parity-safe, but it also erases L* differences between fresh and spoiled meat — test it, do not assume it helps.
- The existing quality gate (dark/glare/blur hints) is the right place for exposure problems: reject or warn instead of "fixing" pixels.

### Gaps
- No meat/food freshness study found that measures CLAHE/HE/Retinex on cross-source CNN accuracy.
- No numbers found for Retinex runtime on mobile CPU.

## Q5. Background removal / meat masking and meat-only patches for domain generalization

### Takeaway
Masking is the most directly relevant step for CrossChick's measured failure (background alone predicts class at 71-100% in LODO), but the literature found gives no ablation proving its benefit: the closest 2026 meat paper uses U-Net segmentation before classification without measuring its effect. The project already has a hue-gated Otsu mask in Python; masking at both train and test time (neutral background) removes the background shortcut but also removes the scene reference that background-based WB would need.

### Cited Findings
- Bramantyo et al. (2026, meat freshness, smartphone): U-Net (ResNet-34 encoder) segments meat before classification; IoU 0.7494, Dice 0.8188 against GrabCut pseudo-labels; no ablation of segmentation's effect ("left for future work"); only basic color/brightness jitter; phone pipeline differences (AWB, exposure) not evaluated — [Bramantyo et al., arXiv 2603.00368](https://arxiv.org/html/2603.00368v1)
- Same paper, out-of-distribution abstention AUROC (MSP / Energy / ODIN): MobileNetV3-Small 0.971 / 0.978 / 0.985; EfficientNet-B0 0.952 / 0.982 / 0.977; on-device TFLite float32 latency on Samsung Galaxy A55: MobileNetV3-Small 6.36 ms, EfficientNet-B0 17.21 ms — [Bramantyo et al. 2026](https://arxiv.org/html/2603.00368v1)
- Same paper: pHash deduplication removed 4,907 of 11,163 frames (43.95%) before splitting — [Bramantyo et al. 2026](https://arxiv.org/html/2603.00368v1)

### Inferences
- Two consistent options (train/serve parity required for either):
  1. **Mask + neutral fill:** compute the meat mask (port the existing Python hue-gate + Otsu + morphology to C++, or a tiny segmentation model), replace non-meat pixels with a constant gray (e.g., ImageNet mean) before the 224 crop/resize, in both training and app. Removes the background shortcut completely. Risk: mask errors on market scenes (blood, plastic, wet trays), and the "not meat" color gate already shows near-threshold cases (keyboard 0.384 vs 0.40).
  2. **Meat-only patches:** sample several square patches fully inside the mask and average predictions. Reduces framing sensitivity (relevant to the live-label fluctuation) and edge effects (yellowing edges after thawing). Cost: N forward passes per decision (~6-20 ms each for small models on mid-range phones, per Bramantyo's A55 numbers; A31 is slower — estimate).
- Masking and background-based WB conflict: option 1 deletes the background that a background-ring illuminant estimate needs. A combined pipeline must estimate WB from the background *before* masking.
- Since A2 "market" augmentation already made the model stable under background swap but did not fix LODO, masking alone is unlikely to close the cross-source gap; the residual problem is meat appearance inconsistency between sources (project finding).

### Gaps
- No published ablation (with vs without meat masking) for meat freshness CNNs under cross-source testing was found.
- No study found on patch-based meat-only classification for freshness.

## Q6. Camera-side controls in Android CameraX/Camera2 (AE/AWB lock, metering regions, HDR/beauty, RAW) and frame-to-frame consistency

### Takeaway
CameraX supports separate AE, AF and AWB metering regions and AE/AWB locks through FocusMeteringAction; by default a metering point sets AF, AE *and* AWB regions, so the project's rule ("AE on meat, AWB from the whole scene") requires explicitly excluding FLAG_AWB. Locking AE+AWB once the box is on the meat is the cheapest way to make consecutive frames and the captured photo use the same color pipeline. Region support is device-dependent and silently ignored when unsupported, so the A31 must be checked.

### Cited Findings
- CameraX FocusMeteringAction: metering mode is a combination of FLAG_AF, FLAG_AE, FLAG_AWB; the **default is FLAG_AF | FLAG_AE | FLAG_AWB** (the point sets all three regions) — [CameraX FocusMeteringAction reference](https://developer.android.com/reference/androidx/camera/core/FocusMeteringAction)
- If a 3A component does not support metering regions, or its maximum region count is 0, its points are ignored; extra points beyond the supported count are dropped — [CameraX FocusMeteringAction](https://developer.android.com/reference/androidx/camera/core/FocusMeteringAction)
- AE/AWB are locked only if FLAG_AE / FLAG_AWB are in the locking mode (`setLockingMode`); otherwise regions update and AE/AWB keep adapting. Auto-cancel default is 5 s (`disableAutoCancel` available); locks persist until `cancelFocusAndMetering` or auto-cancel — [CameraX FocusMeteringAction](https://developer.android.com/reference/androidx/camera/core/FocusMeteringAction)
- Camera2 keys: CONTROL_AWB_LOCK ("whether AWB is currently locked to its latest calculated values"), CONTROL_AE_LOCK, CONTROL_AWB_REGIONS ("metering areas to use for auto-white-balance illuminant estimation"), CONTROL_AE_REGIONS, CONTROL_AWB_MODE, COLOR_CORRECTION_MODE (TRANSFORM_MATRIX uses COLOR_CORRECTION_TRANSFORM + COLOR_CORRECTION_GAINS), CONTROL_SCENE_MODE_HDR ("device-specific HDR mode"); capabilities MANUAL_SENSOR and MANUAL_POST_PROCESSING; hardware levels LEGACY / LIMITED / FULL / LEVEL_3 (LEVEL_3 adds RAW capture and YUV reprocessing) — [Camera2 CaptureRequest reference](https://developer.android.com/reference/android/hardware/camera2/CaptureRequest)
- The maximum number of AWB regions is a CameraCharacteristics key (CONTROL_MAX_REGIONS_AWB), not a CaptureRequest key — [Camera2 CaptureRequest reference (as summarized)](https://developer.android.com/reference/android/hardware/camera2/CaptureRequest)
- Lighting CCT difference of 500 K (6000 vs 6500 K) already gives ΔE*ab 4.71 on chicken breast, i.e., a visible color change — [Güngören & Güngören 2026](https://www.mdpi.com/2304-8158/15/15/2602)

### Inferences
- **Concrete live-scan recipe (inference, low effort):** (1) build a MeteringPoint at the guide-box center with metering mode `FLAG_AF | FLAG_AE` only (AWB stays global, as in the design note); (2) after the label is stable for ~0.5-1 s, issue an action with `setLockingMode(FLAG_AE | FLAG_AWB)` and `disableAutoCancel()`; (3) collect N frames (e.g., 8-15) under the lock and report the median/mean probability; (4) capture the still under the same lock; (5) `cancelFocusAndMetering()` when the user leaves the screen or moves to a new piece. This targets the "consecutive scans 80-100% then 41-65%" and framing-fluctuation reports, which are consistent with AE/AWB re-adapting per frame (plausible cause, not proven).
- Do not use AWB_MODE_OFF / fixed manual gains / custom COLOR_CORRECTION_TRANSFORM as the default: the training photos were taken with auto WB on other phones, so a fixed manual WB on the A31 would be a new domain shift. Locking auto WB keeps the "auto-WB look" the model was trained on while removing frame-to-frame drift.
- Disable scene modes/HDR (keep CONTROL_SCENE_MODE disabled, which is CameraX's default) and avoid any OEM "beauty"/scene-optimizer (in the Samsung camera app; CameraX/Camera2 apps generally do not get them) — inference.
- RAW capture requires the RAW capability (guaranteed at LEVEL_3); the Samsung A31's hardware level and CONTROL_MAX_REGIONS_AWB/AE values were not verified; check with `adb shell dumpsys media.camera` or a tiny CameraCharacteristics dump. RAW is not useful for v1.0 anyway because the training data are processed JPEGs.
- Gallery photos (incl. WhatsApp-recompressed) cannot benefit from camera locks; only training-side robustness (Q7) helps them.

### Gaps
- No measurement found of frame-to-frame AWB/AE color drift on mid-range Android phones, or of how much AE/AWB lock reduces prediction variance.
- Samsung A31 (SM-A315G) Camera2 hardware level, AWB-region support and AWB lock availability not verified.
- Full per-key text for CONTROL_AWB_LOCK (interaction with AWB modes, LEGACY behavior) was not retrieved.

## Q7. Photometric augmentation that simulates illuminant/camera changes without changing the meat's intrinsic color class; augmentation vs test-time correction

### Takeaway
Across two color-is-variable domains (generic DNNs with WB errors; histopathology with stain variation), realistic color augmentation during training is consistently as good as or better than normalizing colors at test time, with no inference cost and no train/serve risk. For CrossChick, a *bounded*, scene-wide illuminant/camera augmentation (von Kries gains + mild color-matrix jitter, applied to the whole frame) is the most evidence-backed low-effort step, but its range must stay smaller than the fresh/spoiled color difference.

### Cited Findings
- WB augmentation (Afifi & Brown) emulates 10 camera renderings per image: 5 color temperatures (2850, 3800, 5500, 6500, 7500 K) x 2 picture styles, via a 3x9 polynomial color mapping blended from k=25 nearest neighbours (RGB-uv histogram + PCA). It outperformed HSV jitter and RGB jitter on WB-error test sets (AlexNet CIFAR-10: 0.889 vs 0.864 HSV vs 0.872 RGB aug; CIFAR-100: 0.670 vs 0.613 vs 0.645). Runtime: 7.3 s CPU / 1.0 s GPU for ten 12-MP outputs; code public — [Afifi & Brown 2019](https://ar5iv.labs.arxiv.org/html/1912.06960); [WB_color_augmenter code](https://github.com/mahmoudnafifi/WB_color_augmenter)
- On real in-camera WB errors the gain from WB augmentation was smaller (AlexNet 0.787 vs 0.772 original when test images were also WB-corrected) — [Afifi & Brown 2019](https://ar5iv.labs.arxiv.org/html/1912.06960)
- Histopathology analog (9 centres, 4 tasks): Tellez et al. compared stain color augmentation and stain color normalization for CNN generalization to unseen centres — [Tellez et al., Medical Image Analysis 2019 (arXiv 1902.06543)](https://arxiv.org/abs/1902.06543). Secondary summaries report that HSV/HED color augmentation is advisable — [survey, arXiv 1912.12378](https://arxiv.org/pdf/1912.12378) — and that traditional normalization had negligible or negative effect while adding cost — [StyPath, arXiv 2007.05008](https://arxiv.org/pdf/2007.05008); and that augmentation usually outperforms normalization — [PMC9852546](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852546) (secondary; Tellez's own numbers not retrieved)
- Meat-freshness smartphone work so far uses only generic color jitter and does not evaluate AWB/exposure differences — [Bramantyo et al. 2026](https://arxiv.org/html/2603.00368v1)

### Inferences
- **Why "no hue/saturation augmentation" and "illuminant augmentation" are compatible:** HSV hue/saturation jitter changes the meat's color *relative to everything else in an arbitrary direction*. A von Kries illuminant shift multiplies R, G, B of the *whole frame* by the same gains (ideally in linear RGB: undo sRGB gamma -> gains -> re-apply gamma), which is what a different light/AWB error does. The meat-vs-background color relation is preserved. Keep shifts within a plausible daylight/LED locus (roughly 3500-7000 K equivalent, i.e., mild) and bounded so they stay smaller than the spoilage color change — exact bounds are a tuning choice (speculation; tune by ablation).
- Simple implementation fitting 1 week (inference): sample a CCT on the Planckian locus -> convert to RGB gains relative to 6500 K -> random strength in [0, 1] -> apply in linear space; optionally a small random 3x3 matrix near identity (diagonal ±5%, off-diagonal ±3%) for camera differences; plus JPEG re-compression (quality 50-90) to mimic WhatsApp photos. Training-only, so no C++ change.
- Interaction with A2 background swap: if the illuminant shift is applied *after* compositing a new background, meat and background shift together (realistic). If applied before, the background is unshifted (unrealistic). Apply after compositing.
- Given the measured cause (b* spoilage direction differs across sources), augmentation cannot fix label/biological inconsistency between sources; it can only remove illuminant/camera nuisance. The 86-90% cross-source target is not supported by any cited evidence for preprocessing alone (inference).

### Gaps
- No food/meat study found that tests WB/illuminant augmentation against test-time WB correction.
- Tellez et al. exact numbers (per-task AUC with/without augmentation/normalization) not retrieved.
- No evidence found on how large an illuminant augmentation can be before it overlaps the fresh->spoiled color change in chicken.

## Q8. Recommended pipeline(s) for CrossChick, ranked by expected benefit vs effort, and an ablation plan

### Takeaway
Ranked for a ~1-week window: (1) camera AE-on-meat + AE/AWB lock + multi-frame aggregation (app only, no retrain; targets the inconsistency reports); (2) bounded scene-wide illuminant/camera + JPEG augmentation (training only, strongest literature support); (3) optional background-ring shades-of-gray WB, test only via ablation because of the background-class correlation; (4) meat mask + neutral fill or meat-only patches if (2) leaves a background shortcut; avoid CLAHE/HE/Lab input. Use a gray card in field-test photos to measure lighting. Validate each step one at a time with LODO + LOSO + market photos + a both-class A31 field set, including a stability metric.

### Cited Findings
- Augmentation > correction for WB errors in DNNs (+9 to +14 points vs +1 to +3 points on synthetic WB-error tests) — [Afifi & Brown 2019](https://ar5iv.labs.arxiv.org/html/1912.06960)
- Color correction gave the largest single reported gain on raw chicken breast (80.05% -> 95.66%) but used corrected data in training and testing (setup details not retrieved) — [Zou et al. 2024](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_proquest_journals_2957647921)
- Lighting CCT moves chicken CIELAB far beyond quality cut-offs; control/report lighting — [Güngören & Güngören 2026](https://www.mdpi.com/2304-8158/15/15/2602)
- CameraX allows AE/AWB regions and locks to be set separately — [CameraX FocusMeteringAction](https://developer.android.com/reference/androidx/camera/core/FocusMeteringAction)
- OOD scoring (Energy/ODIN) reached AUROC 0.978-0.985 with MobileNetV3-Small for rejecting non-meat images in a meat app — [Bramantyo et al. 2026](https://arxiv.org/html/2603.00368v1)

### Inferences
**Ranked pipeline (benefit vs effort; all items are researcher recommendations, not cited results):**

| Rank | Step | Where | Effort | Expected benefit | Main risk |
|---|---|---|---|---|---|
| 1 | Meter AE (and AF) on guide box with `FLAG_AF\|FLAG_AE` only; lock AE+AWB once stable; aggregate 8-15 locked frames (median p); capture still under same lock | App (Kotlin), no retrain | 1-2 days | Fewer flip-flops between consecutive scans and live frames; same pipeline for live label and photo | Region/lock unsupported on A31 (silently ignored); lock from a bad first frame persists -> add re-lock on large scene change |
| 2 | Bounded illuminant (von Kries in linear RGB, mild CCT range) + small CCM jitter + JPEG q50-90, applied after background compositing | Training only | 1-2 days + retrain | Robustness to light/AWB/camera/WhatsApp differences; no parity risk | Too-strong shifts overlap spoilage color -> false-fresh up; must watch false-fresh rate |
| 3 | Test-time shades-of-gray (p≈4-6) estimated on background ring only, clamped gains, fallback to identity | Python + C++ (same code path), train + serve | 2-3 days | Normalizes scene illuminant for live/gallery | Background-class correlation transfers into meat color; colored trays mislead; meat-dominant frames -> fallback |
| 4 | Meat mask -> neutral gray fill (or average of meat-only patches) | Python + C++ | 3-5 days (port mask to C++) | Removes background shortcut; less framing sensitivity; patches reduce edge effects | Mask errors in markets; removes background needed by step 3 (do WB before masking) |
| 5 | Gray card in a corner of every field-test photo (outside guide box) | Protocol only | <1 day | Lets the team measure actual illuminant per photo and explain errors | None for the model |
| Avoid | Per-channel CLAHE/HE/MSRCR; Lab/HSV CNN input; fixed manual WB; gray-world over the whole meat-filled crop | — | — | — | Erases or distorts the color signal; breaks ImageNet RGB pretraining; new domain shift |

**Ablation plan (inference):**
- Change one factor at a time vs the current A2 model: A2 -> A2+aug(2) -> A2+aug+WB(3) -> A2+aug+mask(4) (and app-side step 1 evaluated separately, since it does not change the model).
- Test sets, reported separately: LODO (3 folds) for class; LOSO MD_CQE for t̂; 42 market photos (only "fresh" -> report fresh-recall, not accuracy); the A31 field test with **both** classes and the gray card; plus re-scans of the same piece.
- Metrics: balanced accuracy, **false-fresh rate** (safety), ECE; Wilson/bootstrap 95% CI **per group**; McNemar for paired model comparison on the same images.
- **Stability metric** (for step 1 and the thawed-chicken report): for each piece, 10 consecutive scans/frames -> SD of p(segar) and % class flips; compare locked vs unlocked AE/AWB on the A31 in the same lighting.
- **Synthetic illuminant stress test:** apply von Kries shifts (e.g., 3000, 4000, 5000, 6500, 7500 K) to each held-out image and report the % of predictions that change class; a robust model should have low flip rate while LODO accuracy does not drop.
- **Background-shortcut check after each step:** bg_only and bgswap modes (already in `evaluate.py`) must stay near chance / stable.
- Decision rule: keep a step only if it improves LODO balanced accuracy or stability *without* raising false-fresh beyond its CI, and it does not hurt LOSO t̂ MAE.
- Honesty note for the thesis: given the measured opposite b* spoilage direction across sources, no cited evidence supports reaching 86-90% cross-source accuracy through preprocessing alone; local both-class A31 data is likely required (inference).
- The thawed-chicken case (yellowing edges 6 h after thawing) is probably partly a genuine color change and out of the training distribution (no frozen-thawed samples are described for the three sources); meat-only center patches and multi-frame aggregation reduce edge/framing effects but cannot make the model reliable on thawed meat (inference).

### Gaps
- No published end-to-end comparison of these steps for meat freshness under cross-camera testing exists in the sources found; the ranking is based on transfer from general DNN (Afifi & Brown), raw-food texture (RawFooT), chicken CIELAB lighting (Güngören), and one chicken-CNN color-correction abstract (Zou).
- Latency of each step on the Samsung A31 was not measured; sub-millisecond estimates for gray-world-type statistics are arithmetic estimates, not benchmarks.
