# Image-based classification of iPSC-derived motor neurons from VCP-mutant ALS donors

This repository reanalyses the high-content fluorescence images of iPSC-derived motor neurons in Verzat et al., *Neuropathology and Applied Neurobiology* 2022;48(2):e12770 ([doi:10.1111/nan.12770](https://doi.org/10.1111/nan.12770)). The cultures come from healthy donors and from donors carrying VCP mutations that cause amyotrophic lateral sclerosis (ALS). I score each image field for ALS in three ways: (i) handcrafted features with logistic regression; (ii) logistic regression on frozen ImageNet ResNet18 features; and (iii) a ResNet18 fine-tuned in PyTorch. Each score is tested under random splits and under a split that holds out whole donors, with positive, negative, planted, and technical controls.

## Data

| Source | Content | Fields |
|---|---|---|
| Zenodo record [4664177](https://zenodo.org/records/4664177) (a subset of IDR idr0112) | Untreated wells on plates P11, P16, P17, P20, P27, P28, and P29 | 980 |
| IDR [idr0112](https://github.com/IDR/idr0112-verzat-motorneurons), plate P16 | Isogenic line with the R155C mutation corrected (wells B5 and C5) | 24 |
| IDR idr0112, plate P03 | Untreated and osmotic-stress wells of the seven main lines | 280 |

Three channels are used: DAPI, βIII-tubulin, and TDP-43. Plate P03 has no βIII-tubulin stain.

| Group | Donor | Lines | Mutation | Plates |
|---|---|---|---|---|
| Control | CTRL1, CTRL2, CTRL3 | one line each | none | main set and P03 |
| ALS | ALS-A | MUT1, MUT2 | VCP R155C | main set and P03 |
| ALS | ALS-B | MUT3, MUT4 | VCP R191Q | main set and P03 |
| Isogenic | ALS-A | MUT_ISOGENIC | R155C corrected | P16 only |
| New lines | CTRL6 and ALS-C | CTRL6; MUT5, MUT6 | none; VCP R191Q | P28 only, never used for training |

The images are reused under the CC BY 4.0 licence of the data set. Parts 1a and 1b download them into `data/`, which is not tracked in this repository (about 11 GB of raw images and 12 GB of processed arrays).

## Pipeline

The pipeline has six Parts, all in Python.

| Part | Script | Output folder | Description |
|---|---|---|---|
| 1a | `Part1a_Download_code.py` | `Part1a/` | Reads the index of the 23.9 GB Zenodo zip and downloads only the images used here (three channels, two middle z-planes) |
| 1b | `Part1b_Download_IDR_code.py` | `Part1b/` | Downloads the isogenic and P03 wells from the IDR FTP site over HTTPS |
| 1c | `Part1c_Data_code.py` | `Part1c/` | Builds the field table and donor map, projects the two middle planes, cuts each field into 16 tiles of 224 px, and runs field QC with planted QC controls |
| 2 | `Part2_Features_code.py` | `Part2/` | Measures 15 handcrafted features per field and fits a logistic regression under a random field split and a donor split |
| 3 | `Part3_CNN_code.py` | `Part3/` | Fine-tunes ResNet18 on the tiles under three splits, and fits a logistic regression on frozen ResNet18 features |
| 4 | `Part4_Validation_code.py` | `Part4/` | Compares the three scores by donor, on the isogenic line, and on the new lines. Checks the scores against cell count and shows tile close-ups |

Each Part writes a log and a guardrail ledger with PASS, WARN, or FAIL for each check, and stops at the first FAIL. Figures are saved as SVG and PNG, and the data behind each figure are in the Part's Excel workbook.

## How to run

I ran the pipeline on Fedora Linux with Python 3.13, PyTorch 2.16.0 and torchvision 0.29.2, and one NVIDIA RTX 4090. The scripts expect the repository at `~/PyTorch_iPSC_MN_ALS`; set `MN_ROOT` to use another folder.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy pandas scipy scikit-image scikit-learn matplotlib openpyxl tifffile requests torch torchvision
python Part1a_Download_code.py list      # also downloads annotations_fluoMNs_subset.csv
python Part1a_Download_code.py fetch     # rerun to resume; MN_WORKERS=8 sets parallel downloads
python Part1b_Download_IDR_code.py list
python Part1b_Download_IDR_code.py fetch
python Part1c_Data_code.py
python Part2_Features_code.py
python Part3_CNN_code.py
python Part4_Validation_code.py
```

On my connection, the Zenodo download (Part 1a) took 3.8 hours. Part 3 took 21 minutes on the GPU, and Parts 1c, 2, and 4 each took under one minute.

## Settings

- Images: maximum projection of the two middle z-planes, scaled per plate between the 0.5th and 99.8th percentiles. Each 1080 px field is cut into a 4 x 4 grid of 270 px tiles, resized to 224 px. A tile is kept if nuclei cover at least 0.3% of it and, where stained, βIII-tubulin covers at least 1%.
- Field QC: a field is empty with fewer than 10 nuclei or less than 0.5% βIII-tubulin area, and out of focus when its DAPI focus score is below 0.25 times the plate median.
- Handcrafted features: 15 per field on nuclei, TDP-43, and neurites, with an L2 logistic regression (C = 1, balanced classes).
- Fine-tuned ResNet18: ImageNet weights, all layers trained for 8 epochs with AdamW (learning rate 1e-4 for the backbone and 1e-3 for the output layer, cosine schedule, batch 128), class-balanced loss, and random flips and 90° rotations. The last epoch is used, and a field's score is the mean of its tile logits. PyTorch deterministic algorithms are on.
- Linear probe: the 512 frozen ResNet18 features of each tile, averaged per field, with the same logistic regression as Part 2.
- Splits: random tile split and random field split (5 folds each; Parts 2 and 3 use the same field folds), and donor split (leave one donor out). The donor split gives the main result, because it tests each model on donors it has not seen.
- Inference: an exact permutation over all 10 ways of labelling two of the five donors as ALS. The smallest possible p is 0.10.
- Readings fixed before the real data were analysed: (i) the stress positive control must reach an AUC of at least 0.80 within held-out donors; (ii) arbitrary donor groupings must average 0.65 or less; and (iii) the isogenic line should score lower than its parent lines. Reading (ii) was first a band from 0.35 to 0.65. Simulations showed that with five donors, leave-one-donor-out AUC sits well below 0.5 when there is no effect. The lower bound was therefore removed.
- Seeds: 735921 (splits), 482617 (CNN), 908213 (controls), 169054 (bootstrap), and 374096 and 100272 (Part 1c).

## Controls

- **Positive control.** Osmotic stress against untreated wells on P03, under the donor split. Each donor has both conditions, and the AUC is computed within each held-out donor. P03 has no βIII-tubulin, and this control uses separate models on DAPI and TDP-43.
- **Negative controls.** Labels shuffled within each donor and plate, under the random field split. Six arbitrary donor groupings, each pairing one control and one ALS donor, under the donor split.
- **Planted controls.** Part 1c plants blurred DAPI, background-only fields, and 1% added noise. In Part 2, a 2 SD signal is planted for an arbitrary pair of donors. Part 3 plants a Gaussian blur (sigma 2 px) of DAPI in the shuffled-label fields and in all tiles of two donors. In Part 4, a score is built with a known correlation to nuclei count.
- **Technical controls.** TDP-43 must be more nuclear than βIII-tubulin, which checks the channel order. Tiles are rebuilt from the projections and must match the stored tiles. Part 2 recounts the nuclei. Part 4 recomputes the donor-split scores of all three methods, and the handcrafted isogenic and new-line scores, from the saved inputs.
- **Clone reference.** The isogenic line is compared with the gap between its two parent clones, MUT1 and MUT2.

## Limitations

- The main set has five donors (three control and two ALS). With only 10 possible labellings under the donor split, its permutation p cannot fall below 0.10.
- Each ALS donor has two clones and each control one line. Donor, line, and genotype cannot be separated, and the lines are spread unevenly across plates.
- The stress control runs on P03 without βIII-tubulin, with its own models. It shows that a strong image change carries over to unseen donors, but it does not test the ALS models themselves.
- The new lines come from one plate, with one new control line (20 fields). CTRL6 and ALS-C share sex and the age label "fetal", and IDR does not say whether they come from the same person.
- The Zenodo table gives P29 as day 6 in vitro and IDR gives day 17. P29 was kept.
- The original authors left out the CTRL4 and CTRL5 wells ("too many non neuronal cells") and the P11 CTRL1 wells ("cells are too sparse"). These are not used here.
- The tile rule keeps some nearly empty tiles, and the fine-tuned CNN gives them extreme scores (Part 4 close-ups).
- The CNN settings were fixed before the run and not tuned. Other settings or architectures might score differently, but would face the same five-donor limit.
- The Part 4 comparisons (the clone reference, the plate centring, and the cell-count test) were designed after the Part 3 results were seen, and are reported as observed.

## Results

All three methods looked accurate on random splits, with AUCs from 0.732 to 0.996. None generalised clearly to donors it had not seen. Only the handcrafted features gave a donor-split AUC above 0.5 (0.59), which ranked first of the 10 donor labellings (p = 0.10). Both neural-network methods were at chance (0.42 and 0.45). The controls show that the pipeline can carry a signal to unseen donors: osmotic stress and planted image artefacts were detected in held-out donors with AUCs of 0.995 to 1.000. No guardrail failed. The two WARNs are the P29 date mismatch and the Part 3 isogenic reading.

### Data and quality control

Part 1c built a table of 1,284 fields on eight plates: 980 from the Zenodo subset and 304 from IDR. Of these, 1,246 (97.0%) passed QC. The 38 that failed were empty, and the lowest pass rate was 89% (CTRL2). TDP-43 was more nuclear than βIII-tubulin in 99.8% of 994 evaluable fields (median nuclear:perinuclear ratio 3.12, against 0.80), which confirms the channel order. All planted QC fields behaved as expected: the blurred and background-only fields were flagged (100%), and the fields with added noise passed (100%). In total, 15,194 of the 20,544 tiles were kept.

![Example fields](Part1c/Part1c_MN_1_example_fields.png)

**Example fields on plate P16.** One field each from CTRL1, MUT1 (ALS-A), MUT3 (ALS-B), and the isogenic line. Top row: the whole field with the 4 x 4 tile grid. Middle row: one tile. Bottom row: TDP-43 alone in the same tile.

![Fields per line](Part1c/Part1c_MN_2_fields_per_line.png)

**Fields per line and plate.** (A) Fields per line before and after QC. (B) Passing fields per line and plate. The new lines appear only on P28, and the isogenic line only on P16.

### Handcrafted features (Part 2)

The main set had 886 fields (523 ALS and 363 control) from five donors. Logistic regression gave an AUC of 0.732 under the random field split and 0.590 under the donor split. This donor-split AUC was the highest of the 10 donor labellings (p = 0.10), and it was 0.596 without the nuclei count. CTRL3 scored as high as ALS-B, and the two ALS donors did not both rank above the three controls. Of the single features, nuclear TDP-43 was lower in ALS fields (AUC 0.35), and ALS fields had a larger share of nuclei with a TDP-43 nuclear:perinuclear ratio below 2 (AUC 0.61).

The controls behaved as expected: (i) osmotic stress gave an AUC of 1.000 within held-out donors; (ii) shuffled labels gave 0.510, below the leakage limit of 0.579; (iii) the six arbitrary groupings averaged 0.330 (range 0.144 to 0.427); and (iv) the planted signal gave 0.911 on its own and 0.830 next to the real features, against 0.201 without it.

![Handcrafted features](Part2/Part2_MN_1_features.png)

**Four handcrafted features by donor.** Each panel title gives the field AUC. An AUC above 0.5 means higher values in ALS fields.

![Handcrafted classifier](Part2/Part2_MN_2_classifier.png)

**Handcrafted classifier.** (A) AUC of the main analyses (dark) and the controls (grey). (B) Standardised coefficients of the model fitted to all main fields. (C) Scores on plate P16 from the model trained without ALS-A. The parent lines and the isogenic line come from the held-out donor.

### Fine-tuned ResNet18 and linear probe (Part 3)

| Method | Random tile split | Random field split | Donor split |
|---|---|---|---|
| Handcrafted features + LR (Part 2) | | 0.732 | 0.590 (p = 0.10) |
| Frozen ResNet18 features + LR | | 0.824 | 0.418 (p = 0.30) |
| Fine-tuned ResNet18 | 0.996 | 0.992 | 0.448 (p = 0.20) |

Values are field AUCs, and LR is logistic regression. The fine-tuned CNN separated fields of donors it had seen almost perfectly, but it was at chance on unseen donors. Its donor-split AUC for the true ALS labelling (0.448) fell inside the range of the arbitrary groupings (0.035 to 0.449). Over the 8 epochs, the held-out AUC under the donor split stayed between 0.33 and 0.55, while both random splits rose to 0.99. The tile split and the field split gave almost the same AUC. Most of the inflation therefore comes from the donors, wells, and plates that random splits share.

The CNN controls behaved as expected: (i) osmotic stress gave 1.000 within held-out donors; (ii) the planted blur gave 1.000 with shuffled labels and 0.995 when planted in two donors, against 0.108 for the same two donors without the blur; (iii) shuffled labels gave 0.473; and (iv) the arbitrary groupings averaged 0.206. On plate P16, the model trained without ALS-A scored the isogenic line higher than its parent lines (mean logit 2.10, against -1.27; AUC 0.083). This is opposite to reading (iii). The 81 fits took 21 minutes in total (median 17 s per fit).

![CNN training](Part3/Part3_MN_1_training.png)

**CNN training.** (A) Training loss, one line per fold. The dashed line marks chance (0.693). (B) Held-out field AUC after each epoch. This was recorded for monitoring and was not used to choose the epoch. (C) Field scores under the donor split, with each donor scored by the model that did not see it.

![Method comparison](Part3/Part3_MN_2_comparison.png)

**Methods and CNN controls.** (A) Field AUC for ALS against control by method and split. (B) CNN controls. (C) CNN scores on plate P16 from the model trained without ALS-A.

### Validation (Part 4)

Part 4 recomputed the donor-split scores of all three methods from the saved inputs, with a largest difference of 1.3e-13.

No method ranked both ALS donors above the three controls. The methods also disagreed on the donor order, and their field scores agreed only weakly within donors (Spearman 0.27 to 0.43).

| Method | Isogenic shift from parents (SD) | Gap between MUT1 and MUT2 (SD) | Isogenic between its parents |
|---|---|---|---|
| Handcrafted features + LR | -0.09 | 0.62 | yes |
| Frozen ResNet18 features + LR | +0.86 | 0.55 | no |
| Fine-tuned ResNet18 | +1.38 | 0.76 | no |

With the handcrafted features, the isogenic line lay between its two parent clones. Both neural-network methods placed it further from its parents than the parents are from each other, on the ALS side. No method showed the correction moving the line towards control.

On P28, the AUC for CTRL6 against MUT5 and MUT6 was 0.38 (handcrafted), 0.68 (probe), and 0.67 (CNN). With one new control line, this is weak evidence.

Within donors, fields with more nuclei tended to score more ALS-like, and 13 of the 15 correlations were positive. The planted control (Spearman 0.34 to 0.56) was detected in all five donors, which shows that the test has enough power at these field counts. The correlations passed the Bonferroni threshold in two donors for the handcrafted score, one for the probe, and three for the CNN. In ALS-B, they reached 0.59 (handcrafted) and 0.70 (CNN).

![Validation](Part4/Part4_MN_1_validation.png)

**Validation of the three scores.** (A) Mean held-out score by donor with 95% bootstrap CI, in units of each method's pooled within-line SD. (B) Plate P16, shift of each line from the mean of the two parent clones. (C) Plate P28, shift from the plate mean. (D) Spearman correlation of the score with the nuclei count within each donor. The grey bars are the 95% permutation null, and the crosses are the planted control.

![Close-ups](Part4/Part4_MN_2_closeups.png)

**Close-ups of the CNN scores.** The four highest-scoring (left) and lowest-scoring (right) held-out tiles of each donor under the donor split, one tile per field. The highest-scoring ALS-B tiles are dense clusters of nuclei. In CTRL1, the highest-scoring tiles are nearly empty, and the lowest-scoring tiles are crowded with bright TDP-43 nuclei.

Full results are in `Part2/Part2_MN_features.xlsx`, `Part3/Part3_MN_cnn.xlsx`, and `Part4/Part4_MN_validation.xlsx`, with the data behind each plot in its own sheet.

## Citation

Verzat C, Harley J, Patani R, Luisier R. Image-based deep learning reveals the responses of human motor neurons to stress and VCP-related ALS. *Neuropathology and Applied Neurobiology* 2022;48(2):e12770.
