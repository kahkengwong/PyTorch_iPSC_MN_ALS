# Image-based classification of iPSC-derived motor neurons from VCP-mutant ALS donors

This repository reanalyses the fluorescence images of iPSC-derived motor neurons from Verzat et al., *Neuropathology and Applied Neurobiology* 2022;48(2):e12770 ([doi:10.1111/nan.12770](https://doi.org/10.1111/nan.12770)). The neurons were grown from healthy donors and from donors with VCP mutations that cause amyotrophic lateral sclerosis (ALS).

Here, each image field was scored for ALS using: (i) handcrafted features with logistic regression; (ii) logistic regression on frozen ImageNet ResNet18 features; (iii) ResNet18 fine-tuned in PyTorch. Each score was tested with random splits and with whole donors held out, alongside positive, negative, planted, and technical controls. 

The original study used 10-fold cross-validation on shuffled images. The well and donor splits here also test wells and donors that the models had not seen. 

The guardrail ledger and the positive, negative, and planted controls follow the design of my CEP-IP/CMRF pipeline ([CEP-IP_with_CMRF_in_SEA-AD](https://github.com/kahkengwong/CEP-IP_with_CMRF_in_SEA-AD)). My QuPath reanalysis of TRPM4 immunohistochemistry ([QuPath_TRPM4_IHC](https://github.com/kahkengwong/QuPath_TRPM4_IHC)) uses the same layout of numbered Parts.

## Data

| Source | Content | Fields |
|---|---|---|
| Zenodo [4664177](https://zenodo.org/records/4664177) (a subset of IDR idr0112) | Untreated wells on plates P11, P16, P17, P20, P27, P28, and P29 | 980 |
| IDR [idr0112](https://github.com/IDR/idr0112-verzat-motorneurons), plate P16 | Isogenic line with R155C corrected | 24 |
| IDR idr0112, plate P03 | Untreated and osmotic-stress wells of the seven main lines | 280 |

| Group | Donor | Lines | Mutation | Plates |
|---|---|---|---|---|
| Control | CTRL1, CTRL2, CTRL3 | one line each | none | main set and P03 |
| ALS | ALS-A | MUT1, MUT2 | VCP R155C | main set and P03 |
| ALS | ALS-B | MUT3, MUT4 | VCP R191Q | main set and P03 |
| Isogenic | ALS-A | MUT_ISOGENIC | R155C corrected | P16 only |
| New lines | CTRL6 and ALS-C | CTRL6; MUT5, MUT6 | none; VCP R191Q | P28 only, never used for training |

I used three channels: DAPI, βIII-tubulin, and TDP-43. Plate P03 has no βIII-tubulin stain. I followed the original authors' exclusions (CTRL4, CTRL5, and the P11 CTRL1 wells). The images are reused under the CC BY 4.0 licence of the data set. Parts 1a and 1b save them in `data/`, which is not tracked here (about 23 GB including the processed arrays).

## Pipeline

| Part | Script | Output folder | Description |
|---|---|---|---|
| 1a | `Part1a_Download_code.py` | `Part1a/` | Downloads the annotation table and only the images needed from the 23.9 GB Zenodo zip |
| 1b | `Part1b_Download_IDR_code.py` | `Part1b/` | Downloads the isogenic and P03 wells from IDR |
| 1c | `Part1c_Data_code.py` | `Part1c/` | Builds the field table, projects the two middle z-planes, cuts 224 px tiles, and runs field QC |
| 2 | `Part2_Features_code.py` | `Part2/` | Measures 15 handcrafted features per field and fits a logistic regression |
| 3 | `Part3_CNN_code.py` | `Part3/` | Fine-tunes ResNet18 and fits a linear probe on frozen ResNet18 features |
| 4 | `Part4_Validation_code.py` | `Part4/` | Compares the three scores by donor, on the isogenic line and the new lines, and against cell count, with tile close-ups |

Each Part writes a log, a guardrail ledger (PASS, WARN, or FAIL for each check), SVG and PNG figures, and an Excel workbook holding the data behind each figure. A Part stops at its first FAIL.

## Running the pipeline

Each script reads and writes inside its own folder. Set `MN_ROOT` to point the scripts at another folder.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python Part1a_Download_code.py list      # also downloads annotations_fluoMNs_subset.csv
python Part1a_Download_code.py fetch     # rerun to resume; MN_WORKERS=8 sets parallel downloads
python Part1b_Download_IDR_code.py list
python Part1b_Download_IDR_code.py fetch
python Part1c_Data_code.py
python Part2_Features_code.py
python Part3_CNN_code.py
python Part4_Validation_code.py
```

On my connection the Zenodo download took 3.8 hours. Part 3 took 25 minutes on the GPU, and Parts 1c, 2, and 4 each took under a minute.

## Settings

| Setting | Details |
|---|---|
| Images | Maximum projection of the two middle z-planes, scaled per plate between the 0.5th and 99.8th percentiles, then cut into 16 tiles of 270 px and resized to 224 px |
| Field QC | A field failed if it had fewer than 10 nuclei, under 0.5% βIII-tubulin area, or a DAPI focus score below a quarter of the plate median |
| Tile filter | A tile was dropped if it had under 0.3% nuclear area, or under 1% βIII-tubulin area where stained |
| Logistic regression | L2, C = 1, and balanced classes, on the handcrafted features or on the frozen ResNet18 features averaged per field |
| ResNet18 input | The DAPI, βIII-tubulin, and TDP-43 tiles as the three input channels, with ImageNet normalisation. The βIII-tubulin channel is empty on P03. |
| Fine-tuned ResNet18 | ImageNet weights, 8 epochs, AdamW (learning rates 1e-4 for the backbone and 1e-3 for the head), cosine schedule, batch 128, class-balanced loss, flips and 90° rotations, and deterministic algorithms, all fixed in advance without tuning. The field score is the mean tile logit at the last epoch. |
| Splits | Random tile, random field, and random well splits (5 folds each), and a donor split that leaves one donor out. The field and well folds are the same in Parts 2 and 3. The main set has 80 wells with a median of 12 fields each. |
| Inference | Exact permutation over the 10 ways of labelling two of the five donors as ALS |
| Pre-specified readings | Stress control AUC of at least 0.80 within held-out donors; arbitrary groupings averaging 0.65 or less; isogenic line below its parents. Other results are reported as observed. |
| Seeds | 735921 (splits), 482617 (CNN), 381998 and 681940 (two further CNN training seeds), 908213 (controls), 169054 (bootstrap), and 374096 and 100272 (Part 1c) |

I treat the donor split as the main test, because it shows how a model does on donors it has not seen. For the arbitrary groupings, I dropped a lower bound of 0.35 before analysing the real data, after simulations showed that leave-one-donor-out AUC falls well below 0.5 with five donors and no effect.

## Controls

| Type | Controls |
|---|---|
| Positive | Osmotic stress against untreated wells on P03 (DAPI and TDP-43 only), with the AUC taken within each held-out donor (Parts 2 and 3) |
| Negative | Labels shuffled within donor and plate, and six arbitrary groupings that each pair one control donor with one ALS donor (Parts 2 and 3) |
| Planted | Blurred, empty, and noisy fields (Part 1c); a 2 SD signal in two arbitrary donors (Part 2); a DAPI blur of sigma 2 px (Part 3); and a score with a known correlation to nuclei count (Part 4) |
| Technical | A channel-order check (Part 1c), a nuclei recount (Part 2), tiles rebuilt from the projections (Part 3), and the donor-split scores of all three methods recomputed (Part 4) |
| Reference | The gap between the parent clones MUT1 and MUT2, which share the mutation, used to judge the shift of the isogenic line (Part 4) |

## Results

All three methods looked accurate on random splits (AUC 0.732 to 0.996), but none carried over clearly to donors they had not seen. Keeping each well whole lowered the AUCs (0.663 to 0.903), and holding out whole donors lowered them further. The handcrafted features gave the only donor-split AUC above 0.5 (0.590), which ranked first of the 10 donor labellings (p = 0.10). Both neural-network methods stayed at chance, ranking third and second of the 10 labellings (0.418, p = 0.30; 0.448, p = 0.20). 

Within donors, all three scores tended to rise with nuclei count, which means cell density can affect an image score. The pipeline itself can carry a signal to unseen donors: osmotic stress and a planted DAPI blur were picked up in held-out donors with AUCs of 0.995 to 1.000. No guardrail failed. The two WARNs were the P29 date mismatch (day 6 in vitro in the Zenodo table and day 17 in IDR) and the Part 3 isogenic reading.

### Data and quality control

Part 1c built a table of 1,284 fields on eight plates, 980 from Zenodo and 304 from IDR. Of these, 1,246 (97.0%) passed QC. The 38 that failed were empty, and the lowest pass rate was 89% (CTRL2). TDP-43 was more nuclear than βIII-tubulin in 99.8% of 994 evaluable fields, which confirms the channel order, and every planted QC field was handled correctly. In total, 15,194 of 20,544 tiles were kept.

![Example fields](Part1c/Part1c_MN_1_example_fields.png)

**Example fields on plate P16.** CTRL1, MUT1 (ALS-A), MUT3 (ALS-B), and the isogenic line. The rows show the whole field with its tile grid, one tile, and TDP-43 alone in that tile.

![Fields per line](Part1c/Part1c_MN_2_fields_per_line.png)

**Fields per line and plate, before and after QC.** The new lines appear only on P28 and the isogenic line only on P16.

### Handcrafted features (Part 2)

The main set had 886 fields (523 ALS and 363 control) from five donors. Logistic regression reached an AUC of 0.732 with random field splits, 0.663 with whole wells held out, and 0.590 with whole donors held out. The donor-split AUC was the highest of the 10 donor labellings (p = 0.10), and it barely changed without the nuclei count (0.596). Even so, CTRL3 scored as high as ALS-B. Nuclear TDP-43 was lower in ALS fields (AUC 0.35), and ALS fields had a larger share of nuclei with a TDP-43 nuclear:perinuclear ratio below 2 (AUC 0.61).

All controls behaved as expected. Osmotic stress gave 1.000 within held-out donors, shuffled labels gave 0.510 (limit 0.579), and the six arbitrary groupings averaged 0.330. The planted signal gave 0.911 on its own and 0.830 next to the real features.

![Handcrafted features](Part2/Part2_MN_1_features.png)

**Four handcrafted features by donor.** Each title gives the field AUC, where values above 0.5 mean higher values in ALS fields.

![Handcrafted classifier](Part2/Part2_MN_2_classifier.png)

**Handcrafted classifier.** (A) AUC of the main analyses (dark) and controls (grey). (B) Standardised coefficients. (C) Scores on P16 from the model trained without ALS-A, the donor of the parent lines and the isogenic line.

### Fine-tuned ResNet18 and linear probe (Part 3)

| Method | Random tile split | Random field split | Random well split | Donor split |
|---|---|---|---|---|
| Handcrafted features + LR (Part 2) | | 0.732 | 0.663 | 0.590 (p = 0.10) |
| Frozen ResNet18 features + LR | | 0.824 | 0.730 | 0.418 (p = 0.30) |
| Fine-tuned ResNet18 | 0.996 | 0.992 | 0.903 | 0.448 (p = 0.20) |

Values are field AUCs (LR, logistic regression). The fine-tuned CNN separated fields from donors it had seen almost perfectly but was at chance on new donors. Its donor-split AUC (0.448) sat inside the range of the arbitrary groupings (0.035 to 0.449), and two further training seeds gave 0.470 and 0.482. 

During training, the donor-split AUC moved between 0.33 and 0.55, while the random tile and field splits climbed to 0.99 and the well split to 0.90. Keeping each well whole lowered the field AUC from 0.992 to 0.903, and the rest of the gap appeared only when whole donors were held out. Most of the inflation therefore comes from what the well split still shares (donors, lines, and plates), and a smaller part from shared wells.

The controls again behaved as expected. Stress gave 1.000 within held-out donors, and the planted blur gave 1.000 with shuffled labels and 0.995 in two held-out donors (0.108 without the blur). Shuffled labels gave 0.473, and the arbitrary groupings averaged 0.206. On P16, the model trained without ALS-A scored the isogenic line above its parents (mean logit 2.10 against -1.27; AUC 0.083), the opposite of the pre-specified reading. The 96 fits took 25 minutes.

![CNN training](Part3/Part3_MN_1_training.png)

**CNN training.** (A) Training loss per fold, with chance at 0.693. (B) Held-out field AUC after each epoch, recorded for monitoring only. (C) Field scores with each donor held out.

![Method comparison](Part3/Part3_MN_2_comparison.png)

**Methods and CNN controls.** (A) Field AUC by method and split, with the CNN donor split repeated with two further training seeds. (B) CNN controls. (C) CNN scores on P16 from the model trained without ALS-A.

### Validation (Part 4)

Part 4 reproduced the donor-split scores of all three methods to within 1.3e-13. No method put both ALS donors above the three controls. The methods also disagreed on the donor order, and their field scores agreed only weakly within donors (Spearman 0.27 to 0.43).

| Method | Isogenic shift from parents (SD) | Gap between MUT1 and MUT2 (SD) | Isogenic between its parents |
|---|---|---|---|
| Handcrafted features + LR | -0.09 | 0.62 | yes |
| Frozen ResNet18 features + LR | +0.86 | 0.55 | no |
| Fine-tuned ResNet18 | +1.38 | 0.76 | no |

The handcrafted score placed the isogenic line between its two parent clones. Both neural-network scores placed it further from its parents than the parents are from each other, on the ALS side. None showed the correction moving the line towards control. On P28, the AUC for CTRL6 against MUT5 and MUT6 was 0.38 (handcrafted), 0.68 (probe), and 0.67 (CNN), which is weak evidence with a single new control line.

Within donors, fields with more nuclei tended to score more ALS-like, with 13 of the 15 correlations positive. The planted control (Spearman 0.34 to 0.56) was detected in every donor. After Bonferroni correction, the correlation was significant in two donors for the handcrafted score, one for the probe, and three for the CNN, and it reached 0.70 for the CNN in ALS-B.

![Validation](Part4/Part4_MN_1_validation.png)

**Validation of the three scores.** (A) Mean held-out score by donor with 95% bootstrap CI, in SD units. (B) P16, shift of each line from the mean of the two parent clones. (C) P28, shift from the plate mean. (D) Within-donor Spearman correlation of score with nuclei count, against the 95% permutation null (grey) and the planted control (crosses).

![Close-ups](Part4/Part4_MN_2_closeups.png)

**Close-ups of the CNN scores.** The four highest-scoring (left) and lowest-scoring (right) held-out tiles of each donor, one per field. The top ALS-B tiles are dense clusters of nuclei. In CTRL1, the top tiles are nearly empty, and the bottom tiles are crowded with bright TDP-43 nuclei.

Full results are in the Part 2, 3, and 4 workbooks, with the data behind each plot in its own sheet.

## Limitations

- The main set has five donors (three control and two ALS), which puts the floor of the donor-split p at 0.10. Each ALS donor has two clones and each control donor one line, and the lines sit unevenly on the plates. Donor, line, and genotype therefore cannot be separated.
- The new lines come from one plate with one new control line (20 fields).
- The stress control, with its own models on P03, shows that a strong image change can reach unseen donors but does not test the ALS models.

## Requirements

- **Python:** 3.13, with the packages in `requirements.txt` (including PyTorch 2.16.0 and torchvision 0.29.2)
- **Operating system:** Linux

| Item | Required | Recommended |
|---|---|---|
| RAM | 16 GB | 32 GB |
| CPU | 4 cores | 8 or more cores (Parts 1c and 2 use all but two cores) |
| GPU | NVIDIA GPU with CUDA and 8 GB memory | A recent NVIDIA GPU. Without one, Part 3 runs on the CPU but far more slowly. |
| Storage | 30 GB free | 50 GB |

Part 3 peaked at 6.0 GB of RAM and 4.7 GB of GPU memory. Part 1c used 1.0 GB in its main process and up to 0.3 GB in each worker process.

- **Developed and tested on:** Intel Core i9-14900KF, 64 GB DDR5 RAM, NVIDIA RTX 4090 (24 GB), Fedora 44 (Python 3.13)

## Licence

The code is released under the MIT licence (see `LICENSE`).

## Citation

Verzat C, Harley J, Patani R, Luisier R. Image-based deep learning reveals the responses of human motor neurons to stress and VCP-related ALS. *Neuropathology and Applied Neurobiology* 2022;48(2):e12770.
