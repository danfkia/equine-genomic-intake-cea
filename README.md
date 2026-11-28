# Three-Tiered Genomic Intake & Open-Set Breed-Referral Framework

Code, verification scripts, and aggregate benchmark tables supporting:

> **A three-tiered genomic intake and open-set breed-referral framework for heterogeneous livestock archives**
> Danial Fayazi Kia, Ali Maghsoudi*, Ali Akbar Masoudi, Rasoul Vaez Torshizi, Hossein Bani Saadat, Behrouz Mohammad Nazari

## Architecture Overview
- `src/layer1/`: Order-based dynamic programming for unmapped SNP exports, 64-bit bit-packed orientation-aware exact marker matcher (`packed_match.py`), candidate search baselines, and probe-QC-filtered KING external control (`external_axiom_control.py`).
- `src/layer2/`: Paired map-to-breed evaluation, targeted likelihood-ratio panel repair, missingness-geometry experiments, and review-burden cost-utility modeling.
- `src/layer3/`: Leave-one-release-out open-set breed classification, cross-composition panel stability analysis, and class-balanced / Mondrian conformal remediation benchmarks.
- `results/`: Non-sensitive aggregate CSV/JSON tables reproducing all manuscript tables and diagnostics.
- `figures/`: Matplotlib scripts for main figures.

## Data Availability & Privacy
This repository contains **zero raw genotype matrices and zero individual-level restricted records**.
- **Public comparative equine datasets:** Obtainable from their originating publications (Petersen et al., 2013; Sadeghi et al., 2019; Cosgrove et al., 2020; Yousefi-Mashouf et al., 2021; Mousavi et al., 2023; Bazvand et al., 2024), the Zenodo Turkmen deposit (DOI: `10.5281/zenodo.18052298`), and the Gmel et al. (2026) Axiom supplement (DOI: `10.1093/g3journal/jkag085`).
- **Restricted national registry archive:** Individual-level genotypes from the National Animal Breeding Center (ABC), Karaj, Iran, are restricted under institutional confidentiality and available upon reasonable approved request to ABC.

## Environment
Tested on Python 3.12 (`pip install -r requirements.txt`). External mapped kinship verification requires PLINK 2 (`plink2`).
