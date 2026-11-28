# Equine Genomic Intake & Open-Set Breed-Referral Framework (v2.0)

Code, verification scripts, and aggregate benchmark tables supporting:

> **Decoupling identity reconciliation, marker callability, and open-set breed referral in heterogeneous equine genotype archives**
> Danial Fayazi Kia, Ali Maghsoudi*, Ali Akbar Masoudi, Rasoul Vaez Torshizi, Hossein Bani Saadat, Behrouz Mohammad Nazari

## Quick Clean-Checkout Reproduction (No Restricted Data Required)

Install dependencies and run the self-contained verification and figure generator:

```bash
pip install -r requirements.txt
python reproduce_all.py
```

This verifies key aggregate invariants from `results/` and regenerates `Graphical_Abstract.png`, `Fig1.png`, `Fig5.png`, and `Fig6.png` into `out_figures/` directly from archived non-sensitive outputs.

## Repository Layout & What Can Be Rerun Publicly

| Directory / File | Contents | Publicly Runnable? |
| :--- | :--- | :--- |
| `reproduce_all.py` | Aggregate verification + main figure regeneration (`out_figures/`) | **Yes** (clean checkout, uses `./results/`) |
| `src/layer1/external_axiom_control.py` | 325-pair Gmel et al. (2026) Axiom linkage & probe-mask benchmark | **Yes** (downloads public G3 supplement; requires PLINK 2) |
| `src/layer1/packed_match.py` | 64-bit Numba/LLVM `ctpop` exact orientation-aware marker matcher | **Yes** (standalone module; works on any `int8` genotype matrix) |
| `src/layer1/ordered_dp_alignment.py` | Zero-anchor 24-mer gapped DP aligner for ordered unmapped PED exports | Requires Turkmen deposit (`10.5281/zenodo.18052298`) + reference |
| `src/layer2/`, `src/layer3/`, `src/benchmarks/` | Paired map-to-breed, open-set 9-method/Mondrian, and control-arm pipelines | Requires combined 7-release archive (6 public + restricted ABC) |
| `results/` | Non-sensitive aggregate CSV/JSON tables reproducing Tables 1–7 & S1–S8 | **Yes** (0 raw genotypes, 0 individual IDs) |

## Data Availability & Privacy

This repository contains **zero raw genotype matrices and zero individual-level restricted records**.
- **Public comparative equine datasets:** Obtainable from their originating publications (Petersen et al., 2013; Sadeghi et al., 2019; Cosgrove et al., 2020; Yousefi-Mashouf et al., 2021; Mousavi et al., 2023; Bazvand et al., 2024), the Zenodo Turkmen deposit (`10.5281/zenodo.18052298`), and the Gmel et al. (2026) Axiom supplement (`10.1093/g3journal/jkag085`).
- **Restricted national registry archive:** Individual-level genotypes from the National Animal Breeding Center (ABC), Karaj, Iran, are restricted under institutional confidentiality and available upon reasonable approved request to ABC.
