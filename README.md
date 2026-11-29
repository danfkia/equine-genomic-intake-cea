# Equine Genomic Intake & Open-Set Breed-Referral Framework (v2.1.1 — Zenodo DOI: https://doi.org/10.5281/zenodo.24629420)

Code, standalone Stage-1 tools, aggregate verification suite, and figure-reproduction scripts supporting:

> **Decoupling identity reconciliation, marker callability, and open-set breed referral in heterogeneous equine genotype archives**
> Danial Fayazi Kia, Ali Maghsoudi*, Ali Akbar Masoudi, Rasoul Vaez Torshizi, Hossein Bani Saadat, Behrouz Mohammad Nazari

## Quick Clean-Checkout Reproduction (No Restricted Data Required)

```bash
pip install -r requirements.txt
python reproduce_all.py
```

`reproduce_all.py` verifies numerical invariants across Tables 1–7 and Tables S1–S10 from `results/` and regenerates **all seven** submission graphics (`Graphical_Abstract.png` and `Fig1.png`–`Fig6.png`) into `out_figures/` pixel-identically to the submitted manuscript figures.

## Standalone Public Stage-1 Benchmarks

```bash
# Reproduces the 325-pair Gmel et al. (2026) Axiom linkage & probe-mask benchmark (downloads verified G3 supplement):
python src/layer1/axiom_325_allpairs.py
```

## Repository Layout & Reproducibility Scope

| Path | Description | Clean-Checkout Runnable? |
| :--- | :--- | :--- |
| `reproduce_all.py` | Verifies Tables 1–7 & S1–S10 invariants and regenerates Graphical Abstract + Figs. 1–6 | **Yes** (`./results/`) |
| `src/layer1/axiom_325_allpairs.py` | Standalone 325-pair Gmel et al. (2026) Axiom benchmark (SHA256-verified public zip) | **Yes** (network + `tar`) |
| `src/layer1/external_axiom_control.py` | PLINK 2 cross-role / withheld-mate Axiom control (Table 3) | **Yes** (requires PLINK 2) |
| `src/layer1/packed_match.py` | 64-bit Numba/LLVM `ctpop` exact orientation-aware marker matcher | **Yes** (any `int8` matrix) |
| `src/layer1/ordered_dp_alignment.py` | Zero-anchor 24-mer gapped DP aligner for ordered unmapped PED exports | Needs Zenodo deposit + ref |
| `src/benchmarks/` | Full Stage-2/3 ablation, ABC 214 `NTB`, masking, and scaling drivers | Needs 6 public sets + ABC |
| `results/` | Non-sensitive aggregate CSV/JSON tables (0 raw genotypes, 0 individual IDs) | **Yes** |

## Public Dataset Acquisition & Restricted Registry Access

- **Petersen et al. (2013):** PLOS ONE `10.1371/journal.pone.0054997` (Illumina EquineSNP50).
- **Sadeghi et al. (2019):** Journal of Heredity `10.1093/jhered/esy061` (Axiom MNEc670).
- **Cosgrove et al. (2020):** Scientific Reports `10.1038/s41598-020-66232-1` (Axiom 670K).
- **Yousefi-Mashouf et al. (2021):** PLOS ONE `10.1371/journal.pone.0247123` (Axiom 670K).
- **Mousavi et al. (2023):** Heredity `10.1038/s41437-023-00624-7` (GGP Equine 70K).
- **Bazvand et al. (2024):** PLOS ONE `10.1371/journal.pone.0299109` (EquineSNP70/50).
- **Turkmen unmapped deposit (Moradi Shahrbabak et al., 2025):** Zenodo `10.5281/zenodo.18052298`.
- **Axiom control (Gmel et al., 2026):** G3 `10.1093/g3journal/jkag085` (ZIP SHA256: `3355d32654db35706ff1bc9cd16f06b8cc6b72aa874d045a042f08f7f61cbbc4`).
- **Restricted ABC archive:** Individual-level genotypes are restricted under institutional governance at the National Animal Breeding Center (ABC), Karaj, Iran, and available for qualified research/review verification upon approved request.
