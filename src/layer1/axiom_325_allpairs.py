"""Standalone public CLI reproducing the 325-pair Gmel et al. (2026) Axiom linkage
and probe-mask benchmark (zero restricted data, zero private imports).

Usage:
    python src/layer1/axiom_325_allpairs.py
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC13232502.1/jkag085_supplementary_data.zip"
DIGEST = "3355d32654db35706ff1bc9cd16f06b8cc6b72aa874d045a042f08f7f61cbbc4"
MEMBER = "Supplementary_File_2_G3-2026-406574.7z"
MASK = "Supplementary_File_1_G3-2026-406574.xlsx"
BASE = "original_updated_calls/genotype_data"


def genotype_products(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    called = (m >= 0).astype(np.float64)
    het = (m == 1).astype(np.float64)
    hom0 = (m == 0).astype(np.float64)
    hom2 = (m == 2).astype(np.float64)
    c = called @ called.T
    nh = het @ called.T
    hh = het @ het.T
    opp = hom0 @ hom2.T + hom2 @ hom0.T
    return c, nh, hh, opp


def run_axiom_325(local_zip: Path | None = None) -> dict:
    blob = local_zip.read_bytes() if (local_zip and local_zip.is_file()) else urlopen(URL, timeout=90).read()
    if hashlib.sha256(blob).hexdigest() != DIGEST:
        raise RuntimeError("Gmel et al. (2026) supplement SHA256 mismatch.")

    with TemporaryDirectory(prefix="axiom_325_") as tmp:
        td = Path(tmp)
        with ZipFile(io.BytesIO(blob)) as z:
            arc = td / MEMBER
            arc.write_bytes(z.read(MEMBER))
            subprocess.run(
                ["tar", "-xf", str(arc), "-C", str(td), *[BASE + "." + s for s in ("bed", "bim", "fam")]],
                check=True,
            )
            with ZipFile(io.BytesIO(z.read(MASK))) as book:
                strings = ET.fromstring(book.read("xl/sharedStrings.xml"))
                bad = {e.text for e in strings.findall(".//{*}t") if (e.text or "").startswith("AX-")}
        prefix = td / BASE
        fam = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None, dtype=str)
        bim = pd.read_csv(prefix.with_suffix(".bim"), sep=r"\s+", header=None)
        ids = fam[1].to_numpy(str)
        bits = np.fromfile(prefix.with_suffix(".bed"), np.uint8)
        v = bits[3:].reshape(len(bim), (len(ids) + 3) // 4)
        cols = np.arange(len(ids))
        g = np.array([0, -1, 1, 2], np.int8)[(v[:, cols // 4] >> (2 * (cols % 4))) & 3].T

        stems = np.array([s[:-1] if s.endswith("d") else s for s in ids])
        iu, ju = np.triu_indices(len(ids), k=1)
        is_dup = stems[iu] == stems[ju]
        assert len(iu) == 325 and int(is_dup.sum()) == 13

        valid_mask = ~bim[1].isin(bad).to_numpy()
        pos = (10**9 * bim[0] + bim[3]).to_numpy(np.int64)
        results = []
        for panel_name, mask in [("all_published_autosomes", np.ones(len(bim), bool)),
                                 ("exclude_published_unreliable", valid_mask)]:
            c_idx = np.flatnonzero(mask)
            kept, prev = [], -10**12
            for col in c_idx[np.argsort(pos[c_idx])]:
                if pos[col] - prev >= 100000:
                    kept.append(col)
                    prev = pos[col]
            kept_arr = np.array(kept, dtype=int)
            c, nh, hh, opp = genotype_products(g[:, kept_arr])
            denom = np.minimum(nh, nh.T)
            het_disc = (nh + nh.T - 2 * hh) / np.maximum(1.0, c)
            phi = 0.5 - (nh + nh.T - 2 * hh + 4 * opp) / np.maximum(1.0, 4.0 * denom)
            hd_all, phi_all = het_disc[iu, ju], phi[iu, ju]
            hd_dup, hd_non = hd_all[is_dup], hd_all[~is_dup]
            phi_dup, phi_non = phi_all[is_dup], phi_all[~is_dup]
            results.append({
                "panel": panel_name,
                "autosomal_loci": int(len(c_idx)),
                "spaced_100kb_loci": int(len(kept_arr)),
                "het_disc_AUROC": round(float(roc_auc_score(is_dup, -hd_all)), 6),
                "king_AUROC": round(float(roc_auc_score(is_dup, phi_all)), 6),
                "het_disc_dup_minmax": [round(float(hd_dup.min()), 4), round(float(hd_dup.max()), 4)],
                "het_disc_nondup_minmax": [round(float(hd_non.min()), 4), round(float(hd_non.max()), 4)],
                "king_dup_minmax": [round(float(phi_dup.min()), 4), round(float(phi_dup.max()), 4)],
                "king_nondup_minmax": [round(float(phi_non.min()), 4), round(float(phi_non.max()), 4)],
                "king_ge_0354_tp_fp": [int((phi_dup >= 0.354).sum()), int((phi_non >= 0.354).sum())],
                "het_disc_le_2pct_tp_fp": [int((hd_dup <= 0.02).sum()), int((hd_non <= 0.02).sum())],
            })
    return {"published_mask_probes": len(bad), "autosomal_removed": int((~valid_mask).sum()), "panels": results}


if __name__ == "__main__":
    print(json.dumps(run_axiom_325(), indent=2))
