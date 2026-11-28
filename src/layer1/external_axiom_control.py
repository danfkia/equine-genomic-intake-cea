"""External mapped-panel check against the versioned, public Gmel et al. supplement.

Run with Python 3.12, pandas, numpy, PLINK2 and a 7z-capable bsdtar (Windows tar).
The aggregate output has no row identifiers. The animal-label convention is a
scoring proxy, given the absence of a separate custody key in the supplement.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd


URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC13232502.1/jkag085_supplementary_data.zip"
DIGEST = "3355d32654db35706ff1bc9cd16f06b8cc6b72aa874d045a042f08f7f61cbbc4"
MEMBER = "Supplementary_File_2_G3-2026-406574.7z"
MASK = "Supplementary_File_1_G3-2026-406574.xlsx"
BASE = "original_updated_calls/genotype_data"
FILES = {
    "bed": "5ab094d7e97d846889e49885e920b31b3f6a9fa325bebacb598be3874e0651c2",
    "bim": "b5fd43d669f2ba282da9c54c30e90cd8c09f8d73c55fe0d6cf954e7cf3893833",
    "fam": "13587533e0aab4ae0654c39e60be8c4c297c8485c51786a9eaece3cae0fdeaca",
}


def load_files(blob, private, tar):
    if hashlib.sha256(blob).hexdigest() != DIGEST:
        raise ValueError("Supplement digest differs from PMC version 1")
    with ZipFile(io.BytesIO(blob)) as z:
        a = private / MEMBER
        a.write_bytes(z.read(MEMBER))
        subprocess.run([tar, "-xf", str(a), "-C", str(private), *[BASE+"."+s for s in FILES]], check=True)
        with ZipFile(io.BytesIO(z.read(MASK))) as book:
            strings = ET.fromstring(book.read("xl/sharedStrings.xml"))
            bad = {e.text for e in strings.findall(".//{*}t") if (e.text or "").startswith("AX-")}
    if len(bad) != 120838:
        raise ValueError("Unexpected number of published QC exclusions")
    prefix = private / BASE
    for suffix, expected in FILES.items():
        if hashlib.sha256(prefix.with_suffix("."+suffix).read_bytes()).hexdigest() != expected:
            raise ValueError("Input "+suffix+" digest mismatch")
    return prefix, bad


def read_genotypes(prefix):
    fam = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None, dtype=str)
    bim = pd.read_csv(prefix.with_suffix(".bim"), sep=r"\s+", header=None)
    ids = fam[1].to_numpy(str)
    bits = np.fromfile(prefix.with_suffix(".bed"), np.uint8)
    if tuple(bits[:3]) != (108, 27, 1):
        raise ValueError("Expected variant-major BED file")
    v = bits[3:].reshape(len(bim), (len(ids)+3)//4)
    cols = np.arange(len(ids))
    g = np.array([0, -1, 1, 2], np.int8)[(v[:, cols//4] >> (2*(cols % 4))) & 3].T
    return ids, bim, g


def genotype_scan(left, right, chrom):
    # Same pre-existing two-parity decision and 100 kb thinning as audit_cli.scan.
    ok = np.ones((len(left),len(right)), dtype=bool)
    for parity in (0,1):
        select = chrom % 2 == parity
        if select.sum() < 250:
            return np.zeros_like(ok)
        a,b = left[:,select],right[:,select]
        called_a,called_b = (a>=0).astype("f4"),(b>=0).astype("f4")
        het_a,het_b=(a==1).astype("f4"),(b==1).astype("f4")
        n=called_a@called_b.T
        one,two=het_a@called_b.T,called_a@het_b.T
        discord=one+two-2*(het_a@het_b.T)
        ok &= (n>=200) & (np.minimum(one,two)>=20) & (discord<=.02*n)
    return ok


def similar_king(plink, prefix, variant_ids, private, ids, rows, query_rows):
    wanted=private/"selected.txt"
    wanted.write_text("\n".join(variant_ids)+"\n")
    out=private/"king"
    subprocess.run([plink,"--bfile",str(prefix),"--extract",str(wanted),"--chr-set","31",
                    "--make-king-table","cols=id,nsnp,kinship","--threads","1",
                    "--out",str(out)],check=True,capture_output=True)
    k=pd.read_csv(out.with_suffix(".kin0"),sep=r"\s+")
    k.columns=k.columns.str.lstrip("#")
    ref_index={ids[idx]:i for i,idx in enumerate(rows)}
    q_index={ids[idx]:i for i,idx in enumerate(query_rows)}
    matches=np.zeros((len(rows),len(query_rows)),dtype=bool)
    for rec in k.itertuples():
        a,b=rec.IID1,rec.IID2
        if a in q_index and b in ref_index:
            a,b=b,a
        if a in ref_index and b in q_index:
            matches[ref_index[a],q_index[b]]=rec.NSNP>=1000 and rec.KINSHIP>=.354
    return matches


def score(matches, group):
    n=matches.shape[1]
    unique=matches & (matches.sum(1)[:,None]==1) & (matches.sum(0)[None,:]==1)
    test=np.flatnonzero(group)
    right=np.flatnonzero(np.diag(unique) & group)
    wrong=unique.copy()
    np.fill_diagonal(wrong,False)
    missing_linked=0
    # For each query separately remove the corresponding reference from a copy,
    # retaining other references, query competitors and reciprocal uniqueness.
    for j in test:
        omitted=matches.copy()
        omitted[j,:]=False
        kept=omitted & (omitted.sum(1)[:,None]==1) & (omitted.sum(0)[None,:]==1)
        missing_linked+=int(kept[:,j].any())
    wrong_n=int(wrong[:,group].sum())
    return dict(query_horses=len(test),expected_link=len(right),unexpected_link=wrong_n,
                referred=len(test)-len(right)-wrong_n,withheld_mate_linked=missing_linked,
                alternative_references_per_omitted_query=n-1)


def run(args):
    blob=args.zip.read_bytes() if args.zip else urlopen(URL,timeout=90).read()
    with TemporaryDirectory(prefix="external_equine_") as tmp:
        private=Path(tmp)
        prefix,bad=load_files(blob,private,args.tar)
        ids,bim,g=read_genotypes(prefix)
        # Identifiers define eligibility/truth and are discarded before allele comparison.
        lookup={s:i for i,s in enumerate(ids)}
        names=sorted(i for i in ids if i+"d" in lookup)
        ref=np.array([lookup[i] for i in names])
        query=np.array([lookup[i+"d"] for i in names])
        if len(ref)!=13 or len(np.union1d(ref,query))!=len(ids):
            raise ValueError("Unexpected public pair naming or coverage")
        groups={"all":np.ones(len(names),bool),"Franches-Montagnes":np.array([i.startswith("FM") for i in names]),
                "Lusitano":np.array([i.startswith("LUS") for i in names])}
        valid=~bim[1].isin(bad).to_numpy()
        pos=(10**9*bim[0]+bim[3]).to_numpy(np.int64)
        version=subprocess.check_output([args.plink,"--version"],text=True).strip()
        results=[]
        for panel,mask in [("all_published_autosomes",np.ones(len(bim),bool)),("exclude_published_unreliable",valid)]:
            cols=np.flatnonzero(mask)
            stable=[]
            previous=-10**12
            for col in cols[np.argsort(pos[cols])]:
                if pos[col]-previous>=100000:
                    stable.append(col)
                    previous=pos[col]
            kept=np.array(stable)
            methods={"archived_parity_2pct":genotype_scan(g[np.ix_(ref,kept)],g[np.ix_(query,kept)],
                                                    bim[0].to_numpy()[kept]),
                     "PLINK2_KING_duplicate":similar_king(args.plink,prefix,bim[1].to_numpy()[kept],
                                                          private,ids,ref,query)}
            left,right=g[np.ix_(ref,cols)],g[np.ix_(query,cols)]
            joint=(left>=0)&(right>=0)
            concord=(joint & (left==right)).sum(1)/joint.sum(1)
            mismatch=(joint & ((left==1)!=(right==1))).sum(1)/joint.sum(1)
            for method,signals in methods.items():
                for label,group in groups.items():
                    row=dict(panel=panel,method=method,group=label,loci_before_spacing=len(cols),
                             loci_used_in_identity_test=len(kept),**score(signals,group))
                    for measure,series in [("within_pair_dosage_concordance",concord),
                                           ("within_pair_het_status_disagreement",mismatch)]:
                        for stat,fn in [("min",np.min),("median",np.median),("max",np.max)]:
                            row[f"{measure}_{stat}"]=fn(series[group])
                    results.append(row)
        table=pd.DataFrame(results)
        args.out.mkdir(exist_ok=True,parents=True)
        table.to_csv(args.out/"external_mapped_control.csv",index=False,float_format="%.7g")
        meta=dict(publication="10.1093/g3journal/jkag085",supplement_url=URL,source_sha256=DIGEST,
                  plink_file_sha256=FILES,source_rows=len(ids),unique_identifier_stems=len(names),
                  method="One mapped PLINK matrix, unmodified; published locus mask is a sensitivity analysis",
                  plink_version=version)
        (args.out/"external_source.json").write_text(json.dumps(meta,indent=2)+"\n")
        print(table.query("group=='all'").to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip",type=Path,help="Optional local copy of the pinned supplement")
    p.add_argument("--plink",default="plink2")
    p.add_argument("--tar",default="tar",help="libarchive bsdtar with 7z support")
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    run(p.parse_args())

