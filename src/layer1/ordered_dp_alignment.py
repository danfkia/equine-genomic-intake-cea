"""Retrospective ordered-map pilot. Only aggregate results leave the private data directory."""
import argparse
from bisect import bisect_left
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from numba import njit

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT.parent / "CEA_Submission_Package/sources/windows_study/Code"
sys.path.insert(0, str(VENDOR))
import audit_unmapped_deposit as legacy
from identity import evenly_spaced
from sources import decode_bed, read_bim, sample_table, digest

# Complement-equivalent unordered biallelic categories AC/GT, AG/CT, AT and CG.
CATEGORIES = {3: 0, 12: 0, 5: 1, 10: 1, 9: 2, 6: 3}
LOOKUP = np.array([CATEGORIES.get(i, -1) for i in range(16)], dtype=np.int8)


def raw_categories(raw):
    mask = np.zeros(raw.shape[1], dtype=np.uint8)
    for b in range(4):
        mask |= (raw == b).any(axis=(0, 2)).astype(np.uint8) << b
    return LOOKUP[mask]


def bim_categories(bim):
    codes = {v: 1 << j for j,v in enumerate("ACGT")}
    a, b = (bim[c].map(codes).fillna(0).to_numpy(dtype=np.uint8) for c in [4, 5])
    return LOOKUP[a | b]


def windows(code, bits, length):
    # A complete rolling signature fits in 64 bits. Keep it only if unique.
    n = len(code) - length + 1
    ok = np.ones(n, dtype=bool)
    key = np.zeros(n, dtype=np.uint64)
    for offset in range(length):
        seq = code[offset:offset+n]
        ok &= seq >= 0
        key = (key << bits) | seq.clip(min=0).astype(np.uint64)
    keys, indices, counts = np.unique(key[ok], return_index=True, return_counts=True)
    return keys[counts == 1], np.flatnonzero(ok)[indices[counts == 1]]


def collinear(query, ref):
    # Longest increasing chain of unique matched window starts.
    order = np.argsort(query)
    q, r = query[order], ref[order]
    tails, ids = [], []
    parent = np.full(len(r), -1)
    for t, loc in enumerate(r):
        length = bisect_left(tails, loc)
        if length:
            parent[t] = ids[length-1]
        if length == len(tails):
            tails.append(loc)
            ids.append(t)
        else:
            tails[length], ids[length] = loc, t
    chain = []
    t = ids[-1] if ids else -1
    while t >= 0:
        chain.append(t)
        t = parent[t]
    return r[chain], q[chain]


@njit
def trace_interval(ref, query, ra, qa):
    """Global alignment in one gap. A code below zero indicates an unknown type."""
    n,m=len(ref),len(query)
    direction=np.zeros((n+1,m+1),np.uint8)
    scores=-3*np.arange(m+1)
    for i in range(1,n+1):
        line=np.empty_like(scores)
        line[0]=-3*i
        for j in range(1,m+1):
            a,b=ref[i-1],query[j-1]
            reward=(-1 if min(a,b)<0 else (3 if a==b else -5))
            for k in range(len(ra)):
                x,y=ra[k,i-1],qa[k,j-1]
                if min(x,y)>=0:
                    reward+=2 if (x==1)==(y==1) else -6
            diag=scores[j-1]+reward
            up=scores[j]-3
            left=line[j-1]-3
            if diag>=max(up,left):
                line[j],direction[i,j]=diag,1
            elif up>=left:
                line[j],direction[i,j]=up,2
            else:
                line[j],direction[i,j]=left,3
        scores=line
    xs=np.empty(min(n,m),np.int64)
    ys=np.empty(min(n,m),np.int64)
    i,j,t=n,m,0
    while i>0 and j>0:
        step=direction[i,j]
        if step==1:
            i-=1; j-=1
            xs[t]=i; ys[t]=j; t+=1
        elif step==2:
            i-=1
        else:
            j-=1
    return xs[:t],ys[:t]


def extend_gapped(i,j,ref,query,ra,qa):
    # The order-only seed stage has no access to marker keys or held-out labels.
    # Keep strictly increasing flanks and locally reversible inferred pairs.
    li,lj=collinear(j,i)
    li,lj=li[::-1],lj[::-1]
    left=[li]; right=[lj]
    for a,b,c,d in zip(li[:-1]+1,li[1:],lj[:-1]+1,lj[1:]):
        if not (0<b-a<=1500 and 0<d-c<=1500):
            continue
        x,y=ref[a:b],query[c:d]
        u,v=ra[:,a:b],qa[:,c:d]
        f,g=trace_interval(x,y,u,v)
        rf,rg=trace_interval(x[::-1],y[::-1],u[:,::-1],v[:,::-1])
        _,keep,_=np.intersect1d(f*len(y)+g,(len(x)-1-rf)*len(y)+(len(y)-1-rg),return_indices=True)
        f,g=f[keep],g[keep]
        ok=(x[f]<0)|(y[g]<0)|(x[f]==y[g])
        left.append(f[ok]+a);right.append(g[ok]+c)
    return np.concatenate(left),np.concatenate(right)


def recover_ordered(ref_type, query_type, ref_fit, query_fit, nverify, ref_verify, query_verify, interpolate, dynamic):
    # No genomic positions, identifiers or reference labels in the search stage.
    nfit = 0 if dynamic else len(ref_fit)
    bits, length = (2,24) if nfit == 0 else (2+nfit,10)
    def symbols(category, fit):
        out = category.astype(np.int32).copy()
        valid = out >= 0
        for row in fit:
            valid &= row >= 0
            out = (out << 1) | (row == 1)
        out[~valid] = -1
        return out
    a, ai = windows(symbols(ref_type, ref_fit[:nfit]),bits,length)
    b, bi = windows(symbols(query_type, query_fit[:nfit]),bits,length)
    _, left, right = np.intersect1d(a,b,assume_unique=True,return_indices=True)
    starts_ref,starts_query = collinear(bi[right],ai[left])
    pair_keys = np.concatenate([(starts_ref+off)*len(query_type) + starts_query+off for off in range(length)])
    pair_keys, count = np.unique(pair_keys,return_counts=True)
    i,j = np.divmod(pair_keys[count>=3],len(query_type))
    # Reject conflicts with any other retained link.
    unique = (np.bincount(i,minlength=len(ref_type))[i] == 1) & (np.bincount(j,minlength=len(query_type))[j] == 1)
    i,j=i[unique],j[unique]
    if dynamic:
        i,j=extend_gapped(i,j,ref_type,query_type,ref_fit,query_fit)
    if interpolate and len(i)>1:
        # Between flanks with the same offset, extend across short gaps including
        # monoallelic loci; reject explicit incompatible allele-pair categories.
        order=np.argsort(j)
        i,j=i[order],j[order]
        gap=np.diff(j)
        consistent=(np.diff(i)==gap)&(gap>1)&(gap<=100)
        extended_i=[i]; extended_j=[j]
        for pos in np.flatnonzero(consistent):
            center=np.arange(1,gap[pos])
            ri,qj=i[pos]+center,j[pos]+center
            ok=(ref_type[ri]<0)|(query_type[qj]<0)|(ref_type[ri]==query_type[qj])
            extended_i.append(ri[ok]); extended_j.append(qj[ok])
        i,j=np.concatenate(extended_i),np.concatenate(extended_j)
    if nverify:
        x,y=ref_verify[:,i],query_verify[:,j]
        verified=((x>=0)&(y>=0)&((x==1)==(y==1))).all(axis=0)
        i,j=i[verified],j[verified]
    return i,j


def scan(old, new, keys):
    """Return candidates by actual reference row. Both parity halves must pass original case gates."""
    match = np.ones((len(new),len(old)),dtype=bool)
    sizes = []
    for parity in (0,1):
        cols = (keys//2//10**9)%2 == parity
        sizes.append(int(cols.sum()))
        a,b = old[:,cols],new[:,cols]
        ac, bc=(a>=0).astype("f4"),(b>=0).astype("f4")
        ah,bh=(a==1).astype("f4"),(b==1).astype("f4")
        total=bc@ac.T
        x,y=bh@ac.T,bc@ah.T
        dif=x+y-2*(bh@ah.T)
        match &= (total>=1000)&(np.minimum(x,y)>=100)&(dif<=.015*total)
    return match,sizes


def match_on_shared(ref_ix, query_ix, var, query_het, archive, archive_keys):
    original = var.column.to_numpy()
    _, iv, ii = np.intersect1d(original,ref_ix,return_indices=True)
    eligible_keys=var.key.to_numpy()[iv]
    shared, j,k=np.intersect1d(eligible_keys,archive_keys,return_indices=True)
    choice=evenly_spaced(shared)
    return scan(archive[:,k[choice]],query_het[:,query_ix[ii[j[choice]]]],shared[choice])


def run(args):
    ref = args.data / "ABC/ABC_dataset"
    run = args.cache
    ped=run/"Turkmen_Deposit.ped"
    md=__import__("json").loads((ROOT.parent/"CEA_Submission_Package/inputs/unmapped_deposit_case.json").read_text())
    assert digest(ped) == md["unmapped_deposit_sha256"]
    ids,raw=legacy.read_ped(ped)
    qtype=raw_categories(raw)
    qhet=np.where((raw>=0).all(2),(raw[:,:,0]!=raw[:,:,1]).astype(np.int8),-1)
    fam=sample_table(ref,".fam")
    var,m=read_bim(ref,"ABC")
    bim=pd.read_csv(ref.with_suffix(".bim"),sep=r"\s+",header=None,dtype=str)
    rtype=bim_categories(bim)
    ix={label:i for i,label in enumerate(fam.iid) if (fam.iid==label).sum()==1}
    qr=np.asarray([j for j,label in enumerate(ids) if label in ix])
    rr=np.asarray([ix[ids[j]] for j in qr])
    gt,_=decode_bed(ref,var,np.arange(len(fam)),len(fam),m)
    raw_bim=pd.DataFrame(dict(column=np.arange(m),flip=np.zeros(m,dtype=bool)))
    anc_gt,_=decode_bed(ref,raw_bim,rr,len(fam),m)
    align=run/"private_alignment"
    a=np.load(align/"raw_matrix.npy",mmap_mode="r")
    keys=np.load(align/"raw_keys.npy")
    records=pd.read_csv(align/"records.csv",dtype={"iid":str})
    name_to_row={r.iid:r.row for r in records[records.source=="ABC"].itertuples()}
    expected_abc=np.array([name_to_row[ids[q]] for q in qr])
    unnamed=np.setdiff1d(np.arange(len(ids)),qr)
    # Recreate original independent-marker case analysis only for retrospective concordance.
    gold=[]; gold_maps=[]
    for group in np.array_split(np.random.default_rng(735).permutation(len(qr)),2):
        i,j,r=legacy.infer_loci(raw,gt,var,group,qr,rr)
        g,_=match_on_shared(var.column.to_numpy()[i],j,var,qhet,a,keys)
        gold.append(g)
        gold_maps.append(dict(zip(j,var.column.to_numpy()[i])))
    legacy_extra=np.logical_and(*gold)
    assert legacy_extra[unnamed].any(1).sum()==md["supported_without_exact_name_in_both_passes"]
    reference_lookup={k:v for k,v in gold_maps[0].items() if gold_maps[1].get(k)==v}
    results=[]
    for method, seed in [("direct_ordinal",0),("ordered_alleles",0),("permuted_order_control",0),
                         ("ordered_interpolation",0),("permuted_interpolation_control",0),
                         ("gapped_alleles",0),("permuted_gapped_control",0),("permuted_gapped_two_fit_two_verify",0)]+[
            (name,k) for k in (0,1,2) for name in ("ordered_alleles_two_fit_two_verify","ordered_interpolation_two_verify",
                                                     "gapped_two_fit_two_verify")]:
        fit=np.array([],dtype=int); ver=np.array([],dtype=int)
        order=np.arange(len(qtype))
        if method.startswith("permuted"):
            order=np.random.default_rng(6317).permutation(len(qtype))
        if method.endswith("two_fit_two_verify"):
            fit,ver=np.split(np.random.default_rng(6100+seed).permutation(len(qr))[:4],2)
        if method=="ordered_interpolation_two_verify":
            ver=np.random.default_rng(6100+seed).permutation(len(qr))[:2]
        if method=="direct_ordinal":
            i=np.arange(min(len(qtype),m)); j=i.copy()
        else:
            i,js=recover_ordered(rtype,qtype[order],anc_gt[fit],qhet[qr[fit]][:,order],len(ver),
                                 anc_gt[ver],qhet[qr[ver]][:,order],"interpolation" in method,"gapped" in method)
            j=order[js]
        got,counts=match_on_shared(i,j,var,qhet,a,keys)
        test=np.setdiff1d(np.arange(len(qr)),np.r_[fit,ver])
        qrows=qr[test]
        overlap=np.array([k in reference_lookup for k in j],dtype=bool)
        raw_matches=int(sum(reference_lookup[k]==v for k,v in zip(j[overlap],i[overlap])))
        # Collapse linked archive rows to original audited individual components where known.
        ambiguous=sum(len(set(records.individual_id[hit].dropna().tolist()))>1
                      for hit in got[np.r_[qrows,unnamed]])
        results.append(dict(method=method,seed=seed,fit_pairs=len(fit),verification_pairs=len(ver),
                            abc_columns=m,deposit_columns=len(qtype),mapped_columns=len(i),
                            comparable_with_legacy_map=int(overlap.sum()),same_legacy_ordinal=raw_matches,
                            even_loci=counts[0],odd_loci=counts[1],held_named=len(test),
                            held_named_correct_abc=int(got[qrows,expected_abc[test]].sum()),
                            unnamed_queries=len(unnamed),unnamed_linked=int(got[unnamed].any(1).sum()),
                            unnamed_with_same_legacy_reference=int((got&legacy_extra)[unnamed].any(1).sum()),
                            unnamed_new_reference_rows=int((got&~legacy_extra)[unnamed].sum()),
                            ambiguous_identity_components=int(ambiguous)))
    out=pd.DataFrame(results)
    out.to_csv(args.out,index=False)
    print(out.to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,default=ROOT/"deposit_results.csv")
    with threadpool_limits(1):
        run(ap.parse_args())
