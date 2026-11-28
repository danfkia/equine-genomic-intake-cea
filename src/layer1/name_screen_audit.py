"""Compare two actual identifier-only screens against archived genotype-supported overlap."""
import argparse
from collections import defaultdict
from pathlib import Path
import re

import pandas as pd


def key(value, rule):
    if rule == "exact":
        return value if value.strip() else ""
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def analyze(cache, out):
    records = pd.read_csv(cache/"private_alignment/records.csv", dtype=str, keep_default_na=False)
    eligible = records[records.analysis_status == "included"]
    rows=[]
    for source, part in eligible.groupby("source"):
        ref = eligible[eligible.source != source]
        ref_groups = set(ref.individual_id)
        for rule in ("exact","casefold_alphanumeric"):
            lookup = defaultdict(set)
            for v, identity in zip(ref.iid,ref.individual_id):
                if k := key(v, rule):
                    lookup[k].add(identity)
            # Collapse aliases only for evaluation. Let each horse use every IID in its own file.
            same = part.groupby("individual_id").iid.agg(list)
            flags=[]
            for identity, labels in same.items():
                candidates=set().union(*(lookup.get(key(v,rule), set()) for v in labels))
                flags.append((identity in ref_groups, bool(candidates), identity in candidates,
                              bool(candidates-{identity})))
            counts=pd.DataFrame(flags,columns=["shared","name_flag","name_to_same","has_other"])
            rows.append(dict(source=source,rule=rule,horses=len(counts),genomic_shared=int(counts.shared.sum()),
                             shared_flagged_by_name=int((counts.shared & counts.name_flag).sum()),
                             shared_without_name_flag=int((counts.shared & ~counts.name_flag).sum()),
                             shared_label_points_to_correct_horse=int(counts.name_to_same.sum()),
                             unshared_with_name_flag=int((~counts.shared & counts.name_flag).sum()),
                             horses_flagged_to_other_identity=int(counts.has_other.sum())))
    tbl=pd.DataFrame(rows)
    abc=tbl[tbl.source=="ABC"]
    assert abc.horses.eq(794).all() and abc.genomic_shared.eq(239).all()
    out.mkdir(parents=True,exist_ok=True)
    tbl.to_csv(out/"name_screen.csv",index=False)
    # Exact string hits on original records, before eligibility filtering, for the actual deposit.
    with (cache/"Turkmen_Deposit.ped").open("rb") as fh:
        queries=[line.split(None,2)[1].decode("utf-8") for line in fh if line.strip()]
    assert len(queries)==67
    deposit=[]
    for against, frame in [("ABC_scanned",records[records.source=="ABC"]),("all_scanned",records)]:
        for rule in ("exact","casefold_alphanumeric"):
            labels={key(v,rule) for v in frame.iid}
            deposit.append(dict(reference=against,rule=rule,queries=len(queries),
                                records_with_matching_name=sum(bool(key(v,rule)) and key(v,rule) in labels for v in queries)))
    pd.DataFrame(deposit).to_csv(out/"deposit_name_screen.csv",index=False)
    # Give each potential non-ABC reference horse credit for all aliases occurring
    # in its eligible records and count it only once, using the archived grouping.
    held = eligible[eligible.source=="ABC"]
    others = eligible[eligible.source!="ABC"]
    held_ids = set(held.individual_id)
    support=[]
    for rule in ("exact","casefold_alphanumeric"):
        held_names={key(v,rule) for v in held.iid} - {""}
        groups_flagged=set(others.loc[others.iid.map(lambda v:key(v,rule)).isin(held_names),"individual_id"])
        for breed, subset in others.groupby("target"):
            ids=set(subset.individual_id)
            unflagged=ids-groups_flagged
            support.append(dict(held="ABC",rule=rule,breed=breed,genotype_distinct_in_other_sources=len(ids),
                                would_remain_after_name_check=len(unflagged),
                                of_these_shared_with_ABC=len(unflagged & held_ids),
                                remain_after_genotype_duplicate_exclusion=len(ids-held_ids)))
    pd.DataFrame(support).to_csv(out/"abc_reference_support.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    a=parser.parse_args()
    analyze(a.cache,a.out)
