"""Genotype-only quality control, duplicate verification and relatedness groups."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

def evenly_spaced(keys, minimum=150_000):
    selected=[];last=-10**12
    for i,pos in enumerate(keys//2):
        if pos-last>=minimum:
            selected.append(i);last=pos
    return np.asarray(selected,dtype=int)

def genotype_products(g, kinship):
    v=(g>=0).astype(np.float32);h=(g==1).astype(np.float32)
    common=v@v.T
    nh=h@v.T
    hh=h@h.T
    if not kinship:
        return common,nh,hh
    hom=(g==0).astype(np.float32)@(g==2).astype(np.float32).T
    return common,nh,hh,hom+hom.T

def duplicate_edges(g, keys, active):
    chosen=evenly_spaced(keys)
    parity=(keys[chosen]//2//10**9)%2
    odd=chosen[parity==1];even=chosen[parity==0]
    common,nh,hh=genotype_products(g[:,odd],False)
    disagreement=nh+nh.T-2*hh
    valid=(common>=1000)&(np.minimum(nh,nh.T)>=100)&(disagreement<=.015*common)
    i,j=np.where(np.triu(valid,1))
    keep=active[i]&active[j];i,j=i[keep],j[keep]
    held_a,held_b=g[i][:,even],g[j][:,even]
    held=(held_a>=0)&(held_b>=0)
    held_n=held.sum(1)
    held_diff=(held&((held_a==1)!=(held_b==1))).sum(1)
    het_a=(held&(held_a==1)).sum(1);het_b=(held&(held_b==1)).sum(1)
    accept=(held_n>=1000)&(np.minimum(het_a,het_b)>=100)&(held_diff<=.015*held_n)
    direct=(held&(held_a==held_b)).sum(1)/np.maximum(1,held_n)
    report=pd.DataFrame({"row_a":i,"row_b":j,"joint_odd":common[i,j].astype(int),
                         "joint_even":held_n,"het_discordance_odd":disagreement[i,j]/common[i,j],
                         "het_discordance_even":held_diff/np.maximum(1,held_n),
                         "dosage_concordance_even":direct,"supported":accept})
    return report,odd,even

def component_graph(n,i,j,additional=None):
    matrix=csr_matrix((np.ones(len(i),dtype=np.uint8),(i,j)),shape=(n,n))
    if additional is not None:matrix+=additional
    return connected_components(matrix,directed=False)[1]

def stable_ids(meta, labels):
    d=pd.DataFrame({"component":labels,"record":meta.record})
    return d.groupby("component").record.transform("min").to_numpy()

def replicated_reversals(g,keys,meta,links,individual):
    """Find relative coding disagreement in intersecting panels using disjoint duplicate pairs."""
    checks=[];flags=[]
    use=links[links.supported].copy()
    a=use.row_a.to_numpy();b=use.row_b.to_numpy()
    info=meta.panel.to_numpy();use["a"]=info[a];use["b"]=info[b];use["individual"]=individual[a]
    for (a_panel,b_panel),panel_pairs in use.groupby(["a","b"]):
        if a_panel==b_panel:continue
        pairs=panel_pairs.sort_values("individual").drop_duplicates("individual")
        pair_count=len(pairs)
        if pair_count<10:
            checks.append([a_panel,b_panel,pair_count,0,"insufficient repeated individuals"])
            continue
        x=g[pairs.row_a.to_numpy()];y=g[pairs.row_b.to_numpy()]
        joint=(x>=0)&(y>=0);homo=joint&(x!=1)&(y!=1)
        direct=homo&(x==y);reverse=homo&(x==2-y)
        split=(np.arange(pair_count)%2==0)
        def strong(sub):
            n=reverse[sub].sum(0);good=direct[sub].sum(0)
            return (n>=4)&(good==0)
        flagged=strong(split)&strong(~split)
        checks.append([a_panel,b_panel,pair_count,int(flagged.sum()),"split duplicate-pair confirmation"])
        for key in keys[flagged]:
            flags.append([a_panel,b_panel,int(key),int(key//2//10**9),int((key//2)%10**9)])
    return (pd.DataFrame(checks,columns="panel_a panel_b reused_individuals flagged_loci status".split()),
            pd.DataFrame(flags,columns="panel_a panel_b key chromosome position".split()))

def kinships(g,keys,active,dupes):
    pick=evenly_spaced(keys);m=g[:,pick]
    c,n,h,opposite=genotype_products(m,True)
    denom=np.minimum(n,n.T)
    ss=np.full_like(c,-1)
    np.divide(n+n.T-2*h+4*opposite,4*denom,where=(denom>0)&(c>=1000),out=ss)
    supported=(c>=1000)&(denom>0)
    phi=np.where(supported,.5-ss,-np.inf)
    # Include duplicate links found without relying on dosage direction.
    i0=dupes.loc[dupes.supported,"row_a"].to_numpy(dtype=int)
    j0=dupes.loc[dupes.supported,"row_b"].to_numpy(dtype=int)
    graph=csr_matrix((np.ones(len(i0),dtype=np.uint8),(i0,j0)),shape=(len(g),len(g)))
    edge=(phi>=.0884)&active[:,None]&active[None,:]
    i,j=np.where(np.triu(edge,1))
    kin=pd.DataFrame({"row_a":i,"row_b":j,"joint_markers":c[i,j].astype(int),"phi":phi[i,j]})
    components={}
    for threshold in (.0884,.177):
        keep=phi[i,j]>=threshold
        components[threshold]=component_graph(len(g),i[keep],j[keep],graph)
    return components,kin,len(pick)

def audit(g,keys,meta,ledger,out):
    meta=meta.copy()
    base_good=(g>=0).mean(axis=1)>=.85
    precise,odd,even=duplicate_edges(g,keys,base_good)
    verified=precise[precise.supported]
    duplicate=component_graph(len(g),verified.row_a.to_numpy(dtype=int),verified.row_b.to_numpy(dtype=int))
    identities=stable_ids(meta,duplicate)
    clean_labels=(meta.target!="unresolved")&base_good
    dd=meta.loc[clean_labels,["population"]].assign(identity=identities[clean_labels])
    conflicted=set(dd.groupby("identity").population.nunique().loc[lambda x:x>1].index)
    conflict=np.isin(identities,list(conflicted))
    label_good=clean_labels&~conflict
    checks,reversals=replicated_reversals(g,keys,meta,precise,identities)
    flags=np.isin(keys,reversals.key)
    relatedness_markers=keys[~flags]
    comps,kin,k=kinships(g[:,~flags],relatedness_markers,label_good.to_numpy(),precise)
    meta["individual_id"]=identities
    meta["component"]=stable_ids(meta,comps[.0884])
    meta["component_strict"]=stable_ids(meta,comps[.177])
    meta["call_rate"]=(g>=0).mean(axis=1)
    meta["row"]=np.arange(len(meta))
    meta["analysis_status"]=np.select([~base_good,meta.target.eq("unresolved"),conflict],
                                      ["call_rate_below_85_percent","undocumented_breed","cross_source_label_conflict"],"included")
    meta["records_per_identity"]=meta.groupby("individual_id").record.transform("size")
    details=meta[["record","individual_id","component","component_strict","call_rate","row","analysis_status","records_per_identity"]]
    full=ledger.merge(details,on="record",how="left",validate="one_to_one")
    full.loc[full.selection.eq("non_chip"),"analysis_status"]="non_chip"
    full.to_csv(out/"source_and_identity_ledger.csv",index=False)
    meta.groupby(["source","population_code","population","analysis_status"],dropna=False).size().rename("records").to_csv(out/"population_inventory.csv")
    def export(table,name):
        x=table.copy()
        for a in ("a","b"):
            i=x[f"row_{a}"].to_numpy(dtype=int);x[f"record_{a}"]=meta.record.to_numpy()[i];x[f"source_{a}"]=meta.source.to_numpy()[i]
        x.to_csv(out/name,index=False)
    export(precise,"duplicate_validation.csv");export(kin,"kinship_edges.csv")
    checks.to_csv(out/"relative_orientation_checks.csv",index=False)
    reversals.to_csv(out/"replicated_relative_reversals.csv",index=False)
    active=meta[meta.analysis_status.eq("included")]
    facts={"raw_records":len(full),"chip_records_scanned":len(meta),"active_labelled_records":len(active),
           "distinct_labelled_individuals":int(active.individual_id.nunique()),
           "distinct_primary_components":int(active.component.nunique()),
           "duplicate_pairs":int(len(verified)),"cross_source_pairs":int((meta.source.to_numpy()[verified.row_a]!=meta.source.to_numpy()[verified.row_b]).sum()),
           "conflict_components":len(conflicted),"scanned_odd_markers":len(odd),"scanned_even_markers":len(even),
           "global_shared_markers":len(keys),"replicated_flagged_markers":int(flags.sum()),"kinship_markers":k,
           "ABC_has_unresolved_label":int((full.source.eq("ABC")&full.target.eq("unresolved")).sum())}
    return meta,flags,facts
