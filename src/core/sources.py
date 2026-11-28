"""Read the uploaded source genotypes and construct a traceable, shared allele map."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

TARGETS = ("Arabian", "Thoroughbred", "Turkmen")
SOURCES = ("ABC", "Cosgrove", "Petersen", "Sadeghi", "Mousavi", "Bazvand", "Yousefi-Mashouf")
BED = {
    "ABC": "ABC/ABC_dataset",
    "Cosgrove": "Cosgrove/AHSdataset",
    "Petersen": "Petersen/Peterson2013_02",
    "Sadeghi": "Sadeghi/IR.paper.heredity",
    "Mousavi": "Mousavi/Mousavi2023",
}
LEVELS = {
    "ABC": {
        "ASIL": "Arabian", "ARABIAN": "Arabian", "TURKOMAN": "Turkmen", "TURKOMAN13": "Turkmen",
        "DARESHOURI": "Dareshouri", "KURDISH": "Kurdish", "CASPIAN": "Caspian",
        "CASPIAN_IR": "Caspian", "NTB": "Unresolved",
    },
    "Cosgrove": {"Arabian":"Arabian", "Thoroughbred":"Thoroughbred", "Standardbred":"Standardbred"},
    "Sadeghi": {"Asil":"Arabian", "Turkemen":"Turkmen", "Dareshuri":"Dareshouri",
                "Caspian":"Caspian", "Kurdish":"Kurdish"},
    "Mousavi": {x:x for x in ("Arabian", "Turkmen", "Caspian", "Kurdish")},
    "Bazvand": {"IR-C":"Caspian", "IR-T":"Turkmen", "KU":"Kurdish", "fell":"Fell",
                "arab":"Arabian", "akhal":"Akhal-Teke"},
    "Yousefi-Mashouf": {"5":"Thoroughbred", "1":"Arabian", "2":"Kurdish"},
}
PETERSEN = {"ARR":"Arabian", "TB_US":"Thoroughbred", "TB_UK":"Thoroughbred",
            "CSP":"Caspian", "AKTK":"Akhal-Teke", "FELL":"Fell", "STBDNor":"Standardbred",
            "STBDUS":"Standardbred", "MON":"Mongolian", "TUVA":"Tuva"}
BASES = {"A":"T", "C":"G", "G":"C", "T":"A"}
NUMERIC = {"1":"A", "2":"C", "3":"G", "4":"T"}

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def suffix(prefix,ext):
    return Path(str(prefix)+ext)

def sample_table(prefix, extension):
    rows=[]
    if extension==".fam":
        return pd.read_csv(suffix(prefix,extension),sep=r"\s+",header=None,dtype=str,
                           names=["fid","iid","father","mother","sex","phenotype"],keep_default_na=False)
    with suffix(prefix,extension).open("rb") as f:
        for line in f:
            if line.strip():
                fields=line.split(None,6)[:6]
                if len(fields)!=6:raise ValueError(f"Invalid PED record: {prefix.name}")
                rows.append([x.decode("utf8") for x in fields])
    return pd.DataFrame(rows,columns=["fid","iid","father","mother","sex","phenotype"])

def read_bim(prefix,source):
    d=pd.read_csv(suffix(prefix,".bim"),sep=r"\s+",header=None,dtype=str,
                  names=["chrom","marker","cm","pos","a1","a2"])
    # These files encode the shared archived coordinates in their marker identifiers.
    patterns={"Mousavi":r"^MNEc\.2\.([0-9]+|X)\.(\d+)\.",
              "Sadeghi":r"^([0-9]+|X)-(\d+)$","Petersen":r"^chr([0-9]+|X)\.(\d+)$"}
    if source in patterns:
        old=d.marker.str.extract(patterns[source]);d["chrom"],d["pos"]=old[0],old[1]
    n=len(d)
    d=positions(d)
    a=d.a1.str.upper().replace(NUMERIC);b=d.a2.str.upper().replace(NUMERIC)
    good=a.isin(BASES)&b.isin(BASES)&a.ne(b)&a.ne(b.map(BASES))
    d=d.loc[good].copy();a=a[good];b=b[good]
    complement=a.ne("A")&b.ne("A")
    ca=np.where(complement,a.map(BASES),a);cb=np.where(complement,b.map(BASES),b)
    target=np.where(ca>cb,ca,cb)
    d["key"]=d.coordinate*2+(target=="G").astype(np.int64)
    d["flip"]=cb!=target
    return d.reset_index(names="column"),n

def positions(d):
    d=d.copy();d["chrom"]=pd.to_numeric(d.chrom,errors="coerce").fillna(0).astype(np.int64)
    d["pos"]=pd.to_numeric(d.pos,errors="coerce").fillna(0).astype(np.int64)
    good=d.chrom.between(1,31)&d.pos.gt(0)&~d.duplicated(["chrom","pos"],keep=False)
    d=d.loc[good].copy();d["coordinate"]=d.chrom*1_000_000_000+d.pos
    return d

def read_map(prefix):
    d=pd.read_csv(suffix(prefix,".map"),sep=r"\s+",header=None,dtype=str,
                  names=["chrom","marker","cm","pos"])
    return positions(d).reset_index(names="column"),len(d)

def decode_bed(prefix, d, rows, n, m):
    bed=np.memmap(suffix(prefix,".bed"),mode="r",dtype=np.uint8);stride=(n+3)//4
    if tuple(bed[:3])!=(108,27,1) or bed.size!=3+m*stride:
        raise ValueError(f"Unexpected BED header or size in {prefix.name}")
    g=np.empty((len(rows),len(d)),dtype=np.int8);matrix=bed[3:].reshape(m,stride)
    lookup=np.array([0,-1,1,2],dtype=np.int8);shift=(rows%4)*2;packet=rows//4
    for lo in range(0,len(d),4096):
        t=d.iloc[lo:lo+4096]
        calls=lookup[((matrix[t.column.to_numpy()][:,packet]>>shift)&3)].T
        g[:,lo:lo+len(t)]=np.where((calls>=0)&t.flip.to_numpy(),2-calls,calls)
    return g,np.ones(len(d),dtype=bool)

def decode_ped(prefix,d,rows,n,m):
    encoding=np.zeros(256,np.uint8)
    for ix,(base,num) in enumerate(zip("ACGT","1234"),1):
        encoding[ord(base)]=encoding[ord(base.lower())]=encoding[ord(num)]=ix
    indices=d.column.to_numpy();chunks=[]
    with suffix(prefix,".ped").open("rb") as f:
        for line in f:
            if not line.strip():continue
            chars=np.frombuffer(line.split(None,6)[6],dtype=np.uint8)
            chars=chars[chars>32]
            if chars.size!=2*m:raise ValueError(f"PED allele count mismatch in {prefix.name}")
            chunks.append(encoding[chars].reshape(m,2)[indices])
    if len(chunks)!=n:raise ValueError(f"Inconsistent PED record count in {prefix.name}")
    x=np.stack(chunks)[rows]
    alt=np.where(d.key.to_numpy()%2==1,3,2)
    present=np.stack([(x==b).any(axis=(0,2)) for b in range(5)])
    j=np.arange(len(d));direct=~(present[4]|present[5-alt,j]);reverse=~(present[1]|present[alt,j])
    valid=direct^reverse
    value=np.where(direct,alt,5-alt)[None,:,None]
    called=(x>0).all(2)&valid
    return np.where(called,(x==value).sum(2),-1).astype(np.int8),valid

def record_labels(root,source,prefix,extension):
    d=sample_table(prefix,extension);d["original_row"]=np.arange(len(d))
    d["population_code"]=d.fid;d["selection"]="eligible"
    if source=="Cosgrove":
        annotation=pd.read_csv(root/"Cosgrove/AHS_sample_annotation.txt",sep="\t",dtype=str)
        d=d.merge(annotation[["ID","Breed","source.type"]],left_on="iid",right_on="ID",
                  how="left",validate="one_to_one",sort=False)
        if not d.fid.eq(d.Breed).all():raise ValueError("Cosgrove FAM and annotation disagree")
        d.loc[d["source.type"]!="chip","selection"]="non_chip"
    if source=="Yousefi-Mashouf":
        same=next(prefix.parent.glob("*266522*.ped")).with_suffix("")
        label=sample_table(same,".ped")
        label["raw_iid"]=label.iid.str.split("-",n=1).str[1]
        label=label.rename(columns={"fid":"label_group"})
        d=d.merge(label[["raw_iid","label_group"]],left_on="iid",right_on="raw_iid",
                  how="left",validate="one_to_one",sort=False)
        d["population_code"]=d.label_group
        if d.label_group.value_counts().to_dict()!={"5":58,"2":52,"1":24}:
            raise ValueError("Yousefi label join disagrees with deposit")
    codes=d.population_code
    d["population"]=codes.map(PETERSEN).fillna("Petersen_"+codes) if source=="Petersen" else codes.map(LEVELS[source])
    if d.population.isna().any():raise ValueError(f"Unmapped breed code in {source}")
    d["target"]=np.where(d.population.isin(TARGETS),d.population,
                        np.where(d.population.eq("Unresolved"), "unresolved","outside"))
    d["panel"]=prefix.name;d["source"]=source
    d["record"]=[hashlib.sha256(f"{source}/{prefix.name}/{f}/{i}".encode()).hexdigest()[:20] for f,i in zip(d.fid,d.iid)]
    if d.record.duplicated().any():raise ValueError(f"Repeated identifier within {prefix.name}")
    d=d.sort_values("original_row")
    return d[["record","source","panel","fid","iid","sex","population_code","population","target","selection","original_row"]]

def validate_inputs(root):
    table=pd.read_csv(root/"SHA256.csv")
    for file in table.itertuples():
        p=root/file.file
        if not p.is_file() or p.stat().st_size!=file.bytes or digest(p)!=file.sha256:
            raise ValueError("Input does not match the release fingerprint: "+file.file)
    return table

def read_inputs(root):
    specs=[];maps=[];catalog=[]
    for name,rel in BED.items():
        p=root/rel;d,m=read_bim(p,name)
        specs.append((name,p,d,m,".fam"));maps.append(d[["coordinate","key"]])
    allele_map=pd.concat(maps).drop_duplicates()
    allele_map=allele_map[~allele_map.coordinate.duplicated(keep=False)]
    common=allele_map.key.to_numpy()
    for _,_,d,_,_ in specs:common=np.intersect1d(common,d.key)
    additions=[("Bazvand",root/f"Bazvand/Bazvand-2024_{p}") for p in ("Iranian","Exotic")]
    additions.append(("Yousefi-Mashouf",next((root/"Yousefi-Mashouf").glob("*272724*.map")).with_suffix("")))
    for name,p in additions:
        mfile,m=read_map(p)
        d=mfile.merge(allele_map[allele_map.key.isin(common)],on="coordinate",validate="one_to_one")
        specs.append((name,p,d,m,".ped"))
        common=np.intersect1d(common,d.key)
    matrices=[];data=[];sets=[]
    for name,p,d,m,ext in specs:
        d=d[d.key.isin(common)].sort_values("key")
        md=record_labels(root,name,p,ext);use=np.flatnonzero(md.selection.ne("non_chip"))
        matrix,valid=(decode_bed if ext==".fam" else decode_ped)(p,d,use,len(md),m)
        selected=common[valid]
        matrices.append(matrix[:,valid]);sets.append(selected)
        data.append((md,md.iloc[use].copy()))
        catalog.append({"source":name,"panel":p.name,"input_rows":len(md),"input_markers":m,
                        "scanned_rows":len(use),"shared_usable_before_ped_intersection":int(valid.sum())})
    eligible=common
    for loci in sets:eligible=np.intersect1d(eligible,loci)
    if len(eligible)<5000:raise ValueError("Too few compatible shared markers")
    normalized=[]
    for g,keys in zip(matrices,sets):
        normalized.append(g[:,np.searchsorted(keys,eligible)])
    active=pd.concat([m for _,m in data],ignore_index=True)
    ledger=pd.concat([m for m,_ in data],ignore_index=True)
    g=np.concatenate(normalized)
    if len(active)!=g.shape[0]:raise ValueError("Genotype-to-record alignment failed")
    return eligible,g,active,ledger,pd.DataFrame(catalog)
