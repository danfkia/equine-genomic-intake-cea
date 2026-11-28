"""Disjoint calibration with well-defined outside error rates and score combinations."""
from dataclasses import dataclass
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

SCORES=("distance","confidence","conjunction")

def space(scores,name,known):
    if name=="distance":return scores[:,0]
    if name=="confidence":return scores[:,1]
    x=scores[known]
    mid=np.median(x,axis=0)
    q=np.quantile(x,[.25,.75],axis=0)
    scale=np.maximum(q[1]-q[0],np.maximum(x.std(0)*.10,1e-7))
    return ((scores-mid)/scale).max(1)

@dataclass(frozen=True)
class Decision:
    score:np.ndarray
    reference_limit:float
    outside_limit:float
    @property
    def cutoff(self):return min(self.reference_limit,self.outside_limit)
    def apply(self,rows,call):
        score=self.score[rows]
        return (score<=self.reference_limit)&(score<self.outside_limit)&(call[rows]>=.85)

def calibrate(s,name,y,cal,negatives=True):
    known=cal[y[cal]>=0];negative=cal[y[cal]==-1]
    if not len(known) or (negatives and not len(negative)):
        return None
    score=space(s,name,known)
    u=score[known];lim=float(np.partition(u,int(np.ceil(.95*len(u)))-1)[int(np.ceil(.95*len(u)))-1])
    limit=np.inf
    if negatives:
        v=score[negative];bound=int(.05*len(v))
        limit=float(np.partition(v,bound)[bound])
    return Decision(score,lim,limit)

def observed(y,pred,a,pop):
    known=y>=0;outside=y==-1;correct=known&(pred==y)
    pk=int(known.sum());po=int(outside.sum())
    correct_count=int((correct&a).sum())
    out_count=int((outside&a).sum())
    freq=[]
    for grp in np.unique(pop[outside]):
        m=outside&(pop==grp)
        freq.append(float(a[m].mean()))
    return {"known":pk,"outside":po,"forced_correct":int(correct.sum()),
            "known_correct":correct_count,"known_accepted":int((known&a).sum()),
            "outside_accepted":out_count,
            "KCI":correct_count/pk if pk else np.nan,"FAR":out_count/po if po else np.nan,
            "population_macro_FAR":float(np.mean(freq)) if freq else np.nan,
            "worst_population_FAR":max(freq,default=np.nan)}

def measure(y,pred,a,pop,score,qualifies):
    out=observed(y,pred,a,pop)
    known=y>=0;outside=y==-1;correct=known&(pred==y)
    if known.any() and outside.any():
        out["AUROC"]=roc_auc_score(known,-score)
        out["AUPRC"]=average_precision_score(known,-score)
        ix=np.flatnonzero(qualifies)
        k=ix[np.argsort(score[ix],kind="stable")]
        last=np.flatnonzero(np.r_[score[k[:-1]]!=score[k[1:]],True]) if len(k) else np.array([],int)
        out_n=np.cumsum(outside[k])[last];good=np.cumsum(correct[k])[last]
        out["oracle_KCI_at_5pct_FAR"]=int(np.max(good[out_n<=np.floor(.05*outside.sum())],initial=0))/known.sum()
    return out
