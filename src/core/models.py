"""Training-only marker ranking and fixed candidate classifiers."""
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax, xlogy
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

BUDGETS=(48,96,192,250,500,1000,2000,5000,8262,21307,0)
RANKS=("Delta","FST","In","SpacedRandom")

@dataclass(frozen=True)
class Candidate:
    model:str
    rank:str
    budget:int
    setting:float=2
    @property
    def label(self):
        panel=self.budget or "all"
        return f"{self.model}/{self.rank}/{panel}/{self.setting:g}"

def frequency_stats(g,y,n):
    n_called=np.stack([(g[y==i]>=0).sum(0) for i in range(n)])
    n_alt=np.stack([np.maximum(g[y==i],0).sum(0) for i in range(n)])
    n_het=np.stack([(g[y==i]==1).sum(0) for i in range(n)])
    return n_called,n_alt,n_het

def panels(g,y,n,keys,seed):
    n_called,n_alt,n_het=frequency_stats(g,y,n)
    callfrac=n_called/np.bincount(y,minlength=n)[:,None]
    pooled=n_alt.sum(0)/np.maximum(1,2*n_called.sum(0))
    usable=(n_called>=3).all(0)&(callfrac>=.90).all(0)&(pooled>=.01)&(pooled<=.99)
    eligible=np.flatnonzero(usable)
    if not len(eligible):raise ValueError("No training-supported markers")
    nn=n_called[:,eligible];p=n_alt[:,eligible]/(2*nn);nh=n_het[:,eligible]
    total=nn.sum(0);nbar=nn.mean(0);nc=(total-(nn**2).sum(0)/total)/(n-1)
    pbar=(p*nn).sum(0)/total;hbar=nh.sum(0)/total
    s2=(nn*(p-pbar)**2).sum(0)/((n-1)*nbar)
    term=pbar*(1-pbar)-(n-1)/n*s2
    a=(nbar/nc)*(s2-(term-.25*hbar)/(nbar-1))
    b=nbar/(nbar-1)*(term-((2*nbar-1)/(4*nbar))*hbar)
    c=hbar*.5
    fst=np.divide(a,a+b+c,out=np.full_like(a,-np.inf),where=(a+b+c)>1e-10)
    def entropy(u):return -(xlogy(u,u)+xlogy(1-u,1-u))
    metrics={"Delta":p.max(0)-p.min(0),"FST":fst,"In":entropy(p.mean(0))-entropy(p).mean(0)}
    order={k:eligible[np.argsort(-v,kind="stable")] for k,v in metrics.items()}
    # Draw uniformly distributed positions before allowing a second position per tile.
    coord=keys[eligible]//2;tiles=coord//500_000
    _,group=np.unique(tiles,return_inverse=True)
    raw=np.random.default_rng(seed).permutation(len(eligible))
    level=np.zeros(len(eligible),int);counts=np.zeros(group.max()+1,int)
    for i in raw:
        level[i]=counts[group[i]];counts[group[i]]+=1
    order["SpacedRandom"]=eligible[raw[np.argsort(level[raw],kind="stable")]]
    lead=order["In"][:200]
    # Reference-fit markers retain variation in every training breed. Avoid placing
    # the extra loci near one another, and prefer tiles unused by the 200 lead loci.
    utility=eligible[np.argsort(-np.min(p*(1-p),axis=0),kind="stable")]
    selected=set(lead);tiles_used=set(keys[lead]//2//500_000);additional=[]
    for locus in utility:
        tile=keys[locus]//2//500_000
        if locus not in selected and tile not in tiles_used:
            additional.append(locus);tiles_used.add(tile)
            if len(additional)==50:break
    order["Hybrid200_50"]=np.r_[lead,np.asarray(additional,int)]
    alpha=(n_alt+.5)/(2*n_called+1)
    return order,alpha

def two_evidences(x,alpha):
    called=(x>=0).astype(np.float32);v=np.maximum(x,0).astype(np.float32)
    mu=2*alpha;var=np.maximum(2*alpha*(1-alpha),.1)
    count=called.sum(1)
    ll=(called@(2*np.log1p(-alpha)).T + v@(np.log(alpha/(1-alpha))).T)/np.maximum(1,count[:,None])
    sd=((v*v)@(1/var).T-2*v@(mu/var).T+called@(mu*mu/var).T)/np.maximum(1,count[:,None])
    return ll,np.sqrt(np.maximum(0,sd)),count

class Fitted:
    def __init__(self,candidate,g,fit,y,columns,alpha,seed):
        self.candidate=candidate;self.columns=columns
        self.alpha=np.asarray(alpha[:,columns],dtype=np.float32)
        self.seed=seed
        x=g[np.ix_(fit,columns)].astype(np.float32)
        missing=x<0;num=(~missing).sum(0)
        self.avg=np.maximum(x,0).sum(0)/np.maximum(1,num)
        np.copyto(x,self.avg.astype(np.float32),where=missing)
        self.std=np.maximum(x.std(0),.10)
        z=(x-self.avg)/self.std
        self.model=None
        match candidate.model:
            case "Ridge":
                self.model=LogisticRegression(C=candidate.setting,max_iter=250,class_weight="balanced",tol=.0001)
                self.model.fit(z/np.sqrt(len(columns)),y)
            case "KNN":
                self.model=KNeighborsClassifier(n_neighbors=int(candidate.setting),weights="distance",n_jobs=1)
                self.model.fit(z,y)
            case "SVM":
                self.model=SVC(C=candidate.setting,gamma="scale",class_weight="balanced",cache_size=96)
                self.model.fit(z,y)
            case "RF":
                self.model=RandomForestClassifier(n_estimators=int(candidate.setting),max_features="sqrt",
                    min_samples_leaf=2,n_jobs=1,class_weight="balanced",random_state=seed)
                self.model.fit(z,y)
            case "HGB":
                self.model=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=int(candidate.setting),
                    l2_regularization=1.0,class_weight="balanced",random_state=seed)
                self.model.fit(z,y)
            case "Frequency":
                pass
            case _:
                raise ValueError(candidate.model)
    def predict(self,g,rows,noise=0.0,drop=False):
        x=g[np.ix_(rows,self.columns)].astype(np.float32)
        if noise:
            rng=np.random.default_rng(179203)
            for row in x:
                row[rng.random(len(row))<noise]=-1
        if drop:
            x[:,::5]=-1
        ll,distance,count=two_evidences(x,self.alpha)
        if self.model is None:
            probability=softmax(ll*32,axis=1)
        else:
            np.copyto(x,self.avg.astype(np.float32),where=x<0)
            z=(x-self.avg)/self.std
            model=self.candidate.model
            if model=="Ridge":
                z=z/np.sqrt(len(self.columns))
            if model=="SVM":
                a=self.model.decision_function(z)
                probability=softmax(a if a.ndim==2 else np.column_stack((-a,a)),axis=1)
            else:
                probability=self.model.predict_proba(z)
        prediction=probability.argmax(1)
        return (prediction,np.column_stack((distance[np.arange(len(x)),prediction],1-probability.max(1))),count/len(self.columns))
