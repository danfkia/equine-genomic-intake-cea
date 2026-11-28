"""Retrospective marker recovery prototype with a disjoint replicate check."""
import numpy as np


def old_fingerprints(gt, allele):
    usable = (gt >= 0).all(0)
    count = (gt == 1).sum(0)
    cols = np.flatnonzero(usable & (count >= 5) & (count <= len(gt)-5))
    bits = 1 << np.arange(len(gt), dtype=np.uint64)
    pattern = ((gt[:, cols] == 1) * bits[:, None]).sum(0)
    return pattern + (allele[cols].astype(np.uint64) << np.uint64(len(gt))), cols


def invariant_fingerprints(gt, allele, width):
    het = np.sum(gt == 1, axis=0)
    pick = np.flatnonzero((gt >= 0).all(0) & (het >= 2) & (het <= len(gt)-2))
    place = 3 ** np.arange(width, dtype=np.int64)
    patterns = place @ gt[:, pick].astype(np.int64)
    orientation_free = np.minimum(patterns, 3**width - 1 - patterns)
    return orientation_free * 3 + allele[pick], pick


def candidate_join(left, right, maximum):
    """Match small bins exactly and leave repetitive discovery signatures unresolved."""
    a,l = left
    b,r = right
    order = np.argsort(a,kind="stable")
    a,l = a[order],l[order]
    order = np.argsort(b,kind="stable")
    b,r = b[order],r[order]
    values, end_a, count_a = np.unique(a, return_index=True, return_counts=True)
    keys,end_b,count_b = np.unique(b, return_index=True, return_counts=True)
    _,ix,jx = np.intersect1d(values,keys,return_indices=True,assume_unique=True)
    merged = []
    # At most four pairings for a fingerprint under the recovery setting.
    for da in range(maximum):
        for db in range(maximum):
            good = ((count_a[ix] > da) & (count_a[ix] <= maximum)
                    & (count_b[jx] > db) & (count_b[jx] <= maximum))
            x = l[end_a[ix[good]] + da]
            y = r[end_b[jx[good]] + db]
            merged.append(np.column_stack([x,y]))
    return np.concatenate(merged, axis=0)


def agreements(left, right, i, j):
    a,b = left[:,i],right[:,j]
    joint = (a >= 0) & (b >= 0)
    n = joint.sum(0)
    forward = (joint & (a == b)).sum(0)
    reverse = (joint & (a == 2-b)).sum(0)
    return n, forward, reverse


def keep_concordant(left, right, pairs):
    i,j = pairs.T
    n,a,b = agreements(left,right,i,j)
    best = np.maximum(a,b)
    use = (n >= np.ceil(.72*len(left))) & (best >= .90*n)
    use &= (np.abs(a-b)>=3)
    return i[use],j[use],(b>a)[use], best[use]/n[use]


def dual_unique(i,j,score,ni,nj):
    """Require a mutually best candidate with a margin of one additional call."""
    best_left = np.full(ni,-np.inf)
    best_right = np.full(nj,-np.inf)
    np.maximum.at(best_left,i,score)
    np.maximum.at(best_right,j,score)
    top_left = score == best_left[i]
    top_right = score == best_right[j]
    count_left = np.bincount(i[top_left],minlength=ni)
    count_right = np.bincount(j[top_right],minlength=nj)
    second_left = np.full(ni,-np.inf)
    second_right = np.full(nj,-np.inf)
    np.maximum.at(second_left,i[~top_left],score[~top_left])
    np.maximum.at(second_right,j[~top_right],score[~top_right])
    return (top_left & top_right & (count_left[i]==1) & (count_right[j]==1)
            & (score - second_left[i] >= .025) & (score - second_right[j] >= .025))


def exhaustive_candidates(left, right, types_left, types_right):
    """Enumerate all allele-compatible pairs meeting the masked concordance rule."""
    all_pairs = []
    min_overlap = np.ceil(.72*len(left))
    for state in np.intersect1d(types_left, types_right):
        a = np.flatnonzero(types_left==state)
        b = np.flatnonzero(types_right==state)
        x = left[:,a]
        y = right[:,b]
        y0, y1, y2 = [(y==j).astype(np.float32) for j in range(3)]
        called_y = (y>=0).astype(np.float32)
        for start in range(0,len(a),384):
            sub = x[:,start:start+384]
            x0,x1,x2 = [(sub==j).astype(np.float32) for j in range(3)]
            shared_hets = x1.T @ y1
            forward = (x0.T @ y0) + (x2.T @ y2) + shared_hets
            reverse = (x0.T @ y2) + (x2.T @ y0) + shared_hets
            valid = (sub>=0).astype(np.float32).T @ called_y
            matched = ((valid>=min_overlap) & (np.maximum(forward,reverse)>=.90*valid)
                       & (np.abs(forward-reverse)>=3))
            i,j = np.where(matched)
            all_pairs.append(np.column_stack((a[start+i],b[j])))
    return np.concatenate(all_pairs,axis=0)


def recover(left, right, verify_left, verify_right, types_left, types_right, method, rng):
    if method == "single_fingerprint":
        pairs = candidate_join(old_fingerprints(left,types_left),
                               old_fingerprints(right,types_right),1)
    elif method == "exhaustive":
        pairs = exhaustive_candidates(left, right, types_left, types_right)
    else:
        packs = []
        width = 10
        for _ in range(20):
            sample = rng.choice(len(left),width,replace=False)
            packs.append(candidate_join(invariant_fingerprints(left[sample],types_left,width),
                                        invariant_fingerprints(right[sample],types_right,width),2))
        packed = np.concatenate(packs,axis=0)
        # Two matching subvectors make a candidate. Neither uses verification animals.
        codes = packed[:,0]*right.shape[1] + packed[:,1]
        keys,count = np.unique(codes, return_counts=True)
        keys = keys[count>=2]
        pairs = np.column_stack((keys//right.shape[1],keys%right.shape[1]))
    i,j,flip,score = keep_concordant(left,right,pairs)
    c = dual_unique(i,j,score,left.shape[1],right.shape[1])
    i,j,flip = i[c],j[c],flip[c]
    joint, same, reversed_ = agreements(verify_left,verify_right,i,j)
    agrees = np.where(flip,reversed_,same)
    approved = (joint >= max(10,int(np.ceil(.75*len(verify_left)))))
    approved &= agrees >= .985*joint
    return i[approved],j[approved],flip[approved],len(pairs)
