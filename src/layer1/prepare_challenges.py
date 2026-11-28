"""Custodian stage. Construct blinded PLINK files and keep scoring keys separately.

The provenance hashes and all output counters are aggregate. Temporary BED files,
gold rows and predicted links contain study genotypes or row indices and belong
in the private work directory.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from panel_io import write_panel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sources/v2/code/vendor/core"))
from sources import decode_bed, read_bim, read_map, sample_table

PREFIX = {"ABC": "ABC/ABC_dataset", "Mousavi": "Mousavi/Mousavi2023",
          "Sadeghi": "Sadeghi/IR.paper.heredity", "Petersen": "Petersen/Peterson2013_02",
          "BazvandExotic": "Bazvand/Bazvand-2024_Exotic"}
PAIRS = [("ABC", "Mousavi"), ("ABC", "Sadeghi"), ("BazvandExotic", "Petersen")]
# Each case has a fixed animal-role split. Only the columns and perturbations vary.
SETTINGS = [(10000, "primary", seed) for seed in range(3)] + [
    (4000, "primary", 0), (16000, "primary", 0), (20000, "primary", 0),
    (10000, "observed", 0), (10000, "severe", 0), (10000, "batch", 0),
    (10000, "bad_anchors", 0), (10000, "overlap50", 0)]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_snp_source(data, name):
    prefix = data / PREFIX[name]
    if name != "BazvandExotic":
        bim, m = read_bim(prefix, name)
        n = len(sample_table(prefix, ".fam"))
        calls, _ = decode_bed(prefix, bim, np.arange(n), n, m)
        keys = bim.key.to_numpy()
        suffixes = (".bed", ".bim", ".fam")
    else:
        # Infer the alleles of each PED locus directly from the two observed bases.
        bim, m = read_map(prefix)
        ix = bim.column.to_numpy()
        trans = np.zeros(256, dtype=np.uint8)
        for i, base in enumerate("ACGT", 1):
            for char in (base, base.lower(), str(i)):
                trans[ord(char)] = i
        rows = []
        with prefix.with_suffix(".ped").open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                alleles = np.frombuffer(line.split(None, 6)[6], dtype=np.uint8)
                alleles = trans[alleles[alleles > 32]]
                if len(alleles) != 2*m:
                    raise ValueError("PED/MAP column count mismatch")
                rows.append(alleles.reshape(m, 2)[ix])
        alleles = np.stack(rows)
        states = np.stack([(alleles == i).any(axis=(0, 2)) for i in range(1, 5)])
        # Strand-complement A/C or A/G to T/G or T/C where A is absent.
        good = (states.sum(0) == 2) & ~(states[0] & states[3]) & ~(states[1] & states[2])
        alleles = alleles[:, good, :]
        a_present = states[0, good]
        canonical = np.where((alleles != 0) & ~a_present[None, :, None], 5-alleles, alleles)
        alt_g = (canonical == 3).any(axis=(0, 2))
        alt = np.where(alt_g, 3, 2)
        calls = np.where((alleles > 0).all(2), (canonical == alt[None, :, None]).sum(2), -1).astype(np.int8)
        keys = bim.coordinate.to_numpy()[good]*2 + alt_g.astype(np.int64)
        suffixes = (".ped", ".map")
    order = np.argsort(keys)
    if len(np.unique(keys)) != len(keys):
        raise ValueError("Source marker keys must be unique")
    hashes = {PREFIX[name]+ext: sha(prefix.with_suffix(prefix.suffix+ext)) for ext in suffixes}
    return calls[:, order], keys[order], hashes


def screen(left, right, shared_a, shared_b):
    """Return row pairs, screen-negative queries, and independent gold-screen loci."""
    rng = np.random.default_rng(1908)
    chosen = rng.permutation(len(shared_a))[:2048]
    if len(chosen) < 2048:
        raise ValueError("Two 1024-SNP identity screens are required")
    nearest, passed, negative = [], [], []
    for block in np.array_split(chosen, 2):
        a, b = left[:, shared_a[block]], right[:, shared_b[block]]
        called_a, called_b = (a >= 0).astype("f4"), (b >= 0).astype("f4")
        het_a, het_b = (a == 1).astype("f4"), (b == 1).astype("f4")
        counts = called_a @ called_b.T
        wrong = het_a @ called_b.T + called_a @ het_b.T - 2 * (het_a @ het_b.T)
        distance = np.where(counts >= 400, wrong / np.maximum(counts, 1), np.inf)
        idx = distance.argmin(axis=0)
        best = distance[idx, np.arange(len(b))]
        second = np.partition(distance, 1, axis=0)[1]
        nearest.append(idx)
        passed.append((best <= .025) & (second >= .15))
        # All reference rows must be assessable before labeling a query negative.
        negative.append((counts.min(axis=0) >= 400) & (best >= .15))
    query = np.flatnonzero(passed[0] & passed[1] & (nearest[0] == nearest[1]))
    reference = nearest[0][query]
    _, inv, counts = np.unique(reference, return_inverse=True, return_counts=True)
    unique = counts[inv] == 1
    return reference[unique], query[unique], negative[0] & negative[1], chosen


def choose_columns(left, right, n, nshared, rng):
    common = np.intersect1d(left, right)
    if len(common) < nshared or min(len(left), len(right)) < n or len(np.union1d(left, right)) < 2*n-nshared:
        return None
    both = rng.choice(common, nshared, replace=False)
    needed = n-nshared
    # Prefer array-specific extras to make the design feasible at high budgets.
    left_only = np.setdiff1d(left, right)
    extra = rng.choice(left_only, min(needed, len(left_only)), replace=False)
    if len(extra) < needed:
        extra = np.r_[extra, rng.choice(np.setdiff1d(common, both), needed-len(extra), replace=False)]
    left_keys = rng.permutation(np.r_[both, extra])
    right_keys = rng.permutation(np.r_[both, rng.choice(np.setdiff1d(right, left_keys), needed, replace=False)])
    assert len(np.intersect1d(left_keys, right_keys)) == nshared
    return left_keys, right_keys


def perturb(calls, condition, rng):
    if condition == "observed":
        return
    missing, error = (.20, .02) if condition == "severe" else (.10, .01)
    if condition == "batch":
        # Equal overall expectation of missingness with a rectangular batch failure.
        rows = rng.permutation(calls.shape[0])[:int(.4*calls.shape[0])]
        cols = rng.permutation(calls.shape[1])[:int(.25*calls.shape[1])]
        calls[np.ix_(rows, cols)] = -1
    else:
        calls[rng.random(calls.shape) < missing] = -1
    wrong = (calls >= 0) & (rng.random(calls.shape) < error)
    calls[wrong] = (calls[wrong] + rng.integers(1, 3, int(wrong.sum()), dtype=np.int8)) % 3


def build_pair(data, work, left_name, right_name, manifest):
    x, kx, hash_a = load_snp_source(data, left_name)
    y, ky, hash_b = load_snp_source(data, right_name)
    locked = manifest["input_hashes"]
    for filename, digest in (hash_a | hash_b).items():
        if locked[filename] != digest:
            raise ValueError(f"Source bytes differ from the Windows input manifest: {filename}")
    shared, ia, ib = np.intersect1d(kx, ky, return_indices=True)
    aa, bb, screen_neg, chosen = screen(x, y, ia, ib)
    if len(aa) <= 45:
        raise ValueError(f"Insufficient genotype-supported bridges for {left_name}/{right_name}")
    gold_keys = shared[chosen]
    eligible_a = np.setdiff1d(kx[(x >= 0).mean(0) >= .98], gold_keys)
    eligible_b = np.setdiff1d(ky[(y >= 0).mean(0) >= .98], gold_keys)
    split_rng = np.random.default_rng(314159)
    perm = split_rng.permutation(len(aa))
    aa, bb = aa[perm], bb[perm]
    held = len(aa)-45
    omitted = int(round(.30*held))
    absent = aa[45:45+omitted]
    ref_order = split_rng.permutation(np.setdiff1d(np.arange(len(x)), absent))
    query_order = split_rng.permutation(len(y))
    l_index = np.full(len(x), -1, dtype=int)
    l_index[ref_order] = np.arange(len(ref_order))
    r_index = np.argsort(query_order)
    anchor_rows = np.c_[l_index[aa[:45]], r_index[bb[:45]]]
    group = np.where(screen_neg, "screen_negative", "indeterminate").astype("U22")
    group[bb[:45]] = "anchor"
    group[bb[45:45+omitted]] = "omitted"
    group[bb[45+omitted:]] = "represented"
    mate = np.full(len(y), -1, dtype=int)
    mate[bb] = l_index[aa]
    pair = left_name + "_" + right_name
    cases = []
    for size, condition, seed in SETTINGS:
        name = f"{pair}_{size}_{condition}_{seed}"
        entry = dict(case=name, pair=pair, size=size, condition=condition, seed=seed)
        rng = np.random.default_rng(17033 + 31*size + seed)
        nshared = round((.5 if condition == "overlap50" else .95)*size)
        columns = choose_columns(eligible_a, eligible_b, size, nshared, rng)
        if columns is None:
            cases.append(dict(entry, status="insufficient eligible loci"))
            continue
        lk, rk = columns
        assert not np.intersect1d(np.union1d(lk, rk), gold_keys).size
        a = x[np.ix_(ref_order, np.searchsorted(kx, lk))]
        b = y[np.ix_(query_order, np.searchsorted(ky, rk))]
        reverse = rng.random(size) < .5
        b = np.where((b >= 0) & reverse, 2-b, b).astype(np.int8)
        perturb(b, condition, rng)
        folder = work / "blinded" / name
        folder.mkdir(parents=True, exist_ok=True)
        write_panel(folder/"left", a, lk//2)
        write_panel(folder/"query", b)
        anchor = anchor_rows.copy()
        if condition == "bad_anchors":
            anchor[:3, 1] = np.roll(anchor[:3, 1], 1)
        np.savetxt(folder/"anchors.tsv", anchor, delimiter="\t", fmt="%d",
                   header="left_row\tquery_row", comments="")
        np.savez(work/"gold"/(name+".npz"), left_keys=lk, query_keys=rk, reverse=reverse,
                 group=group[query_order], mate=mate[query_order], seed=seed)
        challenge_hash = hashlib.sha256("".join(sha(f) for f in sorted(folder.iterdir())).encode()).hexdigest()
        cases.append(dict(entry, status="ready", input_sha256=challenge_hash,
                          shared=nshared, nref=len(a), nquery=len(b)))
    return dict(pair=pair, left_rows=len(x), right_rows=len(y), eligible_left=len(eligible_a),
                eligible_right=len(eligible_b), shared_eligible=len(np.intersect1d(eligible_a, eligible_b)),
                bridges=len(aa), represented=held-omitted, omitted=omitted,
                screen_negative=int((group == "screen_negative").sum()),
                indeterminate=int((group == "indeterminate").sum()), source_hashes=hash_a | hash_b), cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work/"gold").mkdir(exist_ok=True)
    source_manifest = json.loads((ROOT/"inputs/Study_Manifest.json").read_text())["core_recipe"]
    pairs, cases = [], []
    for left, right in PAIRS:
        report, rows = build_pair(args.data, args.work, left, right, source_manifest)
        print(report["pair"], report["bridges"], report["eligible_left"], report["shared_eligible"], flush=True)
        pairs.append(report)
        cases.extend(rows)
    (args.work/"design.json").write_text(json.dumps(dict(pairs=pairs, cases=cases), indent=2))


if __name__ == "__main__":
    main()
