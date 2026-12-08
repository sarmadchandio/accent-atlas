"""Reusable port of final-analysis.ipynb, parameterized by embedding model + layer.

Modes
-----
--sweep          : per-layer centered matched-sentence gap -> appends to data/paper_layer_sweep.csv
--full --layer N : full artifact set with suffix _{key}: metrics, between matrix, gap
                   bootstrap, UMAP coords, human-experiment metrics, psychometric bins,
                   RSA (Mantel, noise ceiling, NMDS maps, per-accent corr, residual matrix)

The corpus is pinned to the exact recording set of the Whisper analysis (the emb pickles
after dedup/dropna/accent!=None/shared-sentence filtering), so every model is scored on
identical data. Embeddings come from data/multimodel/{key}_layers.npz (see
extract_embeddings.py).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
GRAPHS = DATA / "graphs"

SEED = 0

FAMILY = {
    "american": "English (native)",
    "german": "Germanic",
    "brportuguese": "Romance", "french": "Romance", "spanish": "Romance",
    "russian": "Slavic",
    "greek": "Hellenic",
    "hindi": "Indo-Aryan", "gujarati": "Indo-Aryan",
    "chcantonese": "Sinitic", "chmandarin": "Sinitic",
    "chsingaporan": "Sinitic", "chtaiwanese": "Sinitic",
    "japanese": "East Asian (Japonic/Koreanic)", "korean": "East Asian (Japonic/Koreanic)",
    "turkish": "Turkic",
    "hebrew": "Semitic",
    "vietnamese": "Southeast Asian", "indonesian": "Southeast Asian",
    "gishu": "Bantu", "runyankore": "Bantu",
}
DISPLAY = {
    "american": "American", "brportuguese": "Br. Portuguese",
    "chcantonese": "Chinese (Cantonese)", "chmandarin": "Chinese (Mandarin)",
    "chsingaporan": "Chinese (Singaporean)", "chtaiwanese": "Chinese (Taiwanese)",
    "french": "French", "german": "German", "gishu": "Gishu", "greek": "Greek",
    "gujarati": "Gujarati", "hebrew": "Hebrew", "hindi": "Hindi",
    "indonesian": "Indonesian", "japanese": "Japanese", "korean": "Korean",
    "runyankore": "Runyankore", "russian": "Russian", "spanish": "Spanish",
    "turkish": "Turkish", "vietnamese": "Vietnamese",
}


def l2(M):
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def load_reference_corpus():
    """The exact recording set of the Whisper analysis (cell 4 of the notebook),
    as a metadata frame keyed by filename stem."""
    df = pd.concat([pd.read_pickle(DATA / "emb_english_accents.pkl"),
                    pd.read_pickle(DATA / "emb_english_native.pkl")], ignore_index=True)
    df = df.drop_duplicates(subset=["path"]).dropna().reset_index(drop=True)
    df = df[df["accent"] != "None"].reset_index(drop=True)
    shared = set(df[df["accent"] == "russian"]["sentence"].unique())
    df = df[df["sentence"].isin(shared)].reset_index(drop=True)
    df["stem"] = (df["path"].str.replace("data/original-audios/", "", regex=False)
                            .str.replace(".wav", "", regex=False))
    return df[["stem", "accent", "speaker", "sentence", "path"]]


def load_layers(key):
    z = np.load(DATA / "multimodel" / f"{key}_layers.npz", allow_pickle=True)
    stems = [p[:-4] for p in z["paths"].tolist()]          # strip .wav
    return stems, z["emb"]                                  # [N, L, 768]


def align(df, stems, emb):
    """Row-align the reference corpus to the npz; returns (df, emb_sub [n, L, 768])."""
    idx = {s: i for i, s in enumerate(stems)}
    keep = df["stem"].map(idx.get).notna()
    d = df[keep].reset_index(drop=True)
    rows = d["stem"].map(idx).values.astype(int)
    return d, emb[rows]


def matched_sentence_populations(d, Z):
    """Cell 22: within/between cosine populations over matched sentences."""
    accents = sorted(d["accent"].unique())
    within_parts = {a: [] for a in accents}
    between_parts = {a: {b: [] for b in accents} for a in accents}
    zcol = list(Z)
    d = d.assign(_z=zcol)
    for _, g in d.groupby("sentence"):
        accs = g["accent"].values
        V = np.vstack(g["_z"].values)
        S = V @ V.T
        for i, a in enumerate(accents):
            ia = np.where(accs == a)[0]
            if ia.size == 0:
                continue
            for b in accents[i:]:
                ib = np.where(accs == b)[0]
                if ib.size == 0:
                    continue
                block = S[np.ix_(ia, ib)]
                if a == b:
                    v = block[np.triu_indices_from(block, 1)]
                    if v.size:
                        within_parts[a].append(v)
                else:
                    between_parts[a][b].append(block.ravel())
    within = {a: (np.concatenate(within_parts[a]) if within_parts[a] else np.array([]))
              for a in accents}
    between = {a: {} for a in accents}
    for i, a in enumerate(accents):
        for b in accents[i:]:
            v = np.concatenate(between_parts[a][b]) if between_parts[a][b] else np.array([])
            between[a][b] = v
            between[b][a] = v
    return accents, within, between


def gap_metric(within, between, accents):
    """Sweep metric: mean over reference accents of (within_mean - mean between_mean)."""
    have = [a for a in accents if within[a].size > 0]
    vals = []
    for a in have:
        w = within[a].mean()
        bs = [between[a][b].mean() for b in accents if b != a and between[a][b].size]
        vals.append(w - float(np.mean(bs)))
    return float(np.mean(vals))


def boot_means_vec(vals, nb, rng):
    if vals.size == 0:
        return np.full(nb, np.nan)
    n = vals.size
    idx = rng.integers(0, n, size=(nb, n))
    return vals[idx].mean(axis=1)



def _human_setup(stems):
    """Resolve the AXB trials against npz stems; return trial table + human distance grid.
    Layer-independent: embeddings enter later."""
    hd = pd.read_csv(DATA / "merged_discrimination.csv")
    hd["same_talker"] = hd["BaselineTalker"] == hd["MatchTalker"]
    pa = np.sort(hd[["BaselineVariety", "ComparisonVariety"]].values, axis=1)
    hd["pair"] = [f"{a}\u2013{b}" for a, b in pa]

    stem_row = {s: i for i, s in enumerate(stems)}
    by_spk = defaultdict(list)
    for s in stem_row:
        by_spk["_".join(s.split("_")[:2])].append(s)

    def _prefix_len(a, b):
        n = min(len(a), len(b))
        for i in range(n):
            if a[i] != b[i]:
                return i
        return n

    def resolve_stem(fname):
        s = fname[:-4]
        if s in stem_row:
            return stem_row[s]
        parts = s.split("_")
        spk_, sent = "_".join(parts[:2]), "_".join(parts[2:])
        best, best_len = None, 0
        for c in by_spk.get(spk_, []):
            plen = _prefix_len(c.split("_", 2)[2], sent)
            if plen > best_len:
                best, best_len = c, plen
        return stem_row[best] if best_len >= 8 else -1

    lookup = {f: resolve_stem(f)
              for c in ["AudfileBaseline", "AudfileLeft", "AudfileRight"]
              for f in hd[c].unique()}
    for c, r in [("AudfileBaseline", "row_baseline"), ("AudfileLeft", "row_left"),
                 ("AudfileRight", "row_right")]:
        hd[r] = hd[c].map(lookup)
    tr = hd[(hd[["row_baseline", "row_left", "row_right"]] >= 0).all(axis=1)].copy()

    exp_accents = sorted(set(hd.BaselineVariety))
    n_exp = len(exp_accents)
    aidx = {a: i for i, a in enumerate(exp_accents)}
    hdd = hd[~hd.same_talker]
    ACC = np.full((n_exp, n_exp), np.nan)
    for p_, g in hdd.groupby("pair"):
        a, b = p_.split("\u2013")
        i, j = aidx[a], aidx[b]
        ACC[i, j] = ACC[j, i] = g.Correct.mean()
    HD = 2 * ACC - 1
    return tr, exp_accents, aidx, HD


def _mantel_r(D1, D2, n_exp):
    iu = np.triu_indices(n_exp, 1)
    x, y = D1[iu], D2[iu]
    m = ~np.isnan(x)
    return float(stats.pearsonr(x[m], y[m])[0])


def run_sweep(key):
    df = load_reference_corpus()
    stems, emb = load_layers(key)
    d, E = align(df, stems, emb)
    tr, exp_accents, aidx, HD = _human_setup(stems)
    n_exp = len(exp_accents)
    print(f"[{key}] sweep on {len(d)} recordings, {E.shape[1]} layers, "
          f"{len(tr)} resolved AXB trials")
    rows = []
    for layer in range(E.shape[1]):
        X = E[:, layer, :].astype(np.float64)
        mu = X.mean(axis=0, keepdims=True)
        Z = l2(X - mu)
        accents, within, between = matched_sentence_populations(d, Z)
        g = gap_metric(within, between, accents)

        # per-layer human agreement: the model takes the AXB test at this layer
        Zs = l2(emb[:, layer, :].astype(np.float64) - mu)
        zb = Zs[tr["row_baseline"].values]
        cos_l = (zb * Zs[tr["row_left"].values]).sum(axis=1)
        cos_r = (zb * Zs[tr["row_right"].values]).sum(axis=1)
        correct = (np.where(cos_l > cos_r, "left", "right") == tr["MatchSide"]).values
        acc_diff = float(correct[~tr.same_talker.values].mean())

        # per-layer Mantel r (point estimate; permutation p only in the full run)
        MD = np.zeros((n_exp, n_exp))
        for a in exp_accents:
            for b in exp_accents:
                if a != b:
                    MD[aidx[a], aidx[b]] = 1.0 - float(np.mean(between[a][b]))
        mr = _mantel_r(HD, MD, n_exp)

        rows.append({"model": key, "layer": layer, "gap": g,
                     "acc_diff": acc_diff, "mantel_r": mr})
        print(f"  layer {layer:2d}: gap {g:+.4f}  acc(diff) {acc_diff:.3f}  "
              f"mantel {mr:+.3f}", flush=True)
    sweep_path = DATA / "paper_layer_sweep.csv"
    old = pd.read_csv(sweep_path) if sweep_path.exists() else pd.DataFrame()
    new = pd.concat([old[old.get("model") != key] if len(old) else old,
                     pd.DataFrame(rows)], ignore_index=True)
    new.to_csv(sweep_path, index=False)
    best = max(rows, key=lambda r: r["gap"])
    print(f"[{key}] best layer: {best['layer']} (gap {best['gap']:+.4f})")
    return best["layer"]


def run_full(key, layer, suffix=None):
    rng = np.random.default_rng(SEED)
    suf = suffix if suffix is not None else f"_{key}"
    df = load_reference_corpus()
    stems, emb = load_layers(key)
    d, E = align(df, stems, emb)
    X = E[:, layer, :].astype(np.float64)
    mu = X.mean(axis=0, keepdims=True)
    Z = l2(X - mu)
    Xr = l2(X)
    print(f"[{key}] full analysis: layer {layer}, {len(d)} recordings")

    # anisotropy demo numbers (cell 18)
    idx = rng.choice(len(d), size=min(1500, len(d)), replace=False)

    def mean_offdiag_cos(M):
        S = M @ M.T
        iu_ = np.triu_indices_from(S, 1)
        return S[iu_].mean()

    accents, within, between = matched_sentence_populations(d, Z)
    have = [a for a in accents if within[a].size > 0]

    # between matrix (cell 27)
    B = pd.DataFrame(index=accents, columns=accents, dtype=float)
    for a in accents:
        for b in accents:
            v = within[a] if a == b else between[a][b]
            B.loc[a, b] = v.mean() if v.size else np.nan
    B.to_pickle(DATA / f"paper_between_matrix{suf}.pkl")

    # gap bootstrap (cell 29), vectorized
    NB = 1000
    within_boot = {a: boot_means_vec(within[a], NB, rng) for a in have}
    rows = []
    for A in have:
        wb = within_boot[A]
        for Bo in accents:
            if Bo == A:
                continue
            gd = wb - boot_means_vec(between[A][Bo], NB, rng)
            lo, hi = np.percentile(gd, [2.5, 97.5])
            rows.append({"accent": A, "other": Bo,
                         "within_mean": float(within[A].mean()),
                         "between_mean": float(between[A][Bo].mean()),
                         "gap": float(gd.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                         "significant": bool(lo > 0 or hi < 0),
                         "other_is_singleton": bool(d[d.accent == Bo].speaker.nunique() < 2)})
    gaps = pd.DataFrame(rows)
    gaps.to_csv(DATA / f"paper_gap_table{suf}.csv", index=False)
    print(f"  gaps: {len(gaps)} pairs, {gaps.significant.sum()} significant")

    # UMAP exports (cells 37/40)
    import umap

    def umap_xy(mat, n, seed=42, **kw):
        return umap.UMAP(n_components=n, random_state=seed, **kw).fit_transform(mat)

    d2 = d.assign(family=d["accent"].map(FAMILY))
    clip_df = pd.DataFrame(umap_xy(Z, 3), columns=["x", "y", "z"])
    clip_df[["x2", "y2"]] = umap_xy(Z, 2)
    clip_df["accent"] = d2["accent"].values
    clip_df["family"] = d2["family"].values
    clip_df["sentence"] = d2["sentence"].values
    clip_df.to_csv(GRAPHS / f"paper_umap_clip{suf}.csv", index=False)

    sp = (pd.DataFrame({"accent": d2["accent"], "speaker": d2["speaker"], "z": list(Z)})
          .groupby(["accent", "speaker"])["z"].apply(lambda x: np.mean(np.vstack(x), axis=0)))
    P = l2(np.vstack(sp.values))
    spk_df = pd.DataFrame(umap_xy(P, 3), columns=["x", "y", "z"])
    spk_df[["x2", "y2"]] = umap_xy(P, 2)
    spk_df["accent"] = [a for a, _ in sp.index]
    spk_df["family"] = [FAMILY[a] for a, _ in sp.index]
    spk_df["speaker"] = [s for _, s in sp.index]
    spk_df.to_csv(GRAPHS / f"paper_umap_speaker{suf}.csv", index=False)

    acc_names = [a for a, _ in sp.index]
    proto = pd.DataFrame(P, index=acc_names).groupby(level=0).mean()
    A = l2(proto.values)
    acc_df = pd.DataFrame(umap_xy(A, 3, n_neighbors=8, min_dist=0.3), columns=["x", "y", "z"])
    acc_df[["x2", "y2"]] = umap_xy(A, 2, n_neighbors=8, min_dist=0.3)
    acc_df["accent"] = list(proto.index)
    acc_df["family"] = [FAMILY[a] for a in proto.index]
    acc_df["n_speakers"] = [int(d2[d2.accent == a].speaker.nunique()) for a in proto.index]
    acc_df.to_csv(GRAPHS / f"paper_umap_accent{suf}.csv", index=False)
    print("  UMAP coords saved")

    # ── human experiment (cells 42/44/48/50/51/53/54) ──────────────────────────────
    hd = pd.read_csv(DATA / "merged_discrimination.csv")
    hd["same_talker"] = hd["BaselineTalker"] == hd["MatchTalker"]

    # stimulus embeddings: ALL clips in the npz, centered with the SAME mu
    all_stems = stems
    Xall = emb[:, layer, :].astype(np.float64)
    Zs = l2(Xall - mu)
    stem_row = {s: i for i, s in enumerate(all_stems)}

    by_spk = defaultdict(list)
    for s in stem_row:
        by_spk["_".join(s.split("_")[:2])].append(s)

    def _prefix_len(a, b):
        n = min(len(a), len(b))
        for i in range(n):
            if a[i] != b[i]:
                return i
        return n

    def resolve_stem(fname):
        s = fname[:-4]
        if s in stem_row:
            return stem_row[s]
        parts = s.split("_")
        spk_, sent = "_".join(parts[:2]), "_".join(parts[2:])
        best, best_len = None, 0
        for c in by_spk.get(spk_, []):
            plen = _prefix_len(c.split("_", 2)[2], sent)
            if plen > best_len:
                best, best_len = c, plen
        return stem_row[best] if best_len >= 8 else -1

    lookup = {f: resolve_stem(f)
              for c in ["AudfileBaseline", "AudfileLeft", "AudfileRight"]
              for f in hd[c].unique()}
    hd["row_baseline"] = hd["AudfileBaseline"].map(lookup)
    hd["row_left"] = hd["AudfileLeft"].map(lookup)
    hd["row_right"] = hd["AudfileRight"].map(lookup)

    # pair-level accuracy vs between cosine (cell 44)
    pa = np.sort(hd[["BaselineVariety", "ComparisonVariety"]].values, axis=1)
    hd["pair"] = [f"{a}–{b}" for a, b in pa]
    pair_cos = {p: float(np.mean(between[p.split("–")[0]][p.split("–")[1]]))
                for p in hd["pair"].unique()}
    pairacc = (hd.groupby(["pair", "same_talker"])
                 .agg(accuracy=("Correct", "mean"), n=("Correct", "size")).reset_index())
    pairacc["between_cos"] = pairacc["pair"].map(pair_cos)
    pairacc.to_csv(DATA / f"paper_human_pairs{suf}.csv", index=False)

    pair_stats = {}
    for st_flag, k in [(False, "diff"), (True, "same")]:
        d_ = pairacc[pairacc.same_talker == st_flag]
        r, p_r = stats.pearsonr(d_.between_cos, d_.accuracy)
        rho, p_rho = stats.spearmanr(d_.between_cos, d_.accuracy)
        pair_stats[k] = dict(pearson_r=float(r), pearson_p=float(p_r),
                             spearman_rho=float(rho), spearman_p=float(p_rho),
                             n_pairs=int(len(d_)))

    # model answers the trials (cell 48)
    tr = hd[(hd[["row_baseline", "row_left", "row_right"]] >= 0).all(axis=1)].copy()
    zb, zl, zr = (Zs[tr[c].values] for c in ["row_baseline", "row_left", "row_right"])
    cos_l = (zb * zl).sum(axis=1)
    cos_r = (zb * zr).sum(axis=1)
    tr["model_correct"] = (np.where(cos_l > cos_r, "left", "right") == tr["MatchSide"])
    tr["margin"] = np.where(tr["MatchSide"] == "left", cos_l - cos_r, cos_r - cos_l)

    per_r = tr.groupby("ParticipantID").apply(
        lambda g: stats.pointbiserialr(g["Correct"], g["margin"])[0])
    wstat, wp = stats.wilcoxon(per_r)

    human_metrics = {
        "n_trials": int(len(hd)), "n_participants": int(hd.ParticipantID.nunique()),
        "n_trials_resolved": int(len(tr)),
        "acc_overall": float(hd.Correct.mean()),
        "acc_same_talker": float(hd[hd.same_talker].Correct.mean()),
        "acc_diff_talker": float(hd[~hd.same_talker].Correct.mean()),
        "model_acc_overall": float(tr.model_correct.mean()),
        "model_acc_same_talker": float(tr[tr.same_talker].model_correct.mean()),
        "model_acc_diff_talker": float(tr[~tr.same_talker].model_correct.mean()),
        "agreement": float((tr.Correct == tr.model_correct).mean()),
        "pair_stats": pair_stats,
        "participant_margin_r_mean": float(per_r.mean()),
        "participant_margin_r_positive": int((per_r > 0).sum()),
        "participant_wilcoxon_p": float(wp),
    }
    with open(DATA / f"paper_human_metrics{suf}.json", "w") as f:
        json.dump(human_metrics, f, indent=2)
    print(f"  model acc on human trials: {human_metrics['model_acc_overall']:.1%}")

    # psychometric bins (cell 48 tail, same shape as data/paper_psychometric_bins.csv)
    edges = np.unique(np.quantile(tr["margin"], np.linspace(0, 1, 9)))
    tr["mbin"] = pd.cut(tr["margin"], edges, include_lowest=True)
    prow = []
    for flag, lab in [(False, "different-talker"), (True, "same-talker")]:
        g = (tr[tr.same_talker == flag].groupby("mbin", observed=True)
             .agg(x=("margin", "mean"), acc=("Correct", "mean"), n=("Correct", "size"),
                  rt_s=("AbsoluteReactionTime", "median")))
        g["rt_s"] = g["rt_s"] / 1000
        g["se"] = np.sqrt(g["acc"] * (1 - g["acc"]) / g["n"])
        g["talker"] = lab
        prow.append(g.reset_index(drop=True))
    pd.concat(prow, ignore_index=True).to_csv(DATA / f"paper_psychometric_bins{suf}.csv",
                                              index=False)

    # RSA: confusion grid, ceiling, Mantel (cell 50)
    exp_accents = sorted(set(hd.BaselineVariety))
    n_exp = len(exp_accents)
    aidx = {a: i for i, a in enumerate(exp_accents)}
    hdd = hd[~hd.same_talker]
    ACC = np.full((n_exp, n_exp), np.nan)
    NTR = np.zeros((n_exp, n_exp), int)
    for p_, g in hdd.groupby("pair"):
        a, b = p_.split("–")
        i, j = aidx[a], aidx[b]
        ACC[i, j] = ACC[j, i] = g.Correct.mean()
        NTR[i, j] = NTR[j, i] = len(g)
    iu = np.triu_indices(n_exp, 1)
    obs = ~np.isnan(ACC[iu])
    HD = 2 * ACC - 1
    MD = np.zeros((n_exp, n_exp))
    for a in exp_accents:
        for b in exp_accents:
            if a != b:
                MD[aidx[a], aidx[b]] = 1.0 - float(np.mean(between[a][b]))

    def split_half(n_splits=200, seed=1):
        rng_ = np.random.default_rng(seed)
        parts = hdd.ParticipantID.unique()
        rs = []
        for _ in range(n_splits):
            h = rng_.permutation(parts)
            g1 = hdd[hdd.ParticipantID.isin(h[:len(h) // 2])].groupby("pair").Correct.mean()
            g2 = hdd[hdd.ParticipantID.isin(h[len(h) // 2:])].groupby("pair").Correct.mean()
            both = g1.index.intersection(g2.index)
            rs.append(stats.pearsonr(g1[both], g2[both])[0])
        return np.array(rs)

    sh = split_half()
    ceiling_half = float(sh.mean())
    ceiling_full = 2 * ceiling_half / (1 + ceiling_half)

    def mantel(D1, D2, n_perm=10000, seed=2):
        x, y = D1[iu], D2[iu]
        m = ~np.isnan(x)
        r_obs = float(stats.pearsonr(x[m], y[m])[0])
        rho_obs = float(stats.spearmanr(x[m], y[m])[0])
        rng_ = np.random.default_rng(seed)
        hits = 0
        for _ in range(n_perm):
            p_ = rng_.permutation(n_exp)
            xp = D1[np.ix_(p_, p_)][iu]
            mm = ~np.isnan(xp)
            if stats.pearsonr(xp[mm], y[mm])[0] >= r_obs:
                hits += 1
        return r_obs, rho_obs, (hits + 1) / (n_perm + 1)

    r_m, rho_m, p_m = mantel(HD, MD)
    print(f"  Mantel r = {r_m:+.3f} (p = {p_m:.4f}), ceiling {ceiling_full:.2f}")

    # NMDS maps (cell 51)
    from sklearn.isotonic import IsotonicRegression
    from scipy.spatial import procrustes
    from scipy.spatial.distance import pdist, squareform

    def nmds_weighted(delta, W, n_dim=2, n_init=16, n_iter=400, seed=3):
        rng_ = np.random.default_rng(seed)
        n = delta.shape[0]
        iu_ = np.triu_indices(n, 1)
        w = W[iu_].astype(float)
        dl = np.where(np.isnan(delta[iu_]), 0.0, delta[iu_])
        w[np.isnan(delta[iu_])] = 0.0
        mobs = w > 0
        V = np.diag(W.sum(1)) - W
        Vp = np.linalg.pinv(V)
        best_X, best_s = None, np.inf
        for _ in range(n_init):
            Xc = rng_.normal(size=(n, n_dim))
            for _it in range(n_iter):
                dd = pdist(Xc)
                iso = IsotonicRegression(increasing=True)
                dhat = np.zeros_like(dd)
                dhat[mobs] = iso.fit_transform(dl[mobs], dd[mobs], sample_weight=w[mobs])
                Dm, Hm = squareform(dd), squareform(dhat)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(Dm > 0, Hm / Dm, 0.0)
                Bm = -W * ratio
                np.fill_diagonal(Bm, 0.0)
                np.fill_diagonal(Bm, -Bm.sum(1))
                Xn = Vp @ Bm @ Xc
                if np.linalg.norm(Xn - Xc) < 1e-9:
                    Xc = Xn
                    break
                Xc = Xn
            dd = pdist(Xc)
            dhat = np.zeros_like(dd)
            dhat[mobs] = IsotonicRegression(increasing=True).fit_transform(
                dl[mobs], dd[mobs], sample_weight=w[mobs])
            s = np.sqrt((w[mobs] * (dd[mobs] - dhat[mobs]) ** 2).sum()
                        / (w[mobs] * dd[mobs] ** 2).sum())
            if s < best_s:
                best_X, best_s = Xc, s
        return best_X, best_s

    Wh = (NTR > 0).astype(float)
    np.fill_diagonal(Wh, 0)
    Xh, stress_h = nmds_weighted(np.clip(HD, 0, None), Wh)
    Wm = np.ones_like(MD)
    np.fill_diagonal(Wm, 0)
    Xm, stress_m = nmds_weighted(MD, Wm)
    Xm_al, Xh_al, disparity = procrustes(Xm, Xh)
    proc_r = float(np.sqrt(1 - disparity))

    pd.DataFrame({
        "accent": exp_accents,
        "family": [FAMILY[a] for a in exp_accents],
        "model_x": Xm_al[:, 0], "model_y": Xm_al[:, 1],
        "human_x": Xh_al[:, 0], "human_y": Xh_al[:, 1],
    }).to_csv(GRAPHS / f"paper_human_model_maps{suf}.csv", index=False)

    rsa = {
        "n_pairs_observed": int(obs.sum()), "n_pairs_total": int(len(obs)),
        "trials_per_pair_mean": float(NTR[iu][obs].mean()),
        "mantel_pearson_r": float(r_m), "mantel_spearman_rho": float(rho_m),
        "mantel_p": float(p_m),
        "ceiling_split_half": float(ceiling_half), "ceiling_split_half_sd": float(sh.std()),
        "ceiling_spearman_brown": float(ceiling_full),
        "model_vs_ceiling": float(r_m / ceiling_full),
        "stress_human": float(stress_h), "stress_model": float(stress_m),
        "procrustes_disparity": float(disparity), "procrustes_r": proc_r,
    }
    with open(DATA / f"paper_human_rsa{suf}.json", "w") as f:
        json.dump(rsa, f, indent=2)

    # per-accent correlation (cell 53)
    perlang = []
    for a in exp_accents:
        i = aidx[a]
        mask = ~np.isnan(HD[i])
        x, y = HD[i][mask], MD[i][mask]
        perlang.append(dict(accent=a, label=DISPLAY.get(a, a),
                            r_pearson=float(stats.pearsonr(x, y)[0]),
                            r_spearman=float(stats.spearmanr(x, y)[0]),
                            n_pairs=int(mask.sum())))
    pd.DataFrame(perlang).sort_values("r_pearson").to_csv(
        DATA / f"paper_human_perlang_corr{suf}.csv", index=False)

    # residual matrix (cell 54)
    _iu = np.triu_indices(n_exp, 1)
    _valid = ~np.isnan(HD[_iu])
    _hv, _mv = HD[_iu][_valid], MD[_iu][_valid]
    _hz = (_hv - _hv.mean()) / _hv.std()
    _mz = (_mv - _mv.mean()) / _mv.std()
    RES = np.full((n_exp, n_exp), np.nan)
    _vi = -1
    for _k, (i, j) in enumerate(zip(*_iu)):
        if _valid[_k]:
            _vi += 1
            RES[i, j] = RES[j, i] = _hz[_vi] - _mz[_vi]
    pd.DataFrame([dict(a=exp_accents[i], b=exp_accents[j],
                       a_label=DISPLAY.get(exp_accents[i], exp_accents[i]),
                       b_label=DISPLAY.get(exp_accents[j], exp_accents[j]),
                       human_dist=HD[i, j], model_dist=MD[i, j],
                       n_trials=int(NTR[i, j]), resid=RES[i, j])
                  for i in range(n_exp) for j in range(n_exp)]).to_csv(
        DATA / f"paper_human_rsa_matrix{suf}.csv", index=False)

    # headline metrics (cell 56)
    metrics = {
        "n_recordings": int(len(d)),
        "n_accents": int(d.accent.nunique()),
        "n_speakers": int(d.speaker.nunique()),
        "n_sentences": int(d.sentence.nunique()),
        "accents_with_within": have,
        "mean_cos_raw": float(mean_offdiag_cos(Xr[idx])),
        "mean_cos_centered": float(mean_offdiag_cos(Z[idx])),
        "duration_eta_sentence": json.loads((DATA / "paper_metrics.json").read_text())["duration_eta_sentence"],
        "duration_eta_accent": json.loads((DATA / "paper_metrics.json").read_text())["duration_eta_accent"],
        "n_pairs": int(len(gaps)),
        "n_significant": int(gaps.significant.sum()),
        "layer": int(layer),
    }
    with open(DATA / f"paper_metrics{suf}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{key}] full artifact set written with suffix {suf}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key", choices=["w2v2", "hubert", "whisper"])
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--suffix", type=str, default=None)
    args = ap.parse_args()
    if args.sweep:
        best = run_sweep(args.key)
        if args.full and args.layer is None:
            args.layer = best
    if args.full:
        assert args.layer is not None, "--layer required (or run with --sweep)"
        run_full(args.key, args.layer, args.suffix)
