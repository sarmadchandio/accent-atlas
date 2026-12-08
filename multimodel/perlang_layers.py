"""Per-accent human-agreement r at every layer of one model.

Fills the gap left by run_full: emits paper_human_perlang_corr_{key}_L{n}.csv for all
layers using the exact computation of analysis_pipeline.run_full (cell 53) — HD row vs
MD row correlation per experiment accent — without the rest of the artifact set.

Usage: python perlang_layers.py whisper
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

from analysis_pipeline import (DATA, DISPLAY, _human_setup, align, l2,
                               load_layers, load_reference_corpus,
                               matched_sentence_populations)


def main(key):
    df = load_reference_corpus()
    stems, emb = load_layers(key)
    d, E = align(df, stems, emb)
    tr, exp_accents, aidx, HD = _human_setup(stems)
    n_exp = len(exp_accents)
    print(f"[{key}] {len(d)} recordings, {E.shape[1]} layers, {n_exp} experiment accents",
          flush=True)
    for layer in range(E.shape[1]):
        X = E[:, layer, :].astype(np.float64)
        mu = X.mean(axis=0, keepdims=True)
        Z = l2(X - mu)
        accents, within, between = matched_sentence_populations(d, Z)
        MD = np.zeros((n_exp, n_exp))
        for a in exp_accents:
            for b in exp_accents:
                if a != b:
                    MD[aidx[a], aidx[b]] = 1.0 - float(np.mean(between[a][b]))
        perlang = []
        for a in exp_accents:
            i = aidx[a]
            mask = ~np.isnan(HD[i])
            x, y = HD[i][mask], MD[i][mask]
            perlang.append(dict(accent=a, label=DISPLAY.get(a, a),
                                r_pearson=float(stats.pearsonr(x, y)[0]),
                                r_spearman=float(stats.spearmanr(x, y)[0]),
                                n_pairs=int(mask.sum())))
        out = pd.DataFrame(perlang).sort_values("r_pearson")
        out.to_csv(DATA / f"paper_human_perlang_corr_{key}_L{layer}.csv", index=False)
        print(f"  layer {layer:2d}: mean rho {out.r_spearman.mean():+.3f}  "
              f"inversions {(out.r_spearman < 0).sum()}/{n_exp}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "whisper")
