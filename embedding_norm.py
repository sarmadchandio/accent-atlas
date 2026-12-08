"""
embedding_norm.py
=================

A small, reusable transform that fixes the **anisotropy** problem in pooled Whisper
embeddings before they are compared with cosine similarity. This is the single most
important methodological fix in the accent-similarity pipeline — see
ANISOTROPY_FINDINGS.md for the full evidence and citations.

THE PROBLEM (why this file exists)
----------------------------------
Mean-pooled Whisper encoder embeddings are "anisotropic": all the vectors point in
roughly the same direction (a shared common component is ~99% of each vector's
length). As a result, the cosine similarity between *any* two clips — same accent or
not — is ~0.98-1.0, and real accent differences are squeezed into the last decimal.
Raw cosine on these embeddings can barely separate same-accent from different-accent
pairs (within-vs-between gap ~0.005 on our data).

THE FIX (what this file does) — center -> L2
--------------------------------------------
A two-step transform, applied in order:

  1. mean-centering : subtract the global mean vector, removing the dominant shared
                      "common direction" that is washing out the differences.
  2. L2-normalize   : scale each vector to unit length, which is what makes the
                      subsequent dot-product == cosine similarity.

This is the committed transform for the whole pipeline. It is deliberately center-only
(NOT whitening): centering removes the anisotropic common direction while leaving the
model's natural variance structure untouched, so the resulting cosines stay
human-readable ("similar -> high"). PCA-whitening was evaluated and dropped — it gave
marginally better machine separation at the cost of compressed, dataset-relative
numbers that are hard to read at face value.

IMPORTANT — fit on training data only
-------------------------------------
`fit()` estimates the global mean from data. This is UNSUPERVISED (it never looks at
accent labels), so fitting on the whole corpus is not label leakage and is fine for
descriptive similarity heatmaps. If you ever build a *predictive* evaluation, still fit
on the train split and apply to the test split to keep the estimate honest.

Usage
-----
    from embedding_norm import EmbeddingNormalizer
    norm = EmbeddingNormalizer().fit(X_train)   # X: (n_clips, 768)
    Z = norm.transform(X)                        # (n_clips, 768), unit-norm rows
    norm.save("data/embedding_normalizer.pkl")
    norm = EmbeddingNormalizer.load("data/embedding_normalizer.pkl")
"""
import pickle

import numpy as np


class EmbeddingNormalizer:
    """Center -> L2-normalize, for cosine-based comparison of Whisper embeddings.

    Parameters
    ----------
    method : {"center"}
        Kept for call-site/back-compat; the only supported transform is center -> L2.
    """

    def __init__(self, method="center"):
        assert method == "center", "only method='center' is supported (whitening was removed)"
        self.method = method

    def fit(self, X):
        """Estimate the transform parameters from a set of embeddings.

        Stores the global mean (`mean_`) — the dominant common direction we subtract.
        """
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        return self

    def transform(self, X):
        """Apply the fitted transform: center -> L2-normalize.

        Returns rows of unit L2 norm, so a dot product between two outputs is their
        cosine similarity.
        """
        X = np.asarray(X, dtype=np.float64)
        Z = X - self.mean_                               # 1. remove common component
        # 2. L2-normalize (epsilon guards against a zero vector)
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)

    def fit_transform(self, X):
        """Convenience: fit on X then transform X."""
        return self.fit(X).transform(X)

    def save(self, path):
        """Pickle the fitted normalizer (the global mean) to `path`."""
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        """Load a previously saved normalizer. Requires this module to be importable."""
        with open(path, "rb") as f:
            return pickle.load(f)
