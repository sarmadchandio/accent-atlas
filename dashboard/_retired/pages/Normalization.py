"""
Dashboard page: "Normalization" — the committed centering fix.

WHAT THIS PAGE SHOWS
--------------------
A sample-based illustration of what CENTERING (center -> L2) does to the Whisper
embeddings before cosine similarity: an accent heatmap, a within/between cosine
histogram, and interactive 3-D UMAP scatters (per-clip and per-speaker). It explains
why raw cosine is unusable (anisotropy) and how centering fixes it.

The figures + metrics are pre-generated artifacts under `data/graphs/` (the canonical
analysis now lives in `final-analysis.ipynb`); this page only loads the PNGs and the
metrics JSON. Everything here is computed on a SAMPLE of the corpus (12 accents, 40 clips
each); the transform itself is fit on the full corpus. See ANISOTROPY_FINDINGS.md for the
underlying study.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Normalization — Centering", layout="wide")
st.title("Fixing anisotropy: centering the embeddings")

GRAPHS = Path("../data/graphs")

# --- load the pre-generated metrics (within/between gap) under data/graphs/ ---------
try:
    metrics = json.loads((GRAPHS / "norm_metrics.json").read_text())
except FileNotFoundError:
    st.error("Missing `data/graphs/norm_metrics.json` — regenerate the centering figures "
             "from final-analysis.ipynb.")
    st.stop()

pt = metrics["per_transform"]

# --- intro: why this page exists ---------------------------------------------------
st.markdown(f"""
Mean-pooled Whisper embeddings are **anisotropic**: nearly every vector points in the
same direction, so the cosine similarity between *any* two clips is ~0.98 and real
accent differences are invisible. The committed fix is **centering**: subtract the
global mean embedding before cosine. That single step removes the dominant common
direction while leaving the model's natural variance structure untouched, so the
cosines stay human-readable (*similar → high*).

This page shows, on a sample of **{metrics['sample_clips']} clips across
{len(metrics['accents'])} accents**, what centering does — through three views:

- **Accent heatmap** — cosine similarity between the average embedding of each accent.
- **Within vs between histogram** — distribution of pairwise cosines for *same-accent*
  pairs (pink) vs *different-accent* pairs (blue). The more these separate, the more
  the metric "sees" accent.
- **UMAP 3-D scatters** — *interactive* 3-D maps coloured by accent (drag to rotate,
  scroll to zoom); tighter same-colour groupings = more accent structure. Two views:
  **per-clip** (one point per recording) and **per-speaker** (each speaker averaged into
  a single blob over all their sentences).

After centering, the within-accent (pink) pairs sit clearly to the **right** of
between-accent (blue) — mean within-accent cosine **{pt['centered']['within']:+.3f}** vs
between **{pt['centered']['between']:+.3f}** (gap **{pt['centered']['gap']:+.3f}**),
versus a gap of essentially zero on the raw embeddings.
""")

st.divider()


@st.cache_data(show_spinner=False)
def _umap_coords(name, kind):
    """Load pre-generated 3-D UMAP coordinates from data/graphs/.

    kind="clip"    -> one point per recording (file norm_{name}_umap3d.csv)
    kind="speaker" -> one point per speaker, averaged (norm_{name}_umap3d_speaker.csv)
    """
    suffix = "_speaker" if kind == "speaker" else ""
    return pd.read_csv(GRAPHS / f"norm_{name}_umap3d{suffix}.csv")


def _style(fig):
    """Common styling: small markers, blank axis titles, tight margins."""
    fig.update_traces(marker=dict(size=4, opacity=0.85))
    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        legend_title_text="accent",
        scene=dict(xaxis_title="", yaxis_title="", zaxis_title=""),
    )
    return fig


def umap3d_clip_fig(name):
    """Per-clip scatter: hover shows accent + sentence number (x/y/z hidden)."""
    d = _umap_coords(name, "clip")
    fig = px.scatter_3d(
        d, x="x", y="y", z="z", color="accent", height=620,
        hover_data={"x": False, "y": False, "z": False, "sentence_num": True},
        labels={"sentence_num": "sentence #"},
    )
    return _style(fig)


def umap3d_speaker_fig(name):
    """Per-speaker scatter: each speaker is one blob (all their sentences averaged).
    Hover shows speaker + accent + how many sentences were averaged (x/y/z hidden)."""
    d = _umap_coords(name, "speaker")
    fig = px.scatter_3d(
        d, x="x", y="y", z="z", color="accent", height=620,
        hover_data={"x": False, "y": False, "z": False, "speaker": True, "n_sentences": True},
        labels={"n_sentences": "# sentences"},
    )
    return _style(fig)


def show_case(name, heading, what_it_does, how_to_read):
    """Render one transform's section: explanation, the two static figures, and the
    full-width interactive 3-D UMAP."""
    st.header(heading)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**What the transform does**")
        st.markdown(what_it_does)
    with c2:
        st.markdown("**How to read the figures**")
        st.markdown(how_to_read)
    a, b = st.columns(2)
    with a:
        st.image(str(GRAPHS / f"norm_{name}_heatmap.png"), caption="Accent × accent cosine")
    with b:
        st.image(str(GRAPHS / f"norm_{name}_hist.png"), caption="Within vs between cosine")
    st.markdown("**Per-clip 3-D UMAP** — one point per recording (hover: accent + sentence #)")
    st.caption("Drag to rotate, scroll to zoom, click a legend entry to toggle that accent")
    st.plotly_chart(umap3d_clip_fig(name), use_container_width=True, key=f"umap3d_clip_{name}")

    st.markdown("**Per-speaker 3-D UMAP** — each speaker averaged into a single blob "
                "(all their sentences); hover: speaker + accent")
    st.plotly_chart(umap3d_speaker_fig(name), use_container_width=True, key=f"umap3d_spk_{name}")
    st.divider()


# --- CENTERED (the committed transform) --------------------------------------------
show_case(
    "centered",
    "Centered (center → L2)",
    """
We subtract the **global mean embedding** before cosine. That single step removes the
dominant common direction — the thing that was washing everything out — while leaving
the model's natural variance structure untouched.
""",
    f"""
The histogram **recenters on 0** and spreads across roughly [−0.8, 1]; the within-accent
(pink) mass now sits clearly to the **right** of between-accent (blue)
(gap = {pt['centered']['gap']:+.3f}). The heatmap shows real warm/cool structure, and
accents group in the UMAP. Because variance is untouched, genuinely-similar pairs still
read **high** (up near 0.9), so the numbers stay intuitive — though about half of all
pairs are now **negative**, which takes getting used to.
""",
)

# --- takeaway ----------------------------------------------------------------------
st.header("Takeaway")
st.markdown("""
- **Raw** Whisper cosine is unusable for comparison — anisotropy hides the accents
  (every pair ~0.98).
- **Centering** (subtract the global mean, then L2-normalize) is the committed fix: it
  removes the common direction, opens up a real within- vs between-accent gap, and keeps
  the familiar *similar → high* behaviour so the scores stay human-readable.

For end users, prefer showing *position in a distribution* (e.g. outside the 95% CI)
rather than the bare cosine.
""")
