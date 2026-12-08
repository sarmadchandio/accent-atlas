"""
Dashboard page: "Paper Analysis" — the canonical matched-sentence + gap analysis.

WHAT THIS PAGE SHOWS
--------------------
The exact analysis written up in METHODS.md and computed in `final-analysis.ipynb`:
full-pool embeddings -> centering -> MATCHED-SENTENCE within/across distributions ->
the within-minus-between GAP bootstrap. It is intentionally separate from the older
"Our Dataset" page (which still uses speaker-averaged similarities and the clip-pooled
bootstrap).

This page only LOADS the artifacts produced by `final-analysis.ipynb`:
  data/paper_metrics.json
  data/paper_gap_table.csv
  data/paper_between_matrix.pkl
  data/graphs/paper_*.png
  data/graphs/paper_umap_{clip,speaker}.csv
Run the notebook first if any are missing.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


DATA = Path("../data")
GRAPHS = DATA / "graphs"

from utils import play_audio
from views import theme as T

# distinct 24-colour qualitative palette (enough for 21 accents and 12 families)
PALETTE = px.colors.qualitative.Dark24

# pretty accent labels (raw code -> display name)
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


@st.cache_data(show_spinner=False)
def _umap(name, suf=""):
    return pd.read_csv(GRAPHS / f"paper_umap_{name}{suf}.csv")


@st.cache_data(show_spinner=False)
def _corpus_files():
    return sorted((DATA / "original-audios").glob("*.wav"))


@st.cache_data(show_spinner=False)
def _speakers_table():
    return pd.read_csv(DATA / "paper_speakers_per_accent.csv")


@st.cache_data(show_spinner=False)
def _duration_stats():
    d = pd.read_csv(DATA / "durations.csv")
    g = d.groupby("accent")["duration"].agg(["mean", "std", "count"]).reset_index()
    g["label"] = g["accent"].map(DISPLAY).fillna(g["accent"])
    return g


@st.cache_data(show_spinner=False)
def _between_matrix(suf=""):
    m = pd.read_pickle(DATA / f"paper_between_matrix{suf}.pkl")
    lab = [DISPLAY.get(a, a) for a in m.index]
    m.index = m.columns = lab
    return m


@st.cache_data(show_spinner=False)
def _psychometric_bins(suf=""):
    return pd.read_csv(DATA / f"paper_psychometric_bins{suf}.csv")


MODEL_KEYS = {
    "Whisper (small)": None,            # final encoder layer — the paper analysis
    "wav2vec 2.0 (base)": "w2v2",
    "HuBERT (base)": "hubert",
}


def layers_available(key):
    return sorted(int(p.stem.rsplit("_L", 1)[-1])
                  for p in DATA.glob(f"paper_metrics_{key}_L*.json"))


def available_models():
    out = {}
    for label, key in MODEL_KEYS.items():
        if key is None:
            if (DATA / "paper_metrics.json").exists():
                out[label] = key
        elif layers_available(key):
            out[label] = key
    return out


def render():
    avail = available_models()
    with st.sidebar:
        st.markdown("#### Embedding model")
        sel = st.radio("Embedding model", list(avail), key="paper_model",
                       label_visibility="collapsed",
                       help="The same analysis, recomputed in a different speech model's "
                            "embedding space. Every model is scored on the identical "
                            "corpus, centered with its own corpus mean.")
        key = avail[sel]
        if key is None:
            suf = ""
            st.selectbox("Layer", ["12 (final)"], key="paper_layer_whisper",
                         disabled=True,
                         help="The paper analysis uses Whisper's final encoder layer.")
        else:
            layers = layers_available(key)
            default = layers.index(12) if 12 in layers else len(layers) - 1
            layer = st.selectbox(
                "Layer", layers, index=default, key=f"paper_layer_{key}",
                help="0 = convolutional front-end, 12 = final transformer layer. "
                     "The Model Comparison tab's layer sweep shows how separability and "
                     "human agreement vary across layers.")
            suf = f"_{key}_L{layer}"
        st.caption("Applies to the Paper Analysis tab; the selection stays with you "
                   "as you scroll.")
    try:
        metrics = json.loads((DATA / f"paper_metrics{suf}.json").read_text())
        gaps = pd.read_csv(DATA / f"paper_gap_table{suf}.csv")
    except FileNotFoundError:
        st.error("Artifacts missing — run `final-analysis.ipynb` first to generate them.")
        return

    # ── headline numbers ───────────────────────────────────────────────────────────────
    st.markdown(f"""
This is the analysis behind the paper: every comparison holds the **sentence constant**,
embeddings are **centered** (not whitened, no masking), and accent distinguishability is
tested with a **within − between gap bootstrap**.
""")
    c = st.columns(4)
    c[0].metric("Recordings", f"{metrics['n_recordings']:,}")
    c[1].metric("Accents", metrics["n_accents"])
    c[2].metric("Speakers", metrics["n_speakers"])
    c[3].metric("Shared sentences", metrics["n_sentences"])

    st.subheader("Listen to the corpus")
    st.markdown("Pick an accent, a speaker, and one of the 49 shared sentences to hear the "
                "actual recording behind the numbers.")
    wavs = _corpus_files()
    if wavs:
        cols = st.columns([1, 1, 3])
        with cols[0]:
            acc_sel = st.selectbox("Accent", sorted({p.name.split("_")[0] for p in wavs}),
                                   key="listen_accent", format_func=lambda a: DISPLAY.get(a, a))
        with cols[1]:
            spk_sel = st.selectbox("Speaker",
                                   sorted({p.name.split("_")[1] for p in wavs
                                           if p.name.startswith(acc_sel + "_")}),
                                   key="listen_speaker")
        sent_map = {" ".join(p.stem.split("_")[2:]).capitalize(): p
                    for p in wavs if p.name.startswith(f"{acc_sel}_{spk_sel}_")}
        with cols[2]:
            sent_sel = st.selectbox("Sentence", sorted(sent_map), key="listen_sentence")
        if sent_sel:
            play_audio(str(sent_map[sent_sel]))
    else:
        st.info("The corpus recordings are not included in the public release, so playback is "
                "unavailable here. All analyses below are computed from the published embeddings.")

    st.divider()

    # ── 1. dataset + centering ─────────────────────────────────────────────────────────
    st.header("1 · Corpus and standardization")
    a, b = st.columns(2)

    with a:
        st.markdown("**Speakers per accent**")
        spk = _speakers_table().sort_values("n_speakers")
        spk["recordings"] = spk["n_speakers"] * int(metrics["n_sentences"])
        spk["kind"] = np.where(spk["single"], "single speaker", "multi-speaker")
        fig1 = px.bar(spk, x="n_speakers", y="label", orientation="h", color="kind",
                      color_discrete_map={"multi-speaker": T.ACCENT, "single speaker": T.CONTRAST},
                      height=560, category_orders={"label": spk["label"].tolist()},
                      labels={"n_speakers": "Distinct speakers", "label": "", "kind": ""},
                      hover_data={"recordings": True, "kind": False})
        fig1.update_traces(marker_line_width=0)
        fig1.update_layout(bargap=0.3, legend=dict(orientation="h", yanchor="top", y=-0.10,
                                                   xanchor="center", x=0.5))
        st.plotly_chart(fig1, use_container_width=True)
        st.caption("119 speakers across 21 accents; every speaker read the same 49 shared "
                   "sentences, so recordings = speakers × 49 (hover shows the count). "
                   "Rust marks the 8 single-speaker accents — comparisons involving these "
                   "rest on one individual, a caveat that recurs throughout.")
        with st.expander("What this graph shows", expanded=True):
            st.markdown("""
**Each bar** = the number of distinct speakers recorded for one accent; **rust** marks
the 8 accents with exactly one speaker. Every speaker read the same 49 shared sentences,
so the analysis grid is fully balanced — recordings = speakers × 49.

**Example.** American (indigo, 26 speakers → 1,274 recordings) yields hundreds of distinct
speaker pairs, so its within-accent similarity is well estimated. Greek (rust, 1 speaker,
49 recordings) has **no** speaker pairs at all — its within-accent similarity is
undefined, so Greek can only appear as the *other* accent in a comparison, and
"similarity to Greek" really means similarity to that one person's voice.
""")

    with b:
        st.markdown("**Recording duration per accent**")
        dur = _duration_stats().sort_values("mean")
        fig2 = px.bar(dur, x="mean", y="label", orientation="h", error_x="std",
                      height=560, category_orders={"label": dur["label"].tolist()},
                      labels={"mean": "Mean duration (s)", "label": ""},
                      hover_data={"mean": ":.2f", "std": ":.2f", "count": True},
                      color_discrete_sequence=[T.ACCENT])
        fig2.update_traces(marker_line_width=0, marker_opacity=0.75,
                           error_x_color=T.INK, error_x_thickness=1.8, error_x_width=5)
        fig2.update_layout(bargap=0.3)
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("Mean ± SD duration of each accent's recordings (matched sentences), "
                   "sorted short → long. Duration is a property of the sentence "
                   f"(~{metrics['duration_eta_sentence']:.0%} of variance), not the accent "
                   f"(~{metrics['duration_eta_accent']:.0%}) — so speaking rate is not an "
                   "accent confound.")
        with st.expander("What this graph shows", expanded=True):
            st.markdown("""
**Each bar** = the mean duration (seconds) of that accent's recordings; the whisker is
±1 SD across recordings — a spread, not a confidence interval. Accents are sorted
short → long.

**Example.** American is shortest (≈3.9 s ± 2.5) and Chinese (Cantonese) longest
(≈5.7 s ± 3.7), but the whiskers overlap almost completely. Formally, accent explains only
~4% of duration variance while the **sentence** explains ~84% — clip length is a property
of the sentence, not the accent, so speaking rate is not a confound for the similarity
results.
""")

    st.divider()

    # ── 2. heatmaps ────────────────────────────────────────────────────────────────────
    st.header("2 · Matched-sentence similarity")
    st.markdown("Mean matched-sentence cosine for every accent pair (diagonal = within-accent).")
    bm = _between_matrix(suf)
    figh = px.imshow(bm.values, x=bm.columns.tolist(), y=bm.index.tolist(),
                     color_continuous_scale=T.SEQ, text_auto=".2f",
                     aspect="auto", height=760,
                     labels=dict(color="mean cosine"))
    figh.update_traces(textfont_size=10,
                       hovertemplate="%{y} × %{x}<br>mean cosine %{z:.3f}<extra></extra>")
    figh.update_xaxes(tickangle=45, side="bottom")
    figh.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(figh, use_container_width=True)
    st.caption("Accent × accent mean matched cosine. Blank diagonal cells are the 8 "
               "single-speaker accents, whose within-accent similarity is undefined.")

    with st.expander("What this graph shows", expanded=True):
        st.markdown("""
**Each cell (row A, column B)** = the average cosine similarity over all pairs of
recordings of the **same sentence** spoken by two **different speakers**, one from accent
A and one from accent B. The matrix is symmetric. The **diagonal** is the within-accent
version (same accent, two different speakers) — it exists only for the 13 multi-speaker
accents.

**Examples.**
- *Diagonal, American:* **+0.73** — two different American speakers reading the same
  sentence land, on average, at cosine 0.73. That is the highest diagonal; Vietnamese has
  the lowest (+0.46).
- *Off-diagonal, American × Chinese (Taiwanese):* **+0.14** — the same sentence in these
  two accents lands far apart; this is American's most distant pairing.
- *Off-diagonal, Hindi × Gujarati:* **+0.59** — *higher than Hindi's own diagonal*
  (+0.50). Hindi speakers resemble the Gujarati speaker more than they resemble each
  other. Cells like this become the **negative gaps** in §3.
""")

    st.divider()

    # ── 3. gap bootstrap ───────────────────────────────────────────────────────────────
    st.header("3 · Are two accents distinguishable? (gap bootstrap)")
    st.markdown("""
For an ordered pair (A, B), **gap = mean_within(A) − mean_between(A, B)**, with a 95%
bootstrap CI. A positive gap (CI above 0) means A's speakers are reliably more alike each
other than to B's. A **negative** gap means A is *more* like B than itself.
*The resampled values aren't independent, so CIs are narrow and most pairs reach
significance — read the **gap size** as the effect.*
""")
    gm = gaps.pivot_table(index="accent", columns="other", values="gap")
    gm.index = [DISPLAY.get(a, a) for a in gm.index]
    gm.columns = [DISPLAY.get(a, a) for a in gm.columns]
    figg = px.imshow(gm.values, x=gm.columns.tolist(), y=gm.index.tolist(),
                     color_continuous_scale=T.DIV_LOW_HIGH, color_continuous_midpoint=0,
                     text_auto=".2f", aspect="auto", height=600,
                     labels=dict(color="gap"))
    figg.update_traces(textfont_size=10,
                       hovertemplate="reference %{y} vs %{x}<br>gap %{z:+.3f}<extra></extra>")
    figg.update_xaxes(tickangle=45, side="bottom")
    figg.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(figg, use_container_width=True)
    st.caption("within − between gap (row = reference accent A, column = other accent B). "
               "Indigo = A separates from B; rust = A's speakers are more like B than like "
               "each other.")

    with st.expander("What this graph shows", expanded=True):
        st.markdown("""
**Each cell (row A, column B)** = **gap = mean_within(A) − mean_between(A, B)** — the row
accent's diagonal value from §2 minus the corresponding off-diagonal cell. Only the 13
multi-speaker accents can serve as a row (singletons have no within value), so the matrix
is 13 × 20, not 21 × 21, and it is **not** symmetric: the Hindi-row/Gujarati-column cell
uses *Hindi's* within-similarity as the reference.

**Examples.**
- *Row American, column German:* 0.730 − 0.497 = **+0.23**, 95% CI [+0.23, +0.24] —
  the CI excludes zero, so American speakers are reliably more like each other than like
  German speakers: the accents separate.
- *Row Hindi, column Gujarati:* 0.500 − 0.588 = **−0.09**, CI [−0.13, −0.05] — *negative
  and significant*: Hindi speakers are more similar to the Gujarati speaker than to one
  another. The embedding nests these two Indo-Aryan accents inside each other.
""")

    ga, gb = st.columns(2)

    with ga:
        st.subheader("Each accent's closest neighbor (smallest gap)")
        closest = (gaps.sort_values("gap").groupby("accent").first().reset_index()
                   [["accent", "other", "gap", "ci_lo", "ci_hi", "other_is_singleton"]]
                   .sort_values("gap").reset_index(drop=True))
        closest.columns = ["accent", "closest accent", "gap", "CI low", "CI high", "neighbor is 1 speaker"]
        st.dataframe(closest.style.format({"gap": "{:+.3f}", "CI low": "{:+.3f}", "CI high": "{:+.3f}"}),
                     use_container_width=True, height=530)
        st.caption("Negative gaps (e.g. Hindi↔Gujarati, Mandarin↔Taiwanese, Korean↔Japanese) recover "
                   "language-family / areal structure. Rows flagged 'neighbor is 1 speaker' compare against "
                   "a single individual, so read those as similarity to that speaker.")

    with gb:
        st.subheader("American English compared to global accents")
        am = gaps[gaps["accent"] == "american"].copy().sort_values("gap", ascending=False)
        am["label"] = am["other"].map(DISPLAY).fillna(am["other"])
        am["err_hi"] = am["ci_hi"] - am["gap"]
        am["err_lo"] = am["gap"] - am["ci_lo"]
        figam = px.bar(am, x="gap", y="label", orientation="h",
                       error_x="err_hi", error_x_minus="err_lo",
                       height=560, category_orders={"label": am["label"].tolist()},
                       labels={"gap": "within − between gap (American as reference)", "label": ""},
                       hover_data={"gap": ":+.3f", "ci_lo": ":+.3f", "ci_hi": ":+.3f"},
                       color_discrete_sequence=[T.ACCENT])
        figam.update_traces(marker_line_width=0, marker_opacity=0.75,
                            error_x_color=T.INK, error_x_thickness=1.8, error_x_width=5)
        figam.update_layout(bargap=0.3)
        st.plotly_chart(figam, use_container_width=True)
        st.caption("American's gap to every accent (closest at the top). Every gap is positive and "
                   "significant — American separates from all 20 accents; even its nearest "
                   "(German, +0.23) is a wide margin, and the most distinct is Chinese-Taiwanese (+0.59).")

    with st.expander("What this table shows", expanded=True):
        st.markdown("""
**Each row** = one multi-speaker accent together with the single other accent it is
*least separated from* — its smallest gap out of the 20 comparisons in the heatmap row
above.

**Example.** The Chinese (Mandarin) row reads *closest accent = Chinese (Taiwanese),
gap −0.042, CI [−0.059, −0.024]*. Of all 20 other accents, Taiwanese has the smallest gap
with Mandarin — and because that gap is negative with a CI entirely below zero, Mandarin
speakers actually resemble the Taiwanese speaker *more* than they resemble one another.
The "neighbor is 1 speaker" flag reminds you that "Taiwanese" here is one individual, not
an accent-wide estimate.
""")

    with st.expander("Full gap table (all ordered pairs)"):
        st.dataframe(gaps, use_container_width=True)

    with st.expander("What this chart shows", expanded=True):
        st.markdown("""
**Each bar** = American's gap to one other accent B: 0.730 (American's within-accent
similarity) minus the American × B cell of the §2 heatmap. Bars are sorted with the
closest accent at the top; whiskers are the 95% bootstrap CI.

**Example.** The Chinese (Taiwanese) bar is 0.730 − 0.136 = **+0.59**, the largest —
Taiwanese-accented English is what the model separates most sharply from native American
speech. Even the smallest bar, German (**+0.23**), sits far above zero, so no accent in
the corpus blends into American.
""")

    st.divider()

    # ── 4. UMAP ────────────────────────────────────────────────────────────────────────
    st.header("4 · UMAP of the centered space")
    st.markdown(
        "Low-dimensional projection of the centered embeddings. Choose **2-D** (best for print) "
    "or **3-D** (rotatable), and colour by individual **accent** or by **language family** "
    "(a qualitative grouping of the 21 accents by their speakers' first-language family). "
    "Colouring by family shows the Sinitic, Romance, Indo-Aryan and East-Asian groups "
    "cohering — the visual counterpart of the negative gaps above."
    )

    ctrl = st.columns(3)
    level = ctrl[0].radio("Granularity", ["Per speaker", "Per clip", "Per accent"])
    view = ctrl[1].radio("View", ["2-D", "3-D"])
    color_by = ctrl[2].radio("Colour by", ["Language family", "Accent"])

    name = {"Per speaker": "speaker", "Per clip": "clip", "Per accent": "accent"}[level]
    color_col = "family" if color_by == "Language family" else "accent"
    d = _umap(name, suf).sort_values(color_col)          # sort so legend/colours group sensibly

    # per-clip only: option to drop the long "asteroids" sentence, a length-driven outlier
    # (119 clips of the same very long sentence that sits apart in the projection).
    OUTLIER_SENTENCE_KEY = "found himself in the neighborhood of the asteroids"
    if name == "clip":
        if st.checkbox("Exclude the long ‘asteroids’ sentence (a per-clip outlier)", value=False,
                       key="umap_drop_asteroids",
                       help="Removes the 119 recordings of “he found himself in the neighborhood "
                        "of the asteroids …”, the longest sentence, which sits apart in the "
                        "projection and can dominate the layout."):
            d = d[~d["sentence"].str.contains(OUTLIER_SENTENCE_KEY, case=False, na=False)]

    # per-accent / per-speaker only: option to print each point's name on the plot itself
    # (per-clip has thousands of points, so labels there would be unreadable).
    show_labels = False
    if name in ("accent", "speaker"):
        show_labels = st.checkbox(
            f"Show {'accent' if name == 'accent' else 'speaker'} names on the plot",
            value=(name == "accent"), key=f"umap_labels_{name}",
            help="Prints each point's label next to it, in addition to the hover tooltip.")
        d = d.copy()
        d["label"] = (d["accent"].map(DISPLAY) if name == "accent"
                      else d["speaker"].astype(str))

    # hover shows both labels plus the grain-specific field, coordinates hidden
    detail = {"speaker": "speaker", "clip": "sentence", "accent": "n_speakers"}[name]
    text_col = "label" if show_labels else None
    if view == "3-D":
        hover = {"x": False, "y": False, "z": False, "accent": True, "family": True, detail: True}
        fig = px.scatter_3d(d, x="x", y="y", z="z", color=color_col, height=640,
                            hover_data=hover, text=text_col, color_discrete_sequence=PALETTE)
        fig.update_layout(scene=dict(xaxis_title="", yaxis_title="", zaxis_title=""))
    else:
        hover = {"x2": False, "y2": False, "accent": True, "family": True, detail: True}
        fig = px.scatter(d, x="x2", y="y2", color=color_col, height=640,
                         hover_data=hover, text=text_col, color_discrete_sequence=PALETTE)
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)

    fig.update_traces(marker=dict(size={"clip": 4, "speaker": 6, "accent": 13}[name],
                                  opacity=0.85))
    if show_labels:
        fig.update_traces(textposition="top center",
                          textfont=dict(size=9, color=T.MUTED))
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend_title_text=color_col)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        {"speaker": "Each speaker = their centered recordings averaged. ",
         "clip": "One point per recording. ",
         "accent": "One point per accent — a speaker-balanced prototype (each speaker's "
               "recordings averaged first, then the speakers averaged; hover shows the "
               "speaker count). "}[name]
        + "Drag to rotate (3-D), scroll to zoom, click a legend entry to toggle it. "
      "Language-family grouping is qualitative; *East Asian* and *Southeast Asian* are "
      "areal groupings, not single genetic families."
    )

    with st.expander("What this graph shows", expanded=True):
        st.markdown("""
**Each point** is whatever the granularity says: a single **recording** (per clip), a
**speaker** (their 49 centered recordings averaged), or an **accent** (a speaker-balanced
prototype). UMAP only tries to keep *neighbors* together — the axes have no units and no
meaning, so read *which points sit near which*, never distances along an axis or the size
of the space between clusters.

**Example (per accent, coloured by language family).** Hover the Chinese (Mandarin) point
and the tooltip shows `n_speakers = 13`. The four Sinitic varieties — Mandarin, Cantonese,
Taiwanese, Singaporean — share one neighbourhood: the visual counterpart of the negative
Mandarin ↔ Taiwanese gap in §3. Switch to the per-speaker view and the 26 American
speakers form a single tight same-colour cluster — which is exactly what a large positive
within − between gap looks like as geometry.
""")

    with st.expander("Why we center embeddings — the anisotropy fix"):
        st.markdown(f"""
Raw mean-pooled Whisper embeddings are **anisotropic**: nearly every vector points in the
same direction, so the cosine between *any* two clips is ~{metrics['mean_cos_raw']:.2f} and real accent
differences are invisible. The committed fix is **centering**: subtract the global mean
embedding, then L2-normalize, before any cosine. That single step removes the dominant
common direction while leaving the model's variance structure untouched, so
genuinely-similar pairs still read high and the numbers stay human-readable (a typical
pair recenters near {metrics['mean_cos_centered']:+.2f}).

The transform is fit once on the full corpus and applied everywhere in this app —
including to audio you upload in the **Compare Your Audio** tab. The full study behind
this choice lives in `ANISOTROPY_FINDINGS.md`.
""")

    st.divider()

    # ── 5. human discrimination experiment ─────────────────────────────────────────────
    st.header("5 · Human discrimination vs. embedding similarity")

    try:
        hm = json.loads((DATA / f"paper_human_metrics{suf}.json").read_text())
        hpairs = pd.read_csv(DATA / f"paper_human_pairs{suf}.csv")
    except FileNotFoundError:
        st.info("Human-experiment artifacts missing — run §9 of `final-analysis.ipynb`.")
        return

    st.markdown(f"""
**{hm['n_participants']} participants**, **{hm['n_trials']:,} AXB trials**: hear a
baseline clip, pick which of two clips (different sentences!) matches its accent.
When the baseline accent has only one talker in the stimulus set, the correct answer is
necessarily the **same voice** as the baseline — those trials are analyzed separately,
since voice identity gives the answer away. **Prediction:** accent pairs the model puts
close together are the ones humans confuse.
""")

    c = st.columns(4)
    c[0].metric("Human accuracy (accent-only trials)", f"{hm['acc_diff_talker']:.1%}",
                help="Different-talker trials — the pure accent-perception test. Chance = 50%.")
    c[1].metric("Human accuracy (same-voice trials)", f"{hm['acc_same_talker']:.1%}",
                help="Baseline accent had a single talker, so the match is the same voice.")
    c[2].metric("Model accuracy (same trials)", f"{hm['model_acc_overall']:.1%}",
                help="Centered-cosine choice on the identical trials "
                 f"(accent-only: {hm['model_acc_diff_talker']:.1%}, "
                 f"same-voice: {hm['model_acc_same_talker']:.1%})")
    c[3].metric("Margin predicts accuracy", f"{hm['participant_margin_r_positive']}/"
            f"{hm['n_participants']} participants",
                help=f"Within-participant point-biserial r between the model's decision margin "
                 f"and correctness; positive for {hm['participant_margin_r_positive']} of "
                 f"{hm['n_participants']} (Wilcoxon p = {hm['participant_wilcoxon_p']:.1e})")

    # per-accent marginal accuracy (bar chart, coloured by talker condition)
    st.subheader("Per-accent human accuracy")
    if (DATA / "paper_human_accent_accuracy.csv").exists():
        acc_df = pd.read_csv(DATA / "paper_human_accent_accuracy.csv").sort_values("acc")
        acc_df["label"] = acc_df["BaselineVariety"].map(DISPLAY).fillna(acc_df["BaselineVariety"])
        cmap = T.COND
        figa = px.bar(acc_df, x="acc", y="label", orientation="h", color="talker",
                      color_discrete_map=cmap, error_x="se", height=620,
                      category_orders={"label": acc_df["label"].tolist()},
                      labels={"acc": "Human accuracy", "label": "", "talker": "Trial condition"},
                      hover_data={"n": True, "acc": ":.1%", "se": False, "label": False})
        figa.update_traces(marker_opacity=0.75,
                           error_x=dict(color=T.INK, thickness=1.6, width=4))
        figa.add_vline(x=0.5, line_dash="dot", line_color=T.MUTED,
                       annotation_text="chance", annotation_position="top left",
                       annotation_font_size=11)
        figa.update_xaxes(range=[0, 1], automargin=True, title_standoff=8)
        figa.update_yaxes(automargin=True)
        figa.update_layout(margin=dict(l=10, r=24, t=34, b=44), bargap=0.28,
                           legend=dict(orientation="h", yanchor="top", y=-0.10,
                                       xanchor="center", x=0.5, title_text=""))
        st.plotly_chart(figa, use_container_width=True)
        st.caption("Marginal accuracy when each accent was the trial's target (408 trials each). "
               "Bars are coloured by talker condition because the two are perfectly "
               "confounded — every single-talker accent is same-talker, every multi-talker "
               "accent is different-talker.")
        with st.expander("What this graph shows — and how it was computed", expanded=True):
            st.markdown("""
**What each bar is.** One bar per accent. We take every trial where that accent was the
**baseline/target** (exactly 408 trials per accent = 51 participants × 8 items) and compute
the fraction the participants answered correctly. The whisker is the binomial standard
error, √(p(1−p)/n).

**Why the colours matter — read this before ranking accents.** Each accent is *entirely*
same-talker **or** *entirely* different-talker, because 8 of the 20 accents have only one
talker in the stimulus set. So this is **not** a clean "which accent is hardest" ranking:
- **blue = different-talker (pure accent test):** baseline and correct match are *different
  voices*, so listeners must generalise across speakers. These are the honest accent trials.
- **orange = same-talker (voice confound):** the correct answer is literally the *same voice*
  as the baseline, so the task collapses toward voice recognition and accuracy shoots up.

The two colours separate almost perfectly (every orange bar sits above every blue bar). That
gap **is** the confound: what looks like "Taiwanese is easy, German is hard" is largely
"same-voice trials are easy, cross-voice trials are hard." Only the blue bars are comparable
to the model's cross-speaker accent geometry.

**A worked example.** The bottom bar, German (blue), reads 0.387 with n = 408: across the
408 trials where German was the target, listeners picked the right clip only **38.7%** of
the time — *below* the 50% chance line, so cross-voice German trials actively misled them.
The top bar, Chinese (Taiwanese) (orange), reads **94.9%** — but it is a same-talker
accent, so most of that accuracy is voice matching, not accent perception.
""")

    # pair-level scatter (interactive: hover shows the accent pair)
    st.subheader("Accent pairs: human accuracy vs. between-accent cosine")
    ps = hm["pair_stats"]
    cond = st.radio("Trials", ["Different talker (accent only)", "Same talker (voice identity)"],
                    horizontal=True)
    flag = cond.startswith("Same")
    dpair = hpairs[hpairs.same_talker == flag]
    stt = ps["same" if flag else "diff"]
    figp = px.scatter(dpair, x="between_cos", y="accuracy", hover_name="pair",
                      hover_data={"between_cos": ":.3f", "accuracy": ":.1%", "n": True,
                                  "same_talker": False},
                      trendline=None, height=480,
                      color_discrete_sequence=[T.CONTRAST if flag else T.ACCENT])
    figp.add_hline(y=0.5, line_dash="dot", line_color=T.MUTED,
                   annotation_text="chance", annotation_position="bottom left")
    figp.update_traces(marker=dict(size=9, opacity=0.8))
    figp.update_layout(xaxis_title="Between-accent cosine (centered embeddings)",
                       yaxis_title="Human accuracy", margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(figp, use_container_width=True)
    st.caption(f"One point per unordered accent pair ({stt['n_pairs']} pairs; hover to see "
           f"which). Pearson r = {stt['pearson_r']:+.2f} (p = {stt['pearson_p']:.3f}), "
           f"Spearman ρ = {stt['spearman_rho']:+.2f} (p = {stt['spearman_p']:.3f}) — "
           "more similar in the embedding → harder for humans.")

    with st.expander("What this graph shows — and how it was computed", expanded=True):
        st.markdown("""
**What each dot is — and how it was built.** Every trial pits two accents against each
other (e.g. Hindi vs. Gujarati). To make one dot we take *all* the trials of a given
accent pair (in the currently selected talker condition — ~20–25 trials, up to ~48), and
compute two things: the fraction the participants got right (→ the dot's height) and the
model's between-accent cosine for that pair (→ the dot's horizontal position). So a dot is
a **per-pair average**, one point per pair. Hover any dot to see the pair and its trial
count *n*.

**The two axes.**
- **x — between-accent cosine:** how similar the model thinks the two accents are, taken
  from the matched-sentence similarity heatmap (§2). Higher = the model places the two
  accents closer together.
- **y — human accuracy:** the fraction of that pair's trials participants got right.
  The dotted line at 0.5 is chance (a coin flip in a two-choice task).

**The two panels (radio above).** *Different talker* trials are the pure accent test —
the correct clip is a different voice, so only the accent can give it away. *Same talker*
trials are the ones where the correct clip is the same voice as the baseline, so voice
identity leaks the answer (accuracy is much higher); we keep them separate for honesty.

**How to read it.** A **downward** trend is the prediction confirmed: the closer the model
puts two accents (right side), the *worse* humans do at telling them apart (lower). The
correlation (r, ρ in the caption) is negative and significant. It's modest in size because
each dot rests on only ~20–25 trials, so individual dots are noisy — the *trend* is the
result, not any single point.

**A worked example (different-talker panel).** The dot at x = 0.365, y = 0.67 is
**Br. Portuguese – Hindi**: the model places the pair fairly far apart, and humans got 67%
of its 43 trials right. The rightmost dot, **German – Greek** (x = 0.646), sits at **48%**
— below chance on its 23 trials: the pair the model rates most similar is one humans could
not tell apart at all. That contrast is the negative correlation in miniature.
""")

    # trial-level psychometric curve (bins exported from the notebook's analysis)
    st.subheader("Trial difficulty: the model as a listener")
    pb = _psychometric_bins(suf)
    pc1, pc2 = st.columns(2)
    with pc1:
        figps = go.Figure()
        for lab, col in T.COND.items():
            g = pb[pb.talker == lab]
            figps.add_trace(go.Scatter(
                x=g["x"], y=g["acc"], mode="lines+markers", name=lab,
                line=dict(color=col, width=1.6), marker=dict(size=7),
                error_y=dict(type="data", array=g["se"], color=col, thickness=1.1, width=3),
                hovertemplate="margin %{x:.2f}<br>accuracy %{y:.1%}<br><extra>" + lab + "</extra>"))
        figps.add_hline(y=0.5, line_dash="dot", line_color=T.MUTED,
                        annotation_text="chance", annotation_position="bottom left")
        figps.add_vline(x=0, line_dash="dash", line_color=T.MUTED)
        figps.update_layout(height=440,
                            xaxis_title="Model margin  cos(base, match) − cos(base, foil)",
                            yaxis_title="Human accuracy", yaxis_tickformat=".0%",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
        st.plotly_chart(figps, use_container_width=True)
        st.caption("Human accuracy by model margin (8 quantile bins; whiskers = binomial SE).")
    with pc2:
        figrt = go.Figure()
        for lab, col in T.COND.items():
            g = pb[pb.talker == lab]
            figrt.add_trace(go.Scatter(
                x=g["x"], y=g["rt_s"], mode="lines+markers", name=lab,
                line=dict(color=col, width=1.6), marker=dict(size=7),
                hovertemplate="margin %{x:.2f}<br>median RT %{y:.2f} s<extra>" + lab + "</extra>"))
        figrt.add_vline(x=0, line_dash="dash", line_color=T.MUTED)
        figrt.update_layout(height=440,
                            xaxis_title="Model margin  cos(base, match) − cos(base, foil)",
                            yaxis_title="Median reaction time (s)",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
        st.plotly_chart(figrt, use_container_width=True)
        st.caption("Median reaction time by model margin — slower overall on the harder "
                   "accent-only trials.")
    st.caption("The model answers the exact same trials via centered cosine; its decision "
               "margin (cos(base, match) − cos(base, foil)) tracks human accuracy — on "
               "accent-only trials, humans dip below chance exactly where the model is "
               "confidently wrong, and cross 50% where the margin crosses 0.")

    with st.expander("What this graph shows — and how it was computed", expanded=True):
        st.markdown("""
**The idea.** Instead of averaging over accents, we let the model *take the same test the
humans took*, trial by trial. Each trial has three clips: a **baseline**, the **match**
(same accent as baseline) and the **foil** (different accent). The model "answers" by
picking whichever of the two clips has the higher centered-cosine similarity to the
baseline — no training, just the geometry.

**The margin (x-axis).** Because the model compares two cosines, we get a graded score:
`margin = cos(baseline, match) − cos(baseline, foil)`. Read it as *how easy the trial
looks to the model*:
- large **positive** → the match is much closer than the foil (easy, pointing the right way);
- near **zero** → the two clips are about equally close (a toss-up);
- **negative** → the *foil* is actually closer, so the embedding is **misleading** on this trial.

Trials are sorted into bins along this margin.

**What each dot is — and how it was built.** Every one of the ~7,600 trials gets a margin
score *from the model*. We sort all trials by that score and cut them into **8 equal-size
bins** (~950 trials each), from most-misleading (far left) to easiest-looking (far right).
Each bin then becomes one dot, computed **separately for the two talker conditions** (blue
= different-talker, orange = same-talker) — so 8 dots per line. A dot's position is:
*x* = the average model margin of the trials in that bin; *y* (left panel) = the fraction
of those trials the humans got right; *y* (right panel) = their median reaction time. The
error bar is the binomial standard error of that fraction. So each dot summarizes ~500–950
real trials — the dots are stable bin averages, not individual trials. (Note: the bins are
defined by the *model's* margin; the *humans'* accuracy is then read off within each bin —
that's exactly what makes a rising curve meaningful.)

**How to read the left panel (accuracy).** If embedding distance behaves like *perceptual*
distance, human accuracy should climb from left to right — and it does. Three things to
notice: (1) accuracy rises steadily with the margin; (2) it crosses the 50% chance line
right where the margin crosses 0 — the model's and the humans' decision boundaries
coincide; (3) on the far-left (misleading) trials humans fall **below chance** — they are
fooled by the very same trials the model is. Error bars are binomial standard errors.

**The right panel (reaction time)** shows people are slower on the harder *accent-only*
trials overall, but reaction time doesn't track the margin as cleanly as accuracy does.

**Why this is the strongest test.** It works at the level of the individual trial (the
finest grain there is) rather than accent averages, and it holds *within* participants —
the margin predicts correctness for 46 of 51 people (see the metric tile above), so it
isn't an artifact of pooling everyone together.

**A worked example.** Suppose on one trial cos(baseline, match) = 0.62 and
cos(baseline, foil) = 0.55. The margin is **+0.07** — mildly easy for the model — so the
trial lands in a middle-right bin, where human accuracy sits modestly above chance. A
trial with margin **−0.20** (the foil actually looks *closer* than the true match) falls
in the leftmost bin — and that is where humans, too, drop below 50%: the very trials that
fool the model fool people.
""")

    # representational similarity: human confusion matrix vs model distance matrix
    st.subheader("The perceptual map vs. the model map")
    try:
        rsa = json.loads((DATA / f"paper_human_rsa{suf}.json").read_text())
    except FileNotFoundError:
        rsa = None
    if rsa:
        st.markdown(f"""
From the different-talker trials we build a symmetric confusion grid (human accuracy per
accent pair, {rsa['n_pairs_observed']} of {rsa['n_pairs_total']} pairs observed,
~{rsa['trials_per_pair_mean']:.0f} trials each), turn it into perceptual distances, and
compare it with the model's distance matrix (1 − between-accent cosine) — a
representational similarity analysis.
""")
        c = st.columns(3)
        c[0].metric("Mantel test", f"r = {rsa['mantel_pearson_r']:+.2f}",
                    help=f"Correlation between the human and model distance matrices; "
                     f"p = {rsa['mantel_p']:.3f} by accent-label permutation "
                     f"(10,000 shuffles). Spearman ρ = {rsa['mantel_spearman_rho']:+.2f}.")
        c[1].metric("Noise ceiling", f"r ≈ {rsa['ceiling_spearman_brown']:.2f}",
                    help=f"Split-half reliability of the human grid "
                     f"(r = {rsa['ceiling_split_half']:.2f} per half, Spearman–Brown "
                     f"corrected). No model can be expected to beat this.")
        c[2].metric("Explainable structure captured", f"{rsa['model_vs_ceiling']:.0%}",
                    help="Mantel r as a fraction of the noise ceiling.")
        maps = pd.read_csv(GRAPHS / f"paper_human_model_maps{suf}.csv")
        maps["name"] = maps["accent"].map(DISPLAY).fillna(maps["accent"])
        fam_order = sorted(maps["family"].unique())
        m1, m2 = st.columns(2)
        for colm, title, xcol, ycol in [(m1, "Model map (1 − between-accent cosine)", "model_x", "model_y"),
                                        (m2, "Human map (confusion distance)", "human_x", "human_y")]:
            with colm:
                figm = px.scatter(maps, x=xcol, y=ycol, color="family", text="name",
                                  height=520, title=title,
                                  color_discrete_sequence=PALETTE,
                                  category_orders={"family": fam_order},
                                  hover_data={"family": True, xcol: False, ycol: False})
                figm.update_traces(marker=dict(size=11, opacity=0.9),
                                   textposition="top center",
                                   textfont=dict(size=10, color=T.MUTED))
                figm.update_xaxes(visible=False)
                figm.update_yaxes(visible=False)
                figm.update_layout(showlegend=False, title_font_size=14,
                                   margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(figm, use_container_width=True)
        st.caption("Both distance matrices projected to 2-D with the same weighted "
                   "non-metric MDS and Procrustes-aligned "
                   f"(alignment correlation {rsa['procrustes_r']:.2f}; stress: model "
                   f"{rsa['stress_model']:.2f}, human {rsa['stress_human']:.2f}). "
                   "Points are colored by language family (hover shows it); the same "
                   "family colors are used in the UMAP above. The human map is built "
                   "from ~30 noisy trials per pair, so read coarse neighborhoods, not "
                   "exact positions.")

        with st.expander("What this graph shows — and how it was computed", expanded=True):
            st.markdown(f"""
**The goal.** The two analyses above compare humans and model at the level of single
trials or single pairs. This one compares the two *whole geometries* — the shape of the
accent space in human ears vs. in the model. (In neuroscience this is called
representational similarity analysis, RSA.)

**Step 1 — the confusion grid.** Using only the accent-only (different-talker) trials, we
fill a {rsa['n_pairs_observed']}-cell table: for every accent pair, how often humans told
them apart. High accuracy = far apart *perceptually*; near-chance = easily confused. We
convert accuracy to a **distance** (chance → 0, perfect → 1). The
{rsa['n_pairs_total'] - rsa['n_pairs_observed']} missing cells are pairs of two
single-talker accents, which have no different-talker trials.

**Step 2 — is the agreement real? (Mantel test).** We correlate the human distances with
the model's distances (1 − similarity). A normal p-value would be wrong here, because
cells that share an accent aren't independent. So the Mantel test builds its null by
**shuffling the accent labels** 10,000 times and asking how often chance beats the real
correlation. Result: r = {rsa['mantel_pearson_r']:+.2f}, p = {rsa['mantel_p']:.3f} — real,
not an artifact.

**Step 3 — how good is that, really? (noise ceiling).** The human grid is noisy (~30
trials per cell), so even a perfect model couldn't correlate 1.0 with it. We measure the
best *achievable* correlation by splitting the participants in half and correlating the two
halves' grids: r ≈ {rsa['ceiling_spearman_brown']:.2f}. Against that ceiling, the model
captures **{rsa['model_vs_ceiling']:.0%}** of the structure that is explainable at all —
the honest way to read the modest raw r.

**Step 4 — the maps.** Each distance table is turned into a 2-D map with multidimensional
scaling (MDS): points that are far apart in the table are placed far apart on the map. MDS
maps have no fixed orientation, so we rotate the human map onto the model map (Procrustes)
purely to make them comparable — no stretching.

**What each point is — and how it was placed.** Each dot is **one accent** (20 dots per
map; American wasn't in the experiment). MDS chooses its 2-D coordinates so that its
on-map distances to every other accent match that accent's row of the distance table as
closely as possible — on the left map, the model's between-accent distances; on the right,
the human confusion distances. There are no axes to read: only the *relative* positions
carry meaning (which accents sit near which). The two maps use two different tables, so a
given accent can land in different spots — the question is whether the *groupings* line up.

**How to read the figure.** Compare *neighborhoods*, not exact spots. The model map (left)
is cleaner (lower stress); the human map (right) is noisier, as the ceiling predicts, but
the same coarse groupings survive — the East-Asian bloc holds together, the Romance
accents stay adjacent — which is the point: the model's accent space and the human
perceptual space share their large-scale structure.

**A worked example.** The East-Asian accents (Korean, Japanese, the Chinese varieties)
form a bloc on *both* maps — shared neighbourhoods like that are what the Mantel r is
crediting. The disagreements are informative too: **Greek and Hebrew** are among the
model's *closer* pairs (between-accent cosine 0.58 → distance 0.42), yet listeners told
them apart 68% of the time — so the pair sits close on the model map but well separated on
the human map. That mismatch reappears as the brightest red cell of the residual map
below.
""")
    else:
        st.info("RSA artifacts missing — run §9c of `final-analysis.ipynb`.")

    # ── per-accent correlation: where does the agreement live? ───────────────────────────
    st.subheader("Where the agreement lives: per-accent correlation")
    if (DATA / f"paper_human_perlang_corr{suf}.csv").exists():
        pl = pd.read_csv(DATA / f"paper_human_perlang_corr{suf}.csv").sort_values("r_pearson")
        pl["sign"] = np.where(pl["r_pearson"] >= 0, "model agrees with humans", "model disagrees")
        figl = px.bar(pl, x="r_pearson", y="label", orientation="h", color="sign",
                      color_discrete_map={"model agrees with humans": T.ACCENT,
                                          "model disagrees": T.CONTRAST},
                      height=620, category_orders={"label": pl["label"].tolist()},
                      text=pl["n_pairs"].map(lambda k: f"n={k}"),
                      labels={"r_pearson": "Per-accent correlation (human vs. model neighbour distances)",
                              "label": "", "sign": ""},
                      hover_data={"r_pearson": ":.2f", "r_spearman": ":.2f",
                                  "n_pairs": True, "label": False, "sign": False})
        figl.update_traces(textposition="outside", textfont_size=9, cliponaxis=False)
        figl.add_vline(x=0, line_color=T.MUTED, line_width=1)
        figl.update_xaxes(range=[-0.55, 0.78], automargin=True, title_standoff=8, zeroline=False)
        figl.update_yaxes(automargin=True)
        figl.update_layout(margin=dict(l=10, r=30, t=16, b=44), bargap=0.26,
                           legend=dict(orientation="h", yanchor="top", y=-0.09,
                                       xanchor="center", x=0.5))
        st.plotly_chart(figl, use_container_width=True)
        st.caption("The single Mantel r = 0.19 split accent-by-accent. Each bar correlates one "
               "accent's row of the human distance matrix with its row of the model matrix. "
               "Positive (blue) = the model reproduces that accent's neighbourhood; negative "
               "(orange) = it gets the neighbourhood backwards. n = pairs behind each bar.")
        with st.expander("What this graph shows — and how it was computed", expanded=True):
            st.markdown("""
**What each bar is — and how it was built.** The Mantel test above collapsed the whole
20×20 comparison into one number (r = 0.19). This chart un-collapses it. For a single
accent — say **German** — we take its **row** of the human distance matrix (how far German
is from each of the other 19 accents, from confusion accuracy) and its matching row of the
**model** distance matrix (1 − between-accent cosine), then compute one Pearson correlation
between those two short vectors. That correlation is the length of German's bar.

**Why `n` varies (12 vs 19).** A multi-talker accent pairs with all 19 others in the
different-talker grid, so its correlation rests on 19 points. A single-talker accent has no
cross-speaker trials against the *other* single-talker accents, so it only pairs with the
12 multi-talker ones → n = 12. Fewer points = a noisier, less trustworthy bar; read the
short-n bars with caution.

**How to read it.**
- **Blue, long →** the model orders this accent's neighbours much like human perception does.
- **Orange (negative) →** the model's sense of this accent's neighbourhood is *anti*-correlated
  with humans — it places accents close that people tell apart, or vice-versa. These are the
  accents worth inspecting in the residual map below.
- The bars average out to the global r = 0.19; the spread around it is the real story —
  agreement is not uniform across the accent space.

**A worked example.** The top bar, **Greek** (+0.51, n = 12): across Greek's 12 observed
pairs, the accents the model places far from Greek are also the ones listeners distinguish
from Greek most reliably — the model gets Greek's neighbourhood right. The bottom bar,
**Br. Portuguese** (−0.37, n = 19), is anti-correlated: the accents the model treats as
its closest neighbours are ones humans separate easily, and vice versa — that whole row of
the model's map deserves suspicion.
""")

    # ── residual map: which specific pairs disagree? ─────────────────────────────────────
    st.subheader("Which pairs disagree: the residual map")
    if (DATA / f"paper_human_rsa_matrix{suf}.csv").exists():
        mtx = pd.read_csv(DATA / f"paper_human_rsa_matrix{suf}.csv")
        order = (pd.read_csv(DATA / "paper_human_accent_accuracy.csv")
                 .sort_values("acc")["BaselineVariety"].tolist())
        lab = [DISPLAY.get(a, a) for a in order]
        R = (mtx.pivot(index="a", columns="b", values="resid")
                .reindex(index=order, columns=order).values)
        figr = px.imshow(R, x=lab, y=lab, color_continuous_scale=T.DIV_HIGH_LOW,
                         zmin=-3.2, zmax=3.2, aspect="auto")
        figr.update_xaxes(tickangle=45, automargin=True, side="bottom")
        figr.update_yaxes(automargin=True)
        figr.update_layout(margin=dict(l=10, r=10, t=16, b=10), height=680)
        figr.update_coloraxes(colorbar_title_text="humans − model (z)",
                              colorbar_title_side="right")
        st.plotly_chart(figr, use_container_width=True)
        st.caption("z(human distance) − z(model distance) for every accent pair. Red = humans "
               "hear the pair as more distinct than the model represents (model "
               "under-separates); blue = the model separates the pair more than humans do. "
               "Blank cells are the 28 all-single-talker pairs with no cross-speaker trials.")
        with st.expander("What this graph shows — and how it was computed", expanded=True):
            st.markdown("""
**What each cell is — and how it was built.** This is the pair-level companion to the bar
chart: instead of one number per accent, one number per *pair*. We take the 162 observed
accent pairs and, for each, its human perceptual distance (from confusion accuracy) and its
model distance (1 − cosine). Both columns are **z-scored** (centred and scaled across the
162 pairs) so they live on the same ruler, and each cell shows **z(human) − z(model)** —
how much more (or less) distinct humans find that pair than the model does. The matrix is
symmetric (pair A–B = B–A), and accents are ordered by marginal human accuracy so it lines
up row-for-row with the per-accent accuracy chart at the top of this section.

**How to read the colours.**
- **Red cell →** humans separate this pair *more* than the model. The model **under-separates**
  it — it represents two accents as closer than people actually hear them (a model blind spot).
- **Blue cell →** the model separates the pair *more* than humans do — it draws a distinction
  people don't reliably make.
- **Near-white →** the two geometries agree on that pair.
- **Blank →** no data: both accents are single-talker, so the pair has no different-talker
  trials. These form the contiguous block in the low-accuracy corner.

**How to use it.** Scan for saturated reds — those are the specific accent confusions the
embedding gets wrong relative to human ears, and the concrete cases to discuss. A whole row
tinted one colour echoes that accent's bar in the chart above.

**A worked example.** The brightest red cell is **Greek–Hebrew** (+3.1): listeners
separated the pair well (68% correct over 25 trials) while the model rates it among its
*more similar* pairs — a genuine model blind spot. The strongest blue cell is
**Br. Portuguese – Chinese (Singaporean)** (−3.1): the model keeps them relatively far
apart, yet humans went *below chance* (25% over 20 trials) — the model draws a distinction
listeners not only miss but get backwards.
""")
