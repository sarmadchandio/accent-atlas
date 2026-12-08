"""Tab: "Model Comparison" — is the accent geometry Whisper-specific?

Reads the per-model artifact sets (suffix "" = Whisper, "_w2v2", "_hubert") produced by
final-analysis.ipynb and multimodel/analysis_pipeline.py, and compares the models on:
separability (within − between gap), the layer sweep, agreement with human perception
(Mantel r vs the noise ceiling), and model-vs-model geometry agreement.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from views import theme as T
from views.paper_analysis import _between_matrix

DATA = Path("../data")

MODEL_COLORS = {
    "Whisper (small)": T.ACCENT,
    "wav2vec 2.0 (base)": T.CONTRAST,
    "HuBERT (base)": T.THIRD,
}


@st.cache_data(show_spinner=False)
def _sweep():
    p = DATA / "paper_layer_sweep.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def _headline_rows(avail):
    rows = []
    for label, suf in avail.items():
        m = json.loads((DATA / f"paper_metrics{suf}.json").read_text())
        gt = pd.read_csv(DATA / f"paper_gap_table{suf}.csv")
        per_acc = gt.groupby("accent").apply(
            lambda r: r["within_mean"].iloc[0] - r["between_mean"].mean(),
            include_groups=False)
        hm, rsa = {}, {}
        if (DATA / f"paper_human_metrics{suf}.json").exists():
            hm = json.loads((DATA / f"paper_human_metrics{suf}.json").read_text())
        if (DATA / f"paper_human_rsa{suf}.json").exists():
            rsa = json.loads((DATA / f"paper_human_rsa{suf}.json").read_text())
        rows.append({
            "model": label,
            "layer": ("encoder (final)" if suf == "" else str(m.get("layer", "?"))),
            "separability gap": float(per_acc.mean()),
            "significant pairs": f"{m['n_significant']}/{m['n_pairs']}",
            "acc. on human trials (accent-only)": hm.get("model_acc_diff_talker", np.nan),
            "Mantel r vs humans": rsa.get("mantel_pearson_r", np.nan),
            "share of explainable structure": rsa.get("model_vs_ceiling", np.nan),
        })
    return pd.DataFrame(rows)


def _default_sets():
    """One artifact set per model for the side-by-side charts: the final layer
    (the Paper Analysis default), falling back to any older unlayered set."""
    out = {}
    if (DATA / "paper_metrics.json").exists():
        out["Whisper (small)"] = ""
    for key, lab in [("w2v2", "wav2vec 2.0 (base)"), ("hubert", "HuBERT (base)")]:
        for suf in (f"_{key}_L12", f"_{key}"):
            if (DATA / f"paper_metrics{suf}.json").exists():
                out[lab] = suf
                break
    return out


PERLANG_KEYS = {"whisper": "Whisper (small)", "w2v2": "wav2vec 2.0 (base)",
                "hubert": "HuBERT (base)"}
SHORT = {"Whisper (small)": "Whisper", "wav2vec 2.0 (base)": "wav2vec 2.0",
         "HuBERT (base)": "HuBERT"}


@st.cache_data(show_spinner=False)
def _perlang_grid():
    """Per-accent human-agreement r for every (model, layer) artifact on disk.
    Cell value of record: r between one accent's row of the human discrimination
    grid and the same row of the model's distance grid (multimodel pipeline cell 53)."""
    rows = []
    for key, label in PERLANG_KEYS.items():
        for layer in range(13):
            p = DATA / f"paper_human_perlang_corr_{key}_L{layer}.csv"
            if not p.exists():
                if key == "whisper" and layer == 12:
                    p = DATA / "paper_human_perlang_corr.csv"  # final-encoder set
                if not p.exists():
                    continue
            t = pd.read_csv(p)
            t["model"], t["layer"] = label, layer
            rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def render():
    avail = _default_sets()
    st.markdown("""
**Is the accent geometry a Whisper artifact?** The full analysis is recomputed in each
model's own embedding space — same corpus, same centering recipe (each model gets its own
corpus mean), same bootstrap, same human-experiment tests. Use the model switch on the
**Paper Analysis** tab to browse any model's full results; this tab puts the models side
by side.
""")
    if len(avail) < 2:
        st.info("wav2vec 2.0 / HuBERT artifacts are still being computed — this tab "
                "fills in automatically once they exist. Only "
                f"{', '.join(avail)} is available so far.")
        return

    # ── headline table ──────────────────────────────────────────────────────────────
    st.subheader("Headline comparison")
    hl = _headline_rows(avail)
    st.dataframe(hl.style.format({
        "separability gap": "{:+.3f}",
        "acc. on human trials (accent-only)": "{:.1%}",
        "Mantel r vs humans": "{:+.2f}",
        "share of explainable structure": "{:.0%}",
    }), use_container_width=True, hide_index=True, column_config={
        "model": st.column_config.TextColumn(
            "model",
            help="The speech model whose embedding space the analysis was run in. "
                 "Whisper is trained with supervision (transcripts + language ID); "
                 "wav2vec 2.0 and HuBERT learn from raw audio alone."),
        "layer": st.column_config.TextColumn(
            "layer",
            help="Which internal layer of the model the embeddings come from "
                 "(12 = final layer, the dashboard default). Different layers "
                 "represent speech differently — use the layer picker on the "
                 "Paper Analysis tab to explore."),
        "separability gap": st.column_config.NumberColumn(
            "separability gap",
            help="How much more similar same-accent speakers are to each other than "
                 "to other accents' speakers, reading the same sentences (difference "
                 "in average cosine similarity). Bigger = the model separates accents "
                 "more sharply; 0 = accents indistinguishable in this space."),
        "significant pairs": st.column_config.TextColumn(
            "significant pairs",
            help="Of the 260 ordered accent pairs, how many the model reliably tells "
                 "apart — pairs whose gap's 95% bootstrap confidence interval "
                 "excludes zero."),
        "acc. on human trials (accent-only)": st.column_config.NumberColumn(
            "acc. on human trials (accent-only)",
            help="The model took the exact listening test our 51 participants took "
                 "(hear a reference clip, pick which of two clips matches its accent), "
                 "answering purely by embedding similarity. Chance = 50%; humans "
                 "scored 58.3% on these trials, where voice identity can't help."),
        "Mantel r vs humans": st.column_config.NumberColumn(
            "Mantel r vs humans",
            help="Does the model's accent map have the same shape as human "
                 "perception? Correlation between the model's accent-distance matrix "
                 "and the matrix of which accents listeners actually confuse "
                 "(significance by permutation test). Higher = more human-like."),
        "share of explainable structure": st.column_config.NumberColumn(
            "share of explainable structure",
            help="Mantel r as a fraction of the noise ceiling (≈0.47) — the best "
                 "correlation ANY model could reach given the noise in the human "
                 "data (~30 trials per accent pair). 100% would mean the model "
                 "captures everything the experiment can reveal."),
    })
    st.caption("Separability gap = mean over reference accents of (within-accent − mean "
               "between-accent cosine), each in that model's centered space. Human-trial "
               "accuracy = the model answering the exact AXB trials via centered cosine "
               "(chance = 50%). Mantel r = correlation between the model's accent-distance "
               "matrix and the human confusion-distance matrix; the share is r as a "
               "fraction of the split-half noise ceiling.")

    # ── layer sweep: two criteria side by side ──────────────────────────────────────
    st.subheader("Layer sweep — how each model's layer was chosen")
    sw = _sweep()
    KEY2LABEL = {"whisper": "Whisper (small)", "w2v2": "wav2vec 2.0 (base)",
                 "hubert": "HuBERT (base)"}
    SUF = {"whisper": "", "w2v2": "_w2v2", "hubert": "_hubert"}
    if len(sw):
        has_agree = "mantel_r" in sw.columns and sw["mantel_r"].notna().any()
        ca, cb = st.columns(2)

        def _chosen_layer(key):
            # ring the final layer — the Paper Analysis default for every model
            return 12

        def _sweep_chart(metric, ytitle, whisper_ref, hovertpl):
            fig = go.Figure()
            for key, lab in KEY2LABEL.items():
                s = sw[(sw.model == key) & (sw.layer >= 0)].sort_values("layer")
                if not len(s) or metric not in s or s[metric].isna().all():
                    continue
                col = MODEL_COLORS[lab]
                fig.add_trace(go.Scatter(
                    x=s["layer"], y=s[metric], name=lab, mode="lines+markers",
                    line=dict(color=col, width=1.6), marker=dict(size=6),
                    customdata=s[["acc_diff"]] if "acc_diff" in s else None,
                    hovertemplate=hovertpl + "<extra>" + lab + "</extra>"))
                best = _chosen_layer(key)
                if best is not None and (s.layer == best).any():
                    yb = float(s[s.layer == best][metric].iloc[0])
                    fig.add_trace(go.Scatter(x=[best], y=[yb], mode="markers",
                                             marker=dict(size=13, color=col,
                                                         symbol="circle-open",
                                                         line=dict(width=2.5)),
                                             showlegend=False, hoverinfo="skip"))
            # fallback: until Whisper's per-layer sweep exists, show its final-encoder value
            has_whisper_curve = len(sw[(sw.model == "whisper") & (sw.layer >= 0)]) > 0
            if whisper_ref is not None and not has_whisper_curve:
                fig.add_hline(y=whisper_ref, line_dash="dot",
                              line_color=MODEL_COLORS["Whisper (small)"],
                              annotation_text="Whisper (final encoder layer)",
                              annotation_font_color=MODEL_COLORS["Whisper (small)"],
                              annotation_position="bottom right")
            fig.update_layout(height=420, xaxis_title="Layer (0 = conv front-end)",
                              yaxis_title=ytitle,
                              legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                              xaxis=dict(dtick=1))
            return fig

        wref = sw[(sw.model == "whisper") & (sw.layer < 0)]
        with ca:
            st.plotly_chart(_sweep_chart(
                "gap", "Separability gap (within − between)",
                float(wref["gap"].iloc[0]) if len(wref) else None,
                "layer %{x}<br>gap %{y:+.3f}"), use_container_width=True)
            st.caption("Criterion 1 — separability: the centered matched-sentence "
                       "within − between gap at each layer. The ring marks layer 12, "
                       "the Paper Analysis default; any layer can be selected there.")
            with st.expander("What this graph compares", expanded=True):
                st.markdown("""
A speech model is a stack of processing **layers**: audio enters at the bottom and each
layer re-describes it a little more abstractly. Any layer can serve as "the embedding" —
so before comparing models, we have to ask *which layer of each model to use*.

**Each line** is one model; **each point** repeats the exact same measurement at one of
its 13 layers: how much more similar two speakers of the *same* accent sound than two
speakers of *different* accents, reading the same sentence (the separability gap).
Higher = that layer separates accents more sharply; 0 = accents are indistinguishable
there.

**What to take from it.** The models disagree about *where* accent lives: wav2vec 2.0 and
HuBERT are sharpest at their acoustic front-end (layer 0) and blur accents as depth
grows, while Whisper sharpens toward the middle and peaks at **layer 8** (+0.21) — well
above its final layer (+0.137), the ringed dashboard default that the paper uses.
""")
        with cb:
            if has_agree:
                wm = (float(wref["mantel_r"].iloc[0])
                      if len(wref) and "mantel_r" in wref and wref["mantel_r"].notna().any()
                      else None)
                st.plotly_chart(_sweep_chart(
                    "mantel_r", "Mantel r vs human confusions", wm,
                    "layer %{x}<br>Mantel r %{y:+.3f}<br>AXB accuracy %{customdata[0]:.1%}"),
                    use_container_width=True)
                st.caption("Criterion 2 — human agreement: Mantel correlation with the "
                           "human confusion grid at each layer (hover also shows the "
                           "model's accuracy on the AXB trials at that layer).")
                with st.expander("What this graph compares", expanded=True):
                    st.markdown("""
Same lines, same layers — but a different question: not *how strongly* a layer separates
accents, but **whether it separates them the way human ears do**. For each layer we build
that layer's map of accent distances and correlate it with the map of which accents our
51 listeners actually confused (the Mantel correlation from the table above). Hovering a
point also shows how well that layer answers the listeners' exact trials.

**What to take from it.** Human-likeness peaks *early*: wav2vec 2.0 and HuBERT reach
r ≈ +0.38 at layers 0–1 — close to the noise ceiling of ≈ 0.47 — and Whisper peaks at
layers 4–5 (+0.28), not at its separability peak. The two criteria genuinely disagree
for Whisper: layer 8 separates accents most sharply, but its middle layers sound most
like human perception. That tension is why both graphs are shown side by side.
""")
            else:
                st.info("Per-layer human-agreement metrics not computed yet — rerun the "
                        "sweep to fill in this panel.")

        # dynamic finalization note: where does each criterion peak?
        if has_agree:
            lines = []
            for key, lab in KEY2LABEL.items():
                s = sw[(sw.model == key) & (sw.layer >= 0)]
                if not len(s):
                    continue
                peaks = {m: int(s.loc[s[m].idxmax(), "layer"])
                         for m in ("gap", "acc_diff", "mantel_r") if s[m].notna().any()}
                spread = max(peaks.values()) - min(peaks.values())
                verdict = ("all three criteria agree" if spread == 0 else
                           "all three point to the acoustic front-end" if spread <= 1 else
                           "the criteria diverge — read the choice with caution")
                lines.append(
                    f"- **{lab}** — separability peaks at layer **{peaks.get('gap')}**, "
                    f"AXB accuracy at **{peaks.get('acc_diff')}**, Mantel r at "
                    f"**{peaks.get('mantel_r')}** — {verdict}"
                    + ".")
            st.markdown("**Finalizing the layer choice.** Three criteria are computed "
                        "at every layer — separability, plus two grounded in human "
                        "judgments:\n" + "\n".join(lines) + "\n\nThe dashboard "
                        "defaults every model to its final layer; use the layer picker "
                        "on the Paper Analysis tab to explore any other layer's full "
                        "analysis.")
    else:
        st.info("Layer sweep not computed yet.")

    # ── Mantel r vs ceiling + rationale ─────────────────────────────────────────────
    cm, cr = st.columns(2)
    with cm:
        st.subheader("Agreement with human perception")
        rows = []
        ceiling = None
        for label, suf in avail.items():
            p = DATA / f"paper_human_rsa{suf}.json"
            if p.exists():
                rsa = json.loads(p.read_text())
                rows.append({"model": label, "r": rsa["mantel_pearson_r"],
                             "p": rsa["mantel_p"]})
                ceiling = rsa["ceiling_spearman_brown"]
        if rows:
            rd = pd.DataFrame(rows)
            figm = px.bar(rd, x="model", y="r", height=420,
                          color="model", color_discrete_map=MODEL_COLORS,
                          labels={"r": "Mantel r (model vs human distances)", "model": ""},
                          hover_data={"p": ":.4f", "model": False})
            figm.update_traces(marker_line_width=0, width=0.55)
            if ceiling is not None:
                figm.add_hline(y=ceiling, line_dash="dot", line_color=T.MUTED,
                               annotation_text=f"noise ceiling ≈ {ceiling:.2f}",
                               annotation_position="top left")
            figm.update_layout(showlegend=False, yaxis_range=[0, max(0.65, (ceiling or 0) + 0.1)])
            st.plotly_chart(figm, use_container_width=True)
            st.caption("Correlation between each model's accent-distance matrix and the "
                       "human confusion-distance matrix (different-talker trials, "
                       "accent-label permutation test). The dotted line is the split-half "
                       "noise ceiling — the best any model could do given the noise in "
                       "the human grid.")
    with cr:
        st.subheader("Where accent lives in each model")
        with st.expander("The interpretation — and the caveat", expanded=True):
            st.markdown("""
**The self-supervised models peak at the acoustic front (layers 0–1).** Layer 0 is the
convolutional front-end — a learned filterbank, before any transformer context.
Mean-pooling it over time gives something close to the clip's **long-term average
spectrum**, a classic accent cue: vowel-space position, spectral tilt, the statistical
footprint of how a speaker realizes phones. The SSL objectives (wav2vec 2.0's contrastive
targets, HuBERT's cluster prediction) reward *phonetic content* and treat accent-flavored
variation as nuisance, so the gap decays as depth increases.

**Whisper peaks mid-encoder instead (layer 8 for separability and AXB accuracy, layers
4–5 for Mantel agreement).** Its supervised multitask training — which includes language
identification — makes the encoder *reorganize* accent information into its middle
layers rather than discard it; the very top layers shed some of it again as they
specialize toward the decoder interface. Notably, Whisper's layer 8 out-separates every
layer of every model (+0.21), well above the final layer the headline analysis uses
(+0.137).

**The caveat worth stating in the paper:** low-level features can also carry
recording-channel information. Two observations argue the SSL layer-0 result is not a
channel artifact: AXB accuracy and Mantel agreement — computed on *cross-speaker* trials
against human judgments — peak at the same acoustic layers, and the two independently
trained models agree with each other almost exactly. Still, reporting a transformer
layer alongside layer 0 is the honest presentation.
""")

    # ── model-vs-model geometry ─────────────────────────────────────────────────────
    st.subheader("Do the models agree with each other?")
    mats = {label: _between_matrix(suf) for label, suf in avail.items()}
    iu = None
    cells = {}
    for label, m in mats.items():
        v = m.values.astype(float)
        if iu is None:
            iu = np.triu_indices(v.shape[0], 1)
        cells[label] = v[iu]

    pairs = list(combinations(avail, 2))
    pcols = st.columns(min(2, len(pairs)))
    ref = mats[list(avail)[0]]
    pair_names = [f"{a} × {b}" for a, b in
                  combinations([c.split(" (")[0] for c in ref.columns], 2)]
    for k, (ma, mb) in enumerate(pairs):
        with pcols[k % len(pcols)]:
            x, y = cells[ma], cells[mb]
            r = float(stats.pearsonr(x, y)[0])
            rho = float(stats.spearmanr(x, y)[0])
            figc = px.scatter(x=x, y=y, height=430,
                              labels={"x": f"{ma} between-accent cosine",
                                      "y": f"{mb} between-accent cosine"},
                              hover_name=[f"{ref.index[i]} × {ref.columns[j]}"
                                          for i, j in zip(*iu)],
                              color_discrete_sequence=[T.ACCENT])
            figc.update_traces(marker=dict(size=7, opacity=0.7))
            lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
            figc.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                                      line=dict(color=T.MUTED, dash="dash", width=1),
                                      showlegend=False, hoverinfo="skip"))
            figc.add_annotation(x=0.03, y=0.97, xref="paper", yref="paper",
                                text=f"r = {r:+.2f} · ρ = {rho:+.2f}",
                                showarrow=False, font=dict(size=13, color=T.INK),
                                bgcolor=T.PANEL, borderpad=4)
            st.plotly_chart(figc, use_container_width=True)
    st.caption("Each dot is one unordered accent pair (210 pairs); its position is that "
               "pair's mean matched-sentence cosine in the two models' centered spaces. "
               "Dots hugging the diagonal = the models represent accent similarity the "
               "same way; hover any dot to see which pair it is.")

    # ── accent-by-accent human agreement (accent × model/layer grid) ────────────────
    st.subheader("Accent-by-accent agreement with human listeners")
    pg = _perlang_grid()
    if len(pg):
        FINAL = 12
        labels = list(PERLANG_KEYS.values())
        # row order: accents sorted by mean final-layer rho (highest ends up on top)
        fin = pg[pg.layer == FINAL].pivot(index="label", columns="model",
                                          values="r_spearman")[labels]
        acc_order = fin.mean(axis=1).sort_values().index.tolist()
        n_acc = len(acc_order)

        # wide grid: every accent × every (model, layer) panel on disk
        cols = [(m, l) for m in labels
                for l in sorted(pg[pg.model == m].layer.unique())]
        Zs = np.column_stack([
            pg[(pg.model == m) & (pg.layer == l)].set_index("label")
              .reindex(acc_order)["r_spearman"].values for m, l in cols])
        Zp = np.column_stack([
            pg[(pg.model == m) & (pg.layer == l)].set_index("label")
              .reindex(acc_order)["r_pearson"].values for m, l in cols])
        xcat = [[SHORT[m] for m, _ in cols], [str(l) for _, l in cols]]
        fig_g = go.Figure(go.Heatmap(
            z=Zs, x=xcat, y=acc_order, customdata=Zp,
            colorscale=T.DIV_LOW_HIGH, zmid=0,
            colorbar=dict(title="ρ", outlinewidth=0, thickness=12),
            hovertemplate=("%{y} · %{x}<br>ρ (Spearman) %{z:+.2f}<br>"
                           "r (Pearson) %{customdata:+.2f}<extra></extra>")))
        fig_g.update_layout(height=200 + 26 * n_acc,
                            xaxis_title="model · layer",
                            margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_g, use_container_width=True)
        st.caption(f"Per-accent human agreement across all {len(cols)} (model, layer) "
                   "panels: each cell correlates one accent's row of the human "
                   "discrimination grid with the same row of that panel's model-distance "
                   "grid (Spearman ρ across its ~12–19 partner accents; hover shows "
                   "Pearson r too). Rows are sorted by agreement at the final layer.")

        # marginal: inversions (rho < 0) per panel, aligned with the grid above
        inv = (Zs < 0).sum(axis=0)
        fig_i = go.Figure(go.Bar(
            x=xcat, y=inv,
            marker_color=[MODEL_COLORS[m] for m, _ in cols], marker_opacity=0.8,
            hovertemplate=("%{x}: %{y} of " + str(n_acc)
                           + " accents inverted<extra></extra>")))
        fig_i.update_layout(height=250, yaxis_title=f"inversions (of {n_acc})",
                            xaxis_title="model · layer", bargap=0.35)
        st.plotly_chart(fig_i, use_container_width=True)
        st.caption("Marginal count of **inversions** per panel — accents whose ρ is "
                   "negative, i.e. the model separates most sharply exactly the "
                   "contrasts human listeners confuse most.")
        with st.expander("What this graph shows", expanded=True):
            st.markdown("""
The headline numbers above say every model tracks human perception *on average*. This
grid pushes the claim down to the **accent level**: for each accent, does the model find
hard the same contrasts humans find hard?

**Each cell** takes one accent (row) and one model-layer panel (column), and correlates
two lists across that accent's partner accents: how well listeners discriminated the
accent from each partner, and how far apart the panel's embedding space places them.
Indigo = the panel agrees with listeners about that accent; rust = it *disagrees* — an
**inversion**, where the pairs the model separates most are the ones humans confuse most.

**What to take from it.** Consistent indigo rows are accents whose perceptual structure
every model captures; consistent rust rows are shared blind spots — evidence the failure
is in the accent's data (few trials, hard contrasts), not any one model. Column structure
repeats the layer-sweep story at finer grain: the self-supervised models agree with
listeners most at their early layers, Whisper in its middle layers (mean ρ peaks at
layers 4–5, where inversions drop to 1 of 20). With ~12–19 pairs behind each cell, a
single pale cell is noise; it's the *rows and blocks* that carry signal.
""")

        # focused view: the three default panels (final layer), values printed
        cfh, cft = st.columns(2)
        with cfh:
            fin_o = fin.reindex(acc_order)
            fig_f = go.Figure(go.Heatmap(
                z=fin_o.values, x=[SHORT[m] for m in labels], y=acc_order,
                colorscale=T.DIV_LOW_HIGH, zmid=0,
                text=np.vectorize(lambda v: f"{v:+.2f}")(fin_o.values),
                texttemplate="%{text}",
                colorbar=dict(title="ρ", outlinewidth=0, thickness=12),
                hovertemplate="%{y} · %{x}<br>ρ %{z:+.2f}<extra></extra>"))
            fig_f.update_layout(height=200 + 26 * n_acc,
                                title="Final layer (the dashboard default)",
                                margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_f, use_container_width=True)
        with cft:
            rows_s = []
            vecs = {m: fin[m] for m in labels}
            for m in labels:
                row = {"model": SHORT[m],
                       "mean ρ": float(fin[m].mean()),
                       "median ρ": float(fin[m].median()),
                       "inversions": f"{int((fin[m] < 0).sum())}/{n_acc}"}
                for o in labels:
                    row[f"vs {SHORT[o]}"] = (
                        "—" if o == m else
                        f"{stats.spearmanr(vecs[m], vecs[o])[0]:+.2f}")
                rows_s.append(row)
            sdf = pd.DataFrame(rows_s)
            st.markdown("**Summary — final-layer panels**")
            st.dataframe(
                sdf.style.format({"mean ρ": "{:+.3f}", "median ρ": "{:+.3f}"}),
                use_container_width=True, hide_index=True, column_config={
                    "model": st.column_config.TextColumn(
                        "model", help="Each row summarizes one model's final-layer "
                        "panel from the grid on the left."),
                    "mean ρ": st.column_config.NumberColumn(
                        "mean ρ", help="Average per-accent agreement with human "
                        "listeners across all accents. Higher = the model's "
                        "accent-level difficulty ranking matches listeners' more "
                        "often."),
                    "median ρ": st.column_config.NumberColumn(
                        "median ρ", help="Same, but robust to the few strongly "
                        "inverted accents dragging the mean."),
                    "inversions": st.column_config.TextColumn(
                        "inversions", help="Accents with negative ρ: the model "
                        "separates most sharply the contrasts listeners confuse "
                        "most. With ~12–19 pairs per accent, small negative values "
                        "can be noise."),
                    **{f"vs {SHORT[o]}": st.column_config.TextColumn(
                        f"vs {SHORT[o]}",
                        help="Rank correlation of accent orderings between this "
                        "row's panel and the named model's panel: rank the "
                        "accents from best- to worst-captured in each, then "
                        "correlate the two orderings (Spearman). High = the two "
                        "models agree on which accents they capture well — the "
                        "accent-level replication claim in one number.")
                       for o in labels},
                })
            with st.expander("What this table shows", expanded=True):
                st.markdown("""
One row per final-layer panel of the grid on the left. **Mean/median ρ** summarize how
well that model's per-accent structure tracks listeners overall; **inversions** counts
its rust cells. The **order ρ** columns ask a different question — not whether each
model agrees with *humans*, but whether the models agree with *each other* about which
accents they capture well: rank the accents by ρ within each panel, then correlate the
rankings. High order-ρ means the accent-level profile replicates across architectures
and training regimes — the geometry is a property of the speech, not of any one model.
""")
    else:
        st.info("Per-accent correlation artifacts not found — run the multimodel "
                "pipeline (and perlang_layers.py) to fill in this section.")
