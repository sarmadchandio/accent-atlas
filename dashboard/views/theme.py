"""Dashboard theme: the "atlas chrome" look (from the theme-picker page itself).

Warm off-white ground, white cards with hairline borders, ink text, indigo accent;
Newsreader serif headings, IBM Plex Sans body, IBM Plex Mono labels. Importing this
module registers and activates the "journal" Plotly template so every figure inherits
fonts/grid/background; the palettes below are for explicit color choices.

Chart palette (indigo/rust/teal on #FAFAF7) is CVD-validated: all-pairs ΔE ≥ 9.0,
normal-vision ΔE ≥ 19.7, contrast ≥ 3:1.
"""
import plotly.graph_objects as go
import plotly.io as pio

# core chrome (mirrors .streamlit/config.toml + app.py CSS)
INK = "#1D2025"
MUTED = "#5B6069"
BG = "#FAFAF7"
SURFACE = "#FFFFFF"
PANEL = "#F3F3EE"
HAIR = "#E5E5DE"

ACCENT = "#4656C4"        # indigo — primary series / accent
CONTRAST = "#C2622D"      # rust — contrast series (same-talker, singletons, disagreement)
THIRD = "#0C8A74"         # teal — third categorical slot (HuBERT in model charts)
GRAY = "#9C988C"          # de-emphasized marks

# condition colors, used consistently everywhere two conditions appear
COND = {"different-talker": ACCENT, "same-talker": CONTRAST}

# sequential ramp (magnitude: similarity heatmaps) — light -> dark indigo
SEQ = ["#F4F5FC", "#E2E6F8", "#C5CCF0", "#A0ABE5", "#7A88D8", "#5665C9", "#3B49AC", "#28338A"]

# diverging ramps (polarity), warm-neutral midpoint.
# gap heatmap: negative (blends in, rust) -> 0 -> positive (separates, indigo)
DIV_LOW_HIGH = ["#8A3F14", "#C2622D", "#DFA579", "#F4F3EE", "#A0ABE5", "#5665C9", "#3B49AC"]
# residual map: negative (model over-separates, indigo) -> 0 -> positive (blind spot, rust)
DIV_HIGH_LOW = list(reversed(DIV_LOW_HIGH))

FONT = '"IBM Plex Sans", "Source Sans Pro", sans-serif'
MONO = '"IBM Plex Mono", ui-monospace, monospace'

pio.templates["journal"] = go.layout.Template(
    layout=dict(
        font=dict(family=FONT, size=13, color=INK),
        title=dict(font=dict(family=FONT, size=15, color=INK)),
        paper_bgcolor=SURFACE,          # matches the white graph cards exactly
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=[ACCENT, CONTRAST, THIRD, "#B08A2E", "#7B5EA7", "#4E8F5B"],
        xaxis=dict(gridcolor=HAIR, zerolinecolor=HAIR, linecolor=HAIR,
                   tickcolor=HAIR, title_font_size=13),
        yaxis=dict(gridcolor=HAIR, zerolinecolor=HAIR, linecolor=HAIR,
                   tickcolor=HAIR, title_font_size=13),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=SURFACE, font=dict(family=FONT, color=INK), bordercolor=HAIR),
        margin=dict(l=10, r=10, t=30, b=10),
        coloraxis=dict(colorbar=dict(outlinewidth=0, thickness=12,
                                     tickfont=dict(size=11, color=MUTED))),
    )
)
pio.templates.default = "simple_white+journal"

# st.plotly_chart defaults to theme="streamlit", which repaints the chart canvas with
# the page background and its own colorway — clashing with the white graph cards and
# this template. Route every call through theme=None so the journal template (with its
# transparent canvas) is the single source of truth.
import streamlit as st  # noqa: E402

_orig_plotly_chart = st.plotly_chart


def _themed_plotly_chart(fig, *args, **kwargs):
    kwargs.setdefault("theme", None)
    # Streamlit 1.45 injects its own theme as the figure's *template* even with
    # theme=None (verified empirically), and template values lose to explicit layout
    # values — so stamp the journal essentials explicitly on every figure.
    try:
        fig.update_layout(
            paper_bgcolor=SURFACE,
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT, color=INK, size=13),
            hoverlabel=dict(bgcolor=SURFACE, bordercolor=HAIR,
                            font=dict(family=FONT, color=INK)),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(gridcolor=HAIR, zerolinecolor=HAIR, linecolor=HAIR, tickcolor=HAIR),
            yaxis=dict(gridcolor=HAIR, zerolinecolor=HAIR, linecolor=HAIR, tickcolor=HAIR),
        )
    except Exception:
        pass
    return _orig_plotly_chart(fig, *args, **kwargs)


if getattr(st.plotly_chart, "__name__", "") != "_themed_plotly_chart":
    st.plotly_chart = _themed_plotly_chart
