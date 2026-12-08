"""Accent Atlas — public dashboard entry point.

Two tabs: the paper's matched-sentence analysis (views/paper_analysis.py) and the
upload-and-compare tool (views/compare.py). Theme lives in .streamlit/config.toml
("Journal": paper-white ground, teal accent); serif headings and the content-width
cap are injected below.
"""
import streamlit as st

from views import theme  # noqa: F401  (activates the journal Plotly template)
from views import paper_analysis, compare, model_compare

st.set_page_config(page_title="Accent Atlas", page_icon="🎧", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
/* cap the content column so wide monitors don't stretch heatmaps edge-to-edge */
.stApp .block-container {max-width: 1380px; padding-top: 2.2rem;}
/* atlas chrome: serif display, Plex Sans body */
body {font-family: 'IBM Plex Sans', 'Source Sans Pro', sans-serif !important;}
h1, h2, h3 {font-family: 'Newsreader', Georgia, serif !important; font-weight: 600 !important;}
/* every graph sits in a white card with a hairline outline.
   No horizontal padding: Plotly sizes to the container width before CSS padding
   applies, so side padding makes the SVG overflow the card border. The chart's
   own template margins provide the inset; overflow:hidden respects the corners. */
div[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #E5E5DE;
    border-radius: 10px;
    overflow: hidden;
    padding: 8px 0 0;
}
div[data-testid="stPlotlyChart"] > div,
div[data-testid="stPlotlyChart"] .js-plotly-plot,
div[data-testid="stPlotlyChart"] .svg-container {
    background: transparent !important;
}
/* sidebar: panel ground with a hairline edge, matching the chrome */
section[data-testid="stSidebar"] {
    background: #F3F3EE;
    border-right: 1px solid #E5E5DE;
}
/* when an explainer box is the last element in a column, stretch it to the column's
   full height so side-by-side boxes end on the same line
   (chain: stColumn > stVerticalBlockBorderWrapper > stVerticalBlock > stExpander) */
div[data-testid="stColumn"] > div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stColumn"] > div[data-testid="stVerticalBlockBorderWrapper"]
  > div[data-testid="stVerticalBlock"] {
    height: 100%;
}
div[data-testid="stColumn"] div[data-testid="stVerticalBlock"]
  > div[data-testid="stExpander"]:last-child {
    flex-grow: 1;
}
div[data-testid="stColumn"] div[data-testid="stVerticalBlock"]
  > div[data-testid="stExpander"]:last-child > details {
    height: 100%;
}
/* explainer expanders ("how to read this"): indigo-tinted, visually distinct from graph cards */
div[data-testid="stExpander"] details {
    background: #EEF0FB;
    border: 1px solid #C5CCF0;
    border-radius: 10px;
}
div[data-testid="stExpander"] summary p {
    color: #3B49AC;
    font-weight: 600;
}
/* card treatment for the headline st.metric tiles: white surface, hairline border */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E5E5DE;
    border-radius: 10px;
    padding: 14px 18px;
}
div[data-testid="stMetric"] label p {
    font-family: 'IBM Plex Mono', ui-monospace, monospace !important;
    font-size: 11.5px !important;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #5B6069;
}
</style>
""", unsafe_allow_html=True)

st.title("Accent Atlas")
st.caption("How 21 English accents sit in Whisper's embedding space — and how you compare. "
           "Companion to the paper's matched-sentence analysis.")

tab_paper, tab_models, tab_compare = st.tabs(
    ["Paper Analysis", "Model Comparison", "Compare Your Audio"])
with tab_paper:
    paper_analysis.render()
with tab_models:
    model_compare.render()
with tab_compare:
    compare.render()
