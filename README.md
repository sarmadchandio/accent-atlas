# Accent Atlas

Where do English accents sit in a speech model's embedding space, and does that geometry
match what human listeners hear?

This repository has the analysis behind the paper and **Accent Atlas**, the interactive
Streamlit dashboard that presents it. The corpus is lab recordings of the same English
sentences read by 119 speakers from 21 first-language backgrounds. Each recording becomes
one embedding vector. Accents are compared with matched-sentence cosine similarity, and the
resulting geometry is tested against a human accent-discrimination experiment.

**What's included:** all the code, the notebooks, and a public data bundle (`data/`, ~54 MB):
every precomputed result the dashboard shows, plus one embedding per recording. So the
dashboard runs straight from a clone.

**What isn't:** the audio recordings and the trial-level listening-experiment data. Without
the audio, the corpus audio players are hidden. Everything else, including "Compare Your
Audio", still works.

**License:** code under [MIT](LICENSE). Data and documentation under
[CC BY 4.0](data/LICENSE.md). Please cite the paper if you use either.

---

## Contents

1. [The analysis in brief](#the-analysis-in-brief)
2. [The dashboard](#the-dashboard)
3. [Repository layout](#repository-layout)
4. [Running it](#running-it)
5. [Hosting and embedding on a website](#hosting-and-embedding-on-a-website)
6. [Reproducing the analysis](#reproducing-the-analysis)
7. [Data layout](#data-layout)
8. [Further reading](#further-reading)

---

## The analysis in brief

The full write-up, with tables, is in [`METHODS.md`](METHODS.md). The canonical code is
[`final-analysis.ipynb`](final-analysis.ipynb).

### 1. Corpus

- **5,831 recordings**: 119 speakers, 21 accents, restricted to the **49 sentences every
  accent read**, so each comparison holds the sentence fixed.
- Accents: American (the only native group), Brazilian Portuguese, Chinese (Cantonese,
  Mandarin, Singaporean, Taiwanese), French, German, Gishu, Greek, Gujarati, Hebrew, Hindi,
  Indonesian, Japanese, Korean, Runyankore, Russian, Spanish, Turkish, Vietnamese.
- Speaking rate is not a confound: sentence explains 84% of duration variance and accent
  only 4%.

### 2. Embeddings

Each clip is resampled to 16 kHz and passed through a speech model. The hidden states are
mean-pooled into one 768-dimensional vector per recording.

- **Primary model:** Whisper (`openai/whisper-small`) encoder. Whisper pads every clip to a
  30-second window, and pooling over the whole window (padding included) gave cleaner accent
  separation than pooling only the speech.
- **Replication models:** wav2vec 2.0 (`facebook/wav2vec2-base`) and HuBERT
  (`facebook/hubert-base-ls960`), with every layer extracted (see `multimodel/`).

### 3. Standardization (centering)

Raw embeddings are strongly **anisotropic**: all vectors point in nearly the same direction,
so any two clips have cosine ≈ 0.98 whatever their accent. Subtracting the corpus-mean
vector before taking cosines (Mu & Viswanath, 2018) removes that shared component.
Afterwards a typical pair scores ≈ 0, a positive score means "more alike than average" and
a negative score means "less alike". Everything below depends on this step. The evidence
and literature are in [`ANISOTROPY_FINDINGS.md`](ANISOTROPY_FINDINGS.md), and the transform
is in [`embedding_norm.py`](embedding_norm.py).

### 4. Matched-sentence similarity

- **Within accent:** cosine between every pair of same-accent speakers reading the *same*
  sentence, pooled over sentences. American speakers are the most consistent (+0.73).
  Vietnamese, Korean and Spanish are the most varied (≈ +0.46–0.49).
- **Between accents:** the same comparison, but with one speaker from each of two accents.
  These values fill the accent × accent heatmap.

### 5. Are two accents distinguishable? (gap bootstrap)

For an ordered pair (A, B):

```
gap = mean_within(A) − mean_between(A, B)
```

A 95% CI comes from 1,000 bootstrap resamples. A positive gap means A's speakers resemble
each other more than they resemble B's. A **negative** gap means A's speakers are closer to
B's than to their own. Within-accent similarity needs at least two speakers, so this is
computed for the 13 accents that have them.

The closest neighbors follow language families: Hindi→Gujarati, Mandarin→Taiwanese,
Korean→Japanese and Spanish→French all have negative gaps. American stands apart from every
other accent: its smallest gap, to German, is +0.23.

### 6. Human accent discrimination (AXB)

**51 participants × 160 trials = 8,160 trials.** On each trial a listener hears a baseline
clip from accent A, then two clips (one from A, one from B) and picks the one that matches.
All three clips are *different sentences*. When the baseline accent has only one talker, the
correct answer is the same voice, so those **same-voice** trials (40%) are analyzed
separately from the **different-talker** trials, which are the pure accent test.

The embedding geometry is tested at three levels:

| Level | Test | Whisper result |
|---|---|---|
| Pair | human accuracy vs. between-accent cosine, 162 pairs | r = −0.19, p = .016 |
| Trial | the model answers each trial by picking the clip with the higher cosine to the baseline | model 62.4% vs. human 68.2%; on different-talker trials model 58.3% vs. human 54.6% |
| Trial | human accuracy vs. the model's decision margin | accuracy rises with the margin and falls *below chance* where the model is confidently wrong; positive for 46/51 participants (Wilcoxon p = 3×10⁻⁸) |
| Matrix | Mantel test, human vs. model distance matrices | r = +0.19, p = .021, against a noise ceiling of ≈ 0.47, so the model captures ~40% of the explainable structure |

The two geometries are also drawn as maps: weighted non-metric MDS of each matrix, aligned by
Procrustes rotation.

### 7. Model and layer comparison

`multimodel/analysis_pipeline.py` reruns the whole analysis for any (model, layer) on the
identical recording set. Each model is centered on its own mean.

| Model (layer) | Gap | AXB accuracy | Mantel r (share of ceiling) |
|---|---:|---:|---:|
| Whisper, final encoder layer (paper) | +0.137 | 62.4% | +0.19 (~41%) |
| Whisper, layer 8 (best gap) | +0.210 | 64.8% | Mantel peaks at layers 4–5 (+0.28) |
| wav2vec 2.0, layer 0 | +0.070 | 72.4% | +0.334 (~71%) |
| HuBERT, layer 0 | +0.085 | 72.9% | +0.338 (~71%) |

The accent geometry replicates across all three models. The self-supervised models peak at
their convolutional front end (layer 0) and track human perception more closely than Whisper.
Whisper's final layer understates what Whisper's intermediate layers capture.

---

## The dashboard

**Accent Atlas** is a Streamlit app (`dashboard/app.py`) with three tabs. On the lab server
it runs at `http://obelix.cs.uiowa.edu:8505`. Every chart has a "how to read this" explainer
next to it.

### Tab 1: Paper Analysis (`views/paper_analysis.py`)

The paper's results in order. A sidebar picks the **embedding model** and **layer** (default:
Whisper, layer 12 = the paper's numbers).

| Section | What it shows |
|---|---|
| Listen to the corpus | play any recording by accent, speaker and sentence |
| 1 · Corpus and standardization | speakers per accent, duration checks, raw vs. centered cosine distributions |
| 2 · Matched-sentence similarity | accent × accent heatmap (diagonal = within-accent consistency, rows = nearest neighbors) |
| 3 · Gap bootstrap | significance heatmap, each accent's closest neighbor, American vs. every other accent |
| 4 · UMAP | 2-D/3-D projections of the centered space, colored by accent or language family |
| 5 · Human vs. embedding | per-accent human accuracy, pair-level scatter, psychometric curve (accuracy and RT vs. model margin), Procrustes-aligned human and model MDS maps, per-accent agreement, residual map of the pairs where humans and model disagree |

### Tab 2: Model Comparison (`views/model_compare.py`)

- **Headline comparison:** gap, AXB accuracy and Mantel r for Whisper, wav2vec 2.0 and HuBERT.
- **Layer sweep:** each metric at every layer of every model, which shows how the layer was
  chosen.
- **Agreement with human perception** and **where accent lives in each model**.
- **Do the models agree with each other?** Correlations between the models' accent
  geometries.
- **Accent-by-accent agreement with human listeners:** a heatmap of Spearman ρ for 20 accents
  × 39 (model, layer) combinations, inversion bars (ρ < 0) and a summary table.

Models are discovered automatically from `data/paper_metrics{_suffix}.json`.

### Tab 3: Compare Your Audio (`views/compare.py`)

- **Your audio ↔ our dataset:** upload a WAV, MP3 or OGG clip. It is embedded with the same
  Whisper pipeline and centered with the corpus mean, then ranked against every accent. A clip
  is flagged as atypical of an accent when its mean similarity to that accent falls outside
  the accent's 95% within-accent bootstrap interval.
- **Your audio ↔ your audio:** the centered cosine similarity between two uploaded clips.

Uploads are written to a temporary file, embedded, and deleted immediately. The app never
stores what visitors upload.

### Implementation notes

- Theme: `.streamlit/config.toml` (paper-white ground, indigo accent) plus a CSS block in
  `app.py`. Streamlit 1.45 lets explicit layout values override its theme template, so
  `views/theme.py` patches `st.plotly_chart` to set backgrounds, fonts and axis colors on
  every figure.
- Heavy resources (Whisper, the embedding table, the normalizer) are loaded lazily and cached
  with `st.cache_resource`.
- The dashboard only *reads* precomputed artifacts (`data/paper_*`). It recomputes nothing
  except embeddings for uploaded clips.
- Old pages are kept in `dashboard/_retired/`.

---

## Repository layout

```
.
├── README.md                  this file
├── METHODS.md                 full methods + results write-up (paper text)
├── ANISOTROPY_FINDINGS.md     why embeddings are centered: diagnostics + literature
├── final-analysis.ipynb       canonical analysis → writes data/paper_* artifacts
├── analysis.ipynb             earlier exploratory notebook (superseded)
├── add-babble.ipynb           noise-mixing experiment (out of scope for the paper)
├── compute_embeddings.py      original Whisper embedding extraction
├── embedding_norm.py          EmbeddingNormalizer (center → L2) used by the dashboard
├── requirements.txt
├── LICENSE                    MIT (code); data/LICENSE.md = CC BY 4.0 (data)
├── Dockerfile                 container for Hugging Face Spaces / any Docker host
├── deploy/huggingface/        Space config + push_space.py
├── data/                      public data bundle (results + embeddings)
├── dashboard/
│   ├── app.py                 entry point, page chrome, the three tabs
│   ├── utils.py               model loading, embedding, similarity helpers
│   ├── run.sh / kill.sh       start / stop on the server (port 8505)
│   ├── .streamlit/config.toml
│   ├── views/
│   │   ├── paper_analysis.py  Tab 1
│   │   ├── model_compare.py   Tab 2
│   │   ├── compare.py         Tab 3
│   │   └── theme.py           shared Plotly template + palette
│   └── _retired/              old pages
└── multimodel/
    ├── extract_embeddings.py  all-layer embeddings → data/multimodel/{key}_layers.npz
    ├── analysis_pipeline.py   port of final-analysis.ipynb for any (model, layer)
    └── perlang_layers.py      per-accent human agreement at every layer
```

---

## Running it

Python 3.12. Put caches somewhere with space, because the models download from Hugging Face.

```bash
git clone https://github.com/sarmadchandio/accent-atlas.git
cd accent-atlas
python -m venv .venv
.venv/bin/pip install -r requirements.txt
export HF_HOME=/path/with/space/hf-cache

cd dashboard
bash run.sh            # starts Streamlit on port 8505, logs to streamlit.log, pid in pid.txt
# or in the foreground:
../.venv/bin/streamlit run app.py
```

`run.sh` stops the process listed in `pid.txt` first, so it doubles as a restart. Run the app
from inside `dashboard/`, because paths like `../data` are relative.

With Docker:

```bash
docker build -t accent-atlas .
docker run -p 7860:7860 accent-atlas      # → http://localhost:7860
```

## Hosting and embedding on a website

A Streamlit app needs a running server, so GitHub Pages can't host it. The repo ships ready
for **[Hugging Face Spaces](https://huggingface.co/spaces)**, which hosts it free with a
public URL. The free CPU tier (2 vCPU, 16 GB RAM) is enough for Whisper-small.

1. Get a Hugging Face account, then create a write token at
   <https://huggingface.co/settings/tokens>.
2. From the repo root:
   ```bash
   pip install huggingface_hub
   huggingface-cli login                                   # paste the token
   python deploy/huggingface/push_space.py <hf-username>/accent-atlas
   ```
   This uploads exactly what git tracks (code and public data), with the Spaces config from
   `deploy/huggingface/SPACE_README.md`. The first build takes ~10 minutes. Rerun the script
   after each commit to update the Space.
3. The app is then live at `https://huggingface.co/spaces/<hf-username>/accent-atlas`.

**Embedding it in another website** (a lab page, a personal site, a course page):

```html
<iframe
  src="https://<hf-username>-accent-atlas.hf.space/?embed=true"
  width="100%" height="1100" style="border:0" loading="lazy"
  title="Accent Atlas"></iframe>
```

`?embed=true` hides Streamlit's own toolbar. A free Space sleeps after 48 hours without
visitors and wakes up (in about a minute) on the next visit.

## Reproducing the analysis

```bash
# 1. Whisper embeddings for the corpus (original pipeline)
python compute_embeddings.py

# 2. Canonical Whisper analysis → data/paper_*.{json,csv,pkl}
jupyter nbconvert --to notebook --execute final-analysis.ipynb

# 3. Replication models: extract every layer (resumable, CPU-friendly)
python multimodel/extract_embeddings.py w2v2 hubert whisper --workers 8 --threads 6

# 4. Layer sweep, then a full artifact set per (model, layer)
cd multimodel
python analysis_pipeline.py w2v2 --sweep                 # → data/paper_layer_sweep.csv
python analysis_pipeline.py w2v2 --full --layer 0        # optional --suffix to name the set
python perlang_layers.py whisper
```

Artifacts from the replication runs are
suffixed `_w2v2`, `_hubert` or `_{key}_L{n}` and sit next to the unsuffixed Whisper ones.
Running the pipeline at Whisper layer 12 reproduces the notebook's numbers exactly, which
serves as a validation check.

## Data layout

**In this repo** (public bundle, CC BY 4.0; full listing in [`data/LICENSE.md`](data/LICENSE.md)):

| Path | Contents |
|---|---|
| `paper_*`, `graphs/paper_*.csv` | every precomputed result the dashboard reads |
| `emb_english_accents.pkl`, `emb_english_native.pkl` | Whisper embeddings per recording |
| `embedding_normalizer.pkl` | fitted center → L2 transform |
| `bootstrap_sent_sims_only.pkl`, `durations.csv` | bootstrap distributions, clip durations |

**Not distributed** (needed only to *recompute* the analysis; available from the authors
where the corpus license and participant consent allow):

| Path | Contents |
|---|---|
| `original-audios/*.wav` | lab corpus, named `{accent}_{speaker}_{SENTENCE}.wav` |
| `merged_discrimination.csv` | AXB trial-level behavioral data (51 participants) |
| `multimodel/{key}_layers.npz` | all-layer embeddings for each model |
| `mozilla-common-voice/` | exploratory cross-language corpus |

## Further reading

- [`METHODS.md`](METHODS.md): every method and result in paper form, plus a guide to reading
  each figure.
- [`ANISOTROPY_FINDINGS.md`](ANISOTROPY_FINDINGS.md): the cosine ≈ 0.98 problem, what causes
  it, and why centering is the fix.
