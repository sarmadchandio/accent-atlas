# The ~0.95 similarity problem: what it is, whether it's real, and how to fix it

*Findings combining a literature review (cited primary sources) with an experiment on this
project's own embeddings. The literature search's automated fact-checker hit an API rate
limit, so citations below are to the canonical peer-reviewed sources directly; the
on-our-data numbers are the verified evidence.*

---

## 1. What you're facing — the name and the cause

The phenomenon is **anisotropy** (a.k.a. the **representation degeneration problem**). The
embeddings of a deep network do **not** fill the vector space; they occupy a narrow cone
pointed in one shared direction. Two consequences:

- a large **common mean component** shared by (almost) every vector, and
- a few **dominant / "rogue" high-variance dimensions**.

Cosine similarity is then dominated by that shared component, so *any* two vectors look
~0.8–0.99 similar and real differences are squeezed into the last decimal.

**On our data this is extreme and measured, not hypothetical:**

| Diagnostic | full-pool embeddings | masked embeddings |
|---|---|---|
| ‖global mean‖ / avg‖embedding‖ | **0.991** | 0.907 |
| variance in top-1 PC | 38.5% | — |
| variance in top-3 PCs | 63.6% | — |
| raw within- vs between-accent cosine **gap** | **0.005** | 0.014 |

A within-vs-between gap of 0.005 means raw cosine can barely tell a same-accent pair from a
different-accent pair. **Masking the padding did not fix this** — anisotropy is a separate,
deeper issue than the 30-second padding.

**Documented everywhere, in both fields:**
- NLP: Ethayarajh, *How Contextual are Contextualized Word Representations?*, EMNLP 2019
  (BERT/ELMo/GPT-2 anisotropic in every layer); Gao et al., *Representation Degeneration
  Problem*, ICLR 2019 (coined the term; caused by a degenerate singular spectrum);
  Mu & Viswanath, *All-but-the-Top*, ICLR 2018 (large common mean vector, energy in a tiny
  subspace).
- Speech/speaker: the same property is why speaker-verification systems never score raw
  encoder outputs — they center, LDA, length-normalize, then PLDA (BUT VoxCeleb system,
  Zeinali et al. 2019; Wang et al., Interspeech 2022).

---

## 2. Is it even a problem? The honest answer: *it depends on the task* — and your task is the one where it matters

There is a genuine published **debate**, and the resolution is task-dependent:

- **"It's overstated" camp.** Cai et al., *Isotropy in the Contextual Embedding Space*,
  ICLR 2021 — the space is **locally isotropic** (isotropic inside clusters) even if globally
  anisotropic. Follow-ups (arXiv 2109.13304; 2311.05928, EACL 2024) find **isotropy-calibration
  methods give no consistent downstream improvement**, i.e. anisotropy doesn't necessarily hurt.
- **"It's incompatible with clustering" framing.** An EACL-2024 analysis (arXiv 2402.03191)
  argues isotropy and clustering are *mathematically at odds*: anisotropy actually **helps**
  classification/clustering, while **isotropy helps ranking / similarity / retrieval**.

**The reconciliation — and why it lands on "yes, fix it" for you:** anisotropy is fine (even
helpful) when you feed embeddings to a *classifier*. It is harmful when you read structure
**directly off cosine similarities** — ranking, retrieval, similarity heatmaps, significance
tests on cosine. That second case is *exactly* this project (accent-similarity matrices,
cosine-based bootstrap tests, the dashboard's per-accent cosine scores).

Our experiment shows both halves at once:
- The accent **signal survives** raw — a nearest-centroid classifier already hits **47.7%**
  (chance = 8.3%). So the data is *not* broken and the accents are *not* genuinely 95% alike.
- But the **cosine values are uninterpretable** raw (gap 0.005). The numbers in your
  similarity heatmaps were measuring the shared common direction, not accent.

So: **can we call it an issue?** For your cosine-similarity comparisons, yes — a real one.
For "is there accent information at all," no — it's there, just buried.

---

## 3. The menu of fixes — how each works, with the on-our-data result

Evaluated by speaker-disjoint accent recovery (transforms fit on train speakers only,
nearest-cosine-centroid, 12 accents, chance 8.3%):

| Fix | What it does | Accent acc. | within−between gap | Source |
|---|---|---|---|---|
| raw | L2-normalize only | 47.7% | 0.005 | — |
| **mean-centering** | subtract global mean, then cosine | 51.8% | 0.244 | universal baseline |
| standardization | z-score each dim | 61.9% | 0.299 | — |
| all-but-the-top (k=1) | center + drop top-1 PC | 57.7% | 0.282 | Mu & Viswanath 2018 |
| all-but-the-top (k=2) | center + drop top-2 PCs (rule: D≈d/100≈7) | 66.6% | 0.221 | Mu & Viswanath 2018 |
| **PCA-whitening** | center + decorrelate + equalize variance | **74.1%** | 0.039 | Su et al. 2021 (BERT-whitening) |
| LDA (supervised) | project onto accent-discriminative axes | **76.7%** | 0.951 | speaker-ID standard |

Others in the literature, not separately benchmarked here:
- **Length normalization** — divide by L2 norm; already implicit in cosine; the standard final
  step in speaker verification (Wang et al. 2022 show it still reduces error even for modern
  embeddings).
- **ZCA whitening** — like PCA-whitening but rotates back to the original axes (keeps
  dimensions interpretable); similar effect.
- **BERT-flow** (Li et al., EMNLP 2020) — a normalizing flow mapping embeddings to a Gaussian;
  **largely superseded by whitening**, which is simpler and as good (Su et al. 2021).
- **PLDA** — probabilistic scoring back-end; the speaker-verification gold standard, but
  supervised and overkill for unsupervised accent comparison. Cosine after centering+LN is a
  special case of PLDA (arXiv 2204.10523).
- **Contrastive fine-tuning** (SimCSE, Gao et al., EMNLP 2021) — fixes anisotropy *at the
  source* by flattening the singular spectrum during training; most powerful but requires
  retraining.

Note PCA-whitening's tiny *absolute* gap (0.039) yet best unsupervised accuracy: whitening
makes the **direction** discriminative even though absolute cosines sit near 0. This is why
classification accuracy, not the raw cosine gap, is the right yardstick.

---

## 4. The standard pipeline in speech/speaker work

The widely used, textbook order before scoring speaker/accent embeddings is:

> **centering → LDA → length-normalization → PLDA (or cosine)**

(Kaldi/BUT VoxCeleb recipes; Zeinali et al. 2019.) For modern large-margin embeddings
(ECAPA-TDNN), Wang et al. (Interspeech 2022) show **cosine after centering + length-norm**
rivals PLDA, so the heavy back-end is increasingly optional. The **unsupervised** reduction
(no labels) drops LDA and PLDA:

> **center → (whiten) → length-normalize → cosine**

---

## 5. Bottom line — recommended fix and order of operations

- **Single most widely used minimal fix:** **mean-centering + length-normalization before
  cosine.** This is the universal first move in *both* NLP and speaker verification. Do this
  at minimum; it is one line and removes the worst of the artifact.
- **Strongest unsupervised option on your data:** **whitening** (center → PCA-whiten →
  L2-normalize → cosine) — +26 points of accent recovery over raw (48% → 74%). This is the
  BERT-whitening recipe (Su et al. 2021).
- **If you use accent labels:** add **LDA** (best here, 77%) — but with only 3–13 speakers per
  accent, fit it under cross-validation to avoid overfitting.

**Recommended order of operations for this project:**
1. Extract the masked ("audio-only") embeddings for the full dataset (as planned).
2. Estimate the transform (mean, and PCA/whitening or LDA) on a **training split only** —
   never on the pairs you'll test — so the significance tests aren't leaky.
3. Apply: **center → [whiten] → L2-normalize → cosine.**
4. **Drop the `[0.8, 1]` rescaling** in the analysis/dashboard. It's a cosmetic linear stretch
   that does not address anisotropy and makes the numbers look more meaningful than they are.
5. Re-run the similarity heatmaps and bootstrap significance tests on the transformed
   embeddings.

## 6. Masked re-confirmation (436 clips, both poolings on the same clips)

The method ranking was re-run on **masked** embeddings (speaker-disjoint, 12 accents, chance 8.3%):

| Method | MASKED | FULL-POOL |
|---|---|---|
| raw | 36.3% | 53.1% |
| center | 44.1% | 56.1% |
| standardize | 63.6% | 59.5% |
| all-but-the-top (k=1) | 54.9% | 59.3% |
| all-but-the-top (k=2) | 58.1% | 62.0% |
| **PCA-whitening** | **69.5%** | 68.6% |
| LDA (supervised) | 68.3% | 74.1% |

Masked ‖mean‖/avg‖emb‖ on this sample = 0.939 (anisotropy persists).

**Confirmed:** normalization is essential on masked too (raw 36% → whitening 70%), whitening is
again the best *unsupervised* method, and `center → whiten → L2-norm → cosine` stands.

**New, important caveat:** masking does **not** improve accent discrimination. After
normalization, masked and full-pool are within fold-noise of each other (whitening 69.5 vs 68.6),
and full-pool is marginally ahead at raw/center/LDA. The padding removed by masking was not pure
noise — via the encoder's bidirectional attention it carried a usable global summary. So masking's
value is **methodological correctness and interpretability** (honest speech-only embeddings; no
length confound for variable-length Common Voice / the noise experiment) — **not** an accuracy
gain on the matched lab-accent task. The normalization (~+30 points) matters far more than the
pooling choice.

## 7. Does a short-audio model (no 30s padding) fix it? No.

Re-ran the same analysis (same 436 clips) with variable-length self-supervised encoders that
take short audio with no fixed window / no padding, mean-pooling the **last** layer:

| Method | Whisper masked | Whisper full | wav2vec2-base | HuBERT-base |
|---|---|---|---|---|
| raw | 36.3% | 53.1% | 35.6% | 44.8% |
| center | 44.1% | 56.1% | 37.4% | 44.6% |
| standardize | 63.6% | 59.5% | 39.2% | 56.9% |
| all-but-the-top (k=2) | 58.1% | 62.0% | 30.7% | 51.7% |
| PCA-whitening | 69.5% | 68.6% | 41.1% | 54.3% |
| LDA | 68.3% | 74.1% | 41.9% | 57.3% |
| ‖mean‖/‖emb‖ | 0.939 | 0.991 | 0.959 | 0.913 |
| PC1 var | — | 38.5% | 24.5% | 24.0% |

Conclusions: (a) anisotropy is **not** caused by Whisper's 30s padding — short, no-padding models
are still anisotropic (‖mean‖/‖emb‖ 0.91–0.96); it is intrinsic to mean-pooled SSL speech
embeddings. (b) wav2vec2/HuBERT are **worse** at accent separation than Whisper-small here
(≤57% vs 68–74%). (c) Normalization still helps in every model.

Caveats: last-layer mean-pool **undersells** wav2vec2/HuBERT — middle layers (~6–9/12) carry more
phonetic/accent info (SUPERB uses a learned layer-weighted sum); a middle layer could change their
numbers. The purpose-built model for this task — **ECAPA-TDNN** (trained on ~3s crops for speaker
embeddings + cosine) — was **not** tested (needs speechbrain + torchaudio); it is the most likely
to show low anisotropy and high separation.
