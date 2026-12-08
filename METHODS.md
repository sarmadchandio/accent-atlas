# Methods

## Dataset

The corpus consisted of controlled laboratory recordings of English sentences read
by 119 speakers across 21 first-language backgrounds (e.g., American, Russian,
Turkish, Korean, Hindi, French, and Brazilian Portuguese). Each speaker read a
fixed set of sentences yielding multiple utterances of the same sentences across
accents. Recordings were stored as single-channel WAV files. To ensure cross-accent
comparisons used identical materials, the corpus was restricted to the 49 sentences
common to all accents.

A second corpus, drawn from the Mozilla Common Voice project, was used only for a
separate, exploratory cross-*linguistic* check (see "Exploratory cross-language
structure"). It is labeled by language rather than English accent: for each of 75
languages with sufficient data, 50 clips were sampled at random (fixed seed), giving
3,750 clips. It does not contribute to the accent analyses or the interactive tool.

## Audio embeddings

Each recording was represented by a single 768-dimensional vector derived from
OpenAI's Whisper model (`whisper-small`), which is an encoder–decoder transformer
trained for multilingual speech recognition. Following the model's input
requirements, each clip was resampled to 16 kHz and converted to a spectrogram (a
standard time-by-frequency picture of the sound). Whisper processes every input in a
fixed 30-second window, so shorter recordings were padded with silence. We average
the model's internal features over the whole window to obtain one vector per
recording. (We compared averaging only the spoken portion against averaging the
entire window, and found the full window gave cleaner, more accent-distinguishing
representations, so the padded region is retained rather than discarded.)

## Comparisons

All comparisons between embeddings used cosine similarity, which measures the angle
between two vectors and is a standard way to compare high-dimensional representations
(cite).

Comparing these embeddings directly, however, tells us little. Whisper represents
every recording in a way that emphasizes what all speech has in common, so the
vectors for any two clips are already very similar to begin with. As a result, even
recordings from clearly different accents receive a uniformly high cosine similarity
(mean ≈ 0.98 in our data), and the variation that actually distinguishes accents is
swamped by this shared signal.

Therefore, before comparing, we standardize the vectors by subtracting the average
embedding, computed over the whole corpus, from each vector (cite Mu & Viswanath,
2018). This removes what is common among all recordings and lets us compare
similarity in relative terms. The range of similarities goes from −1 to 1. Because
the vectors are now expressed relative to the corpus average, a value of 0 marks a
typical pair — two recordings no more alike than any pair drawn at random; positive
values mean two recordings are more alike than average (approaching +1 when most
alike), and negative values mean they are less alike than average (approaching −1
when most dissimilar).

### Within-accent variation

This analysis measures how much the speakers of a given accent differ from one
another. For each accent, we go sentence by sentence and compare how the same
sentence was produced by different speakers, computing the cosine similarity between
every pair of speakers' recordings of that sentence. Pooling these matched-sentence
comparisons across all sentences yields a distribution of within-accent variation for
that accent, which we summarize by its mean and spread. Repeating this for every
accent lets us compare them. A tighter distribution means the accent's speakers are
more consistent with one another, while a wider one means they vary more.

### Across-accent comparison

This analysis measures how much two different accents differ from one another. For
each pair of accents, we compare the same sentence as produced by the two accents'
speakers, computing the cosine similarity between every cross-accent pair of
recordings of that sentence (one speaker from each accent). Pooling these
matched-sentence comparisons across all sentences yields a distribution of
between-accent similarity for that pair, which we summarize by its mean and spread.
Higher values indicate accents that sound more similar, lower values indicate accents
that are more distinct from each other.

### Bootstrapping confidence intervals

Both the within- and across-accent comparisons generate a distribution of cosine
similarities for each accent (or accent pair). To test whether two accents are
significantly different, we use bootstrapping. For an ordered pair (A, B) we took A's
within-accent distribution and the A–B between-accent distribution, resampled each
with replacement 1,000 times, and recorded the difference of their means,
`gap = mean_within(A) − mean_between(A, B)`, on every iteration. The 2.5th and 97.5th
percentiles of those 1,000 gaps form a 95% confidence interval.

If this interval crosses 0, the result is not statistically significant, i.e. we
cannot distinguish accents A and B. If all the values in the interval are positive or
negative, it implies the accents are significantly different. Positive values
indicate that A's speakers are more alike to each other than to B's speakers.
Negative values indicate that A's speakers are actually more alike to B's speakers
than to themselves. Within-accent variability requires at least two speakers, so gaps
are computed for the 13 accents that have them, each against the remaining 20.

## Embedding aggregation (visualizations and prototypes)

For the prototype heatmaps and the dimensionality-reduction plots, utterance-level
embeddings were aggregated at several levels. Sentence-level representations were
obtained by averaging, within an accent, all utterance embeddings of the same
sentence. Speaker-level representations were obtained by averaging all of a given
speaker's utterance embeddings. Accent-level prototypes were computed by a two-stage,
speaker-balanced average: each speaker's utterances were first averaged to a single
speaker vector, and these speaker vectors were then averaged within the accent. This
two-stage scheme prevents speakers who contributed more recordings from dominating
the accent prototype.

## Dimensionality reduction and visualization

To visualize the global structure of the embedding space, embeddings were projected
to three dimensions using Uniform Manifold Approximation and Projection (UMAP) with a
fixed random seed for reproducibility. Projections were produced at three
granularities—individual utterances, speaker averages, and sentence averages—and
rendered as interactive 3-D scatter plots colored by accent.

## Exploratory cross-language structure

As a sanity check on the embedding space, the Common Voice multilingual corpus was
used to verify that unrelated languages occupy distinct regions. An all-pairs
cosine-similarity matrix was computed over the 3,750 multilingual clips, from which
the most dissimilar language pairs and the lowest-similarity language for each
language were ranked. English clips were additionally compared among themselves to
identify the most dissimilar English pairs, which were used to select illustrative
example clips. This branch is exploratory and is independent of the accent analyses
and the interactive tool.

## Human accent-discrimination experiment

To test whether the structure the model recovers matches human perception, we compared
the embedding geometry against a behavioral accent-discrimination experiment. Fifty-one
participants each completed 160 AXB trials (8,160 in total): on each trial the
participant heard a *baseline* recording from accent A, followed by two comparison
recordings — one from accent A, one from a different accent B — and chose which of the
two matched the baseline's accent. All three recordings in a trial were of *different
sentences*, so the task requires abstracting the accent rather than matching the audio.
The 20 non-native accents appeared in all 380 ordered pairs (roughly 21 trials per
pair); the native American accent was not included in the experiment.

One design property shapes the analysis. When the baseline accent is represented by a
single talker in the stimulus set (8 of the 20 accents), the correct comparison clip is
necessarily spoken by the *same voice* as the baseline, and participants can answer from
voice identity alone (accuracy 88.6% on these trials, versus 54.7% when the match was a
different talker). The split is perfectly structural — same-voice trials are exactly the
single-talker-baseline trials, 40% of the data — so all analyses report the two trial
types separately, with the different-talker trials serving as the pure test of accent
perception.

The prediction: accent pairs that lie close together in the centered embedding space
should be the pairs humans confuse. We tested it at two levels.

*Pair level.* For each unordered accent pair we correlated human accuracy with the
pair's mean matched-sentence between-accent cosine (the same quantity as the
accent × accent similarity heatmap), separately for the two trial types.

*Trial level ("the model as a listener").* Each stimulus was mapped back to its corpus
recording (a handful of truncated stimulus filenames were resolved by longest-common-
prefix matching within the same speaker; 87 clips of one sentence absent from the
embedded corpus were dropped, leaving 7,643 of 8,160 trials, 93.7%). The model then
answered every trial with the same rule a participant follows: choose the comparison
clip whose centered-embedding cosine to the baseline is higher. This yields the model's
accuracy on the identical task, its trial-by-trial agreement with participants, and a
graded *decision margin* — cosine(baseline, match) − cosine(baseline, foil) — measuring
how easy each trial looks in the embedding space. Human accuracy and median reaction
time were examined as a function of this margin, and, as a random-effects check, the
margin–correctness correlation was computed within each participant and the 51
coefficients tested against zero with a Wilcoxon signed-rank test.

*Representational comparison (perceptual map).* Finally, the two geometries were
compared wholesale. The different-talker trials were aggregated into a symmetric
confusion grid — human accuracy for each unordered accent pair (162 of 190 pairs
observed; the 28 pairs of two single-talker accents have no different-talker trials) —
and converted to perceptual distances (chance accuracy = 0, perfect discrimination = 1;
below-chance cells clipped at 0). Three analyses used this grid. First, its *noise
ceiling*: participants were repeatedly split in half, the grid rebuilt from each half,
and the two half-grids correlated; the average split-half correlation, extrapolated to
the full sample with the Spearman–Brown formula, is the maximum correlation any model
could achieve against the grid. Second, a *Mantel test*: the correlation between the
human distance matrix and the model's (one minus the between-accent cosine), with
significance assessed by permuting accent labels (10,000 permutations) rather than
individual cells, since cells sharing an accent are not independent. Third, *maps*:
both distance matrices were projected to two dimensions with the same weighted
non-metric multidimensional scaling (Kruskal; SMACOF with isotonic-regression
disparities, missing cells given zero weight) and superimposed by Procrustes rotation,
which is legitimate because an MDS solution has no preferred orientation.

## Interactive comparison tool

The analyses were exposed through an interactive web application built with Streamlit,
comprising two pages. The first allows browsing of the laboratory corpus—selecting and
auditioning recordings by accent, speaker, and sentence, and viewing the precomputed
UMAP projections and the within-/between-accent and pairwise-significance heatmaps. The
second accepts a user-uploaded audio clip (WAV, MP3, or OGG), computes its Whisper
embedding through the identical extraction pipeline, and scores it against the
reference corpus.

For an uploaded clip, cosine similarities to all reference utterances were computed and
averaged per accent. To judge whether the clip was atypical of a given accent, each
accent's cached within-accent bootstrap similarity distribution was used to form a 95%
empirical confidence interval (its 2.5th and 97.5th percentiles); the clip's mean
similarity to that accent was flagged as significantly different when it fell outside
the interval. Results were presented as a ranked, audio-linked table together with the
per-accent significance assessment. The application caches the model and reference
embeddings so repeated queries reuse a single loaded model instance.

---

# Results

All numbers below come from `final-analysis.ipynb`, run on the 5,831 matched-sentence
recordings (119 speakers, 21 accents, the 49 sentences shared by every accent). Every
comparison holds the sentence constant, and all similarities are reported *after*
standardization (subtracting the corpus-average embedding), so they should be read
relative to a typical pair: **0** means two recordings are no more alike than any pair
drawn at random, **positive** means more alike than average, and **negative** means less
alike than average.

## Standardization was necessary

Before standardizing, the embeddings were nearly useless for comparison: the average
cosine similarity between any two recordings was **0.98**, regardless of accent. The model
represents every clip in a way that emphasizes what all speech has in common, so genuine
accent differences were buried under that shared signal. After subtracting the corpus
average, the mean similarity across all pairs fell to **0.01** — i.e., the "typical pair"
now sits at zero, and real structure (some pairs clearly above, some clearly below)
becomes visible. Every result that follows depends on this step.

As a check that the similarities are not just tracking how *long* people spoke, we measured
how much of the variation in recording duration is explained by which sentence was read
versus which accent the speaker had. Sentence accounts for **84%** of duration variation
and accent for only **4%**: people take about as long to read a given sentence whatever
their accent, so speaking rate is not driving the accent results.

## Within-accent consistency: how alike are speakers of the same accent?

For each accent we compared the same sentence as produced by different speakers of that
accent, computing the cosine similarity for every distinct speaker pair on every shared
sentence (49 sentences in total). Pooling those values gives a distribution of
within-accent similarity for that accent; the table reports its **mean** and **SD**
(standard deviation across all comparisons). **Speakers** is the number of speakers of
that accent in the corpus; **Comparisons** is how many matched sentence–speaker-pair
cosines enter the distribution — for an accent with *n* speakers this is
C(*n*, 2) × 49 (e.g. German has 2 speakers → 1 pair × 49 = 49 comparisons; American has
26 → 325 pairs × 49 = 15,925). Only accents with at least two speakers can be summarized;
13 accents qualify.

| Accent | Mean | SD | Speakers | Comparisons |
|---|---:|---:|---:|---:|
| American | +0.73 | 0.17 | 26 | 15,925 |
| Russian | +0.63 | 0.18 | 5 | 490 |
| German | +0.62 | 0.18 | 2 | 49 |
| Japanese | +0.61 | 0.19 | 3 | 147 |
| Chinese (Cantonese) | +0.55 | 0.27 | 10 | 2,205 |
| Hebrew | +0.55 | 0.25 | 4 | 294 |
| Chinese (Mandarin) | +0.54 | 0.25 | 13 | 3,822 |
| Brazilian Portuguese | +0.53 | 0.26 | 5 | 490 |
| Turkish | +0.50 | 0.28 | 13 | 3,822 |
| Hindi | +0.50 | 0.29 | 5 | 490 |
| Spanish | +0.49 | 0.28 | 11 | 2,695 |
| Korean | +0.49 | 0.28 | 10 | 2,205 |
| Vietnamese | +0.46 | 0.28 | 4 | 294 |

American speakers are by far the most alike one another (+0.73, SD 0.17) — unsurprising
for native speakers of the target language, who share the fewest competing first-language
influences — and contribute the largest sample (26 speakers, 15,925 comparisons). Russian,
German, and Japanese also cluster tightly (means ≈ +0.61–0.63) on modest speaker counts.
The accents at the bottom (Vietnamese, Korean, Spanish, around +0.46–0.49) are the most
internally varied in mean similarity; several of them also show the widest SDs (≈ 0.27–0.29),
meaning individual speaker pairs on the same sentence often land far from the accent average
— consistent with a wider range of proficiency levels or regional backgrounds within those
groups. German's estimate rests on only two speakers (49 comparisons), so its high mean
(+0.62) should be read cautiously.

## Across-accent comparison: which accents resemble which?

For every pair of accents we compared the same sentence across the two groups' speakers,
again averaging over all sentences. To ask whether two accents are genuinely
*distinguishable*, we used the **gap**:

> gap = (how alike A's speakers are to each other) − (how alike A's speakers are to B's)

A clearly positive gap means A's speakers are more like one another than like B's — the two
accents are distinct. A gap near zero means A is no more self-similar than it is similar to
B — the model cannot tell them apart. A **negative** gap is the striking case: A's speakers
are *more* like B's speakers than like their own — the two accents are, by this measure,
overlapping or nested.

Of the 260 ordered accent pairs, **228 (88%)** showed a statistically reliable gap.
Because the underlying similarity values are not fully independent, the confidence
intervals are narrow and significance is reached easily; the **size** of the gap, not
merely its significance, is what to read.

The most informative result is each accent's **closest neighbor** — the other accent it
most resembles (its smallest gap):

| Accent | Closest accent | Gap | Note |
|---|---|---|---|
| Hindi | Gujarati | −0.089 | more like Gujarati than itself |
| Chinese (Mandarin) | Chinese (Taiwanese) | −0.042 | more like Taiwanese than itself |
| Korean | Japanese | −0.033 | more like Japanese than itself |
| German | Greek | −0.031 | overlapping (not significant) |
| Hebrew | Greek | −0.030 | overlapping (not significant) |
| Spanish | French | −0.024 | more like French than itself |
| Vietnamese | Chinese (Cantonese) | −0.024 | overlapping (not significant) |
| Turkish | Russian | −0.007 | overlapping (not significant) |
| Brazilian Portuguese | French | +0.004 | essentially indistinguishable |
| Japanese | Chinese (Taiwanese) | +0.011 | nearly indistinguishable |
| Chinese (Cantonese) | Chinese (Taiwanese) | +0.023 | nearly indistinguishable |
| Russian | Greek | +0.033 | barely distinguishable |
| American | German | +0.234 | clearly distinct from everything |

The pattern is linguistically coherent. The strongest overlaps — the most negative gaps —
line up with shared first-language families and geography: **Hindi and Gujarati** (both
Indo-Aryan languages of India), **Mandarin and Taiwanese** Chinese, **Korean and Japanese**
(a long-noted areal similarity), and **Spanish and French** (Romance). In other words, when
two accents are hard to tell apart here, it is almost always because the speakers' native
languages are themselves related. American English sits apart from every other accent (its
smallest gap, to German, is still a large +0.234), consistent with it being the only group
of native speakers.

Fourteen pairs had outright negative gaps; the clearest are:

| Accent (speakers) → neighbor (speakers) | Gap |
|---|---|
| Hindi (n=5) → Gujarati (n=1) | −0.089 |
| Chinese (Mandarin) (n=13) → Chinese (Taiwanese) (n=1) | −0.042 |
| Korean (n=10) → Japanese (n=3) | −0.033 |
| German (n=2) → Greek (n=1) | −0.031 |
| Hebrew (n=4) → Greek (n=1) | −0.030 |
| Spanish (n=11) → French (n=1) | −0.024 |

A practical caveat: several neighbor accents are represented by a single speaker, so a
comparison "against Gujarati" is really a comparison against one Gujarati speaker. These
single-speaker neighbors are flagged in the full results and should be read as similarity
to that individual rather than to the accent as a whole.

## Human confusion mirrors the embedding geometry

The discrimination experiment behaves as the embedding space predicts, at every level of
analysis.

**Pair level.** Across accent pairs, human accuracy falls as the pair's between-accent
cosine rises: on the different-talker trials (the pure accent-perception test) the
correlation is r = −0.19 (p = .016; Spearman ρ = −0.17, p = .035) over 162 pairs. The
same slope appears on the same-voice trials (r = −0.19), shifted up by the voice-identity
advantage. The correlation is modest in size, but each pair's accuracy is estimated from
only ~20–25 trials, so much of the scatter is binomial noise.

**Trial level.** Answering the exact same trials by centered cosine, the model scores
62.4% overall — above chance but below the humans' 68.2%. The comparison inverts on the
two trial types, and informatively so: on the same-voice trials humans far exceed the
model (88.5% vs 68.4% — human listeners exploit voice identity better than a pooled
utterance embedding does), while on the different-talker trials, where accent is the only
cue, the model actually edges out the humans (58.3% vs 54.6%).

**The margin behaves like perceptual difficulty.** Binning trials by the model's decision
margin gives a clean psychometric pattern on the accent-only trials: human accuracy rises
monotonically with the margin, crosses 50% almost exactly where the margin crosses zero,
and — most tellingly — drops *below chance* (≈ 46%) on the trials where the model is
confidently wrong. Humans and model do not merely succeed at similar rates; they are
fooled by the same trials. The effect holds within individuals: the margin–correctness
correlation is positive for 46 of 51 participants (mean r = +0.10, Wilcoxon
p = 3.2 × 10⁻⁸). Median reaction times show the same split as accuracy — ~7.0 s on
same-voice trials against ~8.5 s on accent-only trials — but do not vary systematically
with the margin.

**The two geometries agree, relative to what the data can support.** Comparing the
matrices wholesale, the human perceptual distances correlate with the model's at
r = +0.19 (Spearman ρ = +0.17; Mantel test by accent-label permutation, p = .021). That
number must be read against the grid's noise ceiling: the human data agree with
*themselves* at only r ≈ 0.31 per split half — ≈ 0.47 after Spearman–Brown correction —
because each cell rests on ~30 binary trials. Against that ceiling, the model captures
roughly **40% of the explainable perceptual structure**. The Procrustes-aligned MDS maps
visualize the same comparison (alignment correlation 0.54): the model map is the cleaner
of the two (stress 0.17 vs 0.25) and shows its familiar family structure, while the human
map — noisier, as the ceiling predicts — preserves the same coarse neighborhoods (the
East-Asian bloc, the Romance pairing) with individual accents displaced.

Together these results ground the embedding analysis perceptually: the distances the
model assigns between accents predict which accents human listeners can and cannot tell
apart, down to the level of individual trials — and the residual disagreement is largely
bounded by the reliability of the behavioral measurement itself, not by structure the
model gets wrong.

## How to read the figures

The dashboard's "Paper Analysis" page presents these results as three kinds of figure.

**1. The accent × accent similarity heatmap.** Each cell is the average matched-sentence
similarity between the row accent and the column accent; the diagonal is the
within-accent value from the table above. Colour encodes the number — warm for high
similarity, cool for low. Read it two ways:

- *Down the diagonal:* bright diagonal cells are internally consistent accents. The
  American cell is the brightest (+0.73); the Vietnamese and Korean cells are dimmer
  (≈ +0.46–0.49).
- *Across a row:* scan for the warmest off-diagonal cell to find an accent's nearest
  neighbour. *Example:* in the Hindi row, the Gujarati cell (+0.59) is warmer than most of
  Hindi's own neighbours and close to Hindi's diagonal — the visual signature of two
  accents that overlap. The same shows up for the Mandarin row at the Taiwanese column and
  the Korean row at the Japanese column. Cool, uniform rows (e.g. American) mean an accent
  that stands apart from everything else.

**2. The gap heatmap.** Same layout, but each cell shows the *gap* (row accent's
self-similarity minus its similarity to the column accent) rather than the raw similarity.
Here the diagonal is blank, large positive (warm) cells mean "the row accent is clearly
distinct from this column accent", and **negative (cool) cells are the interesting ones —
the row accent is more like that column accent than like itself.** Two overlays make the
key results readable at a glance:

- **A blue box marks each row's closest neighbour** — the single cell with the smallest
  gap in that row (exactly one per row). These are the pairs summarised in the
  closest-neighbour table above.
- **A black outline marks non-significant pairs** (the 95% CI crosses 0), so they can be
  set aside.

Keep the single-speaker caveat in mind when reading the blue boxes: many of the most
negative gaps point to accents with only one speaker (Gujarati, Chinese-Taiwanese, Greek,
French), where the "accent" is really one individual, whereas a handful of blue boxes land
on genuine multi-speaker accents (Korean → Japanese, Vietnamese → Chinese-Cantonese,
Turkish → Russian) and carry more weight — see the closest-neighbour table above for each
accent's speaker count. *Example:* the Korean row is mostly warm, but the Japanese cell is
cool and negative (−0.033) and blue-boxed — Korean speakers, on these recordings, pattern
slightly closer to Japanese speakers than to each other. *Example:* the entire American row
is warm, its blue box sitting at its *smallest* (still large, +0.234) gap to German — the
picture of an accent distinct from all others.

**3. The UMAP scatter plots.** These compress the 768-dimensional embeddings into an
interactive 3-D map, coloured by accent, at two levels: one point per recording, and one
point per speaker (their recordings averaged). Points that sit near each other are similar;
tight same-colour clumps mean an accent whose speakers group together, and colours that
bleed into one another mean accents the model finds hard to separate. *Example:* American
speakers form a compact, well-separated cluster, matching their high diagonal value, whereas
the South Asian and East Asian accents sit in overlapping neighbourhoods — the same
family-level grouping seen as negative gaps in the heatmap. The plots are exploratory:
UMAP can distort large-scale distances, so they are best used to *see* the groupings that
the heatmaps and gaps quantify, not to measure them.

**4. The human-experiment figures.** Two figures link the embeddings to perception. The
*pair scatter* plots one point per accent pair — between-accent cosine on the x-axis,
human accuracy on the y-axis, different-talker and same-voice trials as separate panels —
and the downward trend line is the headline correlation: pairs the model puts close
together are the pairs humans confuse. The *psychometric curves* plot human accuracy (and
median reaction time) against the model's per-trial decision margin; read the accent-only
(different-talker) curve left to right as "the easier the trial looks in the embedding,
the more often humans get it right", crossing chance where the margin crosses zero.

---

## Implementation status and planned analyses

This section records the completion state of each component, to distinguish finished
analyses from scaffolding present in the codebase but not yet run.

**Completed and reproducible.** The full paper analysis is computed end-to-end in
`final-analysis.ipynb`: embedding loading; the standardization (centering) of embeddings;
within- and between-accent matched-sentence similarity distributions; accent × accent
heatmaps; the within−between gap bootstrap and its confidence intervals; the UMAP
projections; and the comparison against the human accent-discrimination experiment
(pair-level correlation, trial-level model-as-listener, and per-participant margin
analysis). The dashboard's "Paper Analysis" page renders these artifacts. The
exploratory cross-language ranking and the other dashboard pages remain available
separately.

**Pending alignment.** The "Our Dataset" dashboard heatmaps and the upload-scoring CIs
still use the earlier computations (speaker-averaged within/between similarity and the
clip-pooled bootstrap), not yet swapped to the matched-sentence + gap method described
above. The UMAP HTML exports are likewise still on the earlier scale.

**Planned but not completed (present only as non-functional scaffolding).**

- *Noise-robustness experiment.* A speech-in-noise variant of the laboratory corpus
  was generated using a four-minute multi-talker babble masker: each clean utterance
  was padded with 400 ms of silence on each side, mixed with a randomly selected babble
  segment gated by a linear onset/offset envelope (25 ms lead-in, 50 ms ramp) at a 4 dB
  signal-to-noise ratio, and attenuated to prevent clipping. This produced 4,559
  noise-mixed files (of 5,857 clean recordings). However, the noise-mixed clips have
  **not** yet been embedded or compared to their clean counterparts; the intended
  robustness analysis remains to be run.
