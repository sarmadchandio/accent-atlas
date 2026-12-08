# Data license: CC BY 4.0

The files in this folder are released under the
[Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).
You may share and adapt them for any purpose, including commercially, as long as you
give appropriate credit, link to the license, and indicate if changes were made.

Copyright (c) 2026 Sarmad Chandio and the Accent Atlas contributors.

## What is here

Derived results only. **No audio recordings and no trial-level participant data are
included.**

| Files | Contents |
|---|---|
| `paper_metrics*.json`, `paper_gap_table*.csv`, `paper_between_matrix*.pkl` | corpus summary, gap bootstrap table, accent × accent similarity matrix |
| `paper_human_*` | human-experiment results aggregated to accents and accent pairs (accuracy, RSA, per-accent correlation, residuals) |
| `paper_psychometric_bins*.csv` | human accuracy and reaction time binned by the model's decision margin |
| `paper_layer_sweep.csv` | per-layer metrics for Whisper, wav2vec 2.0 and HuBERT |
| `paper_speakers_per_accent.csv`, `durations.csv` | corpus composition and per-recording durations |
| `emb_english_accents.pkl`, `emb_english_native.pkl` | one 768-d Whisper embedding per recording (pandas DataFrame) |
| `embedding_normalizer.pkl` | fitted center → L2 transform (`embedding_norm.EmbeddingNormalizer`) |
| `bootstrap_sent_sims_only.pkl` | within- and between-accent bootstrap similarity distributions |
| `graphs/paper_umap_*.csv`, `graphs/paper_human_model_maps*.csv` | UMAP coordinates; Procrustes-aligned MDS maps |

Suffixes `_w2v2`, `_hubert` and `_{model}_L{n}` mark the replication models and layers.
Unsuffixed files are Whisper, final encoder layer (the paper's numbers).

Speakers are identified only by accent and a corpus speaker number.

`.pkl` files are Python pickles. Load them only from a copy you trust, such as this
repository.
