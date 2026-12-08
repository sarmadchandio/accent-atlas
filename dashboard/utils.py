import streamlit as st
import numpy as np
import pandas as pd
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from sklearn.metrics.pairwise import cosine_similarity
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import ttest_ind
import mimetypes
import sys
import os
import tempfile
from contextlib import contextmanager

# make the project-root embedding_norm module importable (needed to unpickle the normalizer)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from embedding_norm import EmbeddingNormalizer

DATA_DIR = Path("../data")
GRAPHS_DIR = DATA_DIR / "graphs"
ORIG_DIR = DATA_DIR / "original-audios"

GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

# The corpus recordings are not distributed with the public repo (only embeddings and
# results are). Every audio player in the app checks this flag and hides itself without them.
AUDIO_AVAILABLE = ORIG_DIR.is_dir() and any(ORIG_DIR.glob("*.wav"))


@contextmanager
def temp_upload(uploaded_file):
	"""Write an uploaded clip to a private temp file, yield its path, always delete it.

	Uploads are never kept: nothing a visitor uploads persists after it is embedded."""
	suffix = Path(uploaded_file.name).suffix.lower() or ".wav"
	fd, tmp = tempfile.mkstemp(suffix=suffix)
	try:
		with os.fdopen(fd, "wb") as f:
			f.write(uploaded_file.getbuffer())
		yield Path(tmp)
	finally:
		try:
			os.remove(tmp)
		except FileNotFoundError:
			pass

@st.cache_resource(show_spinner=False)
def load_normalizer():
	# committed transform = center -> L2-normalize; fixes anisotropy before cosine
	# (center-only keeps cosines human-readable; see ANISOTROPY_FINDINGS.md / Normalization page)
	return EmbeddingNormalizer.load(DATA_DIR / "embedding_normalizer.pkl")

def set_app_config():
	st.set_page_config(page_title='Accented English', page_icon=':bar_chart:', layout='wide')

# NOTE: the old sidebar_scaler() / rescale_series() helpers were removed. They linearly
# stretched the compressed raw-cosine range (e.g. [0.8, 1] -> [0, 1]) as a cosmetic
# band-aid for anisotropy. The pipeline now de-anisotropizes the embeddings directly
# (center -> L2; see embedding_norm.py), so that rescaling is obsolete.


def plot_significance_heatmap(sent_sims, global_min=None, global_max=1):

	# distributions are computed on normalized (center -> L2) embeddings; no rescaling needed
	language_t_tests = {}
	for i, l1 in enumerate(sent_sims.keys()):
		for l2 in sent_sims[l1].keys():
			within = np.hstack([sent_sims[l1][l1], sent_sims[l2][l2]])
			across = sent_sims[l1][l2]
			t_stat, p_val = ttest_ind(within, across)
			language_t_tests[(l1, l2)] = {'mean-diff': abs(np.mean(within) - np.mean(across)), 'p-val': p_val}

	# Assuming language_t_tests is filled as you described
	languages = sorted(list(set([l for pair in language_t_tests.keys() for l in pair])))

	# Prepare matrix of mean differences and mask non-significant
	mean_diff_matrix = pd.DataFrame(index=languages, columns=languages, dtype=float)
	mask_non_sig = pd.DataFrame(False, index=languages, columns=languages)

	alpha = 0.05  # significance threshold
	for (l1, l2), vals in language_t_tests.items():
		mean_diff_matrix.loc[l1, l2] = vals['mean-diff']
		# Mask if p-val is not significant
		mask_non_sig.loc[l1, l2] = vals['p-val'] >= alpha

	non_sig_matrix = mean_diff_matrix.copy()
	non_sig_matrix[~mask_non_sig] = np.nan  # only non-sig remain

	sig_matrix = mean_diff_matrix.copy()
	sig_matrix[mask_non_sig] = np.nan  # only sig remain

	plt.figure(figsize=(10,9), dpi=150)

	# Plot non-significant (light red)
	sns.heatmap(non_sig_matrix, annot=True, fmt=".2f", square=True,
				cmap=[(1, 0.8, 0.8)], cbar=False, linewidths=0.5, annot_kws={"size": 6})

	# Overlay significant (light blue)
	sns.heatmap(sig_matrix, annot=True, fmt=".2f", square=True, cmap=sns.light_palette("blue", as_cmap=True),
				cbar=False, linewidths=0.5, annot_kws={"size": 6})

	plt.title("Language Pairwise Mean Differences")
	st.pyplot(plt)
	plt.close()


@st.cache_data(show_spinner=False)
def load_embeddings():
	emb_main = pd.read_pickle(DATA_DIR / "emb_english_accents.pkl")
	emb_native = pd.read_pickle(DATA_DIR / "emb_english_native.pkl")
	df = pd.concat([emb_main, emb_native], ignore_index=True)
	df = df.drop_duplicates(subset=['path']).dropna().reset_index(drop=True)
	return df

def play_audio(file_path: str):
	with open(file_path, 'rb') as f:
		st.audio(f.read(), format='audio/wav')

def plot_similarity_heatmap(df, col=None, title='', file_name='heatmap.png'):
	if col:
		heatmap_df = df.pivot_table(columns="accent", values=col)
		# order columns by their value in `col`
		order = sorted(heatmap_df.columns, key=lambda x: df[df['accent'] == x][col].values[0], reverse=True)
		heatmap_df = heatmap_df.reindex(order, axis=1)
		plt.figure(figsize=(15, 1))
		sns.heatmap(heatmap_df, annot=True, cmap="coolwarm", cbar=False, fmt=".2f")
		plt.yticks([])

	else:
		heatmap_df = df
		plt.figure(figsize=(9, 8))
		ax = sns.heatmap(heatmap_df, annot=True, cmap='coolwarm', square=True, cbar_kws={"shrink": .8}, linewidths=.5, fmt=".2f", annot_kws={"size": 6})
		cbar = ax.collections[0].colorbar
		cbar.ax.tick_params(labelsize=6)  # set fontsize here
		plt.xticks(fontsize=7)
		plt.yticks(fontsize=7)

	
	plt.title(title)
	plt.xlabel("")
	plt.ylabel("")
	out_path = GRAPHS_DIR / file_name
	plt.savefig(out_path, dpi=300, bbox_inches='tight')
	plt.tight_layout()
	plt.close()
	return str(out_path)
	
@st.cache_resource(show_spinner=True)
def load_whisper():
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model_name = "openai/whisper-small"
	processor = WhisperProcessor.from_pretrained(model_name)
	model = WhisperForConditionalGeneration.from_pretrained(model_name).to(device)
	forced_decoder_ids = processor.get_decoder_prompt_ids(language="en", task="transcribe")
	decoder_input_ids = torch.tensor([x[1] for x in forced_decoder_ids]).unsqueeze(0).to(device)
	model.config.forced_decoder_ids = forced_decoder_ids
	return processor, model, device, decoder_input_ids

def load_and_preprocess_audio(file_path, processor, device):
	audio, sr = librosa.load(file_path, sr=16000)
	input_features = processor(audio, sampling_rate=sr, return_tensors="pt",
							   truncation=True, padding="max_length").input_features.to(device)
	return input_features

def make_embedding(file_path: str, processor, model, device, decoder_input_ids):
	input_features = load_and_preprocess_audio(file_path, processor, device)
	with torch.no_grad():
		outputs = model(input_features=input_features, output_hidden_states=True, decoder_input_ids=decoder_input_ids)
		enc = outputs.encoder_last_hidden_state
		return enc.mean(dim=1)[0].cpu().numpy()


def render_results_table(df: pd.DataFrame, max_rows=50):
		# Header
		cols = st.columns([0.15, 0.15, 0.12, 0.40, 0.18])
		cols[0].markdown("**Speaker**")
		cols[1].markdown("**Accent**")
		cols[2].markdown("**Similarity**")
		cols[3].markdown("**Sentence**")
		cols[4].markdown("**Audio**")

		# Rows
		for _, row in df.head(max_rows).iterrows():
			c = st.columns([0.15, 0.15, 0.12, 0.40, 0.18])
			c[0].write(row["speaker"])
			c[1].write(row["accent"])
			c[2].write(f"{row['similarity']:.3f}")
			c[3].write(row["sentence"])

			# Inline audio player
			audio_path = Path(row["path"])
			mime, _ = mimetypes.guess_type(str(audio_path))
			try:
				with audio_path.open("rb") as f:
					c[4].audio(f.read(), format=mime or "audio/wav")
			except FileNotFoundError:
				c[4].warning("Missing audio")

def similarity_to_accents(emb, embeddings_df: pd.DataFrame) -> pd.DataFrame:

	# normalize dataset + query with the same committed transform (center->L2), then cosine
	norm = load_normalizer()
	X = norm.transform(np.vstack(embeddings_df['embeddings'].values))
	q = norm.transform(emb.reshape(1, -1))
	sims = cosine_similarity(q, X)[0]

	df = embeddings_df[['speaker', 'accent', 'sentence', 'path']].copy()
	df['similarity'] = pd.Series(sims).round(3)

	# make a truncated sentence just for display
	max_chars = 140
	df['sentence_short'] = df['sentence'].str.slice(0, max_chars) + \
						df['sentence'].str[len(df['sentence']) > max_chars].map(lambda x: '…')
	# play column (unchecked by default); only offered when the corpus audio is present
	df['▶ Play'] = False

	# order & sort
	df = df.sort_values('similarity', ascending=False)[
		['speaker', 'accent', 'similarity', 'sentence_short', 'path', '▶ Play']
	].reset_index(drop=True)

	display_cols = ["speaker", "accent", "similarity", "sentence_short"]
	if AUDIO_AVAILABLE:
		display_cols.append("▶ Play")
	edited = st.data_editor(
		df[display_cols],   # exclude audio_path here
		height=480,
		use_container_width=True,
		hide_index=True,
		num_rows="fixed",
		column_config={
			"speaker": st.column_config.TextColumn(width="small"),
			"accent": st.column_config.TextColumn(width="small"),
			"similarity": st.column_config.NumberColumn(format="%.3f", width="small"),
			"sentence_short": st.column_config.TextColumn("sentence", width="medium"),
			"▶ Play": st.column_config.CheckboxColumn(help="Check a row to play its audio"),
		}
	)


	# get which row(s) were checked
	selected_idx = edited.index[edited['▶ Play']].tolist() if AUDIO_AVAILABLE else []
	# render ONE inline audio player (first selected row)

	# if selected_idx:
	for j in range(len(selected_idx)):
		i = selected_idx[j]
		audio_path = Path("../"+df.loc[i, "path"])   # original has it
		# audio_path = Path("../"+edited.loc[i, 'path'])
		mime, _ = mimetypes.guess_type(str(audio_path))

		st.markdown(
			f"Speaker `{edited.loc[i, 'speaker']}` • "
			f"Accent  `{edited.loc[i, 'accent']}` • "
			f"Similarity `{edited.loc[i, 'similarity']:.3f}`"
		)

		try:
			with audio_path.open('rb') as f:
				c1,_ =  st.columns([1,3])
				with c1:
					st.audio(f.read(), format=mime or "audio/wav")
		except FileNotFoundError:
			st.error(f"Audio not found: {audio_path}")
	if AUDIO_AVAILABLE and not selected_idx:
		st.info("Check a row’s **▶ Play** box to play audio here.")

	sims_df = df.groupby('accent', as_index=False)['similarity'].mean()
	# within-accent bootstrap distributions, computed on the same normalized embeddings
	sent_sims = pd.read_pickle(DATA_DIR / "bootstrap_sent_sims_only.pkl")

	# compute significance of uploaded audio against each accent

	# sims_df has the mean similarity of uploaded audio to each accent
	# sent_sims has the bootstrap distributions of each accent
	# check if the mean of uploaded audio lies within the 95% confidence interval of each accent's distribution
	significance_results = []
	alpha = 0.05
	for _, row in sims_df.iterrows():
		accent = row['accent']
		mean_sim = row['similarity']
		accent_dist = sent_sims[accent][accent]
		lower_bound = np.percentile(accent_dist, 100 * (alpha / 2))
		upper_bound = np.percentile(accent_dist, 100 * (1 - alpha / 2))
		is_significant = mean_sim < lower_bound or mean_sim > upper_bound
		significance_results.append({
			"accent": accent,
			"mean_similarity": mean_sim,
			"95%_CI_lower": lower_bound,
			"95%_CI_upper": upper_bound,
			"is_significantly_different": is_significant
		})
	sims_df = pd.DataFrame(significance_results)
	# if is_significantly_different is True, highlight the row
	def highlight_significant(row):
		return ['background-color: #E2E6F8' if row.is_significantly_different else '' for _ in row]
	# sims_df = sims_df.style.apply(highlight_significant, axis=1)

	styled = (
		sims_df.style
				.apply(highlight_significant, axis=1)
				.format(precision=3)  # <- ensures display rounding
		)


	return styled
