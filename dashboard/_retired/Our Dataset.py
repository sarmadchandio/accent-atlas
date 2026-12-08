# analysis.py
import streamlit as st
import pandas as pd
from utils import play_audio, plot_similarity_heatmap, plot_significance_heatmap
import glob

st.set_page_config(page_title="Accented English - Analysis", layout="wide")
st.title("English Accents - Dataset Analysis")

all_files = glob.glob('../data/original-audios/*.wav')

# Play audio by language/speaker/sentence
st.subheader("Play audio file by selecting a language, speaker, and sentence.")


languages = sorted(list(set([file.split('/')[-1].split('_')[0] for file in all_files])))

cols = st.columns([1,1,3])
with cols[0]:
    language = st.selectbox('Select Language', languages)

with cols[1]:
    available_speakers = sorted(list(set([file.split('/')[-1].split('_')[1] for file in all_files if language in file])))
    speaker = st.selectbox('Select Speaker', available_speakers) if available_speakers else None

with cols[2]:
    sentences = sorted(list(set([' '.join(file.split('/')[-1].split('_')[2:]).replace('.wav','').lower() for file in all_files])))
    selected_sentence = st.selectbox('Select Sentence', sentences)

if speaker and selected_sentence:
    formatted_sentence = selected_sentence.replace(' ', '_').upper()
    file_path = f'../data/original-audios/{language}_{speaker}_{formatted_sentence}.wav'
    if file_path in all_files:
        play_audio(file_path)
    else:
        st.warning("Audio file not found.")

# Display pre-generated graphs
for graph_file in ['averaged_speakers.html','averaged_sentences.html','separate_speakers.html']:
    with open(f'../data/graphs/{graph_file}', 'r') as f:
        st.components.v1.html(f.read(), height=600, scrolling=True)

# Within-accent similarity
st.subheader("Within Accent Variation")

within_speaker = pd.read_csv('../data/within_lang_speak.csv')
within_sentence = pd.read_csv('../data/within_lang_sent.csv')
# min-max across accents purely so the heatmap colours show relative ordering
# (display scaling only — not the old anisotropy band-aid, which is gone)
def _minmax(s):
    return (s - s.min()) / (s.max() - s.min() + 1e-12)
within_speaker['avg_similarity'] = _minmax(within_speaker['avg_similarity'])
within_sentence['avg_similarity'] = _minmax(within_sentence['avg_similarity'])

plot_similarity_heatmap(within_speaker, col='avg_similarity', title='Within Accent Similarity - Speaker Level', file_name='heatmap_within_speaker.png')
plot_similarity_heatmap(within_sentence, col='avg_similarity', title='Within Accent Similarity - Sentence Level', file_name='heatmap_within_sentence.png')

st.write("""
				In speaker-level comparison, all sentence embeddings for each speaker are averaged to produce
				a single speaker-level embedding. Cosine similarity is then computed between these speaker embeddings
				to capture the overall variation across speakers within a accent. This comparison requires atleast two speakers per accent.
			""")
st.image('../data/graphs/heatmap_within_speaker.png', use_container_width=True)

st.write("""
				\n\n\nThe similarity is measured between embeddings of the same sentence spoken by different individuals, 
				capturing how much variation exists in how different speakers articulate or express the same sentence within an accent
			""")
st.image('../data/graphs/heatmap_within_sentence.png', use_container_width=True)


# Across-accent similarity
st.subheader("Across Accent Similarity")
across_speaker = pd.read_pickle('../data/across_lang_speaker.pkl')
across_sentence = pd.read_pickle('../data/across_lang_sentence.pkl')

# min-max for heatmap colour scaling only (the scaler sidebar was removed)
across_speaker = (across_speaker - across_speaker.min()) / (across_speaker.max() - across_speaker.min())
across_sentence = (across_sentence - across_sentence.min()) / (across_sentence.max() - across_sentence.min())

plot_similarity_heatmap(across_speaker,  title='Across Accent Similarity - Speaker Level', file_name='heatmap_across_speaker.png')
plot_similarity_heatmap(across_sentence, title='Across Accent Similarity - Sentence Level', file_name='heatmap_across_sentence.png')

st.write("""
				For each accent, we first compute an average embedding per speaker by combining all their sentence embeddings. 
				These speaker embeddings are then averaged to produce a single accent-level embedding (imagine each accent to be a single point). 
				Cosine similarity is computed between these accent embeddings to compare how similar or different accents are based on aggregated speaker-level variation.
			""")
c1,c2,c3 = st.columns([1,7,1])
with c2:
    st.image('../data/graphs/heatmap_across_speaker.png', use_container_width=True)

st.write("""
				For each accent, we align the same sentence across all speakers, average their embeddings to get a sentence-level
				representation. Cosine similarity is then used to assess how accents differ in expressing the same sentences, 
				capturing structural or phonetic variation at the sentence level across lanuguages.
			""")
c1,c2,c3 = st.columns([1,7,1])
with c2:
    st.image('../data/graphs/heatmap_across_sentence.png', use_container_width=True)


st.subheader("Significance Testing")
st.write("""
    To compare two accents A and B, we estimate within- and across-group similarity distributions. Specifically, we draw 1000
    bootstrap samples of size 30 from the sentence-level embeddings of each accent. From these samples, we compute similarity scores
    both within each accent and between the two accents. Finally, we perform a two-sample t-test between the resulting distributions
    to assess whether the similarity scores for accent A differ significantly from those for accent B.
""")

sent_sims = pd.read_pickle('../data/bootstrap_sent_sims_only.pkl')

c1,c2,c3 = st.columns([1,7,1])
with c2:
    plot_significance_heatmap(sent_sims)
