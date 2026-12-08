"""Tab: "Compare Your Audio" — upload a clip and compare it to the corpus, or two clips
to each other. Whisper + the embedding table load lazily, only once a clip is chosen."""
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

from utils import (
    load_whisper, make_embedding, load_embeddings,
    similarity_to_accents, play_audio, ORIG_DIR, load_normalizer, temp_upload,
)

SAMPLE_CLIP = ORIG_DIR / "american_049_AND_HE_LAY_DOWN_IN_THE_GRASS_AND_CRIED.wav"


def render():
    tab1, tab2 = st.tabs(["Your Audio ↔ Our Dataset", "Your Audio ↔ Your Audio"])

    with tab1:
        st.subheader("Upload your audio file")
        audio_file = st.file_uploader("Upload Audio (wav/mp3/ogg)", type=["wav", "mp3", "ogg"], key="cmp1")

        emb = None
        if audio_file is not None:
            st.audio(audio_file.getvalue())
            processor, model, device, decoder_input_ids = load_whisper()
            # embedded from a temp file that is deleted immediately; uploads are never stored
            with temp_upload(audio_file) as tmp:
                emb = make_embedding(str(tmp), processor, model, device, decoder_input_ids)
        elif SAMPLE_CLIP.exists() and st.toggle(
                "No recording handy? Try a sample clip from the corpus (American, speaker 049)",
                key="cmp1_sample"):
            play_audio(str(SAMPLE_CLIP))
            processor, model, device, decoder_input_ids = load_whisper()
            emb = make_embedding(str(SAMPLE_CLIP), processor, model, device, decoder_input_ids)

        if emb is not None:
            embeddings_df = load_embeddings()
            st.subheader("Comparing your audio with our dataset")
            st.write("""
                        We compute cosine similarity between your audio's embedding and all sentence embeddings in our dataset.
                    """)
            sims_df = similarity_to_accents(emb, embeddings_df)

            st.subheader("Significance Testing Results")
            st.write("""
                        For significance testing, we boostrapped sentence-level similarity distributions within each accent for a total of 1000 iterations with a sample size of 100.
                        We then compute the mean of uploaded audio with the mean of each accent's distribution and check if it lies within the 95% confidence interval.
                        If it lies outside the interval, we can say that the uploaded audio is significantly different from that accent.
                    """)
            st.dataframe(sims_df, use_container_width=True)

    with tab2:
        st.subheader("Upload two audio files")
        c1, c2 = st.columns(2)
        with c1:
            audio_file1 = st.file_uploader("First Audio (wav/mp3/ogg)", type=["wav", "mp3", "ogg"], key="cmp2_a")
        with c2:
            audio_file2 = st.file_uploader("Second Audio (wav/mp3/ogg)", type=["wav", "mp3", "ogg"], key="cmp2_b")

        if audio_file1 and audio_file2:
            c1, c2 = st.columns(2)
            with c1:
                st.audio(audio_file1.getvalue())
            with c2:
                st.audio(audio_file2.getvalue())

            processor, model, device, decoder_input_ids = load_whisper()
            normalizer = load_normalizer()   # committed center -> L2 transform, applied before any cosine
            # temp files are deleted as soon as each clip is embedded; uploads are never stored
            with temp_upload(audio_file1) as t1, temp_upload(audio_file2) as t2:
                emb1 = make_embedding(str(t1), processor, model, device, decoder_input_ids)
                emb2 = make_embedding(str(t2), processor, model, device, decoder_input_ids)
            # normalize both clips with the fitted transform, then cosine (== dot of unit vectors)
            z1 = normalizer.transform(emb1.reshape(1, -1))
            z2 = normalizer.transform(emb2.reshape(1, -1))
            sim = cosine_similarity(z1, z2)[0, 0]
            st.subheader(f"Cosine Similarity (normalized): {sim:.3f}")
        else:
            st.info("Please upload both audio files.")
