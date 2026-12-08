"""Tab: "Compare Your Audio" — upload a clip and compare it to the corpus, or two clips
to each other. Whisper + the embedding table load lazily, only once a clip is chosen."""
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

from utils import (
    load_whisper, make_embedding, load_embeddings,
    similarity_to_accents, play_audio, UPLOADED_DIR, ORIG_DIR, load_normalizer,
)

SAMPLE_CLIP = ORIG_DIR / "american_049_AND_HE_LAY_DOWN_IN_THE_GRASS_AND_CRIED.wav"


def render():
    tab1, tab2 = st.tabs(["Your Audio ↔ Our Dataset", "Your Audio ↔ Your Audio"])

    with tab1:
        st.subheader("Upload your audio file")
        audio_file = st.file_uploader("Upload Audio (wav/mp3/ogg)", type=["wav", "mp3", "ogg"], key="cmp1")

        src_path = None
        if audio_file is not None:
            dest = UPLOADED_DIR / audio_file.name
            with open(dest, "wb") as f:
                f.write(audio_file.getbuffer())
            st.success("File uploaded successfully!")
            src_path = dest
        elif SAMPLE_CLIP.exists() and st.toggle(
                "No recording handy? Try a sample clip from the corpus (American, speaker 049)",
                key="cmp1_sample"):
            src_path = SAMPLE_CLIP

        if src_path is not None:
            play_audio(str(src_path))

            processor, model, device, decoder_input_ids = load_whisper()
            embeddings_df = load_embeddings()
            emb = make_embedding(str(src_path), processor, model, device, decoder_input_ids)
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
            dest1 = UPLOADED_DIR / audio_file1.name
            dest2 = UPLOADED_DIR / audio_file2.name

            with open(dest1, "wb") as f:
                f.write(audio_file1.getbuffer())
            with open(dest2, "wb") as f:
                f.write(audio_file2.getbuffer())

            c1, c2 = st.columns(2)
            with c1:
                play_audio(str(dest1))
            with c2:
                play_audio(str(dest2))
            st.success("Files uploaded successfully!")

            processor, model, device, decoder_input_ids = load_whisper()
            normalizer = load_normalizer()   # committed center -> L2 transform, applied before any cosine
            emb1 = make_embedding(str(dest1), processor, model, device, decoder_input_ids)
            emb2 = make_embedding(str(dest2), processor, model, device, decoder_input_ids)
            # normalize both clips with the fitted transform, then cosine (== dot of unit vectors)
            z1 = normalizer.transform(emb1.reshape(1, -1))
            z2 = normalizer.transform(emb2.reshape(1, -1))
            sim = cosine_similarity(z1, z2)[0, 0]
            st.subheader(f"Cosine Similarity (normalized): {sim:.3f}")
        else:
            st.info("Please upload both audio files.")
