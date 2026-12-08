import streamlit as st
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from utils import (
    set_app_config, load_whisper, make_embedding, load_embeddings,
    similarity_to_accents, play_audio, UPLOADED_DIR, load_normalizer
)

set_app_config()
st.header("Compare Data")

tab1, tab2 = st.tabs(["Your Audio ↔ Our Dataset", "Your Audio ↔ Your Audio"])

processor, model, device, decoder_input_ids = load_whisper()
embeddings_df = load_embeddings()
normalizer = load_normalizer()   # committed center -> L2 transform, applied before any cosine

with tab1:
    st.subheader("Upload your audio file")
    audio_file = st.file_uploader("Upload Audio (wav/mp3/ogg)", type=["wav", "mp3", "ogg"], key="cmp1")
    if audio_file is not None:
        dest = UPLOADED_DIR / audio_file.name
        with open(dest, "wb") as f:
            f.write(audio_file.getbuffer())
        play_audio(str(dest))
        st.success("File uploaded successfully!")

        
        emb = make_embedding(str(dest), processor, model, device, decoder_input_ids)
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
        

        emb1 = make_embedding(str(dest1), processor, model, device, decoder_input_ids)
        emb2 = make_embedding(str(dest2), processor, model, device, decoder_input_ids)
        # normalize both clips with the fitted transform, then cosine (== dot of unit vectors)
        z1 = normalizer.transform(emb1.reshape(1, -1))
        z2 = normalizer.transform(emb2.reshape(1, -1))
        sim = cosine_similarity(z1, z2)[0, 0]
        st.subheader(f"Cosine Similarity (normalized): {sim:.3f}")
    else:
        st.info("Please upload both audio files.")
