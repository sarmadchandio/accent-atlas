# Accent Atlas: container for Hugging Face Spaces (Docker SDK) or any Docker host.
#   docker build -t accent-atlas . && docker run -p 7860:7860 accent-atlas
FROM python:3.12-slim

# ffmpeg lets librosa decode uploaded MP3/OGG clips
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

# Spaces run the container as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only torch keeps the image ~2 GB smaller than the default CUDA build
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt

# bake Whisper into the image so the first upload doesn't wait on a download
RUN python -c "from transformers import WhisperProcessor, WhisperForConditionalGeneration as W; \
WhisperProcessor.from_pretrained('openai/whisper-small'); W.from_pretrained('openai/whisper-small')"

COPY --chown=user . .

# the app resolves ../data relative to dashboard/
WORKDIR /home/user/app/dashboard
EXPOSE 7860
# XSRF protection is off because Streamlit's upload widget fails inside the Spaces iframe
# with it on. The app keeps no state and stores no uploads.
CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--server.enableXsrfProtection=false", \
     "--server.maxUploadSize=25", "--browser.gatherUsageStats=false"]
