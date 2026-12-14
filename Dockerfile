FROM python:3.11-slim
# `base` keeps live transcription responsive on free 2-vCPU hosts. For better accuracy set the
# Space variable WHISPER_MODEL=small (or medium on a bigger machine).
ARG WHISPER_MODEL=base
ENV PYTHONUNBUFFERED=1 \
    WHISPER_MODEL=${WHISPER_MODEL} WHISPER_COMPUTE=int8 STT_ENGINE=local \
    HF_HOME=/code/.cache HF_HUB_DISABLE_SYMLINKS_WARNING=1
WORKDIR /code
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-local.txt .

RUN pip install --no-cache-dir -r requirements-local.txt
# bake the model into the image so the app is ready right after boot
RUN python -c "import os; from faster_whisper import WhisperModel; WhisperModel(os.environ['WHISPER_MODEL'], device='cpu', compute_type='int8')"
COPY app app
RUN useradd -m -u 1000 user && chown -R user:user /code
USER user
EXPOSE 7860
CMD ["sh","-c","uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
