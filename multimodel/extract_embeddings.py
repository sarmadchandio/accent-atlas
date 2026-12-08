"""Extract mean-pooled hidden states from ALL layers of self-supervised speech models
over the full corpus (data/original-audios/*.wav).

Output per model: data/multimodel/{key}_layers.npz with
  paths : [N] filenames
  emb   : [N, n_layers, 768] float32  (layer 0 = conv/frontend output, 1..12 = transformer)

CPU-only box: batch=1, limited threads (shared machine). Resumable — partial results are
saved every SAVE_EVERY clips and picked up on restart.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT / "data" / "original-audios"
OUT = ROOT / "data" / "multimodel"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "w2v2": "facebook/wav2vec2-base",
    "hubert": "facebook/hubert-base-ls960",
    "whisper": "openai/whisper-small",   # encoder hidden states, 30s-padded mean-pool
}
SAVE_EVERY = 250


def save_atomic(out_path, paths, embs):
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, paths=np.array(paths), emb=np.stack(embs))
    os.replace(tmp, out_path)


_worker_state = {}


def _init_worker(name, threads):
    import torch

    torch.set_num_threads(threads)
    if "whisper" in name:
        # match utils.make_embedding: log-mel padded to 30s, encoder mean-pool over
        # the full (padded) sequence — layer 12 then reproduces the paper embedding
        from transformers import WhisperProcessor, WhisperModel
        _worker_state["fe"] = WhisperProcessor.from_pretrained(name)
        _worker_state["model"] = WhisperModel.from_pretrained(name).get_encoder().eval()
        _worker_state["whisper"] = True
    else:
        from transformers import AutoFeatureExtractor, AutoModel
        _worker_state["fe"] = AutoFeatureExtractor.from_pretrained(name)
        _worker_state["model"] = AutoModel.from_pretrained(name).eval()
        _worker_state["whisper"] = False


def _embed_one(path_str):
    import librosa
    import torch

    audio, _ = librosa.load(path_str, sr=16000)
    if _worker_state["whisper"]:
        feats = _worker_state["fe"](audio, sampling_rate=16000, return_tensors="pt",
                                    truncation=True, padding="max_length").input_features
        with torch.no_grad():
            out = _worker_state["model"](feats, output_hidden_states=True)
    else:
        inputs = _worker_state["fe"](audio, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = _worker_state["model"](inputs.input_values, output_hidden_states=True)
    h = torch.stack(out.hidden_states)              # [L, 1, T, 768]
    return Path(path_str).name, h.mean(dim=2)[:, 0, :].numpy().astype(np.float32)


def run_model(key, workers, threads):
    from concurrent.futures import ProcessPoolExecutor

    name = MODELS[key]
    print(f"=== {key} ({name}) — {workers} workers × {threads} threads ===", flush=True)

    files = sorted(AUDIO.glob("*.wav"))
    out_path = OUT / f"{key}_layers.npz"
    done = {}
    if out_path.exists():
        z = np.load(out_path, allow_pickle=True)
        done = {p: e for p, e in zip(z["paths"].tolist(), z["emb"])}
        print(f"resuming: {len(done)} clips already embedded", flush=True)
    pending = [p for p in files if p.name not in done]

    t0, n_new = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(name, threads)) as ex:
        for fname, emb in ex.map(_embed_one, [str(p) for p in pending], chunksize=8):
            done[fname] = emb
            n_new += 1
            if n_new % 200 == 0:
                rate = n_new / (time.time() - t0)
                eta = (len(pending) - n_new) / rate / 60
                print(f"  {n_new}/{len(pending)} new  {rate:.1f} clips/s  ETA {eta:.1f} min",
                      flush=True)
            if n_new % SAVE_EVERY == 0:
                names = [p.name for p in files if p.name in done]
                save_atomic(out_path, names, [done[n] for n in names])
    names = [p.name for p in files if p.name in done]
    save_atomic(out_path, names, [done[n] for n in names])
    print(f"done: {len(names)} clips -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    for key in (args.models or list(MODELS)):
        run_model(key, args.workers, args.threads)
