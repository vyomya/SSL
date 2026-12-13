"""Source separation worker, run as a script in the separation model's own env (SAM-Audio needs Python >= 3.11, the
ssl env is 3.9), so it imports nothing from soundloc:

  <sep env python> soundloc/manual/sep_worker.py job.json

job.json: {"backend": "samaudio" | "audiosep" | "demucs", "model": ..., "device": "cuda", "options": {...},
           "items": [{"mix": "<mono or stereo wav>", "out_dir": "...", "prompts": [{"name": "car", "text": "..."}]}]}
Per prompt it writes <out_dir>/<name>.wav (the target sound, at the model's own rate; mono for the text-queried
models, stereo for Demucs) and finally <out_dir>/_sep_done.json listing what was written. The model loads once for
all items. Demucs ignores the prompts and writes its four fixed stems (drums, bass, other, vocals).
"""
import json
import os
import sys
import time


def _mono_2d(t):
    """Any target tensor/list from a model -> (1, samples) float CPU tensor."""
    import torch
    if isinstance(t, (list, tuple)):
        t = t[0]
    t = torch.as_tensor(t).detach().float().cpu()
    while t.dim() > 2:
        t = t[0]
    if t.dim() == 2 and t.shape[0] > 1 and t.shape[0] < t.shape[1]:
        t = t.mean(0, keepdim=True)
    return t.reshape(1, -1)


def _save(path, wav, sr):
    import soundfile as sf
    sf.write(path, wav.numpy().T, int(sr), subtype="FLOAT")


def run_samaudio(job):
    import torch
    from sam_audio import SAMAudio, SAMAudioProcessor
    opt = job.get("options", {})
    name = job.get("model") or "facebook/sam-audio-large"
    # text prompts only: the video ranker (needs ImageBind) is never used; the text ranker (CLAP) only with
    # --rerank > 1 and the span predictor only with --predict-spans, so leave them out to save memory
    drop = dict(visual_ranker=None)
    if int(opt.get("reranking_candidates", 1)) <= 1:
        drop["text_ranker"] = None
    if not opt.get("predict_spans"):
        drop["span_predictor"] = None
    model = SAMAudio.from_pretrained(name, **drop).eval().to(job.get("device", "cuda"))
    proc = SAMAudioProcessor.from_pretrained(name)
    sr = proc.audio_sampling_rate
    for it in job["items"]:
        written = []
        for p in it["prompts"]:
            kw = dict(audios=[it["mix"]], descriptions=[p["text"]])
            if p.get("anchors"):
                kw["anchors"] = [p["anchors"]]
            batch = proc(**kw).to(job.get("device", "cuda"))
            with torch.inference_mode():
                res = model.separate(batch, predict_spans=bool(opt.get("predict_spans", False)),
                                     reranking_candidates=int(opt.get("reranking_candidates", 1)))
            out = os.path.join(it["out_dir"], p["name"] + ".wav")
            _save(out, _mono_2d(res.target), sr)
            written.append(dict(name=p["name"], text=p["text"], path=out, sr=sr))
            print(f"[sep] {it['mix']} '{p['text']}' -> {out}", flush=True)
        _done(it, written, job)


def run_audiosep(job):
    import torch
    repo = os.path.abspath(job["options"]["audiosep_repo"])
    sys.path.insert(0, repo)
    cwd = os.getcwd()
    os.chdir(repo)  # its config paths are relative to the repo
    try:
        from pipeline import build_audiosep, inference
        dev = torch.device(job.get("device", "cuda"))
        model = build_audiosep(config_yaml="config/audiosep_base.yaml",
                               checkpoint_path=job.get("model") or "checkpoint/audiosep_base_4M_steps.ckpt", device=dev)
        for it in job["items"]:
            written = []
            for p in it["prompts"]:
                out = os.path.join(it["out_dir"], p["name"] + ".wav")
                inference(model, it["mix"], p["text"], out, dev, use_chunk=True)
                written.append(dict(name=p["name"], text=p["text"], path=out, sr=32000))
                print(f"[sep] {it['mix']} '{p['text']}' -> {out}", flush=True)
            _done(it, written, job)
    finally:
        os.chdir(cwd)


def run_demucs(job):
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    model = get_model(job.get("model") or "htdemucs").eval().to(job.get("device", "cuda"))
    for it in job["items"]:
        x, sr = sf.read(it["mix"], dtype="float32", always_2d=True)
        wav = torch.from_numpy(x.T)
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        if sr != model.samplerate:
            import torchaudio
            wav = torchaudio.functional.resample(wav, sr, model.samplerate)
        ref = wav.mean(0)
        with torch.inference_mode():
            stems = apply_model(model, ((wav - ref.mean()) / (ref.std() + 1e-8))[None].to(job.get("device", "cuda")),
                                split=True, overlap=0.25)[0].cpu() * (ref.std() + 1e-8) + ref.mean()
        written = []
        for name, s in zip(model.sources, stems):
            out = os.path.join(it["out_dir"], name + ".wav")
            _save(out, s, model.samplerate)
            written.append(dict(name=name, text=f"demucs {name}", path=out, sr=model.samplerate))
        print(f"[sep] {it['mix']} -> demucs {', '.join(model.sources)}", flush=True)
        _done(it, written, job)


def _done(it, written, job):
    with open(os.path.join(it["out_dir"], "_sep_done.json"), "w") as f:
        json.dump(dict(backend=job["backend"], model=job.get("model"), stems=written, time=time.time()), f, indent=2)


def main():
    with open(sys.argv[1]) as f:
        job = json.load(f)
    for it in job["items"]:
        os.makedirs(it["out_dir"], exist_ok=True)
    {"samaudio": run_samaudio, "audiosep": run_audiosep, "demucs": run_demucs}[job["backend"]](job)


if __name__ == "__main__":
    main()
