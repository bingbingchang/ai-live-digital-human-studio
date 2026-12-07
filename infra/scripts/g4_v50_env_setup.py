"""Step 1 on G4 Blackwell:
1. Cleanly restart ComfyUI on 127.0.0.1:8188 (all 6 H3 weights & Tier2RealtimeNodes already on disk -> ~10s!).
2. Install IndexTTS-2 (IndexTeam/IndexTTS-2) in an ISOLATED uv Python 3.11 venv (`/content/index-tts`) so it
   NEVER conflicts with ComfyUI's PyTorch cu130 / SM120 stack!
3. Start an ultra-clean FastAPI IndexTTS-2 microservice on 127.0.0.1:8796 (`/health`, `/tts`) with 8-dim emo_vector!
4. Ensure FastAPI/uvicorn/bitsandbytes/accelerate are ready on base Python for live_server_v50.py.
"""
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.request

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"
t0 = time.time()


def run(cmd, cwd=None, check=True):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(["bash", "-lc", cmd], cwd=cwd, check=check)


print("=== [1/5] Restart ComfyUI 8188 & Check GPU ===", flush=True)
run("pkill -9 -f 'ComfyUI/main.py' || true", check=False)
run("pkill -9 -f 'indextts_service.py' || true", check=False)
run("pkill -9 -f 'live_server_v50.py' || true", check=False)
time.sleep(1.5)
run("nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader")

COMFY = pathlib.Path("/content/ComfyUI")
if not COMFY.exists():
    raise RuntimeError("/content/ComfyUI missing on G4!")

logf = open("/content/comfy_v50.log", "w")
subprocess.Popen(
    [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188"],
    cwd=str(COMFY), stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
)
logf.close()

for _ in range(45):
    time.sleep(1.5)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=3) as r:
            if r.status == 200:
                print(f"ComfyUI 8188 UP in {time.time()-t0:.1f}s!", flush=True)
                break
    except Exception:
        pass
else:
    print(pathlib.Path("/content/comfy_v50.log").read_text(errors="ignore")[-1500:], flush=True)
    raise RuntimeError("ComfyUI failed to restart!")

print("=== [2/5] Base Python Live Server Deps (fastapi/uvicorn/bitsandbytes/websockets) ===", flush=True)
run("pip install -q fastapi 'uvicorn[standard]' websockets bitsandbytes accelerate sentencepiece")

print("=== [3/5] Install Isolated IndexTTS-2 (uv venv Python 3.11 -> ZERO conflict with ComfyUI!) ===", flush=True)
run("which uv || pip install -q uv")
ITTS = pathlib.Path("/content/index-tts")
if not ITTS.exists():
    run("git clone --depth 1 https://github.com/index-tts/index-tts.git /content/index-tts")

# Download IndexTeam/IndexTTS-2 checkpoints via fast hf_transfer in base Python
CKPT = ITTS / "checkpoints"
CKPT.mkdir(parents=True, exist_ok=True)
if not (CKPT / "gpt.pth").exists() or not (CKPT / "s2mel.pth").exists():
    from huggingface_hub import snapshot_download
    ts = time.time()
    snapshot_download(repo_id="IndexTeam/IndexTTS-2", local_dir=str(CKPT))
    print(f"Downloaded IndexTeam/IndexTTS-2 in {time.time()-ts:.1f}s!", flush=True)
else:
    print("IndexTeam/IndexTTS-2 checkpoints already cached!", flush=True)

# Sync isolated uv venv for IndexTTS-2 (with PyTorch cu128 wheel support for Blackwell SM120!)
if not (ITTS / ".venv" / "bin" / "python").exists():
    run("uv venv --python 3.11 /content/index-tts/.venv", cwd=str(ITTS))
    # Install PyTorch 2.8 cu128 (native sm_120 Blackwell!) + IndexTTS-2 deps + fastapi/uvicorn inside isolated venv
    run(
        "uv pip install --python /content/index-tts/.venv/bin/python "
        "--extra-index-url https://download.pytorch.org/whl/cu128 "
        "'torch==2.8.*' 'torchaudio==2.8.*' "
        "accelerate==1.8.1 cn2an==0.5.22 descript-audiotools==0.7.2 einops>=0.8.1 "
        "ffmpeg-python==0.2.0 fugashi unidic-lite g2p-en==2.1.0 jieba==0.42.1 json5==0.10.0 "
        "librosa==0.10.2.post1 matplotlib==3.10.0 modelscope==1.27.0 munch==4.0.0 numba==0.63.0 "
        "numpy==2.2.6 omegaconf>=2.3.0 opencv-python-headless safetensors==0.5.2 sentencepiece>=0.2.1 "
        "textstat>=0.7.10 tokenizers==0.21.0 transformers==4.52.1 WeTextProcessing "
        "fastapi uvicorn requests tqdm soundfile",
        cwd=str(ITTS),
    )
    run("uv pip install --python /content/index-tts/.venv/bin/python --no-deps -e /content/index-tts", cwd=str(ITTS))

print("=== [4/5] Write & Launch IndexTTS-2 Microservice (127.0.0.1:8796) ===", flush=True)
svc_code = r'''
import os, sys, time, traceback, wave
from pathlib import Path
from typing import List, Optional
import torch
from fastapi import FastAPI
from pydantic import BaseModel

sys.path.insert(0, "/content/index-tts")
from indextts.infer_v2 import IndexTTS2

app = FastAPI(title="IndexTTS-2 Microservice")
TTS_ENGINE = None
READY = False
LOAD_ERR = ""

class TTSReq(BaseModel):
    text: str
    spk_audio_prompt: str
    output_path: str
    emo_vector: Optional[List[float]] = None
    emo_alpha: float = 0.80

@app.on_event("startup")
def _load():
    global TTS_ENGINE, READY, LOAD_ERR
    try:
        t0 = time.time()
        print("[IndexTTS-2] Loading model (use_fp16=True) on CUDA...", flush=True)
        TTS_ENGINE = IndexTTS2(
            cfg_path="/content/index-tts/checkpoints/config.yaml",
            model_dir="/content/index-tts/checkpoints",
            use_fp16=True,
            device="cuda:0",
        )
        READY = True
        print(f"[IndexTTS-2] READY in {time.time()-t0:.1f}s!", flush=True)
    except Exception as e:
        LOAD_ERR = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}"
        print("[IndexTTS-2] LOAD FAILED:", LOAD_ERR, flush=True)

@app.get("/health")
def health():
    return {"ready": READY, "error": LOAD_ERR, "device": "cuda:0" if torch.cuda.is_available() else "cpu"}

@app.post("/tts")
def synthesize(req: TTSReq):
    if not READY or TTS_ENGINE is None:
        return {"ok": False, "error": LOAD_ERR or "IndexTTS-2 still loading"}
    t0 = time.time()
    Path(req.output_path).parent.mkdir(parents=True, exist_ok=True)
    try:
        kwargs = {
            "spk_audio_prompt": req.spk_audio_prompt,
            "text": req.text,
            "output_path": req.output_path,
            "verbose": False,
        }
        if req.emo_vector and len(req.emo_vector) == 8:
            kwargs["emo_vector"] = [float(x) for x in req.emo_vector]
            kwargs["emo_alpha"] = float(req.emo_alpha)
        TTS_ENGINE.infer(**kwargs)
        dur = 0.0
        try:
            with wave.open(req.output_path, "rb") as wf:
                dur = round(wf.getnframes() / float(wf.getframerate()), 3)
        except Exception:
            pass
        return {"ok": True, "output_path": req.output_path, "duration_s": dur, "gen_s": round(time.time() - t0, 3)}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
'''
(ITTS / "indextts_service.py").write_text(svc_code, encoding="utf-8")

ilog = open("/content/indextts_8796.log", "w")
subprocess.Popen(
    ["/content/index-tts/.venv/bin/python", "-m", "uvicorn", "indextts_service:app", "--host", "127.0.0.1", "--port", "8796"],
    cwd=str(ITTS), stdout=ilog, stderr=subprocess.STDOUT, start_new_session=True,
)
ilog.close()

itts_ok = False
for _ in range(90):
    time.sleep(2.0)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8796/health", timeout=3) as r:
            txt = r.read().decode()
            if '"ready":true' in txt or '"ready": true' in txt:
                print("IndexTTS-2 8796 READY:", txt, flush=True)
                itts_ok = True
                break
            elif '"error":"' in txt and '""' not in txt:
                print("IndexTTS-2 ERROR:", txt, flush=True)
                break
    except Exception:
        pass
if not itts_ok:
    print("IndexTTS-2 log tail:", pathlib.Path("/content/indextts_8796.log").read_text(errors="ignore")[-1500:], flush=True)

print("=== [5/5] Quick IndexTTS-2 Warmup Check & GPU VRAM Summary ===", flush=True)
if itts_ok and (COMFY / "input" / "anchor_voice_5s.wav").exists():
    import json
    payload = json.dumps({
        "text": "晚上好呀，今天辛苦啦，慢点说，我一直都在听着呢。",
        "spk_audio_prompt": str(COMFY / "input" / "anchor_voice_5s.wav"),
        "output_path": "/tmp/indextts_warmup.wav",
        "emo_vector": [0.12, 0.0, 0.15, 0.0, 0.0, 0.25, 0.0, 0.72],
        "emo_alpha": 0.80,
    }).encode()
    req = urllib.request.Request("http://127.0.0.1:8796/tts", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        print("IndexTTS-2 WARMUP:", r.read().decode(), flush=True)

run("nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader")
print(f"=== G4 V5.0 ENV SETUP DONE in {time.time()-t0:.1f}s (IndexTTS-2={itts_ok}) ===", flush=True)
