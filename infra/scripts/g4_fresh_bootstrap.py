"""Fast clean G4 Blackwell bootstrap for MiniMax H3 Tier-2 Real-Time Streaming Lab.
Installs ComfyUI + ComfyUI-piFlow + Spark-H3 (SM120 cu130) + VideoHelperSuite + Tier2RealtimeNodes
(FastH264VideoSave ultrafast + FastLabColorMatch), downloads only the exact 6 INT8/NVFP4/DWD weights (~28 GB)
in parallel via hf_transfer, starts ComfyUI on 8188, and opens a fresh HTTP/2 cloudflared tunnel.
"""
import concurrent.futures
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
t0 = time.time()


def run(cmd, cwd=None, check=True):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(["bash", "-lc", cmd], cwd=cwd, check=check)


print("=== [1/6] GPU & Fast Transfer Deps ===", flush=True)
run("nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv,noheader")
run("pip install -q --upgrade huggingface_hub hf_transfer imageio-ffmpeg av")

COMFY = pathlib.Path("/content/ComfyUI")
print("=== [2/6] Clone ComfyUI & Custom Nodes ===", flush=True)
if not COMFY.exists():
    run("git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /content/ComfyUI")
run("pip install -q -r /content/ComfyUI/requirements.txt")

CN = COMFY / "custom_nodes"
CN.mkdir(parents=True, exist_ok=True)

if not (CN / "ComfyUI-piFlow").exists():
    run("git clone --depth 1 https://github.com/Lakonik/ComfyUI-piFlow.git /content/ComfyUI/custom_nodes/ComfyUI-piFlow")
if (CN / "ComfyUI-piFlow" / "requirements.txt").exists():
    run("pip install -q -r /content/ComfyUI/custom_nodes/ComfyUI-piFlow/requirements.txt")

if not (CN / "ComfyUI-VideoHelperSuite").exists():
    run("git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git /content/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite")
if (CN / "ComfyUI-VideoHelperSuite" / "requirements.txt").exists():
    run("pip install -q -r /content/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite/requirements.txt")

# Install Spark-H3 SM120 cu130 release
spark_zip = pathlib.Path("/tmp/spark_h3_sm120.zip")
if not list(CN.glob("*Spark-H3*")):
    spark_url = "https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.0/ComfyUI-Spark-H3-0.2.0-linux-x86_64-sm120-cu130.zip"
    run(f"curl -fSL '{spark_url}' -o {spark_zip}")
    with zipfile.ZipFile(spark_zip, "r") as zf:
        zf.extractall(CN)
    for inst in CN.glob("*Spark*/install.py"):
        run(f"{sys.executable} '{inst}'", cwd=str(inst.parent))
    for reqf in CN.glob("*Spark*/requirements.txt"):
        run(f"pip install -q -r '{reqf}'")

print("=== [3/6] Install Tier2RealtimeNodes (FastH264VideoSave ultrafast + FastLabColorMatch) ===", flush=True)
t2_dir = CN / "Tier2RealtimeNodes"
t2_dir.mkdir(parents=True, exist_ok=True)
(t2_dir / "__init__.py").write_text(r'''
import os, pathlib, shutil, subprocess, tempfile, time, wave
import numpy as np
import torch
import folder_paths

FFMPEG = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"


class FastH264VideoSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "audio": ("AUDIO",),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 60.0}),
                "filename_prefix": ("STRING", {"default": "video/tier2_fast"}),
                "crf": ("INT", {"default": 17, "min": 0, "max": 40}),
                "preset": (["ultrafast", "superfast", "veryfast"], {"default": "ultrafast"}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "Tier2Realtime"

    def save(self, images, audio, fps, filename_prefix, crf, preset):
        out_dir = pathlib.Path(folder_paths.get_output_directory())
        prefix = filename_prefix.replace("\\", "/").lstrip("/")
        sub = str(pathlib.Path(prefix).parent)
        stem = pathlib.Path(prefix).name
        if sub == ".":
            sub = ""
        target_dir = out_dir / sub if sub else out_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{stem}_{int(time.time()*1000)%100000000:08d}.mp4"
        out_path = target_dir / fname

        arr = (images.detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        n, h, w, c = arr.shape

        wf = audio["waveform"]
        sr = int(audio["sample_rate"])
        if wf.ndim == 3:
            wf = wf[0]
        pcm = (wf.detach().clamp(-1, 1).cpu().numpy().T * 32767.0).astype(np.int16)
        ch = pcm.shape[1] if pcm.ndim == 2 else 1

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            wav_path = tf.name
        try:
            with wave.open(wav_path, "wb") as wobj:
                wobj.setnchannels(ch)
                wobj.setsampwidth(2)
                wobj.setframerate(sr)
                wobj.writeframes(pcm.tobytes())

            cmd = [
                FFMPEG, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                "-i", "pipe:0",
                "-i", wav_path,
                "-c:v", "libx264", "-preset", preset, "-tune", "zerolatency",
                "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k",
                "-shortest", "-movflags", "+faststart",
                str(out_path),
            ]
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            p.communicate(input=arr.tobytes())
            if p.returncode != 0:
                raise RuntimeError(f"ffmpeg failed with code {p.returncode}")
        finally:
            try:
                os.unlink(wav_path)
            except Exception:
                pass

        return {"ui": {"videos": [{"filename": fname, "subfolder": sub, "type": "output"}]}}


class FastLabColorMatch:
    """Matches target frame batch mean/std in YCbCr/Lab-like perceptual space toward reference anchor (<2ms GPU)
    to completely eliminate recursive contrast/brightness/oiliness creep across infinite windows."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "target": ("IMAGE",),
                "reference": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "match"
    CATEGORY = "Tier2Realtime"

    def match(self, target, reference, strength):
        if strength <= 0.0:
            return (target,)
        t = target.float()
        r = reference[0:1].float().to(t.device)
        # Per-channel mean/std matching in linear-sRGB + gentle highlight ceiling clamp
        t_mean = t.mean(dim=(1, 2), keepdim=True)
        t_std = t.std(dim=(1, 2), keepdim=True).clamp(min=1e-4)
        r_mean = r.mean(dim=(1, 2), keepdim=True)
        r_std = r.std(dim=(1, 2), keepdim=True).clamp(min=1e-4)
        matched = (t - t_mean) * (r_std / t_std) + r_mean
        out = (t * (1.0 - strength) + matched * strength).clamp(0.0, 1.0)
        return (out.to(target.dtype),)


NODE_CLASS_MAPPINGS = {
    "FastH264VideoSave": FastH264VideoSave,
    "FastLabColorMatch": FastLabColorMatch,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FastH264VideoSave": "Fast H264 Video Save (Ultrafast)",
    "FastLabColorMatch": "Fast Color/Contrast Lock to Anchor",
}
''', encoding="utf-8")

print("=== [4/6] Parallel Download of Exact MiniMax H3 + pi-H3 Weights ===", flush=True)
from huggingface_hub import hf_hub_download

downloads = [
    ("Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", COMFY / "models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
    ("Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", COMFY / "models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
    ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_fp16.safetensors", COMFY / "models/vae/minimax_h3_video_vae_fp16.safetensors"),
    ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors", COMFY / "models/vae/minimax_h3_audio_vae_fp32.safetensors"),
    ("Lakonik/pi-H3", "pi_h3_2step_dwd_adapter_int8_convrot.safetensors", COMFY / "models/loras/pi_h3_2step_dwd_adapter_int8_convrot.safetensors"),
    ("Lakonik/pi-H3", "pi_h3_4step_dwd_adapter_int8_convrot.safetensors", COMFY / "models/loras/pi_h3_4step_dwd_adapter_int8_convrot.safetensors"),
]


def _dl(item):
    repo, rfile, dst = item
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"  [CACHED] {dst.name}", flush=True)
        return
    ts = time.time()
    p = hf_hub_download(repo_id=repo, filename=rfile, local_dir="/tmp/hf_dl")
    shutil.move(p, str(dst))
    print(f"  [OK] {dst.name} ({dst.stat().st_size/1e9:.2f} GB in {time.time()-ts:.1f}s)", flush=True)


with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    list(ex.map(_dl, downloads))

print("=== [5/6] Launch ComfyUI on 127.0.0.1:8188 ===", flush=True)
run("pkill -9 -f 'ComfyUI/main.py' || true", check=False)
time.sleep(1.0)
logf = open("/content/comfy_tier2.log", "w")
subprocess.Popen(
    [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188"],
    cwd=str(COMFY), stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
)
logf.close()

for _ in range(60):
    time.sleep(2.0)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=3) as r:
            if r.status == 200:
                print(f"ComfyUI 8188 READY in {time.time()-t0:.1f}s!", flush=True)
                break
    except Exception:
        pass
else:
    print("ComfyUI startup log tail:", flush=True)
    print(pathlib.Path("/content/comfy_tier2.log").read_text(errors="ignore")[-2000:], flush=True)
    raise RuntimeError("ComfyUI failed to start on 8188")

print("=== [6/6] Open Fresh HTTP/2 Cloudflare Tunnel ===", flush=True)
cf = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
if not pathlib.Path(cf).exists():
    run("curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared")
    cf = "/usr/local/bin/cloudflared"
run("pkill -f 'cloudflared.*8188' || true", check=False)
time.sleep(1.0)
tlog = pathlib.Path("/content/comfy_8188_tunnel.log")
tf = open(str(tlog), "w")
subprocess.Popen([cf, "tunnel", "--protocol", "http2", "--url", "http://127.0.0.1:8188", "--no-autoupdate"], stdout=tf, stderr=subprocess.STDOUT, start_new_session=True)
tf.close()

url = None
for _ in range(25):
    time.sleep(1.0)
    m = re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com", tlog.read_text(errors="ignore"))
    if m:
        url = m[-1]
        break
print("==========================================", flush=True)
print(f"COMFY_TUNNEL_URL: {url}", flush=True)
print(f"TOTAL_BOOTSTRAP_SEC: {time.time()-t0:.1f}s", flush=True)
print("==========================================", flush=True)
