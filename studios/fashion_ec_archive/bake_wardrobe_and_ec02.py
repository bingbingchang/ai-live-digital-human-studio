#!/usr/bin/env python3
"""
M01 苏知意 · 物理离场换装桥接系统（6 条跨状态像素锁片）+ 2号雾霾蓝精致女装素材库（20 条 1K 片）批产引擎
- 完全复用已验证的 G4 Blackwell DasiwaMinimaxH3 + 4B-ClipProj v3.1 + pi-H3 4-step + IndexTTS-2 管线
- 新增三大高阶导演能力：
  1. 跨锚点双锁桥接（start_pose != end_pose，且独立指定 ref_pose 确保人物出画/入画时 100% 锁定对应服装与人脸！）
  2. 入画前置静默缓冲（lead_silence_s=1.8s）：人物从画外走回画面正中后再开口，杜绝空镜幽灵配音！
  3. 试衣间画外音拟真混响滤镜（EC-EMP-002：柔和低通 + 适度衰减），让空镜过渡充满真实直播间烟火气！
"""
import argparse
import json
import math
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
CATALOG_PATH = BASE / "fashion_catalog_v2_wardrobe.json"
VOICE_LOCAL = Path(r"e:\AI\科大云宇宙\outputs\g4_live_assets\h3_tier2_lab\outputs\v3_ultimate\anchor_voice_5s.wav")
HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

EMO_PRESETS = {
    "neutral": [0.12, 0.0, 0.0, 0.0, 0.0, 0.06, 0.0, 0.86],
    "happy": [0.72, 0.0, 0.0, 0.0, 0.0, 0.0, 0.18, 0.20],
    "curious": [0.24, 0.0, 0.0, 0.0, 0.0, 0.0, 0.30, 0.65],
    "comfort": [0.14, 0.0, 0.12, 0.0, 0.0, 0.22, 0.0, 0.76],
}

WIDTH, HEIGHT, FPS = 768, 1024, 24


def _resolve_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


FFMPEG = _resolve_ffmpeg()


def http_json(url: str, payload: Optional[dict] = None, timeout: int = 60, retries: int = 5) -> dict:
    last_err = None
    for i in range(retries):
        try:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
            hdrs = {**HDR, "Content-Type": "application/json"} if payload is not None else HDR
            req = urllib.request.Request(url, data=data, headers=hdrs, method="POST" if payload is not None else "GET")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (i + 1))
    raise RuntimeError(f"HTTP failed {url}: {last_err}")


def upload_multipart(url: str, field: str, local_path: Path, remote_name: str, mime: str, extra_fields: Optional[dict] = None, retries: int = 5) -> dict:
    boundary = "----ECV2" + uuid.uuid4().hex[:10]
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{remote_name}"\r\nContent-Type: {mime}\r\n\r\n'.encode(),
        local_path.read_bytes(),
    ]
    for k, v in (extra_fields or {}).items():
        parts.append(f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}'.encode())
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    body = b"".join(parts)
    last_err = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers={**HDR, "Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
            with urllib.request.urlopen(req, timeout=90) as r:
                raw = r.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (i + 1))
    raise RuntimeError(f"Upload failed {url}: {last_err}")


def synth_tts(tts_url: str, text: str, mood: str, out_wav: Path, retries: int = 5) -> float:
    payload = {
        "text": text,
        "voice_name": VOICE_LOCAL.name,
        "emo_vector": EMO_PRESETS.get(mood, EMO_PRESETS["happy"]),
        "emo_alpha": 0.78,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err = None
    for i in range(retries):
        try:
            req = urllib.request.Request(f"{tts_url}/synth", data=body, headers={**HDR, "Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=180) as r:
                out_wav.write_bytes(r.read())
            with wave.open(str(out_wav), "rb") as wf:
                return wf.getnframes() / float(wf.getframerate())
        except Exception as e:
            last_err = e
            time.sleep(2.5 * (i + 1))
    raise RuntimeError(f"TTS synth failed: {last_err}")


def pad_or_slice_wav(src_wav: Path, start_s: float, dur_s: float, dst_wav: Path):
    subprocess.run([
        FFMPEG, "-y", "-loglevel", "error",
        "-ss", f"{start_s:.4f}", "-t", f"{dur_s:.4f}", "-i", str(src_wav),
        "-af", f"apad=whole_dur={dur_s:.4f}",
        "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le",
        str(dst_wav),
    ], check=True, timeout=60)


def shape_bridge_wav(src_wav: Path, lead_silence_s: float, target_dur_s: float, dst_wav: Path, offscreen_reverb: bool = False):
    """Adds exact lead silence (for walk-in transitions!) or subtle off-camera fitting-room acoustics, padded to finite target_dur_s."""
    filters = []
    if offscreen_reverb:
        filters.append("highpass=f=180,lowpass=f=3600,aecho=0.8:0.7:28:0.18,volume=0.78")
    if lead_silence_s > 0.01:
        ms = int(round(lead_silence_s * 1000))
        filters.append(f"adelay={ms}|{ms}")
    filters.append(f"apad=whole_dur={target_dur_s:.4f}")
    subprocess.run([
        FFMPEG, "-y", "-loglevel", "error",
        "-i", str(src_wav),
        "-af", ",".join(filters),
        "-t", f"{target_dur_s:.4f}",
        "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le",
        str(dst_wav),
    ], check=True, timeout=60)


def build_h3_graph(
    ref_remote: str,
    start_remote: str,
    end_remote: Optional[str],
    subject_desc: str,
    action_text: str,
    frames: int,
    seed: int,
    prefix: str,
    silent_closed_lips: bool = False,
    is_empty_room: bool = False,
    ext_audio_remote: Optional[str] = None,
    overlap_video_remote: Optional[str] = None,
    prev_length: int = 124,
) -> dict:
    if is_empty_room:
        prompt = (
            "integrated_multimodal_description: [Shot 1] Ultra-sharp crystal-clear stationary tripod vertical smartphone livestream footage, "
            "pure raw unedited camera video with zero subtitles, zero captions, and zero on-screen text anywhere, "
            "exact locked framing matching <Picture 1>, zero camera zoom, zero camera pan, zero lighting flicker. "
            f"{subject_desc}, {action_text}. "
            "Completely empty serene cream boutique studio with zero people appearing at any moment.\n\n"
            "overall_soundscape: Quiet natural cozy indoor room tone.\n\nnon_diegetic_music: None."
        )
    elif ext_audio_remote:
        prompt = (
            "integrated_multimodal_description: [Shot 1] Ultra-sharp crystal-clear stationary tripod vertical smartphone livestream footage, "
            "pure raw unedited camera video with zero subtitles, zero captions, and zero on-screen text anywhere, "
            "exact locked framing matching <Picture 1>, zero camera zoom, zero camera pan, zero lighting flicker. "
            f"{subject_desc}, {action_text}. "
            "Natural real-camera skin texture, authentic steady bright daylight boutique lighting, crisp eyes, accurate natural Chinese lip-sync matching the audio track, realistic knit fabric texture and natural five-finger hands.\n\n"
            "overall_soundscape: Clean bright quiet indoor studio vocal acoustics.\n\nnon_diegetic_music: None."
        )
    else:
        lip_lock = (
            "Her lips remain gently closed in a warm natural closed-lip smile throughout the entire shot — completely silent, never opening her mouth to speak and zero lip-flapping. "
            if silent_closed_lips else ""
        )
        prompt = (
            "integrated_multimodal_description: [Shot 1] Ultra-sharp crystal-clear stationary tripod vertical smartphone livestream footage, "
            "pure raw unedited camera video with zero subtitles, zero captions, and zero on-screen text anywhere, "
            "exact locked framing matching <Picture 1>, zero camera zoom, zero camera pan, zero lighting flicker. "
            f"{subject_desc}, {action_text}. {lip_lock}"
            "Natural real-camera skin texture, authentic steady bright daylight boutique lighting, crisp eyes, realistic knit fabric texture and natural five-finger hands. "
            "Silent ambient presence with zero voice and zero speech.\n\n"
            "overall_soundscape: Completely silent quiet indoor room tone with no voices.\n\nnon_diegetic_music: None."
        )

    g: Dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "DasiwaMinimaxH3_dasiwaREF2VAHybridV1.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "Load LakonLab Adapter", "inputs": {"model": ["1", 0], "adapter_name": "pi_h3_4step_dwd_adapter_int8_convrot.safetensors", "adapter_strength": 1.0}},
        "3": {
            "class_type": "ClipProjLoader",
            "inputs": {
                "clip_name": "qwen3-vl-4b-heretic_fp8_e4m3fn.safetensors",
                "type": "auto",
                "projection": "mmh3-4b-ClipProj-v3.1.safetensors",
                "device": "cuda:0",
                "mode": "resident",
            },
        },
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        # Identity/appearance reference image (<Picture 1>)
        "21": {"class_type": "LoadImage", "inputs": {"image": ref_remote}},
        "23": {"class_type": "ImageScale", "inputs": {"image": ["21", 0], "upscale_method": "lanczos", "width": WIDTH, "height": HEIGHT, "crop": "center"}},
        "6": {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": {
                "clip": ["3", 0], "vae": ["4", 0], "audio_vae": ["5", 0],
                "prompt": prompt, "width": WIDTH, "height": HEIGHT, "length": int(frames),
                "ref_image_size": "match", "ref_images.ref_image_0": ["23", 0],
            },
        },
        "19": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["2", 0], "shift_video": 12.0, "shift_audio": 3.0}},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "8": {"class_type": "pi-Flow Scheduler", "inputs": {"model": ["19", 0], "steps": 4, "min_raw_t": 0.0, "max_raw_t": 0.96, "final_step_size_scale": 0.6}},
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "12": {"class_type": "DWD Decode", "inputs": {"samples": ["11", 0]}},
    }

    # Start guide image (may differ from ref_remote for EMPTY -> STAND enter bridges!)
    if start_remote == ref_remote:
        start_img_node = ["23", 0]
    else:
        g["31"] = {"class_type": "LoadImage", "inputs": {"image": start_remote}}
        g["32"] = {"class_type": "ImageScale", "inputs": {"image": ["31", 0], "upscale_method": "lanczos", "width": WIDTH, "height": HEIGHT, "crop": "center"}}
        start_img_node = ["32", 0]

    ext_audio_ref = None
    if ext_audio_remote:
        g["60"] = {"class_type": "LoadAudio", "inputs": {"audio": ext_audio_remote}}
        ext_audio_ref = ["60", 0]

    cond = ["6", 0]
    if overlap_video_remote:
        g["50"] = {
            "class_type": "VHS_LoadVideoPath",
            "inputs": {
                "video": overlap_video_remote,
                "force_rate": 0, "custom_width": 0, "custom_height": 0,
                "frame_load_cap": 5, "skip_first_frames": max(0, prev_length - 5),
                "select_every_nth": 1, "format": "None",
            },
        }
        g["51"] = {"class_type": "ImageBlur", "inputs": {"image": ["50", 0], "blur_radius": 1, "sigma": 0.60}}
        g["52"] = {"class_type": "FastLabColorMatch", "inputs": {"target": ["51", 0], "reference": ["23", 0], "strength": 0.75}}
        guide_in: Dict[str, Any] = {
            "positive": cond, "latent": ["6", 1], "frame_idx": 0,
            "vae": ["4", 0], "image": ["52", 0],
        }
    else:
        guide_in = {
            "positive": cond, "latent": ["6", 1], "frame_idx": 0,
            "vae": ["4", 0], "image": start_img_node,
        }
    if ext_audio_ref:
        guide_in["audio_vae"] = ["5", 0]
        guide_in["audio"] = ext_audio_ref
    g["26"] = {"class_type": "MiniMaxH3AddGuide", "inputs": guide_in}
    cond = ["26", 0]

    if end_remote:
        if end_remote == ref_remote:
            end_img_node = ["23", 0]
        elif end_remote == start_remote:
            end_img_node = start_img_node
        else:
            g["33"] = {"class_type": "LoadImage", "inputs": {"image": end_remote}}
            g["34"] = {"class_type": "ImageScale", "inputs": {"image": ["33", 0], "upscale_method": "lanczos", "width": WIDTH, "height": HEIGHT, "crop": "center"}}
            end_img_node = ["34", 0]
        g["27"] = {
            "class_type": "MiniMaxH3AddGuide",
            "inputs": {"positive": cond, "latent": ["6", 1], "frame_idx": -1, "vae": ["4", 0], "image": end_img_node},
        }
        cond = ["27", 0]

    g["9"] = {"class_type": "BasicGuider", "inputs": {"model": ["19", 0], "conditioning": cond}}
    g["11"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["10", 0], "guider": ["9", 0], "sampler": ["7", 0], "sigmas": ["8", 0], "latent_image": ["6", 1]}}

    if ext_audio_ref:
        audio_out = ext_audio_ref
    else:
        g["13"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}}
        audio_out = ["13", 0]

    g["15"] = {
        "class_type": "FastH264VideoSave",
        "inputs": {"images": ["12", 0], "audio": audio_out, "fps": float(FPS), "filename_prefix": f"ec_fashion_v2/{prefix}", "crf": 16, "preset": "ultrafast"},
    }
    return g


def run_comfy_and_download(comfy_url: str, graph: dict, dst_mp4: Path, timeout_s: int = 300) -> Tuple[float, str]:
    t0 = time.time()
    pid = http_json(f"{comfy_url}/prompt", {"prompt": graph, "client_id": f"ec2_{uuid.uuid4().hex[:6]}"})["prompt_id"]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        time.sleep(1.0)
        hist = http_json(f"{comfy_url}/history/{pid}")
        if pid not in hist:
            continue
        item = hist[pid]
        st = item.get("status") or {}
        if st.get("status_str") == "error":
            raise RuntimeError(json.dumps(st.get("messages", []), ensure_ascii=False)[:600])
        if st.get("completed"):
            exec_s = round(time.time() - t0, 2)
            for out in (item.get("outputs") or {}).values():
                for k in ("videos", "gifs", "images"):
                    for v in (out.get(k) or []):
                        if str(v.get("filename", "")).endswith(".mp4"):
                            sub = v.get("subfolder", "")
                            fn = v["filename"]
                            q = f"filename={urllib.parse.quote(fn)}&subfolder={urllib.parse.quote(sub)}&type=output"
                            dl_err = None
                            for att in range(5):
                                try:
                                    req = urllib.request.Request(f"{comfy_url}/view?{q}", headers=HDR)
                                    with urllib.request.urlopen(req, timeout=120) as r:
                                        dst_mp4.write_bytes(r.read())
                                    dl_err = None
                                    break
                                except Exception as e:
                                    dl_err = e
                                    time.sleep(2.0 * (att + 1))
                            if dl_err:
                                raise dl_err
                            remote_abs = f"/content/ComfyUI/output/{sub}/{fn}" if sub else f"/content/ComfyUI/output/{fn}"
                            return exec_s, remote_abs
            raise RuntimeError("ComfyUI returned no MP4 output")
    raise TimeoutError(f"ComfyUI timed out waiting for {pid}")


def _probe_frames(mp4: Path) -> int:
    cap = cv2.VideoCapture(str(mp4))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return max(1, n)


def mux_single_with_wav(vid_mp4: Path, wav_path: Path, dst_mp4: Path):
    vid_dur = _probe_frames(vid_mp4) / float(FPS)
    with tempfile.TemporaryDirectory() as td:
        pad_wav = Path(td) / "pad.wav"
        subprocess.run([
            FFMPEG, "-y", "-loglevel", "error",
            "-i", str(wav_path),
            "-af", f"apad=whole_dur={vid_dur:.4f}", "-t", f"{vid_dur:.4f}",
            "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(pad_wav),
        ], check=True, timeout=60)
        subprocess.run([
            FFMPEG, "-y", "-loglevel", "error",
            "-i", str(vid_mp4), "-i", str(pad_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(dst_mp4),
        ], check=True, timeout=60)


def stitch_windows_with_lossless_wav(win_mp4s: List[Path], full_wav: Path, dst_mp4: Path, overlap_frames: int = 5):
    if len(win_mp4s) == 1:
        mux_single_with_wav(win_mp4s[0], full_wav, dst_mp4)
        return
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        trimmed = []
        total_frames = 0
        for idx, wp in enumerate(win_mp4s):
            if idx == 0:
                w0_norm = tdir / "w0_norm.mp4"
                subprocess.run([
                    FFMPEG, "-y", "-loglevel", "error",
                    "-i", str(wp), "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
                    str(w0_norm),
                ], check=True, timeout=60)
                trimmed.append(w0_norm)
                total_frames += _probe_frames(w0_norm)
            else:
                tp = tdir / f"w{idx}_trim.mp4"
                subprocess.run([
                    FFMPEG, "-y", "-loglevel", "error",
                    "-i", str(wp), "-vf", f"trim=start_frame={overlap_frames},setpts=PTS-STARTPTS",
                    "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
                    str(tp),
                ], check=True, timeout=60)
                trimmed.append(tp)
                total_frames += _probe_frames(tp)

        vid_dur = total_frames / float(FPS)
        list_txt = tdir / "concat.txt"
        list_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in trimmed), encoding="utf-8")
        cat_mp4 = tdir / "cat_vid.mp4"
        subprocess.run([
            FFMPEG, "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(list_txt),
            "-c:v", "copy", str(cat_mp4),
        ], check=True, timeout=60)
        mux_single_with_wav(cat_mp4, full_wav, dst_mp4)


def compute_dual_qc(mp4_path: Path, start_bgr: np.ndarray, end_bgr: np.ndarray) -> dict:
    cap = cv2.VideoCapture(str(mp4_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    ok0, f0 = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
    okm, fm = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 1))
    oke, fe = cap.read()
    cap.release()
    def sim(ref, img):
        if img is None or ref is None:
            return 0.0
        a = cv2.resize(ref, (256, 341)).astype(np.float32)
        b = cv2.resize(img, (256, 341)).astype(np.float32)
        return round(float(np.mean((a - a.mean()) * (b - b.mean())) / ((a.std() * b.std()) + 1e-6)), 4)
    sharp = round(float(cv2.Laplacian(cv2.cvtColor(fm, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), 1) if okm else 0.0
    return {
        "duration_s": round(n / fps, 2),
        "frames": n,
        "start_corr": sim(start_bgr, f0 if ok0 else None),
        "end_corr": sim(end_bgr, fe if oke else None),
        "sharpness": sharp,
    }


def build_qc_sheet(items: List[Tuple[str, Path]], out_jpg: Path):
    rows = []
    for aid, p in items:
        if not p.exists():
            continue
        cap = cv2.VideoCapture(str(p))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n < 4:
            cap.release()
            continue
        tiles = []
        for idx in (0, n // 4, n // 2, (3 * n) // 4, max(0, n - 1)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = cap.read()
            if not ok:
                fr = np.zeros((240, 180, 3), dtype=np.uint8)
            fr = cv2.resize(fr, (180, 240), interpolation=cv2.INTER_AREA)
            cv2.putText(fr, f"{aid} f{idx}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(fr)
        cap.release()
        rows.append(np.hstack(tiles))
    if rows:
        grid = np.vstack(rows)
        ok, buf = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            out_jpg.parent.mkdir(parents=True, exist_ok=True)
            out_jpg.write_bytes(buf.tobytes())
            print(f"[QC] Saved 5-frame sheet -> {out_jpg} ({grid.shape[1]}x{grid.shape[0]})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-url", required=True)
    ap.add_argument("--tts-url", required=True)
    ap.add_argument("--mode", required=True, choices=["bridges", "ec02_silent", "ec02_voiced", "ec02_all", "all"])
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    comfy_url = args.comfy_url.rstrip("/")
    tts_url = args.tts_url.rstrip("/")
    cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    # Load & upload all 3 anchors (EMPTY, EC01, EC02)
    anchor_bgrs: Dict[str, np.ndarray] = {}
    for pose_key, info in cat["anchors"].items():
        lp = BASE / info["local"]
        assert lp.exists(), f"Missing anchor: {lp}"
        bgr = cv2.imdecode(np.fromfile(str(lp), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert bgr is not None
        anchor_bgrs[pose_key] = bgr
        print(f"[Upload] {pose_key} ({lp.name}) -> ComfyUI ({info['remote']})", flush=True)
        upload_multipart(f"{comfy_url}/upload/image", "image", lp, info["remote"], "image/png", {"overwrite": "true"})

    print(f"[Upload] Voice {VOICE_LOCAL.name} -> IndexTTS-2...", flush=True)
    upload_multipart(f"{tts_url}/upload_voice", "file", VOICE_LOCAL, VOICE_LOCAL.name, "audio/wav")

    # 1. Wardrobe bridges
    if args.mode in ("bridges", "all"):
        b_dir = BASE / "assets_WARDROBE_1k"
        b_dir.mkdir(parents=True, exist_ok=True)
        b_reg_path = BASE / "registry_WARDROBE.json"
        b_reg = json.loads(b_reg_path.read_text(encoding="utf-8")) if b_reg_path.exists() else {"assets": []}
        b_by_id = {a["asset_id"]: a for a in b_reg.get("assets", [])}
        b_qc: List[Tuple[str, Path]] = []

        for idx, item in enumerate(cat["wardrobe_bridges"], 1):
            aid = item["asset_id"]
            if only_set and aid not in only_set:
                continue
            dst = b_dir / f"{aid}_{item['family']}.mp4"
            if dst.exists() and dst.stat().st_size > 150_000 and aid in b_by_id:
                print(f"[BRIDGE {idx}/6] SKIP: {dst.name}", flush=True)
                b_qc.append((aid, dst))
                continue

            sp, ep, rp = item["start_pose"], item["end_pose"], item["ref_pose"]
            s_rem = cat["anchors"][sp]["remote"]
            e_rem = cat["anchors"][ep]["remote"]
            r_rem = cat["anchors"][rp]["remote"]
            subj = cat["subjects"][item["subject_key"]]
            is_empty = (item["subject_key"] == "EMPTY")

            print(f"\n[BRIDGE {idx}/6] BAKING {aid} | {item['title_zh']} ({sp} -> {ep})...", flush=True)
            if item["kind"] == "silent":
                g = build_h3_graph(r_rem, s_rem, e_rem, subj, item["action"], item["frames"], item["seed"], aid, silent_closed_lips=(not is_empty), is_empty_room=is_empty)
                exec_s, _ = run_comfy_and_download(comfy_url, g, dst)
                qc = compute_dual_qc(dst, anchor_bgrs[sp], anchor_bgrs[ep])
                print(f"  ✅ {aid} done in {exec_s}s | {qc}", flush=True)
            elif item["kind"] == "offscreen_voice":
                with tempfile.TemporaryDirectory() as td:
                    tdir = Path(td)
                    raw_wav = tdir / f"{aid}_raw.wav"
                    shaped_wav = tdir / f"{aid}_shaped.wav"
                    dur_s = synth_tts(tts_url, item["speech_text"], item.get("mood", "happy"), raw_wav)
                    vid_frames = 158 if dur_s > 5.0 else 124
                    vid_dur = vid_frames / float(FPS)
                    shape_bridge_wav(raw_wav, 0.35, vid_dur, shaped_wav, offscreen_reverb=True)
                    raw_mp4 = tdir / f"{aid}_vid.mp4"
                    g = build_h3_graph(r_rem, s_rem, e_rem, subj, item["action"], vid_frames, item["seed"], aid, is_empty_room=True)
                    exec_s, _ = run_comfy_and_download(comfy_url, g, raw_mp4)
                    mux_single_with_wav(raw_mp4, shaped_wav, dst)
                    qc = compute_dual_qc(dst, anchor_bgrs[sp], anchor_bgrs[ep])
                    print(f"  ✅ {aid} (offscreen VO {dur_s:.2f}s) done in {exec_s}s | {qc}", flush=True)
            else:
                # bridge_voiced: 1 single seamless 158f (6.58s) shot with exact lead silence (walk-in) or tail walk-out!
                with tempfile.TemporaryDirectory() as td:
                    tdir = Path(td)
                    raw_wav = tdir / f"{aid}_raw.wav"
                    shaped_wav = tdir / f"{aid}_shaped.wav"
                    dur_s = synth_tts(tts_url, item["speech_text"], item.get("mood", "happy"), raw_wav)
                    lead_s = float(item.get("lead_silence_s", 0.0))
                    tail_s = float(item.get("tail_walk_s", 0.4))
                    total_need = dur_s + lead_s + tail_s
                    cur_frames = int(min(158, max(124, ((math.ceil(total_need * FPS) - 2 + 3) // 4) * 4 + 2)))
                    cur_dur = cur_frames / float(FPS)
                    # If speech + lead slightly exceeds 6.58s, compress lead slightly so speech finishes cleanly
                    eff_lead = min(lead_s, max(0.6, cur_dur - dur_s - 0.35)) if lead_s > 0 else 0.0
                    shape_bridge_wav(raw_wav, eff_lead, cur_dur, shaped_wav, offscreen_reverb=False)
                    rem_wav = f"ec2_{aid}.wav"
                    upload_multipart(f"{tts_url}/upload_comfy_input", "file", shaped_wav, rem_wav, "audio/wav")

                    raw_mp4 = tdir / f"{aid}_raw.mp4"
                    g = build_h3_graph(r_rem, s_rem, e_rem, subj, item["action_body"], cur_frames, item["seed"], aid, ext_audio_remote=rem_wav)
                    exec_s, _ = run_comfy_and_download(comfy_url, g, raw_mp4)
                    mux_single_with_wav(raw_mp4, shaped_wav, dst)
                    qc = compute_dual_qc(dst, anchor_bgrs[sp], anchor_bgrs[ep])
                    print(f"  ✅ {aid} (tts={dur_s:.2f}s, lead={eff_lead:.2f}s, {cur_frames}f) done in {exec_s}s | {qc}", flush=True)

            b_qc.append((aid, dst))
            b_by_id[aid] = {
                "asset_id": aid,
                "rel_path": f"assets_WARDROBE_1k/{dst.name}",
                "title_zh": item["title_zh"],
                "macro_state": item["macro_state"],
                "plate_group": item["plate_group"],
                "family": item["family"],
                "start_pose": sp,
                "end_pose": ep,
                "valence": item["valence"],
                "arousal": item["arousal"],
                "expr_state": item["expr_state"],
                "has_audio": item["kind"] != "silent",
                "speech_text": item.get("speech_text", ""),
                **qc,
            }
            b_reg["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            b_reg["assets"] = sorted(b_by_id.values(), key=lambda x: x["asset_id"])
            b_reg_path.write_text(json.dumps(b_reg, ensure_ascii=False, indent=2), encoding="utf-8")

        build_qc_sheet(b_qc, BASE / "qc" / "wardrobe_bridges_qc.jpg")

    # 2. EC02 (20 refined misty-blue assets)
    if args.mode in ("ec02_silent", "ec02_voiced", "ec02_all", "all"):
        out_dir = BASE / "assets_EC02_1k"
        out_dir.mkdir(parents=True, exist_ok=True)
        reg_path = BASE / "registry_EC02.json"
        reg = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {"sku": cat["sku_EC02"], "assets": []}
        by_id = {a["asset_id"]: a for a in reg.get("assets", [])}

        rem_ec02 = cat["anchors"]["P_EC02_STAND"]["remote"]
        bgr_ec02 = anchor_bgrs["P_EC02_STAND"]
        subj_ec02 = cat["subjects"]["EC02"]
        qc_silent: List[Tuple[str, Path]] = []
        qc_voiced: List[Tuple[str, Path]] = []

        clips = cat["clips_EC02"]
        for idx, item in enumerate(clips, 1):
            aid = item["asset_id"]
            if only_set and aid not in only_set:
                continue
            if args.mode == "ec02_silent" and item["kind"] != "silent":
                continue
            if args.mode == "ec02_voiced" and item["kind"] != "voiced":
                continue

            dst = out_dir / f"{aid}_{item['family']}.mp4"
            if dst.exists() and dst.stat().st_size > 150_000 and aid in by_id:
                print(f"[EC02 {idx}/{len(clips)}] SKIP: {dst.name}", flush=True)
                (qc_silent if item["kind"] == "silent" else qc_voiced).append((aid, dst))
                continue

            print(f"\n[EC02 {idx}/{len(clips)}] BAKING {aid} | {item['title_zh']} ({item['kind']})...", flush=True)
            if item["kind"] == "silent":
                g = build_h3_graph(rem_ec02, rem_ec02, rem_ec02, subj_ec02, item["action"], item["frames"], item["seed"], aid, silent_closed_lips=True)
                exec_s, _ = run_comfy_and_download(comfy_url, g, dst)
                qc = compute_dual_qc(dst, bgr_ec02, bgr_ec02)
                print(f"  ✅ {aid} done in {exec_s}s | {qc}", flush=True)
            else:
                with tempfile.TemporaryDirectory() as td:
                    tdir = Path(td)
                    full_wav = tdir / f"{aid}_full.wav"
                    dur_s = synth_tts(tts_url, item["speech_text"], item.get("mood", "happy"), full_wav)
                    print(f"  🎙️ IndexTTS-2 synthesized {dur_s:.2f}s WAV", flush=True)

                    win_len = 124
                    ov_frames = 5
                    target_total_s = dur_s + 0.40
                    plan_frames: List[int] = []
                    covered_s = 0.0
                    while True:
                        start_s_est = 0.0 if not plan_frames else (covered_s - ov_frames / float(FPS))
                        rem_s = target_total_s - start_s_est
                        if rem_s <= 6.45:
                            f_need = int(math.ceil(rem_s * FPS))
                            f_aligned = ((max(74, f_need) - 2 + 3) // 4) * 4 + 2
                            f_aligned = max(74, min(158, f_aligned))
                            plan_frames.append(f_aligned)
                            break
                        plan_frames.append(win_len)
                        covered_s = start_s_est + (win_len / float(FPS))

                    n_win = len(plan_frames)
                    win_mp4s = []
                    prev_remote_mp4 = None
                    prev_actual_frames = win_len
                    cum_video_s = 0.0

                    for w, cur_frames in enumerate(plan_frames):
                        start_s = 0.0 if w == 0 else max(0.0, cum_video_s - (ov_frames / float(FPS)))
                        cur_dur = cur_frames / float(FPS)
                        slice_wav = tdir / f"{aid}_w{w}.wav"
                        pad_or_slice_wav(full_wav, start_s, cur_dur, slice_wav)
                        rem_wav = f"ec2_{aid}_w{w}.wav"
                        upload_multipart(f"{tts_url}/upload_comfy_input", "file", slice_wav, rem_wav, "audio/wav")

                        g = build_h3_graph(
                            rem_ec02, rem_ec02, rem_ec02 if (w == n_win - 1) else None,
                            subj_ec02, item["action_body"], cur_frames,
                            95000 + idx * 10 + w, f"{aid}_w{w}",
                            ext_audio_remote=rem_wav,
                            overlap_video_remote=prev_remote_mp4,
                            prev_length=prev_actual_frames,
                        )
                        w_local = tdir / f"{aid}_w{w}.mp4"
                        exec_s, prev_remote_mp4 = run_comfy_and_download(comfy_url, g, w_local)
                        prev_actual_frames = max(10, _probe_frames(w_local))
                        if w == 0:
                            cum_video_s = prev_actual_frames / float(FPS)
                        else:
                            cum_video_s += max(0, prev_actual_frames - ov_frames) / float(FPS)
                        win_mp4s.append(w_local)
                        print(f"    Window {w+1}/{n_win} ({prev_actual_frames}f / {cur_dur:.2f}s) baked in {exec_s}s", flush=True)

                    stitch_windows_with_lossless_wav(win_mp4s, full_wav, dst, overlap_frames=ov_frames)
                    qc = compute_dual_qc(dst, bgr_ec02, bgr_ec02)
                    print(f"  ✅ {aid} stitched ({n_win} windows) | {qc}", flush=True)

            (qc_silent if item["kind"] == "silent" else qc_voiced).append((aid, dst))
            by_id[aid] = {
                "asset_id": aid,
                "role_id": "M01_EC02_fashion_misty_blue",
                "sku_code": "EC02",
                "rel_path": f"assets_EC02_1k/{dst.name}",
                "title_zh": item["title_zh"],
                "macro_state": item["macro_state"],
                "plate_group": item["plate_group"],
                "family": item["family"],
                "start_pose": "P_EC02_STAND",
                "end_pose": "P_EC02_STAND",
                "valence": item["valence"],
                "arousal": item["arousal"],
                "expr_state": item["expr_state"],
                "has_audio": item["kind"] == "voiced",
                "trigger_intent": item.get("trigger_intent", item["family"]),
                "speech_text": item.get("speech_text", ""),
                **qc,
            }
            reg["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            reg["assets"] = sorted(by_id.values(), key=lambda x: x["asset_id"])
            reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")

        if qc_silent:
            build_qc_sheet(qc_silent, BASE / "qc" / "ec02_silent10_qc.jpg")
        if qc_voiced:
            build_qc_sheet(qc_voiced, BASE / "qc" / "ec02_voiced10_qc.jpg")

    print("\n🎉 BATCH COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
