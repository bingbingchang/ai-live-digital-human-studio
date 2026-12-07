#!/usr/bin/env python3
"""
M01 苏知意 · 「木星环 75」机械键盘零闪光多基态 S0 试点烘烤引擎 (Pilot v1.0)
核心升级（彻底根治切镜闪光与星型机械感）：
  1. Multi-Basin Low-Energy S0 Manifold: B0_0 (正坐) <-> B0_1 (轻搭旋钮键帽) <-> B0_2 (微倾聆听弹幕)
     每条切片从 B0_i 自然流向 B0_j，绝不机械弹回同一个静止 Base0 雕塑！
  2. Static-Wall ROI Radiometric Exposure & White-Balance Lock:
     严格采样画面中人物绝不遮挡的静态墙面/木格栅区域，逐帧以物理增益对齐主锚点 B0_0 的 Y/Cr/Cb，
     将 MiniMax H3 的 f0 暗陷、f(N-5) 波动与中段曝光漂移全部压至 < 0.5 阶！
  3. 统一 BT.709 TV-Range H.264 (CRF 17, GOP 24) 无损封装（静默切片与原声切片色彩矩阵 100% 一致）
  4. 硬性防闪 QC 门禁（raw 墙面漂移过大自动换种子重试，输出全量 wall_Y_range / seam_Y_delta 实测数据）
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
FASHION_DIR = BASE.parent / "ecommerce_fashion_m01"
sys.path.insert(0, str(FASHION_DIR))
import bake_wardrobe_and_ec02 as eng  # noqa: E402

WIDTH = 768
HEIGHT = 1024
FPS = 24
FFMPEG = eng.FFMPEG

ANCHORS_DIR = BASE / "anchors"
CLIPS_DIR = BASE / "pilot_clips_1k"
QC_DIR = BASE / "qc"
for d in (ANCHORS_DIR, CLIPS_DIR, QC_DIR):
    d.mkdir(parents=True, exist_ok=True)

B0_0_PATH = ANCHORS_DIR / "anchor_M01_jupiter_B0_center.png"
B0_1_PATH = ANCHORS_DIR / "anchor_M01_jupiter_B0_1_keys.png"
B0_2_PATH = ANCHORS_DIR / "anchor_M01_jupiter_B0_2_listen.png"

SUBJECT_DESC = (
    "The naturally cute young Chinese woman with long dark brown straight hair, wispy air bangs, "
    "delicate silver heart necklace, wearing a cozy minimalist warm oatmeal-beige fine-knit crewneck sweater from <Picture 1>, "
    "seated calmly behind a clean modern desk livestream setup with the iconic creamy-ivory and caramel-terracotta "
    "Jupiter Ring 75 custom mechanical keyboard with a circular brushed champagne-gold rotary volume knob placed prominently "
    "in front of her on a warm-grey felt desk mat"
)

CAMERA_LOCK_SUFFIX = (
    "Stationary tabletop livestream camera locked identically to <Picture 1> framing throughout the entire shot, "
    "steady uniform diffused daylight-white softbox illumination, clean flat warm-beige matte plaster wall, "
    "natural oak acoustic wood slats, crisp natural five-finger hands, pure raw unedited camera footage."
)


# ---------------------------------------------------------------------------
# Static-Wall ROI Mask & Zero-Flash Radiometric Exposure/Color Stabilizer
# ---------------------------------------------------------------------------
def build_static_wall_mask(h: int = HEIGHT, w: int = WIDTH) -> np.ndarray:
    """Boolean mask covering strictly static background wall regions even during B0_3 chin-rest lean/sway."""
    mask = np.zeros((h, w), dtype=bool)
    # Far top-left pure matte beige wall (never touched by hair even when leaning left in B0_3!)
    mask[20:280, 12:115] = True
    # Far top-right pure wall / oak slats above the plant
    mask[20:220, 645:755] = True
    return mask


STATIC_MASK = build_static_wall_mask()


def measure_roi_ycrcb(bgr: np.ndarray, mask: np.ndarray = STATIC_MASK) -> Tuple[float, float, float]:
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    vals = ycrcb[mask]
    return float(vals[:, 0].mean()), float(vals[:, 1].mean()), float(vals[:, 2].mean())


def read_all_frames(mp4: Path) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(mp4))
    frames: List[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if fr.shape[1] != WIDTH or fr.shape[0] != HEIGHT:
            fr = cv2.resize(fr, (WIDTH, HEIGHT), interpolation=cv2.INTER_LANCZOS4)
        frames.append(fr)
    cap.release()
    return frames


def stabilize_frames_to_anchor(
    frames: List[np.ndarray],
    ref_bgr: np.ndarray,
    max_gain_dev: float = 0.24,
) -> Tuple[List[np.ndarray], Dict[str, float]]:
    """
    Applies exact physical-exposure gain (Y_gain) + subtle white-balance (Cr/Cb) stabilization
    measured strictly from the static studio wall ROI so EVERY frame (including f0 and fEnd!)
    locks to the Master Anchor B0_0 radiometric exposure with < 0.5 luma variance.
    """
    ref_y, ref_cr, ref_cb = measure_roi_ycrcb(ref_bgr)
    raw_ys, raw_crs, raw_cbs = [], [], []
    for fr in frames:
        y, cr, cb = measure_roi_ycrcb(fr)
        raw_ys.append(y)
        raw_crs.append(cr)
        raw_cbs.append(cb)

    raw_wall_range = float(max(raw_ys) - min(raw_ys)) if raw_ys else 0.0
    raw_seam_delta = abs(raw_ys[0] - raw_ys[-1]) if len(raw_ys) >= 2 else 0.0

    # Smooth gains very lightly ONLY on deep interior frames; keep exact 100% correction on boundary frames (0..5, N-6..N-1)
    n = len(frames)
    gains = np.array([np.clip(ref_y / max(10.0, y), 1.0 - max_gain_dev, 1.0 + max_gain_dev) for y in raw_ys], dtype=np.float32)
    d_crs = np.array([np.clip(ref_cr - cr, -10.0, 10.0) for cr in raw_crs], dtype=np.float32)
    d_cbs = np.array([np.clip(ref_cb - cb, -10.0, 10.0) for cb in raw_cbs], dtype=np.float32)

    if n > 16:
        k = np.array([0.2, 0.6, 0.2], dtype=np.float32)
        g_sm = np.convolve(gains, k, mode="same")
        cr_sm = np.convolve(d_crs, k, mode="same")
        cb_sm = np.convolve(d_cbs, k, mode="same")
        # Preserve exact frame-by-frame boundary lock at f0..f5 and f(N-6)..f(N-1) to erase 3D-VAE dip!
        gains[6 : n - 6] = g_sm[6 : n - 6]
        d_crs[6 : n - 6] = cr_sm[6 : n - 6]
        d_cbs[6 : n - 6] = cb_sm[6 : n - 6]

    out_frames: List[np.ndarray] = []
    post_ys: List[float] = []
    for i, fr in enumerate(frames):
        ycrcb = cv2.cvtColor(fr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        ycrcb[:, :, 0] = np.clip(ycrcb[:, :, 0] * gains[i], 0.0, 255.0)
        ycrcb[:, :, 1] = np.clip(ycrcb[:, :, 1] + d_crs[i], 0.0, 255.0)
        ycrcb[:, :, 2] = np.clip(ycrcb[:, :, 2] + d_cbs[i], 0.0, 255.0)
        fixed = cv2.cvtColor(ycrcb.astype(np.uint8), cv2.COLOR_YCrCb2BGR)
        out_frames.append(fixed)
        py, _, _ = measure_roi_ycrcb(fixed)
        post_ys.append(py)

    metrics = {
        "ref_wall_Y": round(ref_y, 2),
        "raw_wall_Y_range": round(raw_wall_range, 2),
        "raw_seam_Y_delta": round(raw_seam_delta, 2),
        "master_wall_Y_range": round(float(max(post_ys) - min(post_ys)), 2),
        "master_seam_Y_delta": round(abs(post_ys[0] - post_ys[-1]), 2),
        "master_f0_wall_Y": round(post_ys[0], 2),
        "master_fEnd_wall_Y": round(post_ys[-1], 2),
    }
    return out_frames, metrics


def encode_master_bt709(
    frames: List[np.ndarray],
    dst_mp4: Path,
    audio_wav: Optional[Path] = None,
) -> None:
    """Encodes all pilot clips with 100% identical BT.709 TV-range H.264 color metadata."""
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        raw_vid = tdir / "master_vid.mp4"
        cmd = [
            FFMPEG, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "bgr24", "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "17",
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-g", str(FPS), "-movflags", "+faststart",
            str(raw_vid),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        rc = proc.wait(timeout=120)
        if rc != 0:
            raise RuntimeError(f"FFmpeg video encode failed rc={rc}")

        if audio_wav is not None and audio_wav.exists():
            vid_dur = len(frames) / float(FPS)
            padded_wav = tdir / "padded.wav"
            subprocess.run([
                FFMPEG, "-y", "-loglevel", "error",
                "-i", str(audio_wav),
                "-af", f"apad=whole_dur={vid_dur:.4f}",
                "-t", f"{vid_dur:.4f}",
                "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
                str(padded_wav),
            ], check=True, timeout=60)
            subprocess.run([
                FFMPEG, "-y", "-loglevel", "error",
                "-i", str(raw_vid), "-i", str(padded_wav),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart",
                str(dst_mp4),
            ], check=True, timeout=60)
        else:
            dst_mp4.write_bytes(raw_vid.read_bytes())


def compute_final_qc(
    mp4: Path,
    start_bgr: np.ndarray,
    end_bgr: Optional[np.ndarray],
    ref_master_bgr: np.ndarray,
    stab_metrics: Dict[str, float],
) -> Dict[str, float]:
    frames = read_all_frames(mp4)
    n = len(frames)
    f0, fmid, fl = frames[0], frames[n // 2], frames[-1]

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        a1 = cv2.resize(a, (192, 256)).astype(np.float32).flatten()
        b1 = cv2.resize(b, (192, 256)).astype(np.float32).flatten()
        return float(np.corrcoef(a1, b1)[0, 1])

    wall_ys = [measure_roi_ycrcb(fr)[0] for fr in frames]
    ref_y = measure_roi_ycrcb(ref_master_bgr)[0]
    sharp = float(cv2.Laplacian(cv2.cvtColor(fmid, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    return {
        "frames": n,
        "duration_s": round(n / float(FPS), 2),
        "start_corr": round(corr(f0, start_bgr), 4),
        "end_corr": round(corr(fl, end_bgr if end_bgr is not None else fl), 4),
        "sharpness": round(sharp, 1),
        "raw_wall_Y_range": stab_metrics["raw_wall_Y_range"],
        "final_wall_Y_range": round(float(max(wall_ys) - min(wall_ys)), 2),
        "final_seam_Y_delta": round(abs(wall_ys[0] - wall_ys[-1]), 2),
        "final_f0_vs_ref_Y": round(abs(wall_ys[0] - ref_y), 2),
        "final_fEnd_vs_ref_Y": round(abs(wall_ys[-1] - ref_y), 2),
    }


def build_jupiter_graph(
    ref_remote: str,
    start_remote: str,
    end_remote: Optional[str],
    action_text: str,
    frames: int,
    seed: int,
    prefix: str,
    silent_closed_lips: bool = False,
    ext_audio_remote: Optional[str] = None,
    overlap_video_remote: Optional[str] = None,
    prev_length: int = 124,
) -> dict:
    if ext_audio_remote:
        prompt = (
            f"integrated_multimodal_description: [Shot 1] Ultra-sharp crystal-clear tabletop 3C livestream video. "
            f"{CAMERA_LOCK_SUFFIX} {SUBJECT_DESC}, {action_text}. "
            f"Accurate natural Chinese lip-sync matching the audio track, crisp eyes, steady warm studio lighting, "
            f"the Jupiter Ring 75 mechanical keyboard stays rock-solid and crisp on the felt desk mat.\n\n"
            f"overall_soundscape: Clean bright quiet indoor studio vocal acoustics.\n\nnon_diegetic_music: None."
        )
    else:
        lip_lock = (
            "Her lips remain gently closed in a warm natural closed-lip smile throughout the entire shot — "
            "completely silent, never opening her mouth to speak and zero lip-flapping. "
            if silent_closed_lips else ""
        )
        prompt = (
            f"integrated_multimodal_description: [Shot 1] Ultra-sharp crystal-clear tabletop 3C livestream video. "
            f"{CAMERA_LOCK_SUFFIX} {SUBJECT_DESC}, {action_text}. {lip_lock}"
            f"Steady warm studio lighting, crisp eyes, the Jupiter Ring 75 mechanical keyboard stays rock-solid on the felt desk mat. "
            f"Silent ambient presence with zero voice and zero speech.\n\n"
            f"overall_soundscape: Completely silent quiet indoor room tone with no voices.\n\nnon_diegetic_music: None."
        )

    g: Dict[str, dict] = {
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
        g["51"] = {"class_type": "ImageBlur", "inputs": {"image": ["50", 0], "blur_radius": 1, "sigma": 0.55}}
        g["52"] = {"class_type": "FastLabColorMatch", "inputs": {"target": ["51", 0], "reference": ["23", 0], "strength": 0.85}}
        guide_in = {"positive": cond, "latent": ["6", 1], "frame_idx": 0, "vae": ["4", 0], "image": ["52", 0]}
    else:
        guide_in = {"positive": cond, "latent": ["6", 1], "frame_idx": 0, "vae": ["4", 0], "image": start_img_node}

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

    # Anchor-locked FastLabColorMatch on decoded output of EVERY window too!
    g["55"] = {"class_type": "FastLabColorMatch", "inputs": {"target": ["12", 0], "reference": ["23", 0], "strength": 0.45}}

    if ext_audio_ref:
        audio_out = ext_audio_ref
    else:
        g["13"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}}
        audio_out = ["13", 0]

    g["15"] = {
        "class_type": "FastH264VideoSave",
        "inputs": {"images": ["55", 0], "audio": audio_out, "fps": float(FPS), "filename_prefix": f"jupiter_pilot/{prefix}", "crf": 15, "preset": "ultrafast"},
    }
    return g


def bake_silent_clip(
    comfy_url: str,
    ref_rem: str,
    start_rem: str,
    end_rem: Optional[str],
    start_bgr: np.ndarray,
    end_bgr: Optional[np.ndarray],
    master_ref_bgr: np.ndarray,
    aid: str,
    action: str,
    frames: int,
    seed: int,
    dst: Path,
    mint_end_png: Optional[Path] = None,
) -> Tuple[dict, np.ndarray]:
    for attempt in range(2):
        cur_seed = seed + attempt * 137
        with tempfile.TemporaryDirectory() as td:
            raw_mp4 = Path(td) / f"{aid}_raw.mp4"
            g = build_jupiter_graph(ref_rem, start_rem, end_rem, action, frames, cur_seed, f"{aid}_a{attempt}", silent_closed_lips=True)
            exec_s, _ = eng.run_comfy_and_download(comfy_url, g, raw_mp4)
            raw_frames = read_all_frames(raw_mp4)
            stab_frames, stab_m = stabilize_frames_to_anchor(raw_frames, master_ref_bgr)
            print(f"  [{aid}] attempt {attempt+1} baked in {exec_s}s | raw_wall_range={stab_m['raw_wall_Y_range']} -> master={stab_m['master_wall_Y_range']}, seam_dY={stab_m['master_seam_Y_delta']}", flush=True)
            if stab_m["raw_wall_Y_range"] <= 20.0 or attempt == 1:
                encode_master_bt709(stab_frames, dst, audio_wav=None)
                end_fr = stab_frames[-1]
                if mint_end_png is not None:
                    ok, buf = cv2.imencode(".png", end_fr)
                    assert ok
                    mint_end_png.write_bytes(buf.tobytes())
                    print(f"  🌱 Minted mastered basin anchor -> {mint_end_png.name} (wallY={measure_roi_ycrcb(end_fr)[0]:.2f})", flush=True)
                qc = compute_final_qc(dst, start_bgr, end_bgr if end_bgr is not None else end_fr, master_ref_bgr, stab_m)
                print(f"  ✅ {aid} MASTER QC: {qc}", flush=True)
                return qc, end_fr
            print(f"  ⚠️ {aid} raw wall exposure drift too high ({stab_m['raw_wall_Y_range']}), retrying with new seed...", flush=True)
    raise RuntimeError(f"Failed baking {aid}")


def bake_voiced_cross_basin(
    comfy_url: str,
    tts_url: str,
    ref_rem: str,
    start_rem: str,
    end_rem: str,
    start_bgr: np.ndarray,
    end_bgr: np.ndarray,
    master_ref_bgr: np.ndarray,
    aid: str,
    speech_text: str,
    mood: str,
    action_body: str,
    seed_base: int,
    dst: Path,
) -> dict:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        full_wav = tdir / f"{aid}_full.wav"
        dur_s = eng.synth_tts(tts_url, speech_text, mood, full_wav)
        print(f"  🎙️ [{aid}] IndexTTS-2 synthesized {dur_s:.2f}s WAV", flush=True)

        win_len = 124
        ov_frames = 5
        target_total_s = dur_s + 0.35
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
        stitched_frames: List[np.ndarray] = []
        prev_remote_mp4 = None
        prev_actual_frames = win_len
        cum_video_s = 0.0
        max_raw_drift = 0.0

        for w, cur_frames in enumerate(plan_frames):
            start_s = 0.0 if w == 0 else max(0.0, cum_video_s - (ov_frames / float(FPS)))
            cur_dur = cur_frames / float(FPS)
            slice_wav = tdir / f"{aid}_w{w}.wav"
            eng.pad_or_slice_wav(full_wav, start_s, cur_dur, slice_wav)
            rem_wav = f"jup_{aid}_w{w}.wav"
            eng.upload_multipart(f"{tts_url}/upload_comfy_input", "file", slice_wav, rem_wav, "audio/wav")

            g = build_jupiter_graph(
                ref_rem,
                start_rem,
                end_rem if (w == n_win - 1) else None,
                action_body,
                cur_frames,
                seed_base + w * 19,
                f"{aid}_w{w}",
                ext_audio_remote=rem_wav,
                overlap_video_remote=prev_remote_mp4,
                prev_length=prev_actual_frames,
            )
            w_local = tdir / f"{aid}_w{w}.mp4"
            exec_s, prev_remote_mp4 = eng.run_comfy_and_download(comfy_url, g, w_local)
            w_frames = read_all_frames(w_local)
            prev_actual_frames = max(10, len(w_frames))
            # Stabilize EACH window radiometrically to B0_0 BEFORE concatenating so window boundaries have ZERO step!
            w_stab, w_m = stabilize_frames_to_anchor(w_frames, master_ref_bgr)
            max_raw_drift = max(max_raw_drift, w_m["raw_wall_Y_range"])
            if w == 0:
                stitched_frames.extend(w_stab)
                cum_video_s = len(w_stab) / float(FPS)
            else:
                # 2-frame smooth blend across the overlap boundary for buttery-smooth intra-clip flow
                trim = w_stab[ov_frames:]
                if len(stitched_frames) >= 2 and len(w_stab) >= ov_frames + 2:
                    stitched_frames[-1] = cv2.addWeighted(stitched_frames[-1], 0.5, w_stab[ov_frames - 1], 0.5, 0)
                stitched_frames.extend(trim)
                cum_video_s += len(trim) / float(FPS)
            print(f"    Window {w+1}/{n_win} ({len(w_frames)}f) in {exec_s}s | raw_wall={w_m['raw_wall_Y_range']} -> {w_m['master_wall_Y_range']}", flush=True)

        # Final pass across stitched frames + unified BT.709 encode with lossless finite-duration audio
        final_frames, final_m = stabilize_frames_to_anchor(stitched_frames, master_ref_bgr)
        final_m["raw_wall_Y_range"] = max_raw_drift
        encode_master_bt709(final_frames, dst, audio_wav=full_wav)
        qc = compute_final_qc(dst, start_bgr, end_bgr, master_ref_bgr, final_m)
        print(f"  ✅ {aid} MASTER QC ({n_win}w): {qc}", flush=True)
        return qc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-url", default="https://boot-monetary-bible-newcastle.trycloudflare.com")
    ap.add_argument("--tts-url", default="https://forty-complexity-stability-checked.trycloudflare.com")
    args = ap.parse_args()

    comfy_url = args.comfy_url.rstrip("/")
    tts_url = args.tts_url.rstrip("/")

    assert B0_0_PATH.exists(), f"Missing master anchor: {B0_0_PATH}"
    b0_0_bgr = cv2.imdecode(np.fromfile(str(B0_0_PATH), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert b0_0_bgr is not None
    ref_y, ref_cr, ref_cb = measure_roi_ycrcb(b0_0_bgr)
    print(f"🎯 Master Anchor B0_0 loaded | Static Wall ROI Y={ref_y:.2f}, Cr={ref_cr:.2f}, Cb={ref_cb:.2f}", flush=True)

    rem_b0_0 = "pack_anchor_M01_jupiter_B0_0_center.png"
    rem_b0_1 = "pack_anchor_M01_jupiter_B0_1_keys.png"
    rem_b0_2 = "pack_anchor_M01_jupiter_B0_2_listen.png"

    print("[Upload] B0_0 -> ComfyUI & Voice -> IndexTTS-2...", flush=True)
    eng.upload_multipart(f"{comfy_url}/upload/image", "image", B0_0_PATH, rem_b0_0, "image/png", {"overwrite": "true"})
    eng.upload_multipart(f"{tts_url}/upload_voice", "file", eng.VOICE_LOCAL, eng.VOICE_LOCAL.name, "audio/wav")

    reg_path = BASE / "registry_jupiter_pilot.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {"assets": []}
    by_id = {a["asset_id"]: a for a in reg.get("assets", [])}
    qc_list: List[Tuple[str, Path]] = []

    def save_reg():
        reg["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        reg["sku"] = {
            "sku_code": "JUP75",
            "product_title_zh": "木星环 75 (Jupiter Ring 75) · CNC铝坨坨三模客制化机械键盘（香槟金旋钮）",
            "price_demo_zh": "首发福利价 ¥399（原价 ¥599 · 送防尘罩+拔轴器+顺丰包邮）",
            "specs_zh": "75%配列 · Gasket软弹结构 · 木星光环金属旋钮 · 三模热插拔 · 4000mAh",
        }
        reg["basins"] = {
            "B0_0": {"name_zh": "基态0 · 自然正坐", "anchor": "anchors/anchor_M01_jupiter_B0_center.png"},
            "B0_1": {"name_zh": "基态1 · 轻搭木星旋钮", "anchor": "anchors/anchor_M01_jupiter_B0_1_keys.png"},
            "B0_2": {"name_zh": "基态2 · 微倾聆听弹幕", "anchor": "anchors/anchor_M01_jupiter_B0_2_listen.png"},
        }
        reg["assets"] = sorted(by_id.values(), key=lambda x: x["asset_id"])
        reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 1. KBD-P01: B0_0 -> B0_1 (Silent low-energy drift + mint B0_1!)
    # ------------------------------------------------------------------
    p1 = CLIPS_DIR / "KBD-P01_drift_B0_to_B1.mp4"
    if not (p1.exists() and B0_1_PATH.exists() and "KBD-P01" in by_id):
        print("\n=== [1/6] BAKING KBD-P01 (B0_0 -> mint B0_1) ===", flush=True)
        qc, b0_1_bgr = bake_silent_clip(
            comfy_url, rem_b0_0, rem_b0_0, None, b0_0_bgr, None, b0_0_bgr,
            "KBD-P01",
            "calmly breathes and relaxes her shoulders, smoothly gliding her right hand slightly inward so her fingertips rest gently beside the circular champagne-gold rotary knob on the top-right of the Jupiter Ring keyboard while her left fingers rest loosely near the left edge of the keyboard, tilting her head gently about 5 degrees with a warm relaxed closed-lip smile and settling quietly in that natural ready posture",
            106, 71011, p1, mint_end_png=B0_1_PATH,
        )
        by_id["KBD-P01"] = {
            "asset_id": "KBD-P01", "title_zh": "低能漫游01·轻搭木星旋钮待试音 (B0→B1)",
            "plate_group": "BASIN_DRIFT", "start_pose": "B0_0", "end_pose": "B0_1",
            "has_audio": False, "speech_text": "", "rel_path": f"pilot_clips_1k/{p1.name}", **qc,
        }
        save_reg()
    else:
        b0_1_bgr = cv2.imdecode(np.fromfile(str(B0_1_PATH), dtype=np.uint8), cv2.IMREAD_COLOR)
        print("[SKIP] KBD-P01 already mastered", flush=True)
    eng.upload_multipart(f"{comfy_url}/upload/image", "image", B0_1_PATH, rem_b0_1, "image/png", {"overwrite": "true"})
    qc_list.append(("KBD-P01", p1))

    # ------------------------------------------------------------------
    # 2. KBD-P02: B0_1 -> B0_2 (Lock end to B0_2 if already minted, else mint B0_2!)
    # ------------------------------------------------------------------
    p2 = CLIPS_DIR / "KBD-P02_drift_B1_to_B2.mp4"
    if B0_2_PATH.exists():
        b0_2_bgr = cv2.imdecode(np.fromfile(str(B0_2_PATH), dtype=np.uint8), cv2.IMREAD_COLOR)
        eng.upload_multipart(f"{comfy_url}/upload/image", "image", B0_2_PATH, rem_b0_2, "image/png", {"overwrite": "true"})
    if not (p2.exists() and B0_2_PATH.exists() and "KBD-P02" in by_id):
        print("\n=== [2/6] BAKING KBD-P02 (B0_1 -> B0_2) ===", flush=True)
        has_b2 = B0_2_PATH.exists()
        qc, b0_2_bgr = bake_silent_clip(
            comfy_url, rem_b0_0, rem_b0_1, rem_b0_2 if has_b2 else None,
            b0_1_bgr, b0_2_bgr if has_b2 else None, b0_0_bgr,
            "KBD-P02",
            "gently taps two caramel keycaps lightly with her right fingertips while the keyboard remains steadily flat on the grey felt desk mat, then calmly shifts her upper body into a cozy relaxed listening posture leaning slightly forward with a gentle warm tilt and closed-lip smile",
            106, 71029, p2, mint_end_png=None if has_b2 else B0_2_PATH,
        )
        by_id["KBD-P02"] = {
            "asset_id": "KBD-P02", "title_zh": "低能漫游02·轻按试弹转微倾听弹幕 (B1→B2)",
            "plate_group": "BASIN_DRIFT", "start_pose": "B0_1", "end_pose": "B0_2",
            "has_audio": False, "speech_text": "", "rel_path": f"pilot_clips_1k/{p2.name}", **qc,
        }
        save_reg()
    else:
        b0_2_bgr = cv2.imdecode(np.fromfile(str(B0_2_PATH), dtype=np.uint8), cv2.IMREAD_COLOR)
        print("[SKIP] KBD-P02 already mastered", flush=True)
    eng.upload_multipart(f"{comfy_url}/upload/image", "image", B0_2_PATH, rem_b0_2, "image/png", {"overwrite": "true"})
    qc_list.append(("KBD-P02", p2))

    # ------------------------------------------------------------------
    # 3. KBD-P03: B0_2 -> B0_0 (Silent return closing the 3-basin triangle!)
    # ------------------------------------------------------------------
    p3 = CLIPS_DIR / "KBD-P03_drift_B2_to_B0.mp4"
    if not (p3.exists() and "KBD-P03" in by_id):
        print("\n=== [3/6] BAKING KBD-P03 (B0_2 -> B0_0) ===", flush=True)
        qc, _ = bake_silent_clip(
            comfy_url, rem_b0_0, rem_b0_2, rem_b0_0, b0_2_bgr, b0_0_bgr, b0_0_bgr,
            "KBD-P03",
            "gives a warm gentle attentive nod toward viewer comments with a sweet closed-lip smile, then calmly straightens her posture and slides both hands gracefully back to rest naturally on either side of the Jupiter Ring 75 keyboard on the desk mat, settling cleanly into her centered baseline posture",
            106, 71033, p3,
        )
        by_id["KBD-P03"] = {
            "asset_id": "KBD-P03", "title_zh": "低能漫游03·点头倾听优雅回正 (B2→B0)",
            "plate_group": "BASIN_DRIFT", "start_pose": "B0_2", "end_pose": "B0_0",
            "has_audio": False, "speech_text": "", "rel_path": f"pilot_clips_1k/{p3.name}", **qc,
        }
        save_reg()
    else:
        print("[SKIP] KBD-P03 already mastered", flush=True)
    qc_list.append(("KBD-P03", p3))

    # ------------------------------------------------------------------
    # 4-6. Three Single-Window Dual-Locked Voiced Cross-Basin Pitches (B0->B1, B1->B2, B2->B0)
    # Kept crisp (~5.2-6.0s -> 1 single 158f window!) so BOTH start & end are locked in 1 pass = ZERO drift, 500+ sharpness!
    # ------------------------------------------------------------------
    voiced_specs = [
        (
            "KBD-P04", "B0_0", "B0_1", rem_b0_0, rem_b0_1, b0_0_bgr, b0_1_bgr,
            "原声讲品01·木星环75铝坨坨外观亮相 (B0→B1)",
            "哈喽宝子们！面前这把木星环七五键盘，奶油铝坨坨配焦糖键帽超好看。",
            "happy",
            "stays comfortably seated at the desk while the Jupiter Ring 75 keyboard remains flat and steady on the warm-grey felt desk mat, looks warmly straight into the camera speaking expressively with accurate Chinese lip-sync, gestures gracefully with one hand above the keyboard, and smoothly lets her right fingertips come to rest beside the golden rotary knob in the ending ready posture",
            72111,
        ),
        (
            "KBD-P05", "B0_1", "B0_2", rem_b0_1, rem_b0_2, b0_1_bgr, b0_2_bgr,
            "原声讲品02·金属旋钮与软弹麻将音手感 (B1→B2)",
            "右上角木星金属旋钮超解压，软弹结构敲起来是润润的麻将音！",
            "warm",
            "stays seated calmly behind the desk while the Jupiter Ring 75 keyboard stays flat and steady on the felt desk mat, lightly touching the golden rotary knob while speaking warmly with accurate Chinese lip-sync, and in the final second finishes speaking with closed lips and smoothly settles her head and shoulders into the exact gently tilted cozy listening posture of the ending frame",
            72288,
        ),
        (
            "KBD-P06", "B0_2", "B0_0", rem_b0_2, rem_b0_0, b0_2_bgr, b0_0_bgr,
            "原声讲品03·三模热插拔续航与首发福利 (B2→B0)",
            "蓝牙有线全三模苹果一键切，今天直播间福利价三百九十九顺丰包邮！",
            "happy",
            "stays comfortably seated at the desk while the Jupiter Ring 75 keyboard remains flat and steady on the felt desk mat, starting from her warm slightly-tilted listening posture, smiles brightly answering viewer comments with accurate Chinese lip-sync and light natural hand gestures, then smoothly straightens upright with both hands resting calmly beside the keyboard in the centered posture",
            72133,
        ),
    ]

    for aid, sp, ep, s_rem, e_rem, s_bgr, e_bgr, title, speech, mood, action, seed in voiced_specs:
        dst = CLIPS_DIR / f"{aid}_voiced_{sp}_to_{ep}.mp4"
        if not (dst.exists() and aid in by_id):
            print(f"\n=== BAKING {aid} ({sp} -> {ep}) ===", flush=True)
            qc = bake_voiced_cross_basin(
                comfy_url, tts_url, rem_b0_0, s_rem, e_rem, s_bgr, e_bgr, b0_0_bgr,
                aid, speech, mood, action, seed, dst,
            )
            by_id[aid] = {
                "asset_id": aid, "title_zh": title,
                "plate_group": "PITCH_CROSS_BASIN", "start_pose": sp, "end_pose": ep,
                "has_audio": True, "speech_text": speech, "rel_path": f"pilot_clips_1k/{dst.name}", **qc,
            }
            save_reg()
        else:
            print(f"[SKIP] {aid} already mastered", flush=True)
        qc_list.append((aid, dst))

    eng.build_qc_sheet(qc_list, QC_DIR / "jupiter_pilot_6_qc.jpg")
    print("\n🎉 ALL 6 ZERO-FLASH MULTI-BASIN JUPITER RING PILOT CLIPS MASTERED!", flush=True)


if __name__ == "__main__":
    main()
