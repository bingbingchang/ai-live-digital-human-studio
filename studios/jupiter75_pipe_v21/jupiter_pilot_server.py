#!/usr/bin/env python3
"""
M01 苏知意 · 「木星环 75」4基态活人感零闪光 AI 直播间服务端 (V2.0 · 含 V5.5 导演直拍台 + 画质/实时回复档位 + 管子验焊入库)
- 100% 严格遵循「管子首尾法兰验证表 (pipe_qc.valid_successors)」：绝不盲接未验证边、绝无死胡同
- 完整恢复并超越 V5.5 核心能力：
  1. 回复策略可选：⚡ 0-GPU母带秒回 / 🤖 智能混动(命中母带秒回+开放弹幕G4实时回) / 🔥 全量G4实时回复 + 👑 神秘人直通 + 公域克制
  2. 画质 & 步数档位可选：448x576(2步极速) / 512x640(2步实时) / 512x640(4步奶油) / 576x768(4步高清) / 768x1024(4步1K母带级)
  3. 🎬 P0 导演直拍台：后台异步多窗直拍（自定义中文/英文动作 + 可选 IndexTTS-2 配音 + 起点/终点基态选择 + 时长/步数覆写 + 零闪光静态墙面曝光锁）
  4. 💾 管子验焊入库门禁 (/api/save_to_vault)：直拍成片一键跑 Body QC + 首尾真帧法兰对接 + 强连通检，合格正式编号 KBD-DIR-001+ 热更新入网！
  5. 纯净 OBS 舞台 (/stage) 与导演中控台 (/) WebSocket 实时同步
"""
import asyncio
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

BASE = Path(__file__).resolve().parent
FASHION_DIR = BASE.parent / "ecommerce_fashion_m01"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(FASHION_DIR))

import bake_wardrobe_and_ec02 as eng  # noqa: E402
import bake_jupiter_pilot as jp  # noqa: E402
import pipe_inspector as pi  # noqa: E402

PORT = int(os.environ.get("JUPITER_PORT", "8800"))
COMFY_URL = os.environ.get("EC_COMFY_URL", "https://boot-monetary-bible-newcastle.trycloudflare.com").rstrip("/")
TTS_URL = os.environ.get("EC_TTS_URL", "https://forty-complexity-stability-checked.trycloudflare.com").rstrip("/")
REG_PATH = BASE / "registry_jupiter_pilot.json"
LIVE_GEN_DIR = BASE / "live_generated"
LIVE_GEN_DIR.mkdir(parents=True, exist_ok=True)

BASIN_NEXT = {"B0_0": "B0_1", "B0_1": "B0_2", "B0_2": "B0_0", "B0_3": "B0_2"}
BASIN_FILES = {
    "B0_0": ("anchors/anchor_M01_jupiter_B0_center.png", "pack_anchor_M01_jupiter_B0_0_center.png"),
    "B0_1": ("anchors/anchor_M01_jupiter_B0_1_keys.png", "pack_anchor_M01_jupiter_B0_1_keys.png"),
    "B0_2": ("anchors/anchor_M01_jupiter_B0_2_listen.png", "pack_anchor_M01_jupiter_B0_2_listen.png"),
    "B0_3": ("anchors/anchor_M01_jupiter_B0_3_chin.png", "pack_anchor_M01_jupiter_B0_3_chin.png"),
}

# Posture-free subject description for Director Studio / dynamic posture shots (NO "seated calmly"!)
SUBJECT_DESC_FREE = (
    "The naturally cute young Chinese woman with long dark brown straight hair, wispy air bangs, "
    "delicate silver heart necklace, wearing a cozy minimalist warm oatmeal-beige fine-knit crewneck sweater from <Picture 1>, "
    "in her bright modern livestream studio behind the desk with the creamy-ivory and caramel-terracotta "
    "Jupiter Ring 75 mechanical keyboard on the grey felt desk mat"
)

# Strictly positive-phrasing framing clauses (zero negative trigger words like RGB/flicker/strobe/zoom/pan!)
CAMERA_FRAMING_BY_MODE = {
    "fixed_desk": jp.CAMERA_LOCK_SUFFIX,
    "free_motion": (
        "Expressive natural indoor livestream camera framing giving complete freedom for full upper-body posture changes, "
        "lively hand gestures, and authentic physical performance, steady uniform diffused daylight-white softbox illumination, "
        "clean warm-beige matte plaster wall, natural oak acoustic wood slats, crisp natural five-finger hands, pure raw unedited camera footage."
    ),
    "lean_in": (
        "Intimate clear indoor livestream camera framing smoothly allowing the host to lean closely toward the lens and pull back naturally, "
        "steady uniform diffused daylight-white softbox illumination, clean warm-beige matte plaster wall, "
        "natural oak acoustic wood slats, crisp natural five-finger hands, pure raw unedited camera footage."
    ),
    "stand_back": (
        "Spacious clear indoor livestream camera framing smoothly accommodating the host pushing her chair back, "
        "standing up gracefully from behind the desk, turning around, or stepping back naturally while keeping her cleanly framed, "
        "steady uniform diffused daylight-white softbox illumination, clean warm-beige matte plaster wall, "
        "natural oak acoustic wood slats, crisp natural five-finger hands, pure raw unedited camera footage."
    ),
}

STAND_BACK_CUES = (
    "站起", "起立", "起身", "站立", "站直", "转一圈", "转圈", "转身", "背过身",
    "退后", "退一步", "往后退", "走开", "离开", "走过来", "全身", "跳一下", "跳舞",
    "stand up", "stands up", "standing up", "turn around", "spin around", "step back", "walk away", "dance",
)
LEAN_IN_CUES = ("凑近", "靠近", "贴近", "凑镜头", "特写", "lean in", "lean close", "closer to the camera")
OPEN_MOUTH_SILENT_CUES = ("哈欠", "大笑", "张嘴", "吐舌", "飞吻", "嘟嘴", "喝水", "抿", "yawn", "laugh", "tongue", "kiss", "sip", "drink")

# Built-in positive Chinese->English visual action phrase map (grouped by synonym tuples so matches never duplicate!)
ZH_ACTION_PHRASES = [
    (("站起来", "站起啦", "站起", "起身", "起立", "站直"), "pushes her chair back smoothly and stands up gracefully from behind the desk into a natural upright standing posture facing the livestream camera"),
    (("坐下", "坐回去"), "gracefully lowers herself and sits comfortably back down into her chair behind the desk"),
    (("转一圈", "转个圈", "转圈"), "turns around smoothly in a graceful full 360-degree spin showing her outfit from the side and back before facing the camera again with a bright smile"),
    (("转身", "侧身"), "turns her body gracefully to the side looking back over her shoulder with a charming natural smile"),
    (("退后", "退一步", "往后退"), "steps gently back half a step from the desk showing more of her figure with a relaxed confident posture"),
    (("凑近", "靠近", "贴近", "凑镜头"), "leans playfully closer toward the livestream camera lens with bright curious eyes and a sweet warm smile"),
    (("比心",), "raises both hands warmly near her cheeks forming a cute heart gesture with crisp five-finger hands"),
    (("挥手", "招手", "拜拜"), "lifts her right hand warmly waving toward the camera with a bright friendly smile"),
    (("打哈欠", "哈欠"), "gives a cute subtle sleepy yawn gently covering her mouth with one hand then laughs shyly"),
    (("托腮",), "props her cheek gently in her palm resting her elbow comfortably on the grey felt desk mat"),
    (("敲键盘", "打字", "敲两下"), "places both hands gracefully over the keycaps typing a lively rhythmic burst across the keys"),
    (("举起", "拿起", "托起"), "gently grasps both sides of the Jupiter Ring 75 keyboard, lifts it slightly tilting toward the camera to show off the anodized frame and golden knob, then sets it neatly back flat on the mat"),
    (("旋钮",), "reaches lightly with her right fingertips to gently turn the circular brushed champagne-gold rotary knob on the top-right corner of the keyboard"),
    (("喝水", "喝口水", "端起杯子"), "reaches smoothly to the right edge of the desk to lift a matte cream ceramic mug, takes a dainty warm sip, and sets it neatly back off-frame"),
    (("撩头发", "撩耳发", "拨头发"), "lifts her hand gracefully to tuck a strand of long dark brown hair softly behind her ear"),
    (("发呆", "放空"), "gazes calmly and dreamily with soft relaxed blinking in a peaceful quiet moment"),
    (("鼓掌", "拍手"), "claps both hands cheerfully twice in warm celebration with a radiant smile"),
    (("害羞", "捂脸", "脸红"), "blushes softly lifting one hand lightly beside her rosy cheek with an endearing modest giggle"),
    (("点头",), "gives warm sincere attentive nods toward viewer comments"),
    (("伸大懒腰", "伸懒腰"), "stretches both arms comfortably in a cozy relaxed breather with a soft natural smile"),
    (("比耶", "剪刀手"), "raises two fingers beside her cheek making a cute cheerful peace sign with a sweet smile"),
    (("飞吻",), "gently brings her right fingertips near her lips and blows a sweet playful kiss toward the lens"),
    (("摊手", "耸肩"), "shrugs her shoulders playfully opening both palms upward with an amused expressive smile"),
    (("眨眼", "wink"), "gives a charming playful single-eye wink toward the camera with a sweet smile"),
    (("吐舌",), "gives a cute playful wink and briefly sticks her tongue out with a mischievous grin"),
    (("敬礼",), "raises her right hand crisply to her temple in a cute playful salute with a bright grin"),
    (("跳舞", "摇摆"), "sways and dances playfully to an upbeat rhythm with cheerful lively arm and shoulder moves"),
    (("歪头",), "tilts her head playfully to one side with sparkling curious eyes and a gentle smile"),
]


def detect_camera_mode(raw_text: str, is_director: bool, end_basin: Optional[str]) -> str:
    low = (raw_text or "").lower()
    if any(k in low for k in STAND_BACK_CUES):
        return "stand_back"
    if any(k in low for k in LEAN_IN_CUES):
        return "lean_in"
    if is_director or not end_basin or end_basin == "free":
        return "free_motion"
    return "fixed_desk"


def build_corner_wall_mask(h: int = jp.HEIGHT, w: int = jp.WIDTH) -> np.ndarray:
    """Ultra-high corner mask untouched even when the host stands up in frame."""
    mask = np.zeros((h, w), dtype=bool)
    mask[8:95, 8:85] = True
    mask[8:95, w - 85 : w - 8] = True
    return mask


CORNER_WALL_MASK = build_corner_wall_mask()


def stabilize_frames_gentle(
    frames: List[np.ndarray],
    ref_bgr: np.ndarray,
    camera_mode: str = "fixed_desk",
) -> Tuple[List[np.ndarray], Dict[str, float]]:
    """Uses full static-wall lock for fixed_desk pipes, and gentle corner-only lock when host stands/moves freely."""
    if camera_mode == "fixed_desk":
        return jp.stabilize_frames_to_anchor(frames, ref_bgr, max_gain_dev=0.24)
    # For standing/free camera shots, sample untouched top corners with conservative max_gain_dev=0.07
    # so standing body/hair overlapping the mid-wall NEVER causes exposure pumping!
    ref_y, ref_cr, ref_cb = jp.measure_roi_ycrcb(ref_bgr, CORNER_WALL_MASK)
    raw_ys, raw_crs, raw_cbs = [], [], []
    for fr in frames:
        y, cr, cb = jp.measure_roi_ycrcb(fr, CORNER_WALL_MASK)
        raw_ys.append(y)
        raw_crs.append(cr)
        raw_cbs.append(cb)
    raw_wall_range = float(max(raw_ys) - min(raw_ys)) if raw_ys else 0.0
    raw_seam_delta = abs(raw_ys[0] - raw_ys[-1]) if len(raw_ys) >= 2 else 0.0
    gains = np.array([np.clip(ref_y / max(10.0, y), 0.93, 1.07) for y in raw_ys], dtype=np.float32)
    d_crs = np.array([np.clip(ref_cr - cr, -4.0, 4.0) for cr in raw_crs], dtype=np.float32)
    d_cbs = np.array([np.clip(ref_cb - cb, -4.0, 4.0) for cb in raw_cbs], dtype=np.float32)
    out_frames: List[np.ndarray] = []
    post_ys: List[float] = []
    for i, fr in enumerate(frames):
        ycrcb = cv2.cvtColor(fr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        ycrcb[:, :, 0] = np.clip(ycrcb[:, :, 0] * gains[i], 0.0, 255.0)
        ycrcb[:, :, 1] = np.clip(ycrcb[:, :, 1] + d_crs[i], 0.0, 255.0)
        ycrcb[:, :, 2] = np.clip(ycrcb[:, :, 2] + d_cbs[i], 0.0, 255.0)
        fixed = cv2.cvtColor(ycrcb.astype(np.uint8), cv2.COLOR_YCrCb2BGR)
        out_frames.append(fixed)
        py, _, _ = jp.measure_roi_ycrcb(fixed, CORNER_WALL_MASK)
        post_ys.append(py)
    return out_frames, {
        "ref_wall_Y": round(ref_y, 2),
        "raw_wall_Y_range": round(raw_wall_range, 2),
        "raw_seam_Y_delta": round(raw_seam_delta, 2),
        "master_wall_Y_range": round(float(max(post_ys) - min(post_ys)), 2),
        "master_seam_Y_delta": round(abs(post_ys[0] - post_ys[-1]), 2),
        "master_f0_wall_Y": round(post_ys[0], 2),
        "master_fEnd_wall_Y": round(post_ys[-1], 2),
    }


def parse_quality_spec(qual: str) -> Tuple[int, int, int]:
    """Parses '2|512x640' or '4|768x1024' into (steps, width, height)."""
    try:
        sp, wh = qual.split("|", 1)
        w, h = wh.lower().split("x", 1)
        steps = 2 if int(sp) <= 2 else 4
        return steps, max(384, min(768, int(w))), max(512, min(1024, int(h)))
    except Exception:
        return 4, 576, 768


def build_dynamic_jupiter_graph(
    ref_remote: str,
    start_remote: str,
    end_remote: Optional[str],
    action_text: str,
    frames: int,
    seed: int,
    prefix: str,
    width: int = 576,
    height: int = 768,
    steps: int = 4,
    silent_closed_lips: bool = False,
    ext_audio_remote: Optional[str] = None,
    overlap_video_remote: Optional[str] = None,
    prev_length: int = 124,
    camera_mode: str = "fixed_desk",
) -> dict:
    """Supports BOTH 2-step fast real-time adapter AND 4-step cinematic adapter at any 3:4 resolution!"""
    subj_clause = jp.SUBJECT_DESC if camera_mode == "fixed_desk" else SUBJECT_DESC_FREE
    cam_clause = CAMERA_FRAMING_BY_MODE.get(camera_mode, jp.CAMERA_LOCK_SUFFIX)
    desk_clause = (
        "the Jupiter Ring 75 mechanical keyboard stays crisp and consistent on the felt desk mat"
        if camera_mode == "fixed_desk"
        else "crisp expressive eyes, realistic flowing dark hair, natural five-finger hands, and smooth realistic full-body motion"
    )

    if ext_audio_remote:
        prompt = (
            f"integrated_multimodal_description: [Shot 1] Ultra-sharp crystal-clear livestream video. "
            f"{cam_clause} {subj_clause}, {action_text}. "
            f"Accurate natural Chinese lip-sync matching the audio track, steady warm studio lighting, {desk_clause}.\n\n"
            f"overall_soundscape: Clean bright quiet indoor studio vocal acoustics.\n\nnon_diegetic_music: None."
        )
    else:
        lip_lock = (
            "Her lips remain gently closed in a warm natural closed-lip smile throughout the entire shot — "
            "completely silent, never opening her mouth to speak and zero lip-flapping. "
            if silent_closed_lips else ""
        )
        prompt = (
            f"integrated_multimodal_description: [Shot 1] Ultra-sharp crystal-clear livestream video. "
            f"{cam_clause} {subj_clause}, {action_text}. {lip_lock}"
            f"Steady warm studio lighting, {desk_clause}. "
            f"Silent ambient presence with zero voice and zero speech.\n\n"
            f"overall_soundscape: Completely silent quiet indoor room tone with no voices.\n\nnon_diegetic_music: None."
        )

    adapter_name = (
        "pi_h3_2step_dwd_adapter_int8_convrot.safetensors"
        if steps <= 2
        else "pi_h3_4step_dwd_adapter_int8_convrot.safetensors"
    )
    max_raw_t = 0.93 if steps <= 2 else 0.96

    g: Dict[str, dict] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "DasiwaMinimaxH3_dasiwaREF2VAHybridV1.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "Load LakonLab Adapter", "inputs": {"model": ["1", 0], "adapter_name": adapter_name, "adapter_strength": 1.0}},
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
        "23": {"class_type": "ImageScale", "inputs": {"image": ["21", 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "center"}},
        "6": {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": {
                "clip": ["3", 0], "vae": ["4", 0], "audio_vae": ["5", 0],
                "prompt": prompt, "width": width, "height": height, "length": int(frames),
                "ref_image_size": "match", "ref_images.ref_image_0": ["23", 0],
            },
        },
        "19": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["2", 0], "shift_video": 12.0, "shift_audio": 3.0}},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "8": {"class_type": "pi-Flow Scheduler", "inputs": {"model": ["19", 0], "steps": int(steps), "min_raw_t": 0.0, "max_raw_t": max_raw_t, "final_step_size_scale": 0.6}},
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "12": {"class_type": "DWD Decode", "inputs": {"samples": ["11", 0]}},
    }

    if start_remote == ref_remote:
        start_img_node = ["23", 0]
    else:
        g["31"] = {"class_type": "LoadImage", "inputs": {"image": start_remote}}
        g["32"] = {"class_type": "ImageScale", "inputs": {"image": ["31", 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "center"}}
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
            g["34"] = {"class_type": "ImageScale", "inputs": {"image": ["33", 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "center"}}
            end_img_node = ["34", 0]
        g["27"] = {
            "class_type": "MiniMaxH3AddGuide",
            "inputs": {"positive": cond, "latent": ["6", 1], "frame_idx": -1, "vae": ["4", 0], "image": end_img_node},
        }
        cond = ["27", 0]

    g["9"] = {"class_type": "BasicGuider", "inputs": {"model": ["19", 0], "conditioning": cond}}
    g["11"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["10", 0], "guider": ["9", 0], "sampler": ["7", 0], "sigmas": ["8", 0], "latent_image": ["6", 1]}}
    g["55"] = {"class_type": "FastLabColorMatch", "inputs": {"target": ["12", 0], "reference": ["23", 0], "strength": 0.45}}

    if ext_audio_ref:
        audio_out = ext_audio_ref
    else:
        g["13"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}}
        audio_out = ["13", 0]

    g["15"] = {
        "class_type": "FastH264VideoSave",
        "inputs": {"images": ["55", 0], "audio": audio_out, "fps": float(jp.FPS), "filename_prefix": f"jupiter_dir/{prefix}", "crf": 16, "preset": "ultrafast"},
    }
    return g


class JupiterLiveState:
    def __init__(self) -> None:
        self.reg: Dict[str, Any] = {}
        self.by_id: Dict[str, Dict[str, Any]] = {}
        self.live_generated: List[Dict[str, Any]] = []
        self.current_clip_id: str = "KBD-P01"
        self.current_basin: str = "B0_0"
        self.viewers: int = 1642
        self.likes: int = 52800
        self.orders: int = 63
        self.gmv: int = 25137
        self.stock: int = 37
        self.danmaku_log: List[Dict[str, Any]] = []
        self.last_public_gpu_ts: float = 0.0

        # V5.5-style full live controls!
        self.config: Dict[str, Any] = {
            "reply_mode": "hybrid",       # vault_only | hybrid | always_live
            "quality": "4|576x768",       # 2|448x576 | 2|512x640 | 4|512x640 | 4|576x768 | 4|768x1024
            "voice_engine": "indextts2",  # indextts2 | silent_visual
            "restraint_enabled": True,    # Public anti-spam cooldown (bypassed by VIP / Director / Prebaked Vault)
            "public_cooldown_s": 25,
            "crowd_sim": False,
            "dir_target_sec": 5,          # 0 (auto) | 5 | 6.4 | 10 | 15
            "dir_steps": 0,               # 0 (follow quality) | 2 | 4
            "dir_resolution": "follow",   # follow | 512x640 | 576x768 | 768x1024
            "dir_start_basin": "auto",    # auto | B0_0 | B0_1 | B0_2 | B0_3
            "dir_end_basin": "free",      # free (V5.5 literal director default) | auto_next | same | B0_0..B0_3
            "api_base": "",
            "api_model": "",
            "api_key": "",
        }

        self.g4_online: bool = False
        self.g4_tts_online: bool = False
        self.g4_busy: bool = False
        self.g4_status_text: str = "检测云端 G4 Blackwell 中…"
        self.g4_lock = threading.Lock()
        self.uploaded_anchors: Set[str] = set()
        self.voice_uploaded: bool = False
        self.reload()

    def reload(self) -> None:
        if REG_PATH.exists():
            self.reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
        else:
            self.reg = {"assets": [], "basins": {}, "sku": {}, "pipe_graph_summary": {}}
        self.by_id = {a["asset_id"]: a for a in self.reg.get("assets", [])}
        lreg = LIVE_GEN_DIR / "live_generated.json"
        if lreg.exists():
            try:
                self.live_generated = [x for x in json.loads(lreg.read_text(encoding="utf-8")) if (BASE / x.get("rel_path", "")).exists()]
                for x in self.live_generated:
                    self.by_id[x["asset_id"]] = x
            except Exception:
                self.live_generated = []

    def admitted_ids(self) -> Set[str]:
        return {a["asset_id"] for a in self.reg.get("assets", []) if a.get("pipe_qc", {}).get("admission_status") == "ADMITTED"}

    def _call_external_llm(self, sys_p: str, user_p: str, max_tokens: int = 160) -> str:
        key = (self.config.get("api_key") or "").strip()
        base = (self.config.get("api_base") or "").strip().rstrip("/")
        if not key or not base:
            return ""
        try:
            payload = {
                "model": (self.config.get("api_model") or "deepseek-chat").strip(),
                "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                "temperature": 0.72,
                "max_tokens": max_tokens,
            }
            req = urllib.request.Request(
                f"{base}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=14) as r:
                raw = json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]
                return re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
        except Exception as e:
            print(f"[LLM err] {e}", flush=True)
            return ""

    def translate_visual_directive(self, raw_zh_or_en: str, has_speech: bool, end_basin: Optional[str], is_director: bool = True) -> str:
        txt = (raw_zh_or_en or "").strip()
        if not txt:
            return (
                "looks warmly straight into the camera speaking expressively with accurate Chinese lip-sync and natural gentle hand gestures above the steady Jupiter Ring 75 keyboard"
                if has_speech
                else "remains naturally relaxed in the livestream studio with warm authentic presence and subtle lifelike micro-movements"
            )
        ascii_ratio = sum(1 for c in txt if ord(c) < 128 and c.isalpha()) / max(1, len(txt))
        if ascii_ratio >= 0.45:
            out = txt
        else:
            llm_en = self._call_external_llm(
                "You are a literal video-generation prompt translator for MiniMax H3. Translate the Chinese visual/action directive faithfully into one concise positive English continuous present-tense action starting with a verb (15-50 words). NEVER include words like RGB, flicker, strobe, zoom, pan, or negative phrasing. Output ONLY the English action.",
                txt,
                max_tokens=120,
            )
            if len(llm_en) >= 12:
                out = llm_en.strip('"\'')
            else:
                hits: List[str] = []
                residual = txt
                for zh_keys, en_desc in ZH_ACTION_PHRASES:
                    matched_k = next((k for k in zh_keys if k in txt), None)
                    if matched_k:
                        hits.append(en_desc)
                        for k in zh_keys:
                            residual = residual.replace(k, "")
                residual_clean = re.sub(r"[\s,，。！？、；：;:\.\!\?~～的着了啦呀啊哦哈再并并且然后角色主播她]+", "", residual)
                if hits:
                    out = ", and ".join(hits[:4])
                    # Preserve any extra Chinese nuance natively for Qwen3-VL-4B instead of dropping it!
                    if is_director and len(residual_clean) >= 2:
                        out += f", faithfully performing: {txt}"
                else:
                    # NEVER swallow the user's directive! MiniMax H3's Qwen3-VL-4B text encoder natively understands Chinese!
                    if is_director:
                        out = f"vividly and naturally performs the exact requested action in front of the livestream camera: {txt}"
                    else:
                        out = f"responds warmly to the viewer with natural lively facial expressions and hand gestures reflecting: {txt}"
        # Strip any accidental banned words that could trigger H3 RGB/flicker hallucinations
        for bad in ("rgb", "strobe", "flicker", "neon", "rainbow"):
            out = re.sub(bad, "", out, flags=re.I)
        if has_speech and "lip-sync" not in out.lower():
            out += ", speaking clearly and naturally with accurate Chinese lip-sync matching the audio track"
        if end_basin and end_basin != "free":
            out += ", and in the final second smoothly settles into the exact ending low-energy resting posture"
        return out

    def compose_live_reply(self, user: str, text: str) -> Tuple[str, str]:
        """Returns (spoken_reply_zh, visual_action_en) for open-ended real-time danmaku replies."""
        llm_raw = self._call_external_llm(
            "你是女装与3C桌搭主播苏知意，正在直播介绍「木星环 75」CNC奶油铝坨坨三模机械键盘（香槟金旋钮、Gasket软弹麻将音、全键热插拔、4000mAh、首发¥399顺丰包邮）。"
            "请用真人温柔口语直接回应观众，严格控制在18-26个汉字（不带表情符号与括号），并给出1句正向英文动作描写。只输出JSON：{\"speech\":\"...\",\"action_en\":\"...\"}",
            f"观众【{user}】说：{text}",
            max_tokens=150,
        )
        if llm_raw:
            m = re.search(r"\{.*\}", llm_raw, flags=re.S)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    sp = str(obj.get("speech", "")).strip()[:48]
                    ac = str(obj.get("action_en", "")).strip()[:240]
                    if len(sp) >= 6:
                        return sp, self.translate_visual_directive(ac or text, has_speech=True, end_basin="auto_next", is_director=False)
                except Exception:
                    pass
        uname = user[:4]
        if any(k in text for k in ("吃", "晚饭", "午饭", "奶茶", "咖啡")):
            sp = f"哈哈谢谢{uname}关心，我播前喝了热拿铁！你吃饭了没呀？"
        elif any(k in text for k in ("轴", "声音", "手感", "麻将")):
            sp = f"{uname}听好啦，木星环七五是五层软弹麻将音，敲起来超润超解压！"
        elif any(k in text for k in ("配色", "颜色", "键帽", "好看")):
            sp = f"对呀{uname}，奶油铝坨坨配焦糖撞色键帽，摆桌上氛围感直接拉满！"
        elif any(k in text for k in ("价", "贵", "优惠", "便宜", "福利")):
            sp = f"{uname}放心，今天直播间首发三百九十九，还送防尘罩和顺丰包邮哦！"
        else:
            sp = f"看到{uname}的弹幕啦！这把木星环七五手感超绝，想看哪个细节随时喊我哦～"
        return sp, self.translate_visual_directive(text, has_speech=True, end_basin="auto_next", is_director=False)

    def route_danmaku_vault(self, user: str, text: str) -> Dict[str, Any]:
        t = text.strip()
        admitted = self.admitted_ids()

        def pick(*cands: str) -> Optional[Dict[str, Any]]:
            for cid in cands:
                if cid in admitted and cid in self.by_id:
                    return self.by_id[cid]
            return None

        if any(k in t for k in ("拍了", "已拍", "下单", "买了", "抢到了", "付款", "冲了")):
            c = pick("KBD-RE-01", "KBD-P06")
            return {"matched": bool(c), "kind": "order", "reason": "实时成交拍手致谢", "clip": c}
        if any(k in t for k in ("热插拔", "换轴", "换键帽", "diy", "DIY", "客制化")):
            c = pick("KBD-FQ-02", "KBD-P04")
            return {"matched": bool(c), "kind": "faq", "reason": "秒回FAQ · 全键热插拔自由DIY", "clip": c}
        if any(k in t for k in ("发货", "顺丰", "快递", "质保", "保修", "退换", "无理由", "售后")):
            c = pick("KBD-FQ-03", "KBD-P06")
            return {"matched": bool(c), "kind": "faq", "reason": "秒回FAQ · 顺丰发货与一年只换不修", "clip": c}
        if any(k in t for k in ("蓝牙", "苹果", "mac", "Mac", "三模", "续航", "电池", "多少钱", "价格", "福利")):
            c = pick("KBD-P06")
            return {"matched": bool(c), "kind": "pitch", "reason": "原声解答 · 三模连接与399福利价", "clip": c}
        if any(k in t for k in ("举起来", "拿起来", "侧面", "边框", "铝坨坨", "看细节")):
            c = pick("KBD-SH-02", "KBD-P04")
            return {"matched": bool(c), "kind": "showcase", "reason": "双手托举展示CNC铝机身与木星旋钮", "clip": c}
        if any(k in t for k in ("敲两下", "试音", "听听声音", "麻将音", "asmr", "ASMR", "打字", "手感")):
            c = pick("KBD-EV-04", "KBD-SH-01", "KBD-P05")
            return {"matched": bool(c), "kind": "showcase", "reason": "现场沉浸式敲轴试音", "clip": c}
        if any(k in t for k in ("旋钮", "拧一下", "音量")):
            c = pick("KBD-P05", "KBD-ID-03")
            return {"matched": bool(c), "kind": "showcase", "reason": "展示香槟金木星光环金属旋钮", "clip": c}
        if any(k in t for k in ("喝水", "喝口水", "润喉", "休息", "歇会", "累不累", "辛苦")):
            c = pick("KBD-EV-02", "KBD-ID-04")
            return {"matched": bool(c), "kind": "event", "reason": "端起奶白陶瓷杯抿温水润嗓", "clip": c}
        if any(k in t for k in ("托腮", "发呆", "放空")):
            c = pick("KBD-ID-07", "KBD-ID-06", "KBD-ID-09")
            return {"matched": bool(c), "kind": "habit", "reason": "进入单手托腮小憩发呆态", "clip": c}
        if any(k in t for k in ("好看", "好美", "漂亮", "温柔", "仙女", "心动", "爱了", "甜")):
            c = pick("KBD-EV-03", "KBD-ID-08")
            return {"matched": bool(c), "kind": "event", "reason": "被弹幕夸赞害羞捂颊偷笑", "clip": c}
        if any(k in t for k in ("来了", "报到", "新人", "晚上好", "你好", "主播好")):
            c = pick("KBD-EV-05", "KBD-P04")
            return {"matched": bool(c), "kind": "welcome", "reason": "惊喜挥手欢迎新进直播间宝子", "clip": c}
        return {"matched": False, "kind": "open", "reason": "开放式自由弹幕", "clip": None}

    def probe_g4_sync(self) -> Dict[str, Any]:
        comfy_ok = tts_ok = False
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{COMFY_URL}/system_stats", headers=eng.HDR), timeout=6) as r:
                comfy_ok = r.status == 200
        except Exception:
            pass
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{TTS_URL}/health", headers=eng.HDR), timeout=6) as r:
                d = json.loads(r.read().decode("utf-8"))
                tts_ok = bool(d.get("ok")) and not bool(d.get("loading"))
        except Exception:
            pass
        self.g4_online, self.g4_tts_online = comfy_ok, tts_ok
        self.g4_status_text = (
            "🟢 Colab G4 Blackwell 在线 (2步极速 / 4步1K 均可用)"
            if (comfy_ok and tts_ok)
            else "⚪ 0-GPU 离线管网模式"
        )
        return {"comfy_ok": comfy_ok, "tts_ok": tts_ok, "busy": self.g4_busy, "status_text": self.g4_status_text}

    def shoot_director_or_live_sync(
        self,
        visual_prompt: str,
        speech_text: str,
        mood: str,
        start_basin: str,
        end_basin: str,
        target_sec: float,
        steps: int,
        width: int,
        height: int,
        title_zh: str,
        is_director: bool = True,
        is_pickup: bool = False,
    ) -> Dict[str, Any]:
        """Unified Cloud G4 Blackwell async shoot engine supporting 2-step fast real-time AND 4-step 1K master!"""
        with self.g4_lock:
            self.g4_busy = True
            t0 = time.time()
            try:
                sp = self.current_basin if (start_basin == "auto" or start_basin not in BASIN_FILES) else start_basin
                camera_mode = detect_camera_mode(visual_prompt, is_director, end_basin)
                # Auto-release seated tail anchor when Director requests standing/turning/stepping back with default auto_next!
                effective_end_basin = end_basin
                if is_director and camera_mode == "stand_back" and end_basin == "auto_next":
                    effective_end_basin = "free"

                if effective_end_basin == "auto_next":
                    ep = BASIN_NEXT.get(sp, "B0_1")
                elif effective_end_basin == "same":
                    ep = sp
                elif effective_end_basin == "free":
                    ep = None
                elif effective_end_basin in BASIN_FILES:
                    ep = effective_end_basin
                else:
                    ep = None if is_director else BASIN_NEXT.get(sp, "B0_1")

                # Upload required basin anchors & voice to G4 once
                need_basins = ["B0_0", sp] + ([ep] if ep else [])
                for b in need_basins:
                    rel, rem = BASIN_FILES[b]
                    lp = BASE / rel
                    if lp.exists() and rem not in self.uploaded_anchors:
                        eng.upload_multipart(f"{COMFY_URL}/upload/image", "image", lp, rem, "image/png", {"overwrite": "true"})
                        self.uploaded_anchors.add(rem)
                if speech_text and not self.voice_uploaded:
                    eng.upload_multipart(f"{TTS_URL}/upload_voice", "file", eng.VOICE_LOCAL, eng.VOICE_LOCAL.name, "audio/wav")
                    self.voice_uploaded = True

                master_bgr = cv2.imdecode(np.fromfile(str(BASE / BASIN_FILES["B0_0"][0]), dtype=np.uint8), cv2.IMREAD_COLOR)
                s_bgr = cv2.imdecode(np.fromfile(str(BASE / BASIN_FILES[sp][0]), dtype=np.uint8), cv2.IMREAD_COLOR)
                e_bgr = cv2.imdecode(np.fromfile(str(BASE / BASIN_FILES[ep][0]), dtype=np.uint8), cv2.IMREAD_COLOR) if ep else None

                cid = f"KBD-{'DIR' if is_director else 'LIVE'}-{uuid.uuid4().hex[:5].upper()}"
                dst = LIVE_GEN_DIR / f"{cid}.mp4"
                has_speech = bool(speech_text.strip())
                allow_open_mouth = any(k in (visual_prompt or "").lower() for k in OPEN_MOUTH_SILENT_CUES)
                action_en = self.translate_visual_directive(visual_prompt, has_speech=has_speech, end_basin=ep or "free", is_director=is_director)
                seed_base = int(time.time() * 10) % 900000 + 40000

                with tempfile.TemporaryDirectory() as td:
                    tdir = Path(td)
                    full_wav: Optional[Path] = None
                    dur_s = 0.0
                    if has_speech:
                        full_wav = tdir / f"{cid}_full.wav"
                        dur_s = eng.synth_tts(TTS_URL, speech_text.strip(), mood, full_wav)

                    # Plan windows cleanly
                    win_len = 124
                    ov_frames = 5
                    desired_s = target_sec if target_sec > 0 else (dur_s + 0.35 if has_speech else 5.17)
                    if has_speech:
                        desired_s = max(desired_s, dur_s + 0.35)
                    desired_s = max(3.75, min(22.0, desired_s))

                    plan_frames: List[int] = []
                    covered_s = 0.0
                    while True:
                        start_s_est = 0.0 if not plan_frames else (covered_s - ov_frames / float(jp.FPS))
                        rem_s = desired_s - start_s_est
                        if rem_s <= 6.45:
                            f_need = int(math.ceil(rem_s * jp.FPS))
                            f_aligned = ((max(74, f_need) - 2 + 3) // 4) * 4 + 2
                            f_aligned = max(74, min(158, f_aligned))
                            plan_frames.append(f_aligned)
                            break
                        plan_frames.append(win_len)
                        covered_s = start_s_est + (win_len / float(jp.FPS))

                    n_win = len(plan_frames)
                    stitched_frames: List[np.ndarray] = []
                    prev_remote_mp4 = None
                    prev_actual_frames = win_len
                    cum_video_s = 0.0
                    max_raw_drift = 0.0

                    for w, cur_frames in enumerate(plan_frames):
                        rem_wav = None
                        if full_wav is not None:
                            start_s = 0.0 if w == 0 else max(0.0, cum_video_s - (ov_frames / float(jp.FPS)))
                            cur_dur = cur_frames / float(jp.FPS)
                            slice_wav = tdir / f"{cid}_w{w}.wav"
                            eng.pad_or_slice_wav(full_wav, start_s, cur_dur, slice_wav)
                            rem_wav = f"dir_{cid}_w{w}.wav"
                            eng.upload_multipart(f"{TTS_URL}/upload_comfy_input", "file", slice_wav, rem_wav, "audio/wav")

                        g = build_dynamic_jupiter_graph(
                            BASIN_FILES["B0_0"][1],
                            BASIN_FILES[sp][1],
                            BASIN_FILES[ep][1] if (ep and w == n_win - 1) else None,
                            action_en,
                            cur_frames,
                            seed_base + w * 23,
                            f"{cid}_w{w}",
                            width=width,
                            height=height,
                            steps=steps,
                            silent_closed_lips=(not has_speech) and (not allow_open_mouth),
                            ext_audio_remote=rem_wav,
                            overlap_video_remote=prev_remote_mp4,
                            prev_length=prev_actual_frames,
                            camera_mode=camera_mode,
                        )
                        w_local = tdir / f"{cid}_w{w}.mp4"
                        _, prev_remote_mp4 = eng.run_comfy_and_download(COMFY_URL, g, w_local)
                        w_frames = jp.read_all_frames(w_local)  # auto-upscales cleanly to 768x1024 Lanczos
                        prev_actual_frames = max(10, len(w_frames))
                        w_stab, w_m = stabilize_frames_gentle(w_frames, master_bgr, camera_mode=camera_mode)
                        max_raw_drift = max(max_raw_drift, w_m["raw_wall_Y_range"])
                        if w == 0:
                            stitched_frames.extend(w_stab)
                            cum_video_s = len(w_stab) / float(jp.FPS)
                        else:
                            trim = w_stab[ov_frames:]
                            if len(stitched_frames) >= 2 and len(w_stab) >= ov_frames + 2:
                                stitched_frames[-1] = cv2.addWeighted(stitched_frames[-1], 0.5, w_stab[ov_frames - 1], 0.5, 0)
                            stitched_frames.extend(trim)
                            cum_video_s += len(trim) / float(jp.FPS)

                    final_frames, final_m = stabilize_frames_gentle(stitched_frames, master_bgr, camera_mode=camera_mode)
                    final_m["raw_wall_Y_range"] = max_raw_drift
                    jp.encode_master_bt709(final_frames, dst, audio_wav=full_wav)
                    qc = jp.compute_final_qc(dst, s_bgr, e_bgr, master_bgr, final_m)

                # Run immediate Pipe Body QC + Preview Flange Weld check against admitted library!
                bqc, f0, fl = pi.inspect_pipe_body(dst, master_bgr, is_pickup=is_pickup)
                in_cnt, out_cnt = 0, 0
                best_in_grade, best_out_grade = "-", "-"
                for a in self.reg.get("assets", []):
                    if a.get("pipe_qc", {}).get("admission_status") != "ADMITTED":
                        continue
                    mp = BASE / a["rel_path"]
                    if not mp.exists():
                        continue
                    cap = cv2.VideoCapture(str(mp))
                    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    ok0, ef0 = cap.read()
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, nf - 1))
                    okl, efl = cap.read()
                    cap.release()
                    if ok0 and okl:
                        if a.get("end_pose") == sp:
                            m_in = pi.evaluate_flange_weld(efl, f0)
                            if m_in["can_connect"]:
                                in_cnt += 1
                                if best_in_grade == "-":
                                    best_in_grade = f"{m_in['grade']}({m_in['seam_ssim']:.3f})"
                        if ep and a.get("start_pose") == ep:
                            m_out = pi.evaluate_flange_weld(fl, ef0)
                            if m_out["can_connect"]:
                                out_cnt += 1
                                if best_out_grade == "-":
                                    best_out_grade = f"{m_out['grade']}({m_out['seam_ssim']:.3f})"

                can_vault = bool(bqc["body_pass"] and in_cnt >= 1 and out_cnt >= 1 and ep is not None)
                clip = {
                    "asset_id": cid,
                    "title_zh": title_zh[:28],
                    "plate_group": "DIRECTOR_SHOT" if is_director else "LIVE_GENERATED",
                    "start_pose": sp,
                    "end_pose": ep or "FREE",
                    "camera_mode": camera_mode,
                    "is_pickup": is_pickup,
                    "has_audio": has_speech,
                    "speech_text": speech_text.strip(),
                    "visual_prompt": visual_prompt.strip(),
                    "action_en": action_en,
                    "rel_path": f"live_generated/{dst.name}",
                    "gen_sec": round(time.time() - t0, 1),
                    "quality_tag": f"{width}×{height} · {steps}步 · {n_win}窗 · {camera_mode}",
                    "saved_to_vault": False,
                    "can_vault": can_vault,
                    "preview_in_cnt": in_cnt,
                    "preview_out_cnt": out_cnt,
                    "preview_in_grade": best_in_grade,
                    "preview_out_grade": best_out_grade,
                    **qc,
                    "pipe_qc": {**bqc, "admission_status": "PREVIEW", "in_degree": in_cnt, "out_degree": out_cnt, "valid_predecessors": [], "valid_successors": []},
                }
                self.by_id[cid] = clip
                self.live_generated.insert(0, clip)
                self.live_generated = self.live_generated[:24]
                (LIVE_GEN_DIR / "live_generated.json").write_text(json.dumps(self.live_generated, ensure_ascii=False, indent=2), encoding="utf-8")
                return {"ok": True, "clip": clip}
            except Exception as e:
                return {"ok": False, "error": str(e)}
            finally:
                self.g4_busy = False

    def save_director_clip_to_vault_sync(self, clip_id: str, force: bool = False) -> Dict[str, Any]:
        """Promotes a verified Director-shot clip into the official 4-Basin Strongly Connected Pipe Graph!"""
        clip = next((c for c in self.live_generated if c["asset_id"] == clip_id), None)
        if not clip:
            return {"ok": False, "error": "未找到该直拍切片"}
        src = BASE / clip["rel_path"]
        if not src.exists():
            return {"ok": False, "error": "直拍视频文件不存在"}
        if not force and not clip.get("can_vault"):
            bqc = clip.get("pipe_qc") or {}
            return {
                "ok": False,
                "error": f"未通过严苛入库门禁（管身={bqc.get('body_score')}分 {bqc.get('body_issues') or []}，头焊={clip.get('preview_in_cnt')}，尾焊={clip.get('preview_out_cnt')}）。建议在导演台选『768×1024 · 4步』+ 闭环基态拍摄后入库！",
            }

        reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
        dir_seq = sum(1 for a in reg.get("assets", []) if str(a.get("asset_id", "")).startswith("KBD-DIR-")) + 1
        new_id = f"KBD-DIR-{dir_seq:02d}"
        dst_name = f"{new_id}_{clip['start_pose']}_to_{clip['end_pose']}.mp4"
        dst = BASE / "pilot_clips_1k" / dst_name
        shutil.copy2(src, dst)

        new_entry = {
            "asset_id": new_id,
            "title_zh": clip["title_zh"].replace("导演直拍·", "导演精选·"),
            "plate_group": "DIRECTOR_VAULT",
            "trigger_intent": "",
            "is_pickup": bool(clip.get("is_pickup", False)),
            "start_pose": clip["start_pose"],
            "end_pose": clip["end_pose"],
            "has_audio": bool(clip.get("has_audio", False)),
            "speech_text": clip.get("speech_text", ""),
            "rel_path": f"pilot_clips_1k/{dst_name}",
            "frames": clip.get("frames", 124),
            "duration_s": clip.get("duration_s", 5.17),
            "start_corr": clip.get("start_corr", 0.99),
            "end_corr": clip.get("end_corr", 0.99),
            "sharpness": clip.get("sharpness", 500.0),
            "final_wall_Y_range": clip.get("final_wall_Y_range", 1.0),
            "final_seam_Y_delta": clip.get("final_seam_Y_delta", 0.2),
        }
        reg.setdefault("assets", []).append(new_entry)
        REG_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")

        # Re-run full All-Pairs Pipe-Flange Inspector!
        summary = pi.run_inspection(REG_PATH)
        reg_after = json.loads(REG_PATH.read_text(encoding="utf-8"))
        admitted_entry = next((a for a in reg_after["assets"] if a["asset_id"] == new_id), None)
        status = (admitted_entry or {}).get("pipe_qc", {}).get("admission_status", "REJECTED")
        if status != "ADMITTED":
            # Roll back cleanly so rejected pipe never pollutes official graph!
            reg_after["assets"] = [a for a in reg_after["assets"] if a["asset_id"] != new_id]
            REG_PATH.write_text(json.dumps(reg_after, ensure_ascii=False, indent=2), encoding="utf-8")
            dst.unlink(missing_ok=True)
            pi.run_inspection(REG_PATH)
            self.reload()
            return {"ok": False, "error": f"全量管网复检判定 {new_id} 未能进入主强连通环，已自动回滚保护管网纯净度！"}

        clip["saved_to_vault"] = True
        clip["vault_asset_id"] = new_id
        (LIVE_GEN_DIR / "live_generated.json").write_text(json.dumps(self.live_generated, ensure_ascii=False, indent=2), encoding="utf-8")
        self.reload()
        return {"ok": True, "asset_id": new_id, "summary": summary}

    def snapshot(self) -> Dict[str, Any]:
        self.reload()
        safe_cfg = {k: v for k, v in self.config.items() if k != "api_key"}
        safe_cfg["has_api_key"] = bool(self.config.get("api_key"))
        return {
            "type": "state_sync",
            "ready": True,
            "sku": self.reg.get("sku", {}),
            "basins": self.reg.get("basins", {}),
            "pipe_graph_summary": self.reg.get("pipe_graph_summary", {}),
            "assets": self.reg.get("assets", []),
            "live_generated": self.live_generated,
            "stats": {"viewers": self.viewers, "likes": self.likes, "orders": self.orders, "gmv": self.gmv, "stock": self.stock},
            "g4": {"comfy_ok": self.g4_online, "tts_ok": self.g4_tts_online, "busy": self.g4_busy, "status_text": self.g4_status_text},
            "config": safe_cfg,
            "danmaku": self.danmaku_log[-40:],
        }


state = JupiterLiveState()
app = FastAPI(title="苏知意 · 木星环75 4基态活人感AI直播间 + P0导演直拍台")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
ws_clients: Set[WebSocket] = set()


async def broadcast(msg: Dict[str, Any]) -> None:
    raw = json.dumps(msg, ensure_ascii=False)
    dead = []
    for ws in list(ws_clients):
        try:
            await ws.send_text(raw)
        except Exception:
            dead.append(ws)
    for d in dead:
        ws_clients.discard(d)


def push_dm(user: str, text: str, kind: str = "viewer", badge: str = "") -> Dict[str, Any]:
    item = {"id": uuid.uuid4().hex[:8], "ts": time.strftime("%H:%M:%S"), "user": user, "text": text, "kind": kind, "badge": badge}
    state.danmaku_log.append(item)
    state.danmaku_log = state.danmaku_log[-80:]
    return item


@app.on_event("startup")
async def on_startup():
    asyncio.create_task(_g4_health_loop())
    asyncio.create_task(_crowd_loop())


async def _g4_health_loop():
    while True:
        try:
            info = await asyncio.to_thread(state.probe_g4_sync)
            await broadcast({"type": "g4_status", "g4": info})
        except Exception:
            pass
        await asyncio.sleep(45)


SAMPLE_USERS = ["阿杰玩外设", "奶油桌搭控", "林小鹿", "码农不秃头", "草莓甜筒", "早八打工人", "青轴退烧了", "苏打气泡水"]
SAMPLE_DMS = [
    "这把木星环75颜值太高了！",
    "支持全键热插拔吗？",
    "敲两下听听麻将音呀～",
    "主播托腮发呆好可爱哈哈",
    "举起来看看铝坨坨边框质感！",
    "主播辛苦啦喝口温水歇会儿～",
    "顺丰发货吗？有质保吗？",
]


async def _crowd_loop():
    tick = 0
    while True:
        await asyncio.sleep(3.5)
        tick += 1
        if not state.config.get("crowd_sim"):
            continue
        state.viewers = max(900, state.viewers + random.randint(-12, 22))
        state.likes += random.randint(18, 90)
        await broadcast({
            "type": "stats_update",
            "stats": {"viewers": state.viewers, "likes": state.likes, "orders": state.orders, "gmv": state.gmv, "stock": state.stock},
        })
        if tick % 3 == 0:
            d = push_dm(random.choice(SAMPLE_USERS), random.choice(SAMPLE_DMS), kind="viewer", badge="粉丝")
            await broadcast({"type": "danmaku_new", "item": d})


@app.get("/")
async def index():
    return FileResponse(BASE / "jupiter_pilot_studio.html", headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"})


@app.get("/stage")
async def stage_page():
    return FileResponse(BASE / "jupiter_stage.html", headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"})


@app.get("/api/pilot")
async def api_pilot():
    return JSONResponse(state.snapshot())


@app.post("/api/config")
async def api_config(body: dict):
    allowed = (
        "reply_mode", "quality", "voice_engine", "restraint_enabled", "public_cooldown_s",
        "crowd_sim", "dir_target_sec", "dir_steps", "dir_resolution", "dir_start_basin", "dir_end_basin",
        "api_base", "api_model", "api_key",
    )
    for k in allowed:
        if k in body:
            state.config[k] = body[k]
    safe_cfg = {k: v for k, v in state.config.items() if k != "api_key"}
    safe_cfg["has_api_key"] = bool(state.config.get("api_key"))
    await broadcast({"type": "config_update", "config": safe_cfg})
    return JSONResponse({"ok": True, "config": safe_cfg})


async def _run_g4_shoot_task(
    visual_prompt: str,
    speech_text: str,
    mood: str,
    start_basin: str,
    end_basin: str,
    target_sec: float,
    steps: int,
    width: int,
    height: int,
    title_zh: str,
    is_director: bool = True,
    is_pickup: bool = False,
    auto_play: bool = True,
):
    tag = f"{width}×{height} · {steps}步"
    await broadcast({
        "type": "g4_status",
        "g4": {"comfy_ok": state.g4_online, "tts_ok": state.g4_tts_online, "busy": True, "status_text": f"🎬 G4 Blackwell 后台异步渲染中（{tag}）…不打断主线！"},
    })
    res = await asyncio.to_thread(
        state.shoot_director_or_live_sync,
        visual_prompt, speech_text, mood, start_basin, end_basin, target_sec,
        steps, width, height, title_zh, is_director, is_pickup,
    )
    if res.get("ok"):
        clip = res["clip"]
        bqc = clip.get("pipe_qc") or {}
        d = push_dm(
            "🎬 导演直拍成片" if is_director else "⚡ G4实时回复",
            f"({clip['gen_sec']}s | {clip['quality_tag']} | 管身{bqc.get('body_score')}分 | 头焊{clip['preview_in_cnt']}/尾焊{clip['preview_out_cnt']}) {speech_text or visual_prompt}",
            kind="host",
            badge="直拍完成" if is_director else "G4实时",
        )
        await broadcast({"type": "danmaku_new", "item": d})
        await broadcast({"type": "live_clip_ready", "clip": clip, "auto_play": auto_play})
    else:
        d = push_dm("系统提示", f"G4 渲染失败：{res.get('error', '')[:100]}", kind="system", badge="失败")
        await broadcast({"type": "danmaku_new", "item": d})
    await broadcast({
        "type": "g4_status",
        "g4": {"comfy_ok": state.g4_online, "tts_ok": state.g4_tts_online, "busy": False, "status_text": state.g4_status_text},
    })


@app.post("/api/director_shoot")
async def api_director_shoot(body: dict):
    """P0 Director Direct-Shoot Studio: async background render on Colab G4 with full quality/steps/basin/speech controls!"""
    visual = str(body.get("visual_prompt", "")).strip()[:280]
    speech = str(body.get("speech_text", "")).strip()[:180]
    if not visual and not speech:
        return JSONResponse({"ok": False, "error": "请至少填写动作画面描述或配音台词"}, status_code=400)
    if not (state.g4_online and state.g4_tts_online):
        await asyncio.to_thread(state.probe_g4_sync)
    if not state.g4_online:
        return JSONResponse({"ok": False, "error": "Colab G4 ComfyUI 当前离线"}, status_code=503)
    if speech and not state.g4_tts_online:
        return JSONResponse({"ok": False, "error": "IndexTTS-2 当前离线，可清空台词拍纯画面闭唇动作"}, status_code=503)
    if state.g4_busy:
        return JSONResponse({"ok": False, "error": "G4 正在渲染上一条直拍，请稍候几秒"}, status_code=409)

    q_steps, q_w, q_h = parse_quality_spec(str(body.get("quality") or state.config["quality"]))
    req_steps = int(body.get("steps") or state.config["dir_steps"] or 0)
    steps = (2 if req_steps <= 2 else 4) if req_steps > 0 else q_steps
    res_override = str(body.get("resolution") or state.config["dir_resolution"] or "follow")
    if res_override != "follow" and "x" in res_override.lower():
        w_s, h_s = res_override.lower().split("x", 1)
        q_w, q_h = int(w_s), int(h_s)

    target_sec = float(body.get("target_sec") if body.get("target_sec") is not None else state.config["dir_target_sec"])
    start_b = str(body.get("start_basin") or state.config["dir_start_basin"] or "auto")
    end_b = str(body.get("end_basin") or state.config["dir_end_basin"] or "free")
    cam_m = detect_camera_mode(visual, True, end_b)
    auto_note = ""
    if cam_m == "stand_back" and end_b == "auto_next":
        end_b = "free"
        auto_note = "（检测到大动作/起身，自动解除坐姿尾帧锁！）"
    mood = str(body.get("mood") or "happy")
    auto_play = bool(body.get("auto_play", True))
    is_pickup = any(k in visual for k in ("举起", "拿起", "托起", "lift", "pick up"))
    title = f"导演直拍·{(visual or speech)[:12]}"

    d = push_dm("🎬 导演台下单", f"[{q_w}×{q_h} · {steps}步 | {cam_m} | {start_b}→{end_b}]{auto_note} {visual or '纯口播'} {('| 🎙️' + speech) if speech else '(🔇纯画面)'}", kind="system", badge="直拍中")
    await broadcast({"type": "danmaku_new", "item": d})
    asyncio.create_task(_run_g4_shoot_task(
        visual, speech, mood, start_b, end_b, target_sec, steps, q_w, q_h, title,
        is_director=True, is_pickup=is_pickup, auto_play=auto_play,
    ))
    return JSONResponse({"ok": True, "quality": f"{q_w}x{q_h}", "steps": steps})


@app.post("/api/save_to_vault")
async def api_save_to_vault(body: dict):
    cid = str(body.get("clip_id", "")).strip()
    if not cid:
        return JSONResponse({"ok": False, "error": "clip_id required"}, status_code=400)
    res = await asyncio.to_thread(state.save_director_clip_to_vault_sync, cid, False)
    if res.get("ok"):
        d = push_dm("管网门禁", f"🟢 导演直拍已通过全量真帧验焊，正式入网编号：{res['asset_id']}！", kind="system", badge="已入网")
        await broadcast({"type": "danmaku_new", "item": d})
        await broadcast(state.snapshot())
    return JSONResponse(res)


@app.post("/api/danmaku")
async def api_danmaku(body: dict):
    user = str(body.get("user", "老板")).strip()[:16] or "老板"
    text = str(body.get("text", "")).strip()[:200]
    is_vip = bool(body.get("is_vip", False))
    force_live = bool(body.get("force_live", False))
    if not text:
        return JSONResponse({"ok": False, "error": "empty"}, status_code=400)

    d = push_dm(user, text, kind="viewer", badge="👑神秘人" if is_vip else "弹幕")
    await broadcast({"type": "danmaku_new", "item": d})

    reply_mode = state.config.get("reply_mode", "hybrid")
    vault_res = state.route_danmaku_vault(user, text)

    # 1) Unless always_live / force_live / VIP custom action, check 0ms verified pipe vault FIRST!
    if vault_res["matched"] and vault_res["clip"] and reply_mode != "always_live" and not force_live:
        c = vault_res["clip"]
        if vault_res["kind"] == "order":
            state.orders += 1
            state.gmv += 399
            state.stock = max(1, state.stock - 1)
            await broadcast({"type": "order_toast", "user": user, "stats": {"viewers": state.viewers, "likes": state.likes, "orders": state.orders, "gmv": state.gmv, "stock": state.stock}})
        h = push_dm("管网秒回", f"⚡ 0ms 命中 [{vault_res['reason']}] → {c['asset_id']}", kind="host", badge="0-GPU")
        await broadcast({"type": "danmaku_new", "item": h})
        await broadcast({"type": "route_to_clip", "target_id": c["asset_id"], "reason": f"{vault_res['reason']} (@{user})"})
        return JSONResponse({"ok": True, "route": "vault", "target_id": c["asset_id"]})

    # 2) Should we trigger real-time Cloud G4 live reply?
    want_live = force_live or is_vip or (reply_mode in ("hybrid", "always_live"))
    if not want_live:
        h = push_dm("播控提示", "当前为【⚡ 0-GPU 母带秒回】模式，开放弹幕已由主播微笑倾听（切至『智能混动』或点亮『👑 神秘人』即可触发 G4 实时回）", kind="system", badge="省算力")
        await broadcast({"type": "danmaku_new", "item": h})
        return JSONResponse({"ok": True, "route": "vault_only_listen"})

    # Check public restraint cooldown (bypassed by VIP or force_live!)
    now = time.time()
    cd = float(state.config.get("public_cooldown_s", 25))
    if state.config.get("restraint_enabled") and not is_vip and not force_live and (now - state.last_public_gpu_ts < cd):
        rem = int(cd - (now - state.last_public_gpu_ts))
        h = push_dm("公域克制", f"🌿 公域实时回复冷却中（剩 {rem}s），点亮 👑 神秘人可无视冷却直通 G4！", kind="system", badge="节流")
        await broadcast({"type": "danmaku_new", "item": h})
        return JSONResponse({"ok": True, "route": "cooldown", "wait_s": rem})

    if not (state.g4_online and state.g4_tts_online):
        await asyncio.to_thread(state.probe_g4_sync)
    if not state.g4_online or state.g4_busy:
        h = push_dm("系统提示", "G4 当前忙碌或离线，已保持 0-GPU 活人管网平滑播控", kind="system", badge="回退")
        await broadcast({"type": "danmaku_new", "item": h})
        return JSONResponse({"ok": True, "route": "g4_busy_fallback"})

    state.last_public_gpu_ts = now
    steps, w, h_px = parse_quality_spec(str(state.config.get("quality", "4|576x768")))
    use_voice = state.config.get("voice_engine", "indextts2") == "indextts2"
    sp_text, act_en = await asyncio.to_thread(state.compose_live_reply, user, text)
    if not use_voice:
        sp_text = ""

    asyncio.create_task(_run_g4_shoot_task(
        act_en, sp_text, "happy", "auto", "auto_next", 0.0 if use_voice else 5.0,
        steps, w, h_px, f"实时回@{user}", is_director=False, is_pickup=False, auto_play=True,
    ))
    return JSONResponse({"ok": True, "route": "g4_live", "speech": sp_text, "quality": f"{w}x{h_px}·{steps}步"})


@app.post("/api/order")
async def api_order(body: dict):
    user = str(body.get("user", "草莓甜筒")).strip()[:16] or "草莓甜筒"
    state.orders += 1
    state.gmv += 399
    state.stock = max(1, state.stock - 1)
    state.likes += 45
    d = push_dm(user, "刚刚拍下了【木星环 75 客制化机械键盘】¥399！", kind="order", badge="已下单")
    await broadcast({"type": "danmaku_new", "item": d})
    await broadcast({"type": "order_toast", "user": user, "stats": {"viewers": state.viewers, "likes": state.likes, "orders": state.orders, "gmv": state.gmv, "stock": state.stock}})
    admitted = state.admitted_ids()
    tid = "KBD-RE-01" if "KBD-RE-01" in admitted else "KBD-P06"
    await broadcast({"type": "route_to_clip", "target_id": tid, "reason": f"🎉 实时成交致谢 (@{user})"})
    return JSONResponse({"ok": True, "orders": state.orders, "gmv": state.gmv})


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    ws_clients.add(ws)
    try:
        await ws.send_text(json.dumps(state.snapshot(), ensure_ascii=False))
        while True:
            raw = await ws.receive_text()
            try:
                m = json.loads(raw)
                if m.get("type") == "clip_report":
                    state.current_clip_id = str(m.get("clip_id") or state.current_clip_id)
                    state.current_basin = str(m.get("basin") or state.current_basin)
            except Exception:
                pass
    except WebSocketDisconnect:
        ws_clients.discard(ws)
    except Exception:
        ws_clients.discard(ws)


for sub in ("anchors", "pilot_clips_1k", "qc", "live_generated"):
    d = BASE / sub
    d.mkdir(parents=True, exist_ok=True)
    app.mount(f"/{sub}", StaticFiles(directory=str(d)), name=sub)


if __name__ == "__main__":
    print(f"🪐 苏知意 · 木星环75 4基态活人感AI直播间 + P0导演直拍台 启动于 http://127.0.0.1:{PORT}/ (OBS舞台: /stage)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
