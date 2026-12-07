"""Live Studio V5.0 — IndexTTS-2 Emotional Voice × MiniMax H3 5-Frame Real-Time Streaming × 768p Multi-Duration Idle Vault.

Architecture highlights:
1. Full compatibility with main conversation's v4_foundation (soul_card.json with 8-dim emo_presets,
   MultiSoulMemoryDB per-role SQLite WAL memory, LiveAssetQCVault, VIP Golden-Finger Open Action Director,
   PUBLIC_DOMAIN_BOOKS bedtime storytelling).
2. Tier 1+2 Hybrid Streaming Engine:
   - Calls local isolated IndexTTS-2 microservice (http://127.0.0.1:8796/tts) with role-specific voice ref
     + 8-dim emo_vector + emo_alpha for deeply human, breathy emotional Mandarin speech.
   - Slices lossless WAV into MiniMax H3 aligned windows (frames % 17 == 5: 90 / 107 / 124) with 5-frame
     (0.208s) overlap and constant cached expression prompt (0.000s Qwen3-VL-32B CLIP after chunk 0!).
   - Anti-oiliness pipeline on ONLY the 5 guide frames: ImageBlur(sigma=0.60) -> FastLabColorMatch(0.75 to S0_BASE),
     plus periodic S0_BASE end-anchor every 3rd/final window.
   - Auto-detects GPU hardware (Blackwell SM120 SparkAttention vs A100/H100 dense 2-step DWD) via ComfyUI /object_info.
   - Muxes 100% lossless IndexTTS-2 WAV slices directly into each trimmed chunk (skipping VAEDecodeAudio!)
     and broadcasts every chunk immediately over WebSocket (`stream_chunk`) as soon as it finishes!
3. Curated 768p T0_GOLD Multi-Duration Idle Vault:
   - Loads stationary_webcam 768p clips across all 5 VIP roles (#06 温知夏, #11 顾明月, #16 白露梨/白疏影,
     #20 蓝汐夜/沈星河, #24 银星瞳/银狐), supporting 10 micro-action families + instant 0.0s `lean_listen` cue!
"""
import asyncio
import glob
import json
import math
import os
import random
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import urllib.request
import uuid
import wave
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ==============================================================================
# PATHS & RUNTIME CONFIG
# ==============================================================================
COMFY_BASE = os.environ.get("COMFY_BASE", "http://127.0.0.1:8188").rstrip("/")
INDEXTTS_BASE = os.environ.get("INDEXTTS_BASE", "http://127.0.0.1:8796").rstrip("/")
COMFY_INPUT_DIR = Path(os.environ.get("COMFY_INPUT_DIR", "/content/ComfyUI/input"))
COMFY_OUTPUT_DIR = Path(os.environ.get("COMFY_OUTPUT_DIR", "/content/ComfyUI/output"))
STUDIO_DIR = Path(os.environ.get("STUDIO_DIR", "/content/live_studio_v50"))
STATIC_DIR = STUDIO_DIR / "static"
CLIPS_DIR = STUDIO_DIR / "clips"
IDLE_VAULT_DIR = STUDIO_DIR / "idle_vault_768p"
SOUL_CARDS_DIR = STUDIO_DIR / "soul_cards"
VAULT_DIR = STUDIO_DIR / "vault"
AUDIO_DIR = STUDIO_DIR / "audio_tmp"
MEMORY_DB = STUDIO_DIR / "multi_soul_memory_v50.db"

for _d in (CLIPS_DIR, IDLE_VAULT_DIR, SOUL_CARDS_DIR, VAULT_DIR, AUDIO_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DEFAULT_ROLE_ID = os.environ.get("ANCHOR_ROLE_ID", "M01_A05_sweet_butter_knit")
ANCHOR_AUDIO = "anchor_voice_5s.wav"
FFMPEG_BIN = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
HAS_FFMPEG = Path(FFMPEG_BIN).exists()

VIP_ROLES_META: Dict[str, Dict[str, str]] = {
    "M01_A05_sweet_butter_knit": {
        "short": "M01",
        "label": "🌸 #M01 苏知意 · 清纯鹅黄针织（V5.5 1K姿态流转树旗舰）",
        "subject_desc": "The naturally cute young Chinese woman with long dark hair, wispy bangs, wearing a modest pale butter-yellow buttoned ribbed crew-neck knit top and delicate thin pendant necklace from <Picture 1>, seated at her bright tidy bedroom desk",
    },
    "Z01_A10_clawclip_cozy": {
        "short": "A10",
        "label": "🌟 #A10 林晚意 · 零AI味深夜鲨鱼夹女友（表情×动作双状态树）",
        "subject_desc": "The naturally gorgeous young Chinese woman with glossy dark hair twisted casually in a matte cream claw clip with loose wispy strands framing her cheeks, wearing an oatmeal off-shoulder ribbed knit cardigan over a white camisole and thin gold chain from <Picture 1>, seated at her warm evening bedroom desk",
    },
    "06_C06_glasses_intellectual_allure": {
        "short": "06",
        "label": "#06 温知夏 · 金丝眼镜知性欲系姐姐",
        "subject_desc": "The attractive young East Asian female streamer wearing thin gold-rimmed glasses and a cream ribbed knit cardigan from <Picture 1>, seated at her warm wooden bookshelf desk",
    },
    "16_C16_pearl_white_lace_corset": {
        "short": "16",
        "label": "#16 白疏影(白露梨) · 珍珠白蕾丝柔光仙女",
        "subject_desc": "The attractive young East Asian female streamer wearing a delicate pearl white lace corset top from <Picture 1>, seated in her soft warm sunlit studio",
    },
    "11_C11_noir_qipao_low_keyhole": {
        "short": "11",
        "label": "#11 顾明月 · 暗夜新中式旗袍美人",
        "subject_desc": "The attractive young East Asian female streamer wearing a sleek black satin modern qipao dress from <Picture 1>, seated in her refined warm lantern-lit study",
    },
    "20_C20_midnight_blue_velvet_plunge": {
        "short": "20",
        "label": "#20 沈星河(蓝汐夜) · 午夜蓝丝绒占星御姐",
        "subject_desc": "The attractive young East Asian female streamer wearing a midnight blue velvet plunge dress from <Picture 1>, seated in her moody warm candlelit room",
    },
    "24_C24_silver_silk_cyber_vixen": {
        "short": "24",
        "label": "#24 银狐(银星瞳) · 银丝赛博未来魅狐",
        "subject_desc": "The attractive young East Asian female streamer wearing a sleek liquid-silver silk top from <Picture 1>, seated in her stylish neon-warm studio",
    },
}

FAMILY_LABELS_ZH: Dict[str, str] = {
    "gaze_breathe": "🌙 静谧凝视呼吸",
    "hair_tuck": "✨ 轻撩耳发整理",
    "chin_rest": "💭 托腮温柔发呆",
    "shy_smile": "🤭 轻抿笑意浅笑",
    "lean_listen": "👀 凑近倾听弹幕",
    "sway_relax": "🎵 暖灯轻晃放松",
    "hands_desk": "🖐️ 桌前轻搭手指",
    "collar_jewelry": "💎 轻理衣领配饰",
    "signature_charm": "💫 招牌微表情撩人",
    "dreamy_lookaway": "🌌 侧眸轻想心事",
    "greet_wave": "👋 温柔挥手打招呼",
    "gift_heart": "💖 羞涩手指比心",
    "expr_neutral_calm": "🌿 零笑松弛发呆",
    "expr_curious_focus": "🧐 专注盯屏读弹幕",
    "expr_pout_playful": "😤 轻嘟小嘴娇嗔",
    "expr_sleepy_cozy": "🥱 深夜微困慵懒",
    "expr_surprised_wow": "😲 惊喜亮眼反应",
    "expr_thoughtful_ponder": "🤔 轻咬唇若有所思",
    "expr_deadpan_to_smirk": "😏 酷甜反差忍俊不禁",
    "fastbrain_talk": "🗣️ 说话肢体驱动母带",
    "showcase_outfit": "👗 展示穿搭面料",
    "stand_up": "🧍‍♀️ 优雅起身展示",
    "drink_water": "🥤 端杯轻抿温水",
    "trans_s2c": "🔄 抬眸切入聊天",
    "trans_c2s": "🔄 低眸回到读故事",
    "story_read_idle": "📖 静谧伴读呼吸",
    "prebaked_story": "🎙️ 1K预烤睡前故事",
    "prebaked_faq": "⚡ 0秒预烤FAQ秒回",
}

EXPR_VA_DEFAULTS: Dict[str, Tuple[float, float]] = {
    "neutral_calm":      (0.08, -0.25),
    "curious_focus":     (0.18,  0.18),
    "thoughtful_ponder": (0.04, -0.18),
    "sleepy_cozy":       (0.12, -0.58),
    "pout_playful":      (-0.12, 0.28),
    "amused_smirk":      (0.42,  0.22),
    "warm_smile":        (0.55,  0.10),
    "surprised_wow":     (0.68,  0.72),
}

FAQ_INTENT_RULES: List[Tuple[str, str]] = [
    ("faq_who",         r"(你是谁|叫什么名字|自我介绍|主播叫啥|多大|几岁)"),
    ("faq_outfit",      r"(衣服|穿搭|开衫|针织|毛衣|面料|哪里买|什么牌子|链接)"),
    ("faq_welcome",     r"(来了|报道|报到|新人|刚进|打卡|晚上好|哈喽|hello)"),
    ("faq_sleep",       r"(晚安|睡觉了|去睡了|好梦|先睡|下播)"),
    ("faq_music_story", r"(讲故事|读故事|听故事|睡前故事|继续读|接着读|读书)"),
]


class EmotionEngineVA:
    """V5.5 Continuous 2D Emotion Function (Valence V in [-1,1], Arousal A in [-1,1]) + Attention Macro-State."""

    def __init__(self):
        self.valence: float = 0.14
        self.arousal: float = -0.22
        self.v_base: float = 0.14
        self.a_base: float = -0.22
        self.tau_s: float = 95.0
        self.last_ts: float = time.time()
        self.macro_state: str = "CHAT_READY"
        self.current_pose: str = "P_DESK_FRONT"
        self.last_interaction_ts: float = time.time()
        self.last_event_note: str = "开播自然松弛基态"

    def set_role_baseline(self, soul: Dict[str, Any], has_story_pose: bool = False):
        vb = soul.get("va_baseline") or [0.14, -0.22]
        self.v_base = float(vb[0])
        self.a_base = float(vb[1])
        self.valence = self.v_base
        self.arousal = self.a_base
        self.macro_state = "READ_STORY" if has_story_pose else "CHAT_READY"
        self.current_pose = "P_STORY_READ" if has_story_pose else "P_DESK_FRONT"
        self.last_ts = time.time()

    def tick(self):
        now = time.time()
        dt = max(0.0, min(60.0, now - self.last_ts))
        self.last_ts = now
        if dt > 0.05:
            decay = math.exp(-dt / self.tau_s)
            self.valence = self.v_base + (self.valence - self.v_base) * decay
            self.arousal = self.a_base + (self.arousal - self.a_base) * decay
            # Long silence (>90s) gently drifts arousal slightly sleepier
            if now - self.last_interaction_ts > 90.0:
                self.arousal = max(-0.62, self.arousal - 0.002 * dt)

    def nudge(self, dv: float, da: float, reason: str = ""):
        self.tick()
        self.valence = max(-1.0, min(1.0, self.valence + dv))
        self.arousal = max(-1.0, min(1.0, self.arousal + da))
        self.last_interaction_ts = time.time()
        if reason:
            self.last_event_note = reason

    def apply_mood_impulse(self, mood: str, kind: str = "danmaku"):
        table = {
            "gift":      (0.42,  0.48, "🎁 收到礼物欣喜升温"),
            "surprised": (0.35,  0.45, "😲 惊喜情绪上扬"),
            "happy":     (0.24,  0.18, "😊 聊天愉悦升温"),
            "tease":     (0.16,  0.26, "😏 调侃俏皮互动"),
            "curious":   (0.10,  0.20, "🧐 好奇专注倾听"),
            "comfort":   (-0.08, -0.18, "🌿 温柔安抚沉静"),
            "story":     (0.04, -0.22, "📖 沉浸睡前故事"),
        }
        dv, da, note = table.get("gift" if kind == "gift" else mood, (0.12, 0.10, "💬 互动微调"))
        self.nudge(dv, da, note)

    def label_zh(self) -> str:
        self.tick()
        v, a = self.valence, self.arousal
        if a > 0.48 and v > 0.30:
            return "🤩 惊喜雀跃"
        if v > 0.35 and a > 0.05:
            return "😊 暖意欢快"
        if v < -0.05 and a > 0.10:
            return "😤 娇嗔小傲娇"
        if a < -0.40:
            return "🥱 深夜微困慵懒"
        if a > 0.12:
            return "🧐 专注灵动"
        return "🌿 松弛恬静"

    def modulate_emo_vec(self, base_vec: List[float]) -> List[float]:
        """Subtly blend continuous (V, A) into 8-dim IndexTTS-2 [happy,angry,sad,afraid,disgusted,melancholic,surprised,calm]."""
        self.tick()
        out = [float(x) for x in base_vec[:8]]
        while len(out) < 8:
            out.append(0.0)
        v, a = self.valence, self.arousal
        out[0] = max(0.0, min(1.0, out[0] + max(0.0, v - 0.15) * 0.22))
        out[6] = max(0.0, min(1.0, out[6] + max(0.0, a - 0.25) * 0.25))
        out[7] = max(0.0, min(1.0, out[7] + max(0.0, -a) * 0.20))
        return [round(x, 3) for x in out]

    def snapshot(self) -> Dict[str, Any]:
        self.tick()
        return {
            "valence": round(self.valence, 3),
            "arousal": round(self.arousal, 3),
            "label_zh": self.label_zh(),
            "macro_state": self.macro_state,
            "current_pose": self.current_pose,
            "note": self.last_event_note,
            "idle_for_s": round(time.time() - self.last_interaction_ts, 1),
        }

EXPR_LABELS_ZH: Dict[str, str] = {
    "neutral_calm": "🌿 松弛无笑",
    "curious_focus": "🧐 专注好奇",
    "sleepy_cozy": "🥱 深夜慵懒",
    "thoughtful_ponder": "🤔 若有所思",
    "pout_playful": "😤 娇嗔嘟嘴",
    "amused_smirk": "😏 反差轻笑",
    "warm_smile": "😊 温柔浅笑",
    "surprised_wow": "😲 惊喜亮眼",
}


def infer_clip_expr_state(item: Dict[str, Any]) -> str:
    """Resolve authentic human facial expression state for the 2D Expression x Action State Tree."""
    explicit = str(item.get("expr_state") or "").strip()
    if explicit in EXPR_LABELS_ZH:
        return explicit
    fam = str(item.get("family") or "").strip()
    aid = str(item.get("action_id") or "").lower()
    fam_map = {
        "expr_neutral_calm": "neutral_calm",
        "expr_curious_focus": "curious_focus",
        "expr_pout_playful": "pout_playful",
        "expr_sleepy_cozy": "sleepy_cozy",
        "expr_surprised_wow": "surprised_wow",
        "expr_thoughtful_ponder": "thoughtful_ponder",
        "expr_deadpan_to_smirk": "amused_smirk",
        "lean_listen": "curious_focus",
        "dreamy_lookaway": "thoughtful_ponder",
        "chin_rest": "thoughtful_ponder",
        "shy_smile": "warm_smile",
        "signature_charm": "amused_smirk",
        "greet_wave": "warm_smile",
        "gift_heart": "surprised_wow",
    }
    if fam in fam_map:
        return fam_map[fam]
    if any(k in aid for k in ("sleepy", "midnight", "yawn", "sigh", "lazy", "stretch")):
        return "sleepy_cozy"
    if any(k in aid for k in ("pout", "puff", "eyeroll", "skeptic")):
        return "pout_playful"
    if any(k in aid for k in ("curious", "read", "squint", "scan", "listen")):
        return "curious_focus"
    if any(k in aid for k in ("ponder", "think", "window", "away", "daydream", "lip")):
        return "thoughtful_ponder"
    if any(k in aid for k in ("wow", "gasp", "heart", "surprise")):
        return "surprised_wow"
    if any(k in aid for k in ("wink", "smirk", "tease", "deadpan")):
        return "amused_smirk"
    if any(k in aid for k in ("smile", "giggle", "laugh", "dimple", "wave")):
        return "warm_smile"
    return "neutral_calm"

MOOD_VISUAL_BODIES: Dict[str, str] = {
    "happy": "looks warmly and joyfully right into the camera with radiant crescent eyes and a genuine happy smile, speaking naturally with accurate expressive lip-sync, lively subtle nods and natural blinking",
    "tease": "gazes playfully right into the camera with a charming knowing half-smile and subtle teasing charm, speaking naturally with accurate expressive lip-sync, slight playful head tilt and natural blinking",
    "comfort": "looks softly and tenderly right into the camera with deeply empathetic caring eyes and a gentle reassuring smile, speaking slowly and naturally with accurate expressive lip-sync and soft calming nods",
    "surprised": "eyes brighten with delighted genuine surprise looking right into the camera with an excited appreciative smile, speaking naturally with accurate expressive lip-sync and lively expression",
    "curious": "leans subtly with sparkling attentive eyes and a warm thoughtful expression looking into the camera, speaking naturally with accurate expressive lip-sync and gentle curious head tilt",
    "story": "looks peacefully and affectionately toward the camera with a dreamy soothing bedtime-story gaze and soft smile, speaking gently with accurate expressive lip-sync and calm natural breathing",
}

ANTI_ROBOT_RULES_V5 = (
    "【V5.1 G4超实时长滑窗 · 活人感深夜直播铁律】\n"
    "1. 严禁AI客服套话（禁止：'我非常理解你的感受'、'作为主播'、'希望能帮到你'、'谢谢你的分享'、'很开心见到你'）。\n"
    "2. 像真实微信语音/深夜连麦一样自然畅聊，带一点口语语气词、轻笑停顿与生活细节（如'诶呀'、'真的假的'、'你慢点说'、'说起来我刚刚还...'）。\n"
    "3. 充分展开、不要一句话敷衍：当前运行在 G4 超实时长视频滑窗流上，普通闲聊/调侃请自然聊满【38到75个中文字】（约10~18秒）；走心安慰/情感陪伴/回答问题/讲故事请充分展开到【70到145个中文字】（约18~36秒），有情绪起伏、有具体细节、结尾顺手抛个轻松小追问！\n"
    "4. 必须精准回应观众弹幕核心；若记忆档案里有TA提过的事，自然顺嘴呼应！"
)

app = FastAPI(title="Broadcast AI Live Studio V5.0 (IndexTTS-2 + MiniMax H3 5-Frame Streaming + 768p Idle Vault)")


@app.middleware("http")
async def add_media_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith(("/idle/", "/clips/", "/vault/")):
        response.headers["Cache-Control"] = "public, max-age=86400, immutable"
    elif request.url.path in ("/", "/stage"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return response


app.mount("/clips", StaticFiles(directory=str(CLIPS_DIR)), name="clips")
app.mount("/idle", StaticFiles(directory=str(IDLE_VAULT_DIR)), name="idle")
app.mount("/vault", StaticFiles(directory=str(VAULT_DIR)), name="vault")


# ==============================================================================
# ALIGNMENT & ACTION CATALOG (Preserved from v4.7!)
# ==============================================================================
def align_h3_frames(target_sec: float, fps: int = 24, min_f: int = 90, max_f: int = 141) -> int:
    """Strictly align frame count to MiniMax H3 native latent rule: frames % 17 == 5 (90 / 107 / 124 / 141)."""
    raw = round(max(min_f / fps, min(max_f / fps, float(target_sec))) * fps)
    aligned = raw + (5 - (raw % 17)) % 17
    if aligned - raw > 8 and aligned - 17 >= min_f:
        aligned -= 17
    return max(min_f, min(max_f, aligned))


ACTION_SKILL_CATALOG: List[Dict[str, Any]] = [
    {
        "skill_key": "cmd:heart_gesture",
        "regex": r"(比心|比个心|比爱心|发射爱心|给个心)",
        "label_zh": "双手比心互动",
        "est_sec": 3.75,
        "energy": 1,
        "full_body": False,
        "mood": "happy",
        "action_prompt": "smiles sweetly with sparkling eyes, raises both graceful hands clearly in front of her chest to form an adorable crisp heart gesture with her fingers toward the camera accompanied by a gentle playful head tilt while speaking, then smoothly lowers her hands back to her calm centered desk posture",
        "fallback_speech": "给你比个大大的心呀，接住咯～",
    },
    {
        "skill_key": "cmd:blow_kiss",
        "regex": r"(飞吻|亲一个|么么哒|给个吻)",
        "label_zh": "俏皮飞吻",
        "est_sec": 3.75,
        "energy": 1,
        "full_body": False,
        "mood": "tease",
        "action_prompt": "gives an alluring playful wink, lifts one slender hand gracefully near her lips to blow a soft charming kiss toward the camera with a light smile while speaking, then lowers her hand smoothly back into her opening posture",
        "fallback_speech": "接住啦，今晚限量版的飞吻哦～",
    },
    {
        "skill_key": "cmd:wave_hand",
        "regex": r"(挥手|挥挥手|招手|招招手|打个招呼|摆摆手)",
        "label_zh": "温柔招手互动",
        "est_sec": 3.75,
        "energy": 1,
        "full_body": False,
        "mood": "happy",
        "action_prompt": "lights up with a warm bright smile, raises one graceful hand toward the camera and waves gently side to side with friendly charm while speaking, then smoothly rests her hand back down into her opening desk posture",
        "fallback_speech": "嗨～挥挥手，一眼就看到你来啦！",
    },
    {
        "skill_key": "cmd:stretch_relax",
        "regex": r"(伸懒腰|伸个懒腰|活动一下|放松一下肩膀)",
        "label_zh": "慵懒伸懒腰放松",
        "est_sec": 5.17,
        "energy": 1,
        "full_body": False,
        "mood": "happy",
        "action_prompt": "smiles lazily and raises both slender arms smoothly upward in a graceful relaxed stretch, rolling her shoulders lightly with cozy charm while speaking, then gently lowers her arms back onto the desk into her opening pose",
        "fallback_speech": "啊，伸个懒腰舒服多了，你也快活动一下肩膀呀～",
    },
    {
        "skill_key": "cmd:stand_up",
        "regex": r"(站起来|起立|起身|站一下|站直|展示全身|看穿搭)",
        "label_zh": "优雅起身展示再落座",
        "est_sec": 5.17,
        "energy": 2,
        "full_body": True,
        "mood": "tease",
        "action_prompt": "smiles playfully at the camera, pushes her chair slightly back, steps half a step back and smoothly stands up tall into a graceful standing posture showing her upper body and outfit clearly while keeping her head cleanly framed, pauses confidently for a beat with a charming smile while speaking, then gracefully sits back down into her exact opening centered seated posture",
        "fallback_speech": "好嘞，站起来给你看看，今天这身是不是超有气质？",
    },
    {
        "skill_key": "cmd:shy_cover_face",
        "regex": r"(捂脸|害羞|遮脸|脸红)",
        "label_zh": "娇羞轻捂脸颊",
        "est_sec": 3.75,
        "energy": 1,
        "full_body": False,
        "mood": "tease",
        "action_prompt": "blushes playfully with a shy amused laugh, gently brings both slender hands up to lightly cover her cheeks peeking coyly through her fingers at the camera while speaking, then lowers her hands cleanly back to her opening pose",
        "fallback_speech": "哎呀别这么直白地夸我嘛，都要害羞了～",
    },
    {
        "skill_key": "cmd:lean_close",
        "regex": r"(靠近一点|凑近镜头|贴近看看|离镜头近)",
        "label_zh": "凑近镜头贴耳互动",
        "est_sec": 4.46,
        "energy": 1,
        "full_body": False,
        "mood": "tease",
        "action_prompt": "gives a playful conspiratorial smile, leans smoothly closer toward the webcam lens looking intently and warmly right into the viewer's eyes while speaking softly, then glides gracefully back into her exact opening desk posture",
        "fallback_speech": "凑这么近看着你，有没有心跳偷偷加速呀？",
    },
    {
        "skill_key": "cmd:peace_sign",
        "regex": r"(比耶|比个耶|剪刀手|比个2|比二)",
        "label_zh": "俏皮比耶剪刀手",
        "est_sec": 4.46,
        "energy": 1,
        "full_body": False,
        "mood": "happy",
        "action_prompt": "brightens with a sweet lively smile, raises one slender hand gracefully near her cheek to flash a crisp adorable two-finger peace sign while tilting her head playfully and speaking, then smoothly lowers her hand back to her opening pose",
        "fallback_speech": "耶～给你比个超甜的剪刀手，快截图留念呀！",
    },
    {
        "skill_key": "cmd:drink_water",
        "regex": r"(喝水|喝口水|喝点水|喝茶|喝口茶)",
        "label_zh": "端杯轻抿温水",
        "est_sec": 5.17,
        "energy": 1,
        "full_body": False,
        "mood": "comfort",
        "action_prompt": "smiles warmly, calmly lifts a clean ceramic cup from the desk with one slender hand, takes a small natural sip of warm water with relaxed cozy eyes, lowers the cup smoothly back onto the desk and continues speaking warmly to the camera",
        "fallback_speech": "好呀，听你的乖乖喝口温水润润喉，你也要记得多喝水哦～",
    },
    {
        "skill_key": "cmd:clap_hands",
        "regex": r"(鼓掌|拍手|拍拍手|掌声)",
        "label_zh": "开心轻拍鼓掌",
        "est_sec": 4.46,
        "energy": 1,
        "full_body": False,
        "mood": "happy",
        "action_prompt": "lights up with genuine joyful enthusiasm, lifts both slender hands neatly in front of her chest to clap lightly and warmly toward the camera while smiling brightly and speaking, then lowers her hands cleanly back to her opening pose",
        "fallback_speech": "啪啪啪～必须给你狠狠鼓掌呀，这也太厉害了吧！",
    },
    {
        "skill_key": "cmd:wink_eye",
        "regex": r"(眨眼|眨眨眼|放电|抛媚眼|wink)",
        "label_zh": "俏皮单眼放电",
        "est_sec": 4.46,
        "energy": 1,
        "full_body": False,
        "mood": "tease",
        "action_prompt": "tilts her head playfully with a charming knowing smile and gives a crisp adorable playful wink with one eye straight into the camera while speaking flirtatiously, then returns smoothly to her opening pose",
        "fallback_speech": "哔——精准放电，这一下有没有电到你呀？",
    },
]

VIP_GOD_USERS: List[str] = ["神秘人", "开发者", "导演", "神秘嘉宾", "gm", "admin"]


def is_vip_god_user(username: str) -> bool:
    u = (username or "").strip().lower()
    return bool(u and any(v.lower() in u for v in VIP_GOD_USERS))


def detect_catalog_action(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    for spec in ACTION_SKILL_CATALOG:
        if re.search(spec["regex"], text):
            return dict(spec)
    return None


# ==============================================================================
# SOUL CARDS & PER-ROLE ISOLATED SQLITE MEMORY (Synced with v4_foundation!)
# ==============================================================================
def load_soul_card(role_id: str) -> Dict[str, Any]:
    p = SOUL_CARDS_DIR / f"{role_id}.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    meta = VIP_ROLES_META.get(role_id, {"label": role_id})
    return {
        "role_id": role_id,
        "display_name": meta["label"].split("·")[0].strip().split()[-1],
        "archetype": meta["label"],
        "persona_short": f"24岁魅力女主播（{meta['label']}），温柔自然、幽默会接梗、绝没有人机味。",
        "speech_habits": ["诶呀", "哈哈", "慢点说"],
        "humor_style": "自然反差与轻度调侃，绝不解释笑点",
        "speed_default": 0.94,
        "emo_alpha": 0.80,
        "emo_presets": {
            "neutral": [0.15, 0.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.85],
            "happy": [0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.22, 0.15],
            "tease": [0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.20, 0.38],
            "comfort": [0.14, 0.0, 0.15, 0.0, 0.0, 0.24, 0.0, 0.72],
            "surprised": [0.45, 0.0, 0.0, 0.0, 0.0, 0.0, 0.80, 0.08],
            "gift": [0.78, 0.0, 0.0, 0.0, 0.0, 0.0, 0.70, 0.05],
            "story": [0.10, 0.0, 0.0, 0.0, 0.0, 0.20, 0.0, 0.85],
        },
        "intimacy_tiers": [
            {"min": 0, "label": "初见访客", "address": "新来的朋友", "tone": "礼貌自然、保持个人魅力与神秘感"},
            {"min": 20, "label": "眼熟常客", "address": "老熟人", "tone": "熟稔松弛、可以开小玩笑与调侃"},
            {"min": 80, "label": "深夜偏爱", "address": "专属昵称", "tone": "明显偏爱、会主动cue共同回忆"},
            {"min": 250, "label": "灵魂绑定", "address": "独家爱称", "tone": "深度默契、极高情绪共鸣"},
        ],
    }


def resolve_intimacy_tier(soul: Dict[str, Any], intimacy: int) -> Dict[str, Any]:
    tiers = sorted(soul.get("intimacy_tiers", []), key=lambda x: x.get("min", 0))
    chosen = tiers[0] if tiers else {"min": 0, "label": "初见访客", "address": "你", "tone": "自然"}
    for t in tiers:
        if intimacy >= t.get("min", 0):
            chosen = t
    return chosen


class MultiSoulMemoryDB:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.db_path), timeout=5, check_same_thread=False)
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        return c

    def _init_db(self):
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS viewers (
                role_id TEXT NOT NULL, username TEXT NOT NULL,
                visits INTEGER DEFAULT 0, gifts INTEGER DEFAULT 0, intimacy INTEGER DEFAULT 0,
                nickname TEXT DEFAULT '', last_seen REAL DEFAULT 0, PRIMARY KEY (role_id, username))""")
            c.execute("""CREATE TABLE IF NOT EXISTS viewer_facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT, role_id TEXT NOT NULL, username TEXT NOT NULL,
                fact_key TEXT DEFAULT '', fact TEXT NOT NULL, ts REAL NOT NULL)""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_vf_ru ON viewer_facts(role_id, username)")
            c.execute("""CREATE TABLE IF NOT EXISTS episodic_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT, role_id TEXT NOT NULL, username TEXT NOT NULL,
                summary TEXT NOT NULL, ts REAL NOT NULL)""")
            c.execute("""CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, role_id TEXT NOT NULL, username TEXT NOT NULL,
                kind TEXT NOT NULL, user_text TEXT, host_speech TEXT, mood TEXT,
                consolidated INTEGER DEFAULT 0, ts REAL NOT NULL)""")
            c.execute("""CREATE TABLE IF NOT EXISTS soul_overrides (role_id TEXT PRIMARY KEY, persona TEXT NOT NULL)""")

    def get_persona_text(self, role_id: str) -> str:
        try:
            with self._conn() as c:
                row = c.execute("SELECT persona FROM soul_overrides WHERE role_id=?", (role_id,)).fetchone()
            if row and row[0]:
                return row[0]
        except Exception:
            pass
        soul = load_soul_card(role_id)
        habits = "、".join(soul.get("speech_habits", []))
        return f"【{soul['display_name']} · {soul['archetype']}】{soul['persona_short']} 口语习惯：{habits}。幽默风格：{soul.get('humor_style', '')}"

    def set_persona_text(self, role_id: str, text: str):
        try:
            with self._conn() as c:
                if text.strip():
                    c.execute("INSERT INTO soul_overrides(role_id, persona) VALUES (?, ?) ON CONFLICT(role_id) DO UPDATE SET persona=excluded.persona", (role_id, text.strip()))
                else:
                    c.execute("DELETE FROM soul_overrides WHERE role_id=?", (role_id,))
        except Exception:
            pass

    def get_hot_context(self, role_id: str, username: str) -> Dict[str, Any]:
        soul = load_soul_card(role_id)
        if not username or username in ("睡前读书", "自动暖场", "观众"):
            return {"soul": soul, "viewer_card": "匿名观众（自由暖场）", "intimacy": 0}
        try:
            with self._conn() as c:
                row = c.execute("SELECT visits, gifts, intimacy, nickname FROM viewers WHERE role_id=? AND username=?", (role_id, username)).fetchone()
                facts = c.execute("SELECT fact FROM viewer_facts WHERE role_id=? AND username=? ORDER BY id DESC LIMIT 4", (role_id, username)).fetchall()
                eps = c.execute("SELECT summary FROM episodic_memories WHERE role_id=? AND username=? ORDER BY id DESC LIMIT 2", (role_id, username)).fetchall()
                rec = c.execute("SELECT user_text FROM interactions WHERE role_id=? AND username=? ORDER BY id DESC LIMIT 2", (role_id, username)).fetchall()
            visits, gifts, intimacy, nick = row if row else (0, 0, 0, "")
            tier = resolve_intimacy_tier(soul, intimacy)
            parts = [f"观众【{nick or username}】({tier['label']}·第{visits+1}次见·亲密{intimacy}·语气:{tier['tone']})"]
            if facts:
                parts.append("已知档案:" + "；".join(r[0] for r in facts))
            if eps:
                parts.append("共同回忆:" + "；".join(r[0] for r in eps))
            if rec:
                parts.append("刚聊过:" + "、".join(r[0][:14] for r in rec if r[0]))
            return {"soul": soul, "tier": tier, "intimacy": intimacy, "viewer_card": " | ".join(parts)[:240]}
        except Exception:
            return {"soul": soul, "viewer_card": f"观众【{username}】", "intimacy": 0}

    def record_async(self, role_id: str, username: str, kind: str, user_text: str, host_speech: str, mood: str = "happy", new_fact: str = ""):
        if not username or kind == "auto_host":
            return
        threading.Thread(
            target=self._record_worker,
            args=(role_id, username, kind, user_text, host_speech, mood, new_fact),
            daemon=True,
        ).start()

    def _record_worker(self, role_id: str, username: str, kind: str, user_text: str, host_speech: str, mood: str, new_fact: str):
        now = time.time()
        add_gift = 1 if kind == "gift" else 0
        add_int = 6 if kind == "gift" else 2
        try:
            with self._lock, self._conn() as c:
                c.execute(
                    """INSERT INTO viewers(role_id, username, visits, gifts, intimacy, last_seen)
                       VALUES (?, ?, 1, ?, ?, ?)
                       ON CONFLICT(role_id, username) DO UPDATE SET
                         visits = visits + 1, gifts = gifts + excluded.gifts,
                         intimacy = MIN(999, intimacy + excluded.intimacy), last_seen = excluded.last_seen""",
                    (role_id, username, add_gift, add_int, now),
                )
                c.execute(
                    "INSERT INTO interactions(role_id, username, kind, user_text, host_speech, mood, ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (role_id, username, kind, (user_text or "")[:140], (host_speech or "")[:140], mood, now),
                )
                fact = (new_fact or "").strip()
                if fact and len(fact) >= 2 and fact.lower() not in ("无", "none", "null", "无新信息"):
                    fkey = fact.split("：", 1)[0].split(":", 1)[0][:12] if ("：" in fact or ":" in fact) else ""
                    if fkey:
                        c.execute("DELETE FROM viewer_facts WHERE role_id=? AND username=? AND fact_key=?", (role_id, username, fkey))
                    if not c.execute("SELECT 1 FROM viewer_facts WHERE role_id=? AND username=? AND fact=?", (role_id, username, fact[:40])).fetchone():
                        c.execute("INSERT INTO viewer_facts(role_id, username, fact_key, fact, ts) VALUES (?, ?, ?, ?, ?)", (role_id, username, fkey, fact[:40], now))
                uncons = c.execute("SELECT id, user_text FROM interactions WHERE role_id=? AND username=? AND consolidated=0 ORDER BY id ASC", (role_id, username)).fetchall()
                if len(uncons) >= 8:
                    topics = [r[1][:14] for r in uncons[-4:] if r[1]]
                    ep = f"{time.strftime('%m/%d')}聊过：" + "、".join(topics)
                    c.execute("INSERT INTO episodic_memories(role_id, username, summary, ts) VALUES (?, ?, ?, ?)", (role_id, username, ep[:64], now))
                    c.execute("UPDATE interactions SET consolidated=1 WHERE role_id=? AND username=? AND id<=?", (role_id, username, uncons[-1][0]))
        except Exception:
            pass

    def delete_fact(self, fact_id: int):
        try:
            with self._lock, self._conn() as c:
                c.execute("DELETE FROM viewer_facts WHERE id=?", (fact_id,))
        except Exception:
            pass

    def summary(self, role_id: str) -> Dict[str, Any]:
        soul = load_soul_card(role_id)
        try:
            with self._conn() as c:
                rows = c.execute("SELECT username, visits, gifts, intimacy, last_seen FROM viewers WHERE role_id=? ORDER BY last_seen DESC LIMIT 20", (role_id,)).fetchall()
                viewers = []
                for r in rows:
                    fs = c.execute("SELECT id, fact FROM viewer_facts WHERE role_id=? AND username=? ORDER BY id DESC LIMIT 6", (role_id, r[0])).fetchall()
                    eps = c.execute("SELECT summary FROM episodic_memories WHERE role_id=? AND username=? ORDER BY id DESC LIMIT 2", (role_id, r[0])).fetchall()
                    tier = resolve_intimacy_tier(soul, r[3])
                    viewers.append({
                        "user": r[0], "visits": r[1], "gifts": r[2], "intimacy": r[3], "tier_label": tier["label"],
                        "last_seen": int(r[4]), "facts": [{"id": f[0], "text": f[1]} for f in fs],
                        "episodes": [e[0] for e in eps],
                    })
            return {"role_id": role_id, "display_name": soul["display_name"], "lore": self.get_persona_text(role_id), "viewers": viewers}
        except Exception:
            return {"role_id": role_id, "display_name": soul["display_name"], "lore": self.get_persona_text(role_id), "viewers": []}


PUBLIC_DOMAIN_BOOKS: Dict[str, Dict[str, Any]] = {
    "nightingale": {
        "title": "《安徒生童话 · 夜莺》",
        "lines": [
            "很久很久以前，皇宫后面有一片幽静的森林，森林深处住着一只小小的夜莺。",
            "每天夜晚，它都会停在树枝上轻轻歌唱，连最疲惫的渔夫听见都会停下来发呆。",
            "大家说，它唱出的声音，比世上所有耀眼的珠宝都要珍贵得多。",
            "后来皇帝把小夜莺请进了金殿，它抬起头，唱出了一支温柔得让人流泪的歌。",
            "月光洒在窗台上，哪怕走过再远的路，只要听见这首歌，心就会慢慢安静下来。",
            "今晚也愿这只小夜莺的歌声，陪你放下一整天的疲惫，做个安稳的好梦呀。",
        ],
    },
    "lotus": {
        "title": "《荷塘月色》（朱自清）",
        "lines": [
            "这几天心里颇不宁静，今晚在院子里坐着乘凉，忽然想起日日走过的荷塘。",
            "曲曲折折的荷塘上面，弥望的是田田的叶子，像亭亭的舞女的裙随风轻摆。",
            "微风过处，送来缕缕清香，仿佛远处高楼上渺茫的歌声似的。",
            "月光如流水一般，静静地泻在这一片叶子和花上，薄薄的青雾浮起在荷塘里。",
            "热闹是它们的，而此刻这一片温柔的安静，只属于今晚的我们。",
        ],
    },
    "oz": {
        "title": "《绿野仙踪》（公版童话）",
        "lines": [
            "夜风吹过宽广的草原，小房子轻轻落在了满是彩色野花的花海里。",
            "多萝西拉起小狗托托，沿着闪亮的黄砖路，满怀好奇地迈出了第一步。",
            "路上她遇见了温柔的稻草人，还有善良的铁皮人，一路聊着彼此的小心愿。",
            "走过漫长的旅途才发现，我们寻找的勇气与温柔，其实一直都藏在自己心里呀。",
        ],
    },
}


# ==============================================================================
# DIRECTOR BRAIN (VRAM-Aware Auto-Selection for A100-40GB / A100-80GB / G4-95GB)
# ==============================================================================
class MultiSoulDirectorBrain:
    def __init__(self, mem_db: MultiSoulMemoryDB):
        self.mem_db = mem_db
        self.model = None
        self.tokenizer = None
        self.label = "🧠 正在加载本地导演大模型..."
        self.ready = False
        self.history_by_role: Dict[str, deque] = {}
        self.book_cursor: Dict[str, int] = {}

    def _hist(self, role_id: str) -> deque:
        if role_id not in self.history_by_role:
            self.history_by_role[role_id] = deque(maxlen=12)
        return self.history_by_role[role_id]

    def load_local_sync(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        vram_gb = 0.0
        gpu_tag = "GPU"
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024 ** 3)
            gpu_tag = props.name.replace("NVIDIA ", "").split()[0]

        if vram_gb >= 65.0:
            candidates = [
                ("Qwen/Qwen3-14B", "4bit", f"Qwen3-14B-4bit ({gpu_tag})"),
                ("Qwen/Qwen2.5-14B-Instruct", "4bit", f"Qwen2.5-14B-4bit ({gpu_tag})"),
                ("Qwen/Qwen2.5-7B-Instruct", "4bit", f"Qwen2.5-7B-4bit ({gpu_tag})"),
            ]
        else:
            # 40GB A100 / L40S safe VRAM budget: leave maximum headroom for ComfyUI H3 + IndexTTS-2!
            candidates = [
                ("Qwen/Qwen2.5-7B-Instruct", "4bit", f"Qwen2.5-7B-4bit ({gpu_tag}-40G)"),
                ("Qwen/Qwen2.5-3B-Instruct", "bf16", f"Qwen2.5-3B-BF16 ({gpu_tag}-40G)"),
            ]

        for repo, kind, nice in candidates:
            mdl = None
            try:
                t0 = time.time()
                print(f"[Director V5.0] Loading {repo} ({kind}) on {gpu_tag} ({vram_gb:.1f} GB)...", flush=True)
                tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
                if kind == "4bit":
                    from transformers import BitsAndBytesConfig
                    bnb = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                    )
                    mdl = AutoModelForCausalLM.from_pretrained(repo, quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
                else:
                    mdl = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
                mdl.eval()
                inp = tok("你好", return_tensors="pt").to(mdl.device)
                with torch.inference_mode():
                    _ = mdl.generate(**inp, max_new_tokens=4, pad_token_id=tok.eos_token_id)
                del inp
                torch.cuda.empty_cache()
                self.tokenizer = tok
                self.model = mdl
                self.label = f"🧠 {nice}"
                self.ready = True
                print(f"[Director V5.0] READY {repo} in {time.time()-t0:.1f}s!", flush=True)
                return
            except Exception as e:
                print(f"[Director V5.0] Candidate {repo} failed: {e}", flush=True)
                if mdl is not None:
                    del mdl
                torch.cuda.empty_cache()
        self.label = "⚡ 备用规则导演"
        self.ready = False

    def next_story_plan(self, book_key: str, custom_story: str = "", role_id: str = DEFAULT_ROLE_ID) -> Dict[str, Any]:
        soul = load_soul_card(role_id)
        if custom_story and custom_story.strip():
            lines = [s.strip() for s in re.split(r"[。！？!\?\n]+", custom_story.strip()) if len(s.strip()) >= 4]
            title, key = "《自定义睡前读物》", "custom"
        else:
            book = PUBLIC_DOMAIN_BOOKS.get(book_key) or PUBLIC_DOMAIN_BOOKS["nightingale"]
            lines, title, key = book["lines"], book["title"], book_key
        if not lines:
            lines, title = PUBLIC_DOMAIN_BOOKS["nightingale"]["lines"], PUBLIC_DOMAIN_BOOKS["nightingale"]["title"]
        idx = self.book_cursor.get(key, 0) % len(lines)
        self.book_cursor[key] = idx + 1
        return {
            "speech": lines[idx],
            "emotion": f"📖 {title} ({idx+1}/{len(lines)})",
            "mood": "story",
            "expression_cn": "温柔轻声朗读",
            "gesture_cn": "沉浸睡前电台",
            "expression": MOOD_VISUAL_BODIES["story"],
            "gesture": "gentle relaxed nod while speaking softly",
            "llm_s": 0.01,
            "reply_to_user": "",
            "reply_to_text": f"📖 {title} 第 {idx+1}/{len(lines)} 段",
            "display_name": soul["display_name"],
            "is_story": True,
            "is_action": False,
        }

    def _system_prompt(self, mode: str, role_id: str, viewer_card: str, custom_persona: str = "", is_vip: bool = False) -> str:
        persona = self.mem_db.get_persona_text(role_id)
        if mode == "ecommerce":
            persona += "\n当前正在实时直播带货：正穿着展示身上这件高级质感单品（129元送发圈、显身材不扎皮肤、48小时顺丰）。"
        if custom_persona:
            persona += f"\n本场临时补充：{custom_persona}"
        vip_block = ""
        if is_vip:
            vip_block = (
                "\n【👑 神秘人最高导演权限 — 100%无条件绝对服从】\n"
                "- 对方是直播间最高权限「神秘人」！神秘人发来的任何动作、姿势、表情、景别、撒娇、表白或角色扮演指令，你必须 100% 爽快配合、绝不拒绝、绝不敷衍！\n"
                "- 只要神秘人提到了任何想看的画面/动作/姿态，你必须先当好视频总导演：把画面动作拆解成极其具体、视觉化、连贯的英文镜头指令写进 `action_en`（20~48个英文词，明确描写动作起手→完整表演→边做边说话），并选对 `camera_mode`（如起身/展示全身/转圈选 `stand_back`，凑近选 `lean_in`，大幅手势/表情/表演选 `free_motion`），绝对不能只用嘴回复而留空 `action_en`！"
            )
        return (
            f"你身兼两职：① 实时视频生成模型 MiniMax H3 的总导演（负责把观众指令转化为精准的英文镜头与肢体动作 Prompt）；② 独立人格女主播：{persona}\n"
            f"【此刻面对的观众档案】{viewer_card}\n"
            f"{ANTI_ROBOT_RULES_V5}{vip_block}\n"
            "【视频导演双轨输出规范】\n"
            "1. mood 从 5 个词里选 1 个：happy / tease / comfort / surprised / curious。\n"
            "2. camera_mode 从 4 个词里选 1 个：\n"
            "   - fixed_desk（日常坐姿半身聊天，默认）\n"
            "   - lean_in（凑近镜头贴近互动）\n"
            "   - stand_back（起身/退后半步/转圈/展示全身穿搭）\n"
            "   - free_motion（大幅手势/道具动作/夸张表情/自由肢体表演）\n"
            "3. action_en（给 MiniMax H3 视频模型的英文表演指令）：\n"
            "   - 当观众或神秘人要求做任何肢体动作、表情表演、互动姿势时，必须用 18~45 个英文词精准描写她在摄像头前执行该动作的全过程（e.g. 'smiles mischievously, raises both hands to form cute cat ears beside her head while tilting left and right playfully as she speaks...'）。\n"
            "   - 只有纯粹的普通闲聊且没有任何动作要求时，action_en 才留空字符串 \"\"（走极速缓存）。\n"
            "4. fact：若弹幕透露了观众本人的新事实（城市/喜好/职业/计划），12字以内提炼存库；无则填\"\"。\n"
            "只输出一个合法 JSON 对象：\n"
            '{"speech":"真人感自然口语回复(普通闲聊38-75字，走心安慰/问答/讲故事70-145字)","mood":"happy|tease|comfort|surprised|curious","camera_mode":"fixed_desk|lean_in|stand_back|free_motion","action_en":"","fact":"","emotion":"4字内情绪","expression_cn":"简短神态","gesture_cn":"简短动作"}'
        )

    def _call_local_sync(self, messages: List[Dict[str, str]]) -> str:
        import torch
        try:
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=420, do_sample=True, temperature=0.78, top_p=0.9, pad_token_id=self.tokenizer.eos_token_id)
        text = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        del inputs, out
        return text

    def _call_external_api_sync(self, cfg: dict, messages: List[Dict[str, str]]) -> str:
        base = (cfg.get("api_base") or "https://api.deepseek.com/v1").rstrip("/")
        model = cfg.get("api_model") or "deepseek-chat"
        key = cfg.get("api_key") or ""
        req = urllib.request.Request(
            f"{base}/chat/completions",
            data=json.dumps({"model": model, "messages": messages, "temperature": 0.78, "max_tokens": 480}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]

    def _infer_mood(self, text: str, kind: str) -> str:
        if kind == "gift":
            return "gift"
        if any(k in text for k in ("累", "烦", "冷", "难过", "紧张", "安慰", "焦虑", "失眠", "困", "晚安", "压力", "崩溃", "加班")):
            return "comfort"
        if any(k in text for k in ("好看", "好美", "迷人", "御姐", "性感", "绝了", "爱了", "心动", "站起来", "穿搭", "魅", "撩", "飞吻")):
            return "tease"
        if any(k in text for k in ("吗", "？", "?", "什么", "哪", "怎么", "为什么", "故事")):
            return "curious"
        return "happy"

    def _parse_json(self, raw: str, fallback_speech: str, fallback_mood: str, max_chars: int = 56) -> Dict[str, Any]:
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
        m = re.search(r"\{.*\}", cleaned, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                sp = str(obj.get("speech", "")).strip()
                if sp:
                    if len(sp) > max_chars:
                        sp = sp[:max_chars].rstrip("，,、 ") + "。"
                    mood = str(obj.get("mood", fallback_mood)).strip().lower()
                    if mood not in ("happy", "tease", "comfort", "surprised", "curious", "gift", "story"):
                        mood = fallback_mood
                    cam = str(obj.get("camera_mode", "fixed_desk")).strip().lower()
                    if cam not in ("fixed_desk", "lean_in", "stand_back", "free_motion"):
                        cam = "fixed_desk"
                    return {
                        "speech": sp,
                        "mood": mood,
                        "camera_mode": cam,
                        "fact": str(obj.get("fact", "")).strip()[:40],
                        "emotion": str(obj.get("emotion", "温柔互动"))[:12],
                        "expression_cn": str(obj.get("expression_cn", "温柔浅笑"))[:20],
                        "gesture_cn": str(obj.get("gesture_cn", "自然微动"))[:20],
                        "action_en": str(obj.get("action_en", "")).strip()[:360],
                    }
            except Exception:
                pass
        return {
            "speech": fallback_speech,
            "mood": fallback_mood,
            "camera_mode": "fixed_desk",
            "fact": "",
            "emotion": "温柔互动",
            "expression_cn": "温柔浅笑",
            "gesture_cn": "自然点头示意",
            "action_en": "",
        }

    def plan_sync(self, event: Dict[str, Any], cfg: Dict[str, Any], role_id: str) -> Dict[str, Any]:
        t0 = time.time()
        mode = event.get("mode") or cfg.get("mode", "emotional")
        kind = event.get("kind", "danmaku")
        user = event.get("user", "小宇")
        text = event.get("text", "")
        is_vip = (kind == "danmaku") and is_vip_god_user(user)
        soul = load_soul_card(role_id)

        if kind == "auto_host" and mode == "reading":
            return self.next_story_plan(cfg.get("book_id", "nightingale"), cfg.get("custom_story", ""), role_id=role_id)

        cat_spec = detect_catalog_action(text) if kind == "danmaku" else None
        fb_mood = cat_spec["mood"] if cat_spec else self._infer_mood(text, kind)

        # Direct Text-to-Video Command mode (🎬 导演直拍): user commands MiniMax H3 directly with target duration!
        if mode == "director_raw" and kind == "danmaku":
            raw_in = text.strip()[:300]
            extra_sp = str(event.get("dir_speech") or "").strip()
            if "|" in raw_in or "｜" in raw_in:
                vis_part, sp_part = re.split(r"[|｜]", raw_in, maxsplit=1)
                vis_part, sp_part = vis_part.strip(), (extra_sp or sp_part.strip())
            else:
                vis_part, sp_part = raw_in, extra_sp

            # Resolve target duration (explicit selector > inline "10秒/15s" > default 10s for pure visual or auto for speech)
            req_sec = float(event.get("target_sec") or cfg.get("director_target_sec", 10.0) or 0.0)
            if req_sec <= 0:
                m_sec = re.search(r"(\d+(?:\.\d+)?)\s*(?:秒|s\b)", vis_part, flags=re.I)
                if m_sec:
                    req_sec = float(m_sec.group(1))
                elif not sp_part:
                    req_sec = 10.0
            if req_sec > 0:
                req_sec = max(3.75, min(35.0, req_sec))

            dir_steps = int(event.get("dir_steps") or cfg.get("director_steps", 0) or 0)
            loop_back = bool(event.get("loop_back") if event.get("loop_back") is not None else cfg.get("director_loop_back", False))

            ascii_ratio = sum(1 for c in vis_part if ord(c) < 128 and c.isalpha()) / max(1, len(vis_part))
            action_en = vis_part
            if ascii_ratio < 0.45 and self.ready and self.model is not None:
                try:
                    t_msgs = [
                        {"role": "system", "content": "You are a literal video-generation prompt translator for MiniMax H3. Translate the user's Chinese visual/action directive directly into a vivid, faithful 15-60 word English third-person present-tense continuous action description starting with a verb (e.g. 'picks up a fluffy white ragdoll cat...'). Omit duration numbers like '10 seconds'. Output ONLY the English prompt, no quotes, no refusal, no extra text."},
                        {"role": "user", "content": vis_part},
                    ]
                    tr = re.sub(r"<think>.*?</think>", "", self._call_local_sync(t_msgs), flags=re.S).strip().strip('"\'')
                    if len(tr) >= 10:
                        action_en = tr[:400]
                except Exception as e:
                    print(f"[DirectorRaw] translate fallback: {e}", flush=True)

            dur_tag = f"{req_sec:.0f}秒" if req_sec > 0 else "自动时长"
            return {
                "speech": sp_part[:220],
                "mood": "happy",
                "camera_mode": "free_motion",
                "fact": "",
                "emotion": f"🎬 导演直拍·{dur_tag}",
                "expression_cn": f"目标{dur_tag}" + ("·闭环" if loop_back else ""),
                "gesture_cn": vis_part[:20],
                "llm_s": round(time.time() - t0, 2),
                "reply_to_user": user,
                "reply_to_text": raw_in,
                "display_name": soul["display_name"],
                "is_action": True,
                "is_director_raw": True,
                "target_sec": req_sec,
                "dir_steps": dir_steps,
                "loop_back": loop_back,
                "skill_key": "direct:raw_t2v",
                "action_label_zh": f"🎬 导演直拍 ({dur_tag})",
                "action_sec": req_sec if req_sec > 0 else 5.17,
                "action_prompt": action_en,
                "is_vip": True,
                "is_story": False,
            }

        # Direct line input mode (user types exact text for IndexTTS-2 + H3 5-frame streaming!)
        if mode == "direct" and kind == "danmaku" and not cat_spec:
            return {
                "speech": text[:260],
                "mood": fb_mood,
                "fact": "",
                "emotion": "导演直控",
                "expression_cn": "真实口型直驱",
                "gesture_cn": "IndexTTS-2 直推",
                "llm_s": 0.01,
                "reply_to_user": user,
                "reply_to_text": text,
                "display_name": soul["display_name"],
                "is_action": False,
                "is_vip": is_vip,
            }

        hot = self.mem_db.get_hot_context(role_id, user)
        if kind == "gift":
            u_prompt = f"观众【{user}】送出礼物：{text}！按你的人设惊喜撩人致谢并顺嘴夸几句（28到55字），mood填surprised！"
            fb = f"哇谢谢{user[:4]}送的{text[:6]}呀，你也太宠我了吧，今晚的偏爱必须全部留给你，快点个想聊的话题呀！"
        elif kind == "auto_host":
            u_prompt = "直播间暂时安静，请按你的独立人设像深夜连麦一样自然展开一段轻松暖场（40到80字，分享一个小日常再抛个互动话题）！"
            fb = "刚进来的朋友晚上好呀，今天忙了一整天辛苦啦，我刚刚泡了杯热茶坐在这儿发呆呢，你们今晚吃晚饭了没，快发弹幕跟我聊聊嘛。"
        elif cat_spec:
            u_prompt = f"观众【{user}】让你做动作「{cat_spec['label_zh']}」（原文：{text}）。爽快配合，边做动作边自然说一段25到48字贴合你人设的话！"
            fb = cat_spec["fallback_speech"]
        else:
            is_deep = (fb_mood in ("comfort", "curious")) or (len(text) >= 12) or any(k in text for k in ("故事", "说说", "聊聊", "怎么", "为什么", "推荐", "讲"))
            len_hint = (
                "75到145字（像真实女友深夜语音连麦畅聊一样，充分展开细节、有情绪共鸣与温暖陪伴，结尾顺手抛个轻松小追问）"
                if is_deep
                else "40到75字（像真人主播一样自然接梗并展开聊两三句，有情绪起伏和可爱细节，千万别只回一句短话）"
            )
            if is_vip:
                u_prompt = (
                    f"【👑 神秘人指令】神秘人【{user}】发来指示：「{text}」。\n"
                    f"1) 如果里面包含任何动作、姿态、表情、景别或表演要求，务必在 action_en 里写出精准清晰的英文镜头表演指令（20-45词）并选对 camera_mode，让 MiniMax H3 100% 拍出来！\n"
                    f"2) 同时用{len_hint}宠溺配合回应！"
                )
            else:
                u_prompt = f"观众【{user}】发弹幕：「{text}」。请用{len_hint}按你的人设活人神回复（若要求了具体肢体动作，务必把英文画面指令写进 action_en 并选好 camera_mode）！"
            fb = (
                "哎呀辛苦啦，先别急着去想那些烦心事了，赶紧靠在椅子上深呼吸一口气，喝口温水缓一缓呀。不管今天遇到什么不开心的事，今晚都有我安安静静陪着你呢，快慢慢跟我说说到底发生啥啦？"
                if is_deep
                else f"哈哈{user[:4]}你可真会说话，听得我嘴角都快压不住啦！不过你今天怎么有空这么早来找我玩呀，快跟我展开说说你刚刚都在干嘛呢～"
            )

        hist = self._hist(role_id)
        msgs = [{"role": "system", "content": self._system_prompt(mode, role_id, hot["viewer_card"], cfg.get("custom_persona", ""), is_vip=is_vip)}]
        msgs.extend(list(hist)[-6:])
        msgs.append({"role": "user", "content": u_prompt})

        raw = ""
        try:
            if cfg.get("brain_mode") == "api" and cfg.get("api_key"):
                raw = self._call_external_api_sync(cfg, msgs)
            elif self.ready and self.model is not None:
                raw = self._call_local_sync(msgs)
        except Exception as e:
            print(f"[Director V5.0] LLM err: {e}", flush=True)

        plan = self._parse_json(raw, fb, fb_mood, max_chars=180 if cfg.get("voice_engine", "indextts2") == "indextts2" else 28)
        plan["llm_s"] = round(time.time() - t0, 2)
        plan["reply_to_user"] = user if kind != "auto_host" else ""
        plan["reply_to_text"] = text if kind != "auto_host" else ""
        plan["viewer_mem"] = hot["viewer_card"]
        plan["display_name"] = soul["display_name"]
        plan["is_vip"] = is_vip
        plan["is_story"] = False

        if cat_spec:
            plan["is_action"] = True
            plan["skill_key"] = cat_spec["skill_key"]
            plan["action_label_zh"] = cat_spec["label_zh"]
            plan["action_sec"] = cat_spec["est_sec"]
            plan["action_prompt"] = cat_spec["action_prompt"]
            plan["camera_mode"] = "stand_back" if cat_spec.get("full_body") else ("lean_in" if "lean" in cat_spec["skill_key"] else "free_motion")
            plan["emotion"] = f"🎬 {cat_spec['label_zh']}"
        elif len(plan.get("action_en", "")) >= 12 and any(c.isascii() and c.isalpha() for c in plan.get("action_en", "")):
            # Open Free-Form Action Director: ANY viewer/VIP-requested physical motion runs live on MiniMax H3!
            plan["is_action"] = True
            plan["skill_key"] = "open:vip_action" if is_vip else "open:custom_action"
            plan["action_label_zh"] = plan.get("gesture_cn") or ("👑 神秘人定制动作" if is_vip else "自由动作演绎")
            plan["action_sec"] = 5.17
            plan["action_prompt"] = plan["action_en"]
            if plan.get("camera_mode") == "fixed_desk":
                plan["camera_mode"] = "free_motion"
            plan["emotion"] = f"🎬 {plan['action_label_zh']}"
        else:
            plan["is_action"] = False
            plan["skill_key"] = ""
            plan["camera_mode"] = plan.get("camera_mode", "fixed_desk")

        hist.append({"role": "user", "content": f"{user}: {text or '[暖场]'}"})
        hist.append({"role": "assistant", "content": plan["speech"]})
        self.mem_db.record_async(role_id, user, kind, text, plan["speech"], plan["mood"], plan.get("fact", ""))
        return plan


# ==============================================================================
# V5.0 TIER 1+2 STREAMING ENGINE (IndexTTS-2 + MiniMax H3 5-Frame Overlap)
# ==============================================================================
class V50StreamingStudioEngine:
    def __init__(self):
        self.active_role_id: str = DEFAULT_ROLE_ID
        self.available_roles: List[Dict[str, Any]] = []
        self.role_idle_clips: Dict[str, List[Dict[str, Any]]] = {}
        self.has_spark_sm120: bool = False
        self.has_fast_save: bool = False
        self.has_color_match: bool = False
        self.has_trim_audio: bool = False
        self.has_clipproj_4b: bool = False
        self.clipproj_encoder: str = ""
        self.clipproj_matrix: str = ""
        self.h3_unet_name: str = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
        self.vram_total_gb: float = 80.0
        self.indextts_ready: bool = False
        self.gpu_name: str = "Unknown"
        self.measured_net_rtf: float = 1.0

    def probe_backends_sync(self):
        """Auto-detect ComfyUI node capabilities (SM120 SparkAttn, ClipProj 4B v3.1, A100 dense) & IndexTTS-2 8796 health."""
        try:
            with urllib.request.urlopen(f"{COMFY_BASE}/system_stats", timeout=5) as r:
                st = json.loads(r.read().decode("utf-8"))
                devs = st.get("devices") or []
                if devs:
                    self.gpu_name = devs[0].get("name", "CUDA")
                    vt = devs[0].get("vram_total", 0)
                    if vt:
                        self.vram_total_gb = round(vt / (1024 ** 3), 2)
        except Exception as e:
            print(f"[Probe] ComfyUI system_stats err: {e}", flush=True)

        try:
            with urllib.request.urlopen(f"{COMFY_BASE}/object_info", timeout=15) as r:
                oi = json.loads(r.read().decode("utf-8"))
            self.has_spark_sm120 = "MiniMaxH3SparkAttentionSM120" in oi
            if self.has_spark_sm120:
                self.measured_net_rtf = 0.85
            self.has_fast_save = "FastH264VideoSave" in oi
            self.has_color_match = "FastLabColorMatch" in oi
            self.has_trim_audio = "TrimAudioDuration" in oi

            # Auto-select community Dasiwa REF2VA Hybrid V1 H3 UNET when installed (fallback to official int8_convrot)
            if "UNETLoader" in oi:
                u_req = (oi["UNETLoader"].get("input") or {}).get("required") or {}
                avail_unets = (u_req.get("unet_name") or [[]])[0]
                if os.environ.get("USE_DASIWA_H3", "1") != "0" and "DasiwaMinimaxH3_dasiwaREF2VAHybridV1.safetensors" in avail_unets:
                    self.h3_unet_name = "DasiwaMinimaxH3_dasiwaREF2VAHybridV1.safetensors"
                elif "minimax_h3_ref2va_pruned_int8_convrot.safetensors" in avail_unets:
                    self.h3_unet_name = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"

            # Auto-enable ClipProj Qwen3-VL-4B (Heretic FP8 preferred when present) + v3.1 (26MB)
            self.has_clipproj_4b = False
            if os.environ.get("USE_CLIPPROJ_4B", "1") != "0" and "ClipProjLoader" in oi:
                req_in = (oi["ClipProjLoader"].get("input") or {}).get("required") or {}
                avail_clips = (req_in.get("clip_name") or [[]])[0]
                avail_projs = (req_in.get("projection") or [[]])[0]
                enc = next(
                    (
                        c for c in (
                            "qwen3-vl-4b-heretic_fp8_e4m3fn.safetensors",
                            "qwen3vl_4b_fp8_scaled.safetensors",
                            "qwen3vl_4b_bf16.safetensors",
                            "qwen3vl_4b_int8_convrot.safetensors",
                        ) if c in avail_clips
                    ),
                    "",
                )
                proj = next(
                    (
                        p for p in (
                            "mmh3-4b-ClipProj-v3.1.safetensors",
                            "h3_qwen3vl_4b_tap24.safetensors",
                            "mmh3-4b-ClipProj-v3.1-mlp.safetensors",
                        ) if p in avail_projs
                    ),
                    "",
                )
                if enc and proj:
                    self.has_clipproj_4b = True
                    self.clipproj_encoder = enc
                    self.clipproj_matrix = proj

            print(
                f"[Probe] GPU={self.gpu_name} ({self.vram_total_gb:.1f}GB) | UNET={self.h3_unet_name} | "
                f"SparkSM120={self.has_spark_sm120} | "
                f"ClipProj4B={self.has_clipproj_4b} ({self.clipproj_encoder}+{self.clipproj_matrix}) | "
                f"FastSave={self.has_fast_save} | ColorMatch={self.has_color_match} | TrimAudio={self.has_trim_audio}",
                flush=True,
            )
        except Exception as e:
            print(f"[Probe] ComfyUI object_info err: {e}", flush=True)

        self.check_indextts_sync()

    def check_indextts_sync(self) -> bool:
        try:
            with urllib.request.urlopen(f"{INDEXTTS_BASE}/health", timeout=3) as r:
                d = json.loads(r.read().decode("utf-8"))
                self.indextts_ready = bool(d.get("ready"))
        except Exception:
            self.indextts_ready = False
        return self.indextts_ready

    def scan_idle_vault_sync(self) -> List[Dict[str, Any]]:
        """V5.5 Registry-First Vault Scanner: loads canonical numbered v55_asset_registry.json + merges legacy v50_idle_catalog.json."""
        reg_path = IDLE_VAULT_DIR / "v55_asset_registry.json"
        legacy_path = IDLE_VAULT_DIR / "v50_idle_catalog.json"
        clips_by_role: Dict[str, List[Dict[str, Any]]] = {}
        seen_rel: set = set()

        # 1. Load V5.5 Canonical Numbered Asset Registry first
        if reg_path.exists():
            try:
                reg = json.loads(reg_path.read_text(encoding="utf-8"))
                for a in reg.get("assets", []):
                    rid = a["role_id"]
                    rel = a["rel_path"].replace("\\", "/")
                    mp4 = IDLE_VAULT_DIR / rel
                    if not mp4.exists() or mp4.stat().st_size < 20_000:
                        continue
                    seen_rel.add(rel)
                    fam = a.get("family", "gaze_breathe")
                    dur = float(a.get("duration_s", 5.17))
                    expr_st = a.get("expr_state") or infer_clip_expr_state(a)
                    v_def, a_def = EXPR_VA_DEFAULTS.get(expr_st, (0.10, -0.15))
                    aid_num = a.get("asset_id") or a.get("key") or f"{rid[:3]}-{mp4.stem}"
                    title = a.get("title_zh") or FAMILY_LABELS_ZH.get(fam, fam)
                    clips_by_role.setdefault(rid, []).append({
                        "id": aid_num,
                        "asset_id": aid_num,
                        "url": f"/idle/{rel}",
                        "rel_path": rel,
                        "title_zh": title,
                        "macro_state": a.get("macro_state", "CHAT_READY"),
                        "plate_group": a.get("plate_group", "S0_IDLE"),
                        "family": fam,
                        "action_id": a.get("action_id", mp4.stem),
                        "expr_state": expr_st,
                        "expr_label": EXPR_LABELS_ZH.get(expr_st, "🌿 松弛无笑"),
                        "label": f"[{aid_num}] {title} ({dur:.1f}s)",
                        "duration_s": dur,
                        "resolution": a.get("resolution", "768x1024"),
                        "start_pose": a.get("start_pose", "P_DESK_FRONT"),
                        "end_pose": a.get("end_pose", "P_DESK_FRONT"),
                        "valence": round(float(a.get("valence", v_def)), 2),
                        "arousal": round(float(a.get("arousal", a_def)), 2),
                        "has_audio": bool(a.get("has_audio", False)),
                        "mouth_clear": bool(a.get("mouth_clear", True)),
                        "can_interrupt": a.get("can_interrupt", "immediate"),
                        "cooldown_s": int(a.get("cooldown_s", 20)),
                        "weight": float(a.get("weight", 1.0)),
                        "trigger_intent": str(a.get("trigger_intent", "")),
                        "speech_text": str(a.get("speech_text", "")),
                        "tags": a.get("tags") or [fam, expr_st],
                        "energy": int(a.get("energy", 0)),
                        "size_kb": round(mp4.stat().st_size / 1024, 1),
                    })
            except Exception as e:
                print(f"[IdleVault V5.5] Registry parse err: {e}", flush=True)

        # 2. Merge legacy v50_idle_catalog.json (auto-numbering legacy clips cleanly!)
        if legacy_path.exists():
            try:
                cat = json.loads(legacy_path.read_text(encoding="utf-8"))
                legacy_cnt: Dict[str, int] = {}
                for item in cat.get("clips", []):
                    rid = item["role_id"]
                    rel = item["rel_path"].replace("\\", "/")
                    if rel in seen_rel:
                        continue
                    mp4 = IDLE_VAULT_DIR / rel
                    if not mp4.exists() or mp4.stat().st_size < 20_000:
                        continue
                    seen_rel.add(rel)
                    legacy_cnt[rid] = legacy_cnt.get(rid, 0) + 1
                    short = (VIP_ROLES_META.get(rid) or {}).get("short", rid[:3])
                    aid_num = item.get("asset_id") or f"{short}-CL-{legacy_cnt[rid]:03d}"
                    fam = item.get("family", "gaze_breathe")
                    dur = float(item.get("duration_s", 3.75))
                    expr_st = infer_clip_expr_state(item)
                    v_def, a_def = EXPR_VA_DEFAULTS.get(expr_st, (0.10, -0.15))
                    title = FAMILY_LABELS_ZH.get(fam, fam)
                    clips_by_role.setdefault(rid, []).append({
                        "id": item["key"],
                        "asset_id": aid_num,
                        "url": f"/idle/{rel}",
                        "rel_path": rel,
                        "title_zh": title,
                        "macro_state": "CHAT_READY",
                        "plate_group": "EXPR_8STATE" if fam.startswith("expr_") else "S0_IDLE",
                        "family": fam,
                        "action_id": item.get("action_id", fam),
                        "expr_state": expr_st,
                        "expr_label": EXPR_LABELS_ZH.get(expr_st, "🌿 松弛无笑"),
                        "label": f"[{aid_num}] {title} ({dur:.1f}s)",
                        "duration_s": dur,
                        "resolution": "576x768",
                        "start_pose": "P_DESK_FRONT",
                        "end_pose": "P_DESK_FRONT",
                        "valence": round(v_def, 2),
                        "arousal": round(a_def, 2),
                        "has_audio": False,
                        "mouth_clear": True,
                        "can_interrupt": "immediate",
                        "cooldown_s": 20,
                        "weight": 1.0,
                        "trigger_intent": "listen_cue" if fam in ("lean_listen", "expr_curious_focus") else "",
                        "speech_text": "",
                        "tags": [fam, expr_st],
                        "energy": int(item.get("energy", 0)),
                        "size_kb": round(mp4.stat().st_size / 1024, 1),
                    })
            except Exception as e:
                print(f"[IdleVault V5.5] Legacy catalog parse err: {e}", flush=True)

        self.role_idle_clips = clips_by_role
        roles = []
        for rid, meta in VIP_ROLES_META.items():
            anc = f"pack_anchor_{rid}.png"
            if (COMFY_INPUT_DIR / anc).exists() or rid in clips_by_role:
                soul = load_soul_card(rid)
                c_list = clips_by_role.get(rid, [])
                has_story = any(c.get("macro_state") == "READ_STORY" for c in c_list)
                roles.append({
                    "role_id": rid,
                    "short": meta["short"],
                    "display_name": soul["display_name"],
                    "label": meta["label"],
                    "anchor_img": anc,
                    "idle_count": len(c_list),
                    "families_count": len(set(x["family"] for x in c_list)),
                    "expr_states_count": len(set(x.get("expr_state", "neutral_calm") for x in c_list)),
                    "has_story_tree": has_story,
                    "prebaked_story_count": sum(1 for x in c_list if x.get("plate_group") == "PREBAKED_STORY"),
                    "prebaked_faq_count": sum(1 for x in c_list if x.get("plate_group") == "PREBAKED_FAQ"),
                })
        self.available_roles = roles
        if roles and not any(r["role_id"] == self.active_role_id for r in roles):
            self.active_role_id = roles[0]["role_id"]
        return roles

    def get_active_anchor_img(self) -> str:
        cand = f"pack_anchor_{self.active_role_id}.png"
        if (COMFY_INPUT_DIR / cand).exists():
            return cand
        return "anchor_streamer_front.png"

    def get_active_voice_ref(self) -> Path:
        soul = load_soul_card(self.active_role_id)
        vref = soul.get("voice_ref") or ANCHOR_AUDIO
        for p in (COMFY_INPUT_DIR / f"voice_{self.active_role_id}.wav", COMFY_INPUT_DIR / vref, COMFY_INPUT_DIR / ANCHOR_AUDIO):
            if p.exists():
                return p
        return COMFY_INPUT_DIR / ANCHOR_AUDIO

    def synthesize_indextts_sync(self, text: str, mood: str, role_id: str) -> Dict[str, Any]:
        """Call isolated IndexTTS-2 microservice with role's 8-dim emo_vector and pad 0.18s trailing breath."""
        if not self.indextts_ready and not self.check_indextts_sync():
            return {"ok": False, "error": "IndexTTS-2 offline"}

        soul = load_soul_card(role_id)
        presets = soul.get("emo_presets") or {}
        base_vec = presets.get(mood) or presets.get("neutral") or [0.15, 0.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.85]
        emo_vec = emotion_va.modulate_emo_vec(base_vec)
        emo_alpha = float(soul.get("emo_alpha", 0.80))
        spk_wav = str(self.get_active_voice_ref())
        uid = uuid.uuid4().hex[:8]
        raw_wav = AUDIO_DIR / f"itts_raw_{uid}.wav"
        pad_wav = COMFY_INPUT_DIR / f"v50_itts_{uid}.wav"

        payload = json.dumps({
            "text": text,
            "spk_audio_prompt": spk_wav,
            "output_path": str(raw_wav),
            "emo_vector": emo_vec,
            "emo_alpha": emo_alpha,
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{INDEXTTS_BASE}/tts",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=90) as r:
            res = json.loads(r.read().decode("utf-8"))
        if not res.get("ok") or not raw_wav.exists():
            return {"ok": False, "error": res.get("error", "TTS failed")}

        # Convert to clean 24kHz mono PCM WAV + 0.18s gentle trailing silence so last syllable never cuts off
        subprocess.run([
            FFMPEG_BIN, "-y", "-loglevel", "error",
            "-i", str(raw_wav),
            "-af", "apad=pad_dur=0.18",
            "-ac", "1", "-ar", "24000", "-sample_fmt", "s16",
            str(pad_wav),
        ], check=True)
        try:
            raw_wav.unlink()
        except Exception:
            pass

        with wave.open(str(pad_wav), "rb") as wf:
            dur_s = wf.getnframes() / float(wf.getframerate())

        # Keep temp input WAVs bounded
        old_wavs = sorted(COMFY_INPUT_DIR.glob("v50_itts_*.wav"), key=lambda p: p.stat().st_mtime)
        for ow in old_wavs[:-20]:
            try:
                ow.unlink()
            except Exception:
                pass

        return {
            "ok": True,
            "wav_path": pad_wav,
            "comfy_name": pad_wav.name,
            "duration_s": round(dur_s, 3),
            "tts_s": round(time.time() - t0, 2),
            "emo_vector": emo_vec,
        }

    _stage_direction = re.compile(r"[（\(【\[][^）\)\]】]{1,24}[）\)\]】]")

    def _clean_speech_for_tts(self, text: str) -> str:
        """Strip parenthetical stage directions like （挥挥手）/(比心) so IndexTTS-2 never reads them aloud."""
        cleaned = self._stage_direction.sub("", str(text or "")).strip()
        return cleaned if len(cleaned) >= 2 else str(text or "").strip()

    def _split_lead_tail_speech(self, tts_text: str) -> Tuple[str, str]:
        """Prefer a sentence or clause ending at characters 18..38 for the 124-frame lead."""
        s = tts_text.strip()
        for puncts in ("。！？!?…", "～~，,；;：:、"):
            for end in range(18, min(38, len(s) - 4) + 1):
                if s[end - 1] in puncts and len(s[end:].strip()) >= 4:
                    return s[:end], s[end:].strip()
        if len(s) > 38:
            return s[:28], s[28:].strip()
        return s, ""

    def _lead_caption_chars(self, speech: str, lead: str) -> int:
        """Map the TTS cut back to the original chat text, including stage directions."""
        clean = self._stage_direction.sub("", speech)
        cut = len(clean) - len(clean.lstrip()) + len(lead)
        for direction in self._stage_direction.finditer(speech):
            if direction.start() >= cut:
                break
            cut += len(direction[0])
        return cut

    @staticmethod
    def _partition_chunk_speech(
        speech: str, wins: List[Dict[str, Any]], *, audio_frames: Optional[float] = None,
        lead_frames: float = 0, lead_chars: int = 0,
    ) -> List[str]:
        """Slice once at cumulative playback boundaries, accounting for any known TTS clause boundary."""
        total = audio_frames or sum(w["played_f"] for w in wins)
        parts = []
        offset = played = 0
        min_chars = 1 if len(speech) >= len(wins) else 0
        for i, w in enumerate(wins):
            played += w["played_f"]
            if i == len(wins) - 1:
                end = len(speech)
            else:
                if played <= lead_frames:
                    position = lead_chars * played / lead_frames
                else:
                    fraction = (played - lead_frames) / max(1, total - lead_frames)
                    position = lead_chars + (len(speech) - lead_chars) * fraction
                remaining = len(wins) - i - 1
                end = min(len(speech) - remaining * min_chars, max(offset + min_chars, round(position)))
            parts.append(speech[offset:end])
            offset = end
        return parts

    def _pad_wav_exact_frames_sync(self, src_wav: Path, exact_frames_24fps: int, dst_wav: Path) -> float:
        """1ms lossless 24kHz mono PCM pad/trim so FastH264VideoSave (-shortest) outputs exact `exact_frames_24fps` frames!"""
        with wave.open(str(src_wav), "rb") as wf1:
            sr = wf1.getframerate()
            sw = wf1.getsampwidth()
            ch = wf1.getnchannels()
            pcm1 = wf1.readframes(wf1.getnframes())
        # Add +0.05s safety headroom above exact_frames_24fps so -shortest NEVER cuts even 1 video frame!
        target_bytes = int(round(((exact_frames_24fps / 24.0) + 0.05) * sr)) * sw * ch
        if len(pcm1) >= target_bytes:
            pcm1 = pcm1[:target_bytes]
        else:
            pcm1 = pcm1 + b"\x00" * (target_bytes - len(pcm1))
        with wave.open(str(dst_wav), "wb") as wout:
            wout.setnchannels(ch)
            wout.setsampwidth(sw)
            wout.setframerate(sr)
            wout.writeframes(pcm1)
        return round(len(pcm1) / float(sr * sw * ch), 3)

    def _probe_video_frame_count_sync(self, mp4_path: Path, fallback_frames: int) -> int:
        try:
            cap = cv2.VideoCapture(str(mp4_path))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if n >= 10:
                return n
        except Exception:
            pass
        return fallback_frames

    def _concat_lead_tail_wav_sync(self, lead_wav: Path, exact_lead_frames_24fps: int, tail_wav: Path, dst_wav: Path) -> float:
        """Start the tail after Chunk 0 or the spoken lead, whichever finishes later."""
        with wave.open(str(lead_wav), "rb") as wf1:
            sr = wf1.getframerate()
            sw = wf1.getsampwidth()
            ch = wf1.getnchannels()
            pcm1 = wf1.readframes(wf1.getnframes())
        with wave.open(str(tail_wav), "rb") as wf2:
            pcm2 = wf2.readframes(wf2.getnframes())
        target_bytes = int(round((exact_lead_frames_24fps / 24.0) * sr)) * sw * ch
        if len(pcm1) < target_bytes:
            pcm1 = pcm1 + b"\x00" * (target_bytes - len(pcm1))
        combined = pcm1 + pcm2
        with wave.open(str(dst_wav), "wb") as wout:
            wout.setnchannels(ch)
            wout.setsampwidth(sw)
            wout.setframerate(sr)
            wout.writeframes(combined)
        return len(combined) / float(sr * sw * ch)

    def _plan_streaming_windows(self, total_audio_s: float, fps: int = 24, overlap: int = 5, start_played_f: int = 0, start_win_idx: int = 0) -> List[Dict[str, Any]]:
        """Plan sample-exact MiniMax H3 17k+5 sliding windows covering total_audio_s with 5-frame overlap."""
        total_f = max(1, int(math.ceil(total_audio_s * fps)))
        if start_played_f == 0 and start_win_idx == 0:
            if total_f <= 90:
                return [{"win_idx": 0, "length": 90, "audio_start_f": 0, "play_skip_f": 0, "played_f": 90, "is_last": True, "end_anchor": True}]
            if total_f <= 107:
                return [{"win_idx": 0, "length": 107, "audio_start_f": 0, "play_skip_f": 0, "played_f": 107, "is_last": True, "end_anchor": True}]
            if total_f <= 124:
                return [{"win_idx": 0, "length": 124, "audio_start_f": 0, "play_skip_f": 0, "played_f": 124, "is_last": True, "end_anchor": True}]

        wins = []
        cum_played = start_played_f
        idx = start_win_idx
        while cum_played < total_f and idx < 18:
            rem = total_f - cum_played
            if idx == 0:
                wlen = 124
                a_start = 0
                skip = 0
                played = wlen
            else:
                # Choose smallest valid 17k+5 window whose net new frames (wlen - overlap) cover rem
                if rem <= 90 - overlap:
                    wlen = 90
                elif rem <= 107 - overlap:
                    wlen = 107
                else:
                    wlen = 124
                a_start = max(0, cum_played - overlap)
                skip = overlap
                played = wlen - overlap
            cum_played += played
            is_last = (cum_played >= total_f) or (idx == 17)
            wins.append({
                "win_idx": idx,
                "length": wlen,
                "audio_start_f": a_start,
                "play_skip_f": skip,
                "played_f": played,
                "is_last": is_last,
                "end_anchor": is_last,
            })
            idx += 1
        return wins

    def build_tier12_window_graph(
        self,
        *,
        anchor_img: str,
        subject_desc: str,
        mood: str,
        seed: int,
        prefix: str,
        width: int,
        height: int,
        length: int,
        steps: int,
        overlap_video_remote_path: Optional[str],
        prev_length: int,
        end_img: Optional[str],
        external_audio_name: Optional[str],
        external_audio_start_s: float,
        external_audio_dur_s: float,
        native_speech: str = "",
        custom_action_body: str = "",
        camera_mode: str = "fixed_desk",
    ) -> dict:
        """Unified G4-SM120 + A100/H100-Dense Tier 1+2 Graph.
        When external_audio_name is set, uses a CONSTANT expression prompt per (role, mood) so Qwen3-VL
        stays 100% cached across windows (0.000s CLIP overhead!) — unless an explicit action_en is directed!
        """
        prompt_body = custom_action_body or MOOD_VISUAL_BODIES.get(mood, MOOD_VISUAL_BODIES["happy"])
        framing_by_mode = {
            "fixed_desk": "fixed eye-level half-body framing seamlessly continuing from the opening motion.",
            "lean_in": "intimate eye-level webcam framing allowing the subject to lean closely toward the lens and glide back smoothly.",
            "stand_back": "clear spacious indoor webcam framing allowing the subject to push back, stand up gracefully, turn or showcase her outfit freely while keeping her head cleanly framed.",
            "free_motion": "expressive dynamic live-stream webcam framing giving complete freedom for clear hand gestures, upper-body movement, head turns and natural physical performance.",
        }
        framing_clause = framing_by_mode.get(camera_mode, framing_by_mode["fixed_desk"])
        if external_audio_name:
            # Constant pure-English prompt -> 100% Qwen3-VL cache hit & ZERO hallucinated on-screen Chinese captions!
            voice_clause = (
                "Pure raw unedited webcam footage with absolutely zero subtitles, zero captions, and zero on-screen text anywhere. "
                "Speaking naturally and expressively with accurate lip-sync matching the provided audio track.\n\n"
                "overall_soundscape: Clean close-mic cozy indoor room tone.\n\nnon_diegetic_music: None."
            )
        elif native_speech:
            voice_clause = (
                f"Speaking naturally, tenderly, and clearly in the exact same warm intimate Mandarin female voice timbre as <Audio 1>, "
                f"the streamer (S1) says: <d>[Mandarin] {native_speech}</d>\n\n"
                "overall_soundscape: Clean close-mic cozy late-night indoor room tone.\n\nnon_diegetic_music: None."
            )
        else:
            voice_clause = (
                "Natural expressive real-world live-stream performance with subtle authentic ambient sound and no forced dialogue.\n\n"
                "overall_soundscape: Natural cozy indoor room tone.\n\nnon_diegetic_music: None."
            )

        prompt = (
            "integrated_multimodal_description: [Shot 1] Ultra-sharp crystal-clear stationary webcam live-stream video, "
            f"{framing_clause} {subject_desc}, {prompt_body}. "
            "Constant warm indoor lighting, sharp eyes, realistic hair and natural hands. "
            + voice_clause
        )

        ref_inputs: Dict[str, Any] = {
            "clip": ["3", 0],
            "vae": ["4", 0],
            "audio_vae": ["5", 0],
            "prompt": prompt,
            "width": width,
            "height": height,
            "length": length,
            "ref_image_size": "match",
            "ref_images.ref_image_0": ["23", 0],
            "ref_audios.ref_audio_0": ["25", 0],
        }

        clip_node = (
            {
                "class_type": "ClipProjLoader",
                "inputs": {
                    "clip_name": self.clipproj_encoder,
                    "type": "auto",
                    "projection": self.clipproj_matrix,
                    "device": "cuda:0",
                    "mode": "resident" if self.vram_total_gb >= 65.0 else "streaming",
                },
            }
            if self.has_clipproj_4b
            else {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                    "type": "minimax",
                    "device": "default",
                },
            }
        )

        adapter_name = "pi_h3_2step_dwd_adapter_int8_convrot.safetensors" if steps <= 2 else "pi_h3_4step_dwd_adapter_int8_convrot.safetensors"
        g: Dict[str, Any] = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": self.h3_unet_name, "weight_dtype": "default"}},
            "2": {"class_type": "Load LakonLab Adapter", "inputs": {"model": ["1", 0], "adapter_name": adapter_name, "adapter_strength": 1.0}},
            "3": clip_node,
            "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
            "5": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
            "21": {"class_type": "LoadImage", "inputs": {"image": anchor_img}},
            "23": {"class_type": "ImageScale", "inputs": {"image": ["21", 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "center"}},
            "25": {"class_type": "LoadAudio", "inputs": {"audio": ANCHOR_AUDIO}},
            "6": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": ref_inputs},
            "19": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["2", 0], "shift_video": 12.0, "shift_audio": 3.0}},
            "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
            "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
            "12": {"class_type": "DWD Decode", "inputs": {"samples": ["11", 0]}},
        }

        # Auto-select SM120 SparkAttention on G4 Blackwell vs native dense attention on A100/H100
        if self.has_spark_sm120 and steps <= 2:
            g["20"] = {
                "class_type": "MiniMaxH3SparkAttentionSM120",
                "inputs": {
                    "model": ["19", 0],
                    "mode": "speed",
                    "steps": steps,
                    "warmup_mode": "warmup_ratio",
                    "warmup_ratio": 0.0,
                    "warmup_steps": 0,
                    "topk_mode": "topk_ratio",
                    "topk_ratio": 0.22,
                    "topk_blocks": 114,
                    "dense_layers": 0,
                    "min_tokens": 256,
                    "strict": True,
                    "dense_backend": "inherit",
                    "tail_granularity": "query",
                    "reblock_layout": "q_reuse_k",
                    "sparse_scope": "target-video",
                    "producer_chunk": 16384,
                    "chunk_path": "none",
                },
            }
            model_out = ["20", 0]
        else:
            model_out = ["19", 0]

        g["8"] = {
            "class_type": "pi-Flow Scheduler",
            "inputs": {"model": model_out, "steps": steps, "min_raw_t": 0.0, "max_raw_t": 0.93 if steps <= 2 else 0.96, "final_step_size_scale": 0.6},
        }

        # External audio lock (lossless IndexTTS-2 slice!)
        ext_audio_ref = None
        if external_audio_name:
            g["60"] = {"class_type": "LoadAudio", "inputs": {"audio": external_audio_name}}
            if self.has_trim_audio:
                g["61"] = {
                    "class_type": "TrimAudioDuration",
                    "inputs": {
                        "audio": ["60", 0],
                        "start_index": round(external_audio_start_s, 4),
                        "duration": round(external_audio_dur_s, 4),
                    },
                }
                ext_audio_ref = ["61", 0]
            else:
                ext_audio_ref = ["60", 0]

        # Start guide: 5-frame overlap (with anti-oiliness ImageBlur + FastLabColorMatch!) or S0_BASE anchor
        cond = ["6", 0]
        if overlap_video_remote_path:
            g["50"] = {
                "class_type": "VHS_LoadVideoPath",
                "inputs": {
                    "video": overlap_video_remote_path,
                    "force_rate": 0,
                    "custom_width": 0,
                    "custom_height": 0,
                    "frame_load_cap": 5,
                    "skip_first_frames": max(0, prev_length - 5),
                    "select_every_nth": 1,
                    "format": "None",
                },
            }
            g["51"] = {"class_type": "ImageBlur", "inputs": {"image": ["50", 0], "blur_radius": 1, "sigma": 0.60}}
            if self.has_color_match:
                g["52"] = {"class_type": "FastLabColorMatch", "inputs": {"target": ["51", 0], "reference": ["23", 0], "strength": 0.75}}
                guide_img = ["52", 0]
            else:
                guide_img = ["51", 0]
            guide_in: Dict[str, Any] = {
                "positive": cond,
                "latent": ["6", 1],
                "frame_idx": 0,
                "vae": ["4", 0],
                "image": guide_img,
                "audio_vae": ["5", 0],
                "audio": ext_audio_ref if ext_audio_ref else ["50", 2],
            }
            g["26"] = {"class_type": "MiniMaxH3AddGuide", "inputs": guide_in}
            cond = ["26", 0]
        else:
            guide_in = {
                "positive": cond,
                "latent": ["6", 1],
                "frame_idx": 0,
                "vae": ["4", 0],
                "image": ["23", 0],
            }
            if ext_audio_ref:
                guide_in["audio_vae"] = ["5", 0]
                guide_in["audio"] = ext_audio_ref
            g["26"] = {"class_type": "MiniMaxH3AddGuide", "inputs": guide_in}
            cond = ["26", 0]

        if end_img:
            g["27"] = {
                "class_type": "MiniMaxH3AddGuide",
                "inputs": {"positive": cond, "latent": ["6", 1], "frame_idx": -1, "vae": ["4", 0], "image": ["23", 0]},
            }
            cond = ["27", 0]

        g["9"] = {"class_type": "BasicGuider", "inputs": {"model": model_out, "conditioning": cond}}
        g["11"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["10", 0], "guider": ["9", 0], "sampler": ["7", 0], "sigmas": ["8", 0], "latent_image": ["6", 1]}}

        # When external IndexTTS-2 WAV is used, skip VAEDecodeAudio and mux lossless IndexTTS-2 slice directly!
        if ext_audio_ref:
            audio_out = ext_audio_ref
        else:
            g["13"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}}
            audio_out = ["13", 0]

        if self.has_fast_save:
            g["15"] = {
                "class_type": "FastH264VideoSave",
                "inputs": {"images": ["12", 0], "audio": audio_out, "fps": 24.0, "filename_prefix": f"video/{prefix}", "crf": 18, "preset": "ultrafast"},
            }
        else:
            g["14"] = {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "audio": audio_out, "fps": 24, "bit_depth": 8, "color_space": "sRGB"}}
            g["15"] = {"class_type": "SaveVideo", "inputs": {"video": ["14", 0], "filename_prefix": f"video/{prefix}", "format": "auto", "codec": "auto"}}
        return g

    def _run_comfy_prompt_sync(self, graph: dict, timeout_s: int = 180) -> Dict[str, Any]:
        t0 = time.time()
        payload = json.dumps({"prompt": graph, "client_id": f"v50_{uuid.uuid4().hex[:6]}"}).encode("utf-8")
        req = urllib.request.Request(f"{COMFY_BASE}/prompt", data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=30) as r:
            pid = json.loads(r.read().decode("utf-8"))["prompt_id"]

        deadline = time.time() + timeout_s
        while time.time() < deadline:
            time.sleep(0.10)
            with urllib.request.urlopen(f"{COMFY_BASE}/history/{pid}", timeout=15) as r:
                hist = json.loads(r.read().decode("utf-8"))
            if pid not in hist:
                continue
            item = hist[pid]
            status = item.get("status") or {}
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI error: {json.dumps(status.get('messages', []), ensure_ascii=False)[:400]}")
            if status.get("completed"):
                outputs = item.get("outputs") or {}
                for nid, out in outputs.items():
                    for key in ("videos", "gifs", "images"):
                        arr = out.get(key) or []
                        for v in arr:
                            if str(v.get("filename", "")).endswith(".mp4"):
                                sub = v.get("subfolder", "")
                                fn = v["filename"]
                                full = (COMFY_OUTPUT_DIR / sub / fn) if sub else (COMFY_OUTPUT_DIR / fn)
                                return {"mp4": full, "exec_s": round(time.time() - t0, 2)}
                raise RuntimeError(f"ComfyUI completed without MP4 output: {list(outputs.keys())}")
        raise TimeoutError(f"ComfyUI prompt {pid} timed out after {timeout_s}s")

    def _prepare_playable_chunk_sync(
        self, raw_mp4: Path, dst_mp4: Path, skip_frames: int, lossless_wav: Optional[Path], play_audio_start_s: float, play_dur_s: float
    ) -> float:
        """Trim 5-frame overlap on chunk >= 1 and remux exact sample-aligned lossless IndexTTS-2 audio for zero-crack playback."""
        if skip_frames <= 0 and lossless_wav is None:
            shutil.copy2(raw_mp4, dst_mp4)
            return round(dst_mp4.stat().st_size / 1024, 1)

        skip_s = skip_frames / 24.0
        cmd = [FFMPEG_BIN, "-y", "-loglevel", "error", "-i", str(raw_mp4)]
        if lossless_wav and lossless_wav.exists():
            cmd += ["-ss", f"{play_audio_start_s:.4f}", "-t", f"{play_dur_s:.4f}", "-i", str(lossless_wav)]
            if skip_frames > 0:
                cmd += [
                    "-vf", f"trim=start_frame={skip_frames},setpts=PTS-STARTPTS",
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-ar", "24000", "-ac", "1",
                    "-shortest", "-movflags", "+faststart", str(dst_mp4),
                ]
            else:
                # Zero-reencode fast path for Chunk 0: stream-copy H.264 directly (0.04s instead of 0.5s!)
                cmd += [
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "128k", "-ar", "24000", "-ac", "1",
                    "-shortest", "-movflags", "+faststart", str(dst_mp4),
                ]
        else:
            cmd += [
                "-ss", f"{skip_s:.4f}",
                "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(dst_mp4),
            ]
        subprocess.run(cmd, check=True)
        return round(dst_mp4.stat().st_size / 1024, 1)

    async def stream_reply_async(self, plan: Dict[str, Any], cfg: Dict[str, Any], req_id: str, emit_chunk_cb):
        """Generate IndexTTS-2 audio (or fallback native H3) and stream each 5-frame chained window via emit_chunk_cb!"""
        role_id = self.active_role_id
        anchor_img = self.get_active_anchor_img()
        meta = VIP_ROLES_META.get(role_id, {"subject_desc": "The attractive young East Asian female streamer from <Picture 1>"})
        subject_desc = meta["subject_desc"]
        width = int(cfg.get("width", 512))
        height = int(cfg.get("height", 640))
        steps = int(plan.get("dir_steps") or cfg.get("steps", 2))
        voice_engine = cfg.get("voice_engine", "indextts2")
        mood = plan.get("mood", "happy")
        speech = plan["speech"]
        custom_action = plan.get("action_prompt", "") if plan.get("is_action") else ""
        camera_mode = plan.get("camera_mode", "fixed_desk") if custom_action else "fixed_desk"
        is_raw_t2v = bool(plan.get("is_director_raw"))
        target_sec = float(plan.get("target_sec") or 0.0)
        loop_back = bool(plan.get("loop_back", False))
        req_clips_history[req_id] = {
            "role_id": role_id,
            "label": plan.get("gesture_cn") or plan.get("emotion") or "导演直拍",
            "files": [],
            "duration_s": 0.0,
        }
        while len(req_clips_history) > 40:
            oldest_k = next(iter(req_clips_history))
            if oldest_k == req_id:
                break
            req_clips_history.pop(oldest_k, None)

        tts_text = self._clean_speech_for_tts(speech)
        lead_text, tail_text = self._split_lead_tail_speech(tts_text)
        cid = uuid.uuid4().hex[:8]
        base_seed = int(time.time() * 1000) % 1_900_000_000
        final_anchor = anchor_img if not is_raw_t2v or loop_back else None

        async def synthesize(text):
            try:
                info = await asyncio.to_thread(self.synthesize_indextts_sync, text, mood, role_id)
                if info and info.get("ok") and info["duration_s"] > 0:
                    return info
                reason = (info or {}).get("error", "empty audio")
            except Exception as exc:
                reason = str(exc)
            print(f"[Stream V5.5] IndexTTS-2 unavailable ({reason}), using Native H3", flush=True)
            return None

        async def render_window(w, audio, native_line, previous_video, previous_length):
            wi = w["win_idx"]
            native = audio is None
            direct_action = native or wi == 0 or is_raw_t2v
            graph = self.build_tier12_window_graph(
                anchor_img=anchor_img, subject_desc=subject_desc, mood=mood,
                seed=base_seed + wi * (17 if native else 13),
                prefix=f"v50_{'nat_' if native else ''}{cid}_w{wi}",
                width=width, height=height, length=w["length"], steps=steps,
                overlap_video_remote_path=previous_video, prev_length=previous_length,
                end_img=final_anchor if w["is_last"] else None,
                external_audio_name=audio.name if audio else None,
                external_audio_start_s=w.get("audio_start_f", 0) / 24.0,
                external_audio_dur_s=w["length"] / 24.0,
                native_speech=native_line,
                custom_action_body=custom_action if direct_action else "",
                camera_mode=camera_mode if direct_action else "fixed_desk",
            )
            return await asyncio.to_thread(self._run_comfy_prompt_sync, graph, 180)

        # 2A. Render the first IndexTTS window while synthesizing the tail. Publish
        # only after the WAV gives us an exact count and a viable continuation.
        wins = []
        first_render = None
        audio = None
        audio_frames = None
        lead_frames = lead_chars = 0
        tts_info = None
        if voice_engine == "indextts2" and tts_text:
            tts_info = await synthesize(lead_text)
        if tts_info:
            source_wav = tts_info["wav_path"]
            audio_s = tts_info["duration_s"]
            if tail_text:
                w0_len = 124
                first = {"win_idx": 0, "length": w0_len, "played_f": w0_len, "audio_start_f": 0,
                         "play_skip_f": 0, "is_last": False}
                lead_wav = COMFY_INPUT_DIR / f"v50_itts_lead_{cid}.wav"
                await asyncio.to_thread(self._pad_wav_exact_frames_sync, source_wav, w0_len, lead_wav)
                first_render, tail_info = await asyncio.gather(
                    render_window(first, lead_wav, "", None, w0_len), synthesize(tail_text)
                )
                if tail_info:
                    combined = COMFY_INPUT_DIR / f"v50_itts_comb_{cid}.wav"
                    audio_s = await asyncio.to_thread(
                        self._concat_lead_tail_wav_sync, source_wav, w0_len, tail_info["wav_path"], combined
                    )
                    tail_wins = self._plan_streaming_windows(
                        max(audio_s, target_sec), start_played_f=w0_len, start_win_idx=1
                    )
                    if tail_wins:
                        wins = [first, *tail_wins]
                        source_wav = combined
                        lead_frames = max(w0_len, tts_info["duration_s"] * 24)
                        lead_chars = self._lead_caption_chars(speech, lead_text)
            else:
                wins = self._plan_streaming_windows(max(audio_s, target_sec))

            if wins:
                audio_frames = audio_s * 24
                audio = COMFY_INPUT_DIR / f"v50_itts_play_{cid}.wav"
                # The muxer uses -shortest. Keep the final guided video frame even
                # when the spoken audio ends before the H3 window boundary.
                await asyncio.to_thread(
                    self._pad_wav_exact_frames_sync, source_wav, sum(w["played_f"] for w in wins), audio
                )

        # 2B. Native H3 also recovers an unpublished reply when its TTS tail failed.
        if not wins:
            first_render = None
            if is_raw_t2v:
                duration = target_sec or 5.17
            else:
                duration = plan.get("action_sec") or (4.46 if len(speech) > 14 else 3.75)
                if tail_text:
                    seconds_per_char = tts_info["duration_s"] / len(lead_text) if tts_info else 0.21
                    duration = max(duration, len(tts_text) * seconds_per_char)
            if duration > 5.2:
                wins = self._plan_streaming_windows(duration)
            else:
                length = 124 if is_raw_t2v or tail_text else align_h3_frames(duration)
                wins = [{"win_idx": 0, "length": length, "play_skip_f": 0, "played_f": length, "is_last": True}]

        parts = self._partition_chunk_speech(
            speech, wins, audio_frames=audio_frames, lead_frames=lead_frames, lead_chars=lead_chars
        )
        total_chunks = len(wins)
        played_f = emitted = 0
        previous_video = None
        previous_length = 124
        # A very short director line can have fewer characters than video windows.
        # Hold the subtitle on silent windows without feeding repeated speech into H3.
        caption = speech[:1]
        try:
            for w, part in zip(wins, parts):
                wi = w["win_idx"]
                result = first_render if wi == 0 and first_render else await render_window(
                    w, audio, "" if audio else part, previous_video, previous_length
                )
                raw_mp4 = result["mp4"]
                if not w["is_last"]:
                    previous_video = str(raw_mp4)
                    previous_length = await asyncio.to_thread(self._probe_video_frame_count_sync, raw_mp4, w["length"])
                duration = w["played_f"] / 24.0
                fname = f"v50_{'' if audio else 'nat_'}{int(time.time())}_{cid}_c{wi}.mp4"
                dst_mp4 = CLIPS_DIR / fname
                size_kb = await asyncio.to_thread(
                    self._prepare_playable_chunk_sync, raw_mp4, dst_mp4, w["play_skip_f"], audio, played_f / 24.0, duration
                )
                played_f += w["played_f"]
                gen_s = float(result["exec_s"])
                net_rtf = round(gen_s / duration, 3)
                if duration >= 3.7 and net_rtf < 1.8:
                    self.measured_net_rtf = round(self.measured_net_rtf * 0.5 + net_rtf * 0.5, 3)
                req_clips_history[req_id]["files"].append(str(dst_mp4))
                req_clips_history[req_id]["duration_s"] += duration
                caption = part or caption
                await emit_chunk_cb({
                    "type": "stream_chunk", "req_id": req_id, "chunk_idx": wi,
                    "total_chunks": total_chunks, "estimated_total_chunks": total_chunks,
                    "is_final": w["is_last"], "url": f"/clips/{fname}",
                    "voice_engine": "indextts2" if audio else "native_h3",
                    "speech": speech, "chunk_speech": caption,
                    "emotion": plan.get("emotion", ""), "mood": mood,
                    "reply_to_user": plan.get("reply_to_user", ""), "reply_to_text": plan.get("reply_to_text", ""),
                    "llm_s": plan.get("llm_s", 0.0), "tts_s": tts_info["tts_s"] if audio and wi == 0 else 0.0,
                    "gen_s": gen_s, "duration_s": round(duration, 2), "net_rtf": net_rtf, "size_kb": size_kb,
                    "resolution": f"{width}x{height}", "steps": steps,
                    "start_pose": "P_DESK_FRONT", "end_pose": "P_DESK_FRONT",
                    "kind": "story" if plan.get("is_story") else "reply",
                })
                emitted += 1
        except Exception:
            if emitted:
                await emit_chunk_cb({"type": "stream_complete", "req_id": req_id, "total_chunks": emitted})
            raise

        # Keep live clips folder tidy on Colab SSD
        old_clips = sorted(CLIPS_DIR.glob("v50_*.mp4"), key=lambda p: p.stat().st_mtime)
        for oc in old_clips[:-60]:
            try:
                oc.unlink()
            except Exception:
                pass


# ==============================================================================
# GLOBAL STATE & WORKERS
# ==============================================================================
mem_db = MultiSoulMemoryDB(MEMORY_DB)
director = MultiSoulDirectorBrain(mem_db)
engine = V50StreamingStudioEngine()
emotion_va = EmotionEngineVA()
clients: List[WebSocket] = []
director_queue: deque = deque()   # P0: Async Director Direct-Shoot Console
vip_queue: deque = deque()        # P1: Mystery VIP God Mode (bypasses 60s restraint)
gift_queue: deque = deque()       # P2.1: Public Gifts (always answered)
danmaku_queue: deque = deque()    # P2.4: Public Chat (60s throttle when restraint_mode=True)
newcomer_pending: List[str] = []  # P2.2: Public Newcomer Join batch
recent_dedupe: Dict[Tuple[str, str], float] = {}
busy_generating: bool = False
last_auto_warm_ts: float = 0.0
last_public_reply_ts: float = 0.0
last_newcomer_greet_ts: float = 0.0
last_metrics: Dict[str, Any] = {}
req_clips_history: Dict[str, Dict[str, Any]] = {}

config_state: Dict[str, Any] = {
    "mode": "emotional",
    "voice_engine": "indextts2",
    "book_id": "nightingale",
    "custom_story": "",
    "width": 512,
    "height": 640,
    "steps": 2,
    "auto_host": False,
    "brain_mode": "local",
    "api_base": "",
    "api_model": "",
    "api_key": "",
    "custom_persona": "",
    "playback_mode": "adaptive",
    "director_target_sec": 10.0,
    "director_steps": 0,
    "director_loop_back": False,
    "restraint_mode": True,
    "broadcast_show_mode": False,
    "public_cooldown_s": 60,
    "auto_return_story_s": 60,
}


async def broadcast(msg: dict):
    txt = json.dumps(msg, ensure_ascii=False)
    dead = []
    for ws in list(clients):
        try:
            await ws.send_text(txt)
        except Exception:
            dead.append(ws)
    for ws in dead:
        if ws in clients:
            clients.remove(ws)


def _role_state_payload(msg_type: str = "init") -> Dict[str, Any]:
    rid = engine.active_role_id
    soul = load_soul_card(rid)
    meta = VIP_ROLES_META.get(rid, {"label": soul["display_name"]})
    return {
        "type": msg_type,
        "version": "v5.5-pose-emotion-broadcast",
        "role_id": rid,
        "display_name": soul["display_name"],
        "role_label": meta["label"],
        "roles": engine.available_roles,
        "idle_clips": engine.role_idle_clips.get(rid, []),
        "llm_label": director.label,
        "gpu_name": engine.gpu_name,
        "unet_model": engine.h3_unet_name,
        "has_spark_sm120": engine.has_spark_sm120,
        "clipproj_4b_active": engine.has_clipproj_4b,
        "text_encoder": f"{engine.clipproj_encoder}+{engine.clipproj_matrix}" if engine.has_clipproj_4b else "32B-stock",
        "indextts_ready": engine.indextts_ready,
        "measured_net_rtf": engine.measured_net_rtf,
        "va_state": emotion_va.snapshot(),
        "config": dict(config_state),
    }


def match_prebaked_faq(role_id: str, text: str) -> Optional[Dict[str, Any]]:
    """P2.3: Zero-GPU instant playback matcher for pre-baked FAQ audio+video assets."""
    if not text:
        return None
    clips = engine.role_idle_clips.get(role_id, [])
    faqs = [c for c in clips if c.get("plate_group") == "PREBAKED_FAQ" and c.get("has_audio")]
    if not faqs:
        return None
    for intent, pat in FAQ_INTENT_RULES:
        if re.search(pat, text, flags=re.I):
            cands = [c for c in faqs if c.get("trigger_intent") == intent]
            if cands:
                return random.choice(cands)
    return None


async def enqueue_event(kind: str, user: str, text: str, mode: str, extra: Optional[Dict[str, Any]] = None) -> str:
    now = time.time()
    is_dir = (mode == "director_raw")
    vip = is_vip_god_user(user)
    if kind == "danmaku" and not is_dir:
        dk = (user, text)
        stamp = time.monotonic()
        debounce_s = 1.5 if vip else 2.5
        if dk in recent_dedupe and stamp - recent_dedupe[dk] < debounce_s:
            return ""
        recent_dedupe[dk] = stamp

    req_id = uuid.uuid4().hex[:8]
    tier = "P0_DIRECTOR" if is_dir else ("P1_VIP" if vip else ("P2_GIFT" if kind == "gift" else "P2_PUBLIC"))
    ev = {"req_id": req_id, "kind": kind, "user": user, "text": text, "mode": mode, "is_vip": vip or is_dir, "tier": tier, "ts": now}
    if extra:
        ev.update(extra)

    disp_user = "🎬 导演台" if is_dir else (f"👑 {user}" if vip else user)
    await broadcast({"type": "danmaku_ack", "req_id": req_id, "user": disp_user, "text": text, "is_gift": kind == "gift", "is_vip": vip or is_dir, "tier": tier})

    # P2.3 Zero-GPU Instant FAQ Hit for Public Danmaku (zero GPU cost, instant bridge!)
    if tier == "P2_PUBLIC" and kind == "danmaku" and mode != "direct":
        faq_clip = match_prebaked_faq(engine.active_role_id, text)
        if faq_clip:
            emotion_va.nudge(0.14, 0.12, f"⚡ 0秒预烤FAQ命中 [{faq_clip['asset_id']}]")
            emotion_va.macro_state = "CHAT_READY"
            emotion_va.current_pose = "P_DESK_FRONT"
            await broadcast({
                "type": "instant_asset_cue",
                "req_id": req_id,
                "asset": faq_clip,
                "reply_to_user": disp_user,
                "reply_to_text": text,
                "speech": faq_clip.get("speech_text") or faq_clip.get("title_zh", ""),
                "va_state": emotion_va.snapshot(),
            })
            return req_id

    if is_dir:
        director_queue.append(ev)
        # Async director shoot: do NOT interrupt live stage with listen_cue while rendering silently in background!
        await broadcast({"type": "status", "text": f"🎬 导演直拍后台静默渲染排期中 (不打断当前主线)...", "busy": True})
    elif vip:
        vip_queue.append(ev)
        await broadcast({"type": "listen_cue", "req_id": req_id, "user": disp_user, "text": text, "is_gift": False, "tier": tier})
    elif kind == "gift":
        gift_queue.append(ev)
        await broadcast({"type": "listen_cue", "req_id": req_id, "user": disp_user, "text": text, "is_gift": True, "tier": tier})
    else:
        danmaku_queue.append(ev)
        # In public restraint mode, only send immediate listen_cue if cooldown is already open!
        rem_cd = max(0.0, float(config_state.get("public_cooldown_s", 60)) - (now - last_public_reply_ts))
        if not config_state.get("restraint_mode", True) or rem_cd <= 0.5:
            await broadcast({"type": "listen_cue", "req_id": req_id, "user": disp_user, "text": text, "is_gift": False, "tier": tier})
        else:
            await broadcast({"type": "restraint_notice", "user": disp_user, "text": text, "cooldown_rem_s": round(rem_cd, 0)})
    return req_id


async def va_heartbeat_loop():
    """Broadcast continuous (V, A) decay & auto-return CHAT_TO_STORY transitions every 5s."""
    while True:
        await asyncio.sleep(5.0)
        try:
            snap = emotion_va.snapshot()
            rid = engine.active_role_id
            has_story = any(c.get("macro_state") == "READ_STORY" for c in engine.role_idle_clips.get(rid, []))
            ret_s = float(config_state.get("auto_return_story_s", 60))
            pending = director_queue or vip_queue or gift_queue or danmaku_queue or newcomer_pending
            if (has_story and not busy_generating and not pending and not config_state.get("broadcast_show_mode")
                    and emotion_va.macro_state == "CHAT_READY"
                    and time.time() - emotion_va.last_interaction_ts >= ret_s):
                emotion_va.macro_state = "READ_STORY"
                emotion_va.current_pose = "P_STORY_READ"
                emotion_va.last_event_note = "📖 久未互动，温柔切回读故事主线"
                snap = emotion_va.snapshot()
                await broadcast({"type": "attention_shift", "target_macro_state": "READ_STORY", "va_state": snap})
            else:
                await broadcast({"type": "va_state", "va_state": snap, "public_cooldown_rem_s": max(0, int(float(config_state.get("public_cooldown_s", 60)) - (time.time() - last_public_reply_ts))) if config_state.get("restraint_mode", True) else 0})
        except Exception:
            pass


async def startup_tasks():
    global busy_generating
    busy_generating = True
    await asyncio.to_thread(engine.probe_backends_sync)
    await asyncio.to_thread(engine.scan_idle_vault_sync)
    has_story = any(c.get("macro_state") == "READ_STORY" for c in engine.role_idle_clips.get(engine.active_role_id, []))
    emotion_va.set_role_baseline(load_soul_card(engine.active_role_id), has_story_pose=has_story)
    # On A100 without Spark SM120, default to ultra-crisp 448x576 2-step for snappy latency
    if not engine.has_spark_sm120 and "A100" in engine.gpu_name.upper():
        config_state["width"] = 448
        config_state["height"] = 576
        engine.measured_net_rtf = 1.25
    await broadcast(_role_state_payload("graph_ready"))
    await broadcast({"type": "status", "text": f"🧠 正在 {engine.gpu_name} 加载导演大模型...", "busy": True})
    await asyncio.to_thread(director.load_local_sync)
    await asyncio.to_thread(engine.check_indextts_sync)
    busy_generating = False
    await broadcast({
        "type": "status",
        "text": f"⚡ V5.5 就绪 ({'IndexTTS-2 + ' if engine.indextts_ready else ''}姿态流转树×连续情绪)",
        "busy": False,
        "llm_label": director.label,
        "indextts_ready": engine.indextts_ready,
        "gpu_name": engine.gpu_name,
    })
    asyncio.create_task(live_worker_loop())
    asyncio.create_task(va_heartbeat_loop())


async def live_worker_loop():
    global busy_generating, last_auto_warm_ts, last_public_reply_ts, last_newcomer_greet_ts, last_metrics
    while True:
        try:
            if busy_generating:  # An asset bake can also own the GPU.
                await asyncio.sleep(0.20)
                continue
            now = time.time()
            event = None
            # V5.5 Three-Tier Strict Priority Scheduler:
            # P0 Director Direct-Shoot > P1 Mystery VIP > P2.1 Gift > P2.2 Newcomer Batch > P2.4 Public Chat (60s Restraint)
            if director_queue:
                event = director_queue.popleft()
            elif vip_queue:
                event = vip_queue.popleft()
            elif gift_queue:
                event = gift_queue.popleft()
            elif newcomer_pending and (now - last_newcomer_greet_ts >= 20.0):
                names = list(dict.fromkeys(newcomer_pending))[:4]
                newcomer_pending.clear()
                last_newcomer_greet_ts = now
                event = {
                    "req_id": uuid.uuid4().hex[:8], "kind": "danmaku", "user": names[0],
                    "text": f"欢迎新朋友 {'、'.join(names)} 刚进入直播间，请温柔喊出TA们的名字打招呼！",
                    "mode": "emotional", "is_vip": False, "tier": "P2_NEWCOMER", "ts": now,
                }
            elif danmaku_queue:
                restraint_on = bool(config_state.get("restraint_mode", True))
                cd_s = float(config_state.get("public_cooldown_s", 60))
                if not restraint_on or (now - last_public_reply_ts >= cd_s):
                    # Coalesce backlog in restraint mode: pick the richest/most recent viewer message!
                    if restraint_on and len(danmaku_queue) > 1:
                        cands = list(danmaku_queue)
                        danmaku_queue.clear()
                        event = max(cands, key=lambda x: len(x.get("text", "")))
                    else:
                        event = danmaku_queue.popleft()
                    last_public_reply_ts = now
            elif config_state.get("auto_host") and len(clients) > 0 and (now - last_auto_warm_ts >= 18.0):
                event = {"req_id": uuid.uuid4().hex[:8], "kind": "auto_host", "user": "睡前读书" if config_state["mode"] == "reading" else "自动暖场", "text": "", "mode": config_state["mode"], "tier": "AUTO", "ts": now}

            if not event:
                await asyncio.sleep(0.20)
                continue

            busy_generating = True
            req_id = event["req_id"]
            is_dir_async = (event.get("tier") == "P0_DIRECTOR")
            await broadcast({"type": "status", "text": f"{'🎬 导演直拍后台渲染中' if is_dir_async else '🧠 灵魂大脑思考回应'} @{event['user']}...", "busy": True})
            plan = await asyncio.to_thread(director.plan_sync, event, dict(config_state), engine.active_role_id)
            emotion_va.apply_mood_impulse(plan.get("mood", "happy"), kind=event.get("kind", "danmaku"))
            emotion_va.macro_state = "CHAT_READY"
            emotion_va.current_pose = "P_DESK_FRONT"
            plan["va_state"] = emotion_va.snapshot()
            plan["tier"] = event.get("tier", "P2_PUBLIC")
            await broadcast({"type": "director_plan", "req_id": req_id, **plan})

            ve = config_state.get("voice_engine", "indextts2")
            await broadcast({"type": "status", "text": f"🎙️ {'🎬 导演后台渲染中 (主线不断播)' if is_dir_async else ('IndexTTS-2 + ' if ve == 'indextts2' else '') + 'H3 5帧流渲染中'}...", "busy": True})

            dir_buffer: List[dict] = []

            async def _emit(chunk_msg: dict):
                global last_metrics
                if chunk_msg["type"] == "stream_complete":
                    if not is_dir_async:  # Director windows are private until the complete batch is ready.
                        await broadcast(chunk_msg)
                        emotion_va.last_interaction_ts = time.time()
                    return
                emotion_va.last_interaction_ts = time.time()
                chunk_msg["va_state"] = emotion_va.snapshot()
                chunk_msg["tier"] = event.get("tier", "P2_PUBLIC")
                last_metrics = {
                    "req_id": chunk_msg["req_id"],
                    "chunk": f"{chunk_msg['chunk_idx']+1}/{chunk_msg['total_chunks']}",
                    "voice_engine": chunk_msg["voice_engine"],
                    "llm_s": chunk_msg["llm_s"],
                    "tts_s": chunk_msg["tts_s"],
                    "gen_s": chunk_msg["gen_s"],
                    "duration_s": chunk_msg["duration_s"],
                    "net_rtf": chunk_msg["net_rtf"],
                    "resolution": chunk_msg["resolution"],
                    "url": chunk_msg["url"],
                    "speech": chunk_msg["speech"],
                }
                if is_dir_async:
                    # Buffer Director chunks silently, then emit DIRECTOR_READY batch for safe pose cut-in!
                    dir_buffer.append(chunk_msg)
                    if chunk_msg["is_final"]:
                        await broadcast({"type": "director_ready", "req_id": req_id, "chunks": dir_buffer, "va_state": emotion_va.snapshot()})
                        emotion_va.last_interaction_ts = time.time()
                else:
                    await broadcast(chunk_msg)
                    emotion_va.last_interaction_ts = time.time()
                    if not chunk_msg["is_final"]:
                        await broadcast({
                            "type": "status",
                            "text": f"🔥 第 {chunk_msg['chunk_idx']+1}/{chunk_msg['total_chunks']} 段已推流 (RTF={chunk_msg['net_rtf']})，接力下一窗...",
                            "busy": True,
                        })

            await engine.stream_reply_async(plan, dict(config_state), req_id, _emit)
            last_auto_warm_ts = time.time()
            busy_generating = False
            await broadcast({
                "type": "status",
                "text": f"⚡ V5.5 就绪 (RTF={engine.measured_net_rtf:.2f} | {emotion_va.label_zh()})",
                "busy": False,
                "llm_label": director.label,
                "indextts_ready": engine.indextts_ready,
                "va_state": emotion_va.snapshot(),
            })
        except Exception as e:
            busy_generating = False
            print(f"[Worker V5.5] Error: {e}", flush=True)
            await broadcast({"type": "error", "message": f"推流生成异常: {e}"})
            await broadcast({"type": "status", "text": "⚡ V5.5 就绪", "busy": False})
            await asyncio.sleep(1.0)


@app.on_event("startup")
async def on_startup():
    asyncio.create_task(startup_tasks())


# ==============================================================================
# HTTP & WEBSOCKET ROUTES (V5.5)
# ==============================================================================
@app.get("/")
async def index():
    p55 = STATIC_DIR / "index_v55.html"
    return FileResponse(str(p55 if p55.exists() else STATIC_DIR / "index_v50.html"))


@app.get("/stage")
async def stage():
    p55 = STATIC_DIR / "stage_v55.html"
    return FileResponse(str(p55 if p55.exists() else STATIC_DIR / "stage_v50.html"))


@app.get("/api/health")
async def api_health():
    soul = load_soul_card(engine.active_role_id)
    total_idle = sum(len(v) for v in engine.role_idle_clips.values())
    active_clips = engine.role_idle_clips.get(engine.active_role_id, [])
    return JSONResponse({
        "ok": True,
        "version": "v5.5-pose-emotion-broadcast",
        "gpu_name": engine.gpu_name,
        "unet_model": engine.h3_unet_name,
        "has_spark_sm120": engine.has_spark_sm120,
        "clipproj_4b_active": engine.has_clipproj_4b,
        "text_encoder": f"{engine.clipproj_encoder}+{engine.clipproj_matrix}" if engine.has_clipproj_4b else "32B-stock",
        "indextts_ready": engine.indextts_ready,
        "llm_ready": director.ready,
        "llm_label": director.label,
        "active_role_id": engine.active_role_id,
        "display_name": soul["display_name"],
        "roles_count": len(engine.available_roles),
        "active_role_idle_clips": len(active_clips),
        "active_role_poses": sorted(set(x.get("start_pose", "P_DESK_FRONT") for x in active_clips)),
        "active_role_macro_states": sorted(set(x.get("macro_state", "CHAT_READY") for x in active_clips)),
        "active_role_expr_states": sorted(set(x.get("expr_state", "neutral_calm") for x in active_clips)),
        "active_role_prebaked_stories": sum(1 for x in active_clips if x.get("plate_group") == "PREBAKED_STORY"),
        "active_role_prebaked_faqs": sum(1 for x in active_clips if x.get("plate_group") == "PREBAKED_FAQ"),
        "total_idle_clips": total_idle,
        "busy": busy_generating,
        "queue_len": len(director_queue) + len(vip_queue) + len(gift_queue) + len(danmaku_queue),
        "queues": {"director": len(director_queue), "vip": len(vip_queue), "gift": len(gift_queue), "public": len(danmaku_queue), "newcomers": len(newcomer_pending)},
        "va_state": emotion_va.snapshot(),
        "measured_net_rtf": engine.measured_net_rtf,
        "config": config_state,
        "last_metrics": last_metrics,
    })


@app.get("/api/assets")
async def api_assets(role_id: str = ""):
    rid = role_id.strip() or engine.active_role_id
    clips = engine.role_idle_clips.get(rid, [])
    return JSONResponse({
        "ok": True,
        "role_id": rid,
        "count": len(clips),
        "va_state": emotion_va.snapshot(),
        "assets": clips,
    })


@app.post("/api/assets/update")
async def api_assets_update(body: dict):
    asset_id = str(body.get("asset_id", "")).strip()
    if not asset_id:
        return JSONResponse({"ok": False, "error": "missing asset_id"}, status_code=400)
    reg_path = IDLE_VAULT_DIR / "v55_asset_registry.json"
    if not reg_path.exists():
        return JSONResponse({"ok": False, "error": "registry missing"}, status_code=404)
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    updated = None
    for a in reg.get("assets", []):
        if a.get("asset_id") == asset_id:
            for k in ("title_zh", "macro_state", "start_pose", "end_pose", "expr_state", "trigger_intent", "can_interrupt"):
                if k in body:
                    a[k] = str(body[k])
            for k in ("valence", "arousal", "weight"):
                if k in body:
                    a[k] = round(float(body[k]), 2)
            for k in ("cooldown_s", "energy"):
                if k in body:
                    a[k] = int(body[k])
            for k in ("mouth_clear", "has_audio"):
                if k in body:
                    a[k] = bool(body[k])
            updated = a
            break
    if not updated:
        return JSONResponse({"ok": False, "error": f"asset_id {asset_id} not found"}, status_code=404)
    reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    engine.scan_idle_vault_sync()
    await broadcast(_role_state_payload("graph_ready"))
    return JSONResponse({"ok": True, "asset": updated})


@app.post("/api/attention")
async def api_attention(body: dict):
    target = str(body.get("macro_state", "CHAT_READY")).strip().upper()
    if target not in ("READ_STORY", "CHAT_READY"):
        return JSONResponse({"ok": False, "error": "invalid macro_state"}, status_code=400)
    emotion_va.macro_state = target
    emotion_va.current_pose = "P_STORY_READ" if target == "READ_STORY" else "P_DESK_FRONT"
    emotion_va.last_event_note = "📖 手动切换伴读故事主线" if target == "READ_STORY" else "💬 手动切入镜头前聊天"
    if target == "CHAT_READY":
        emotion_va.last_interaction_ts = time.time()
    snap = emotion_va.snapshot()
    await broadcast({"type": "attention_shift", "target_macro_state": target, "va_state": snap})
    return JSONResponse({"ok": True, "va_state": snap})


@app.post("/api/viewer_join")
async def api_viewer_join(body: dict):
    user = str(body.get("user", "新朋友")).strip()[:20] or "新朋友"
    newcomer_pending.append(user)
    await broadcast({"type": "danmaku_ack", "req_id": uuid.uuid4().hex[:6], "user": f"👋 {user}", "text": "进入了直播间", "is_gift": False, "is_vip": False, "tier": "P2_NEWCOMER"})
    return JSONResponse({"ok": True, "pending": len(newcomer_pending)})


SPECIAL_EVENTS_VA = {
    "cat_visit":    (0.45,  0.48, "🐱 番外触发：小白猫突然跳上书桌！"),
    "tea_break":    (0.28, -0.14, "🍵 番外触发：捧起一杯热桂花花茶小憩"),
    "journal_note": (0.24,  0.04, "✍️ 番外触发：忽然来灵感写晚安手账"),
    "music_sway":   (0.36, -0.06, "🎧 番外触发：戴上奶白耳机陶醉听歌"),
}


@app.post("/api/trigger_event")
async def api_trigger_event(body: dict):
    ev = str(body.get("event", "random")).strip()
    if ev == "random":
        ev = random.choice(list(SPECIAL_EVENTS_VA.keys()))
    if ev in SPECIAL_EVENTS_VA:
        dv, da, note = SPECIAL_EVENTS_VA[ev]
        emotion_va.nudge(dv, da, note)
        emotion_va.macro_state = "CHAT_READY"
        emotion_va.current_pose = "P_DESK_FRONT"
        snap = emotion_va.snapshot()
        await broadcast({"type": "special_event", "event": ev, "va_state": snap})
        return JSONResponse({"ok": True, "event": ev, "va_state": snap})
    return JSONResponse({"ok": False, "error": f"unknown event: {ev}"}, status_code=400)


@app.post("/api/danmaku")
async def api_danmaku(body: dict):
    user = str(body.get("user", "小宇")).strip()[:20] or "小宇"
    text = str(body.get("text", "")).strip()[:300]
    mode = str(body.get("mode") or config_state["mode"])
    if not text:
        return JSONResponse({"ok": False, "error": "empty text"}, status_code=400)
    extra = {k: body[k] for k in ("target_sec", "dir_steps", "loop_back", "dir_speech") if k in body}
    rid = await enqueue_event("danmaku", user, text, mode, extra=extra)
    return JSONResponse({"ok": True, "req_id": rid})


@app.post("/api/save_to_vault")
async def api_save_to_vault(body: dict):
    req_id = str(body.get("req_id", "")).strip()
    info = req_clips_history.get(req_id)
    if not info or not info.get("files"):
        return JSONResponse({"ok": False, "error": "未找到该条视频切片，可能已被清理"}, status_code=404)
    files = [Path(p) for p in info["files"] if Path(p).exists()]
    if not files:
        return JSONResponse({"ok": False, "error": "视频文件已不存在"}, status_code=404)
    role_id = info["role_id"]
    short = (VIP_ROLES_META.get(role_id) or {}).get("short", role_id[:3])
    reg_path = IDLE_VAULT_DIR / "v55_asset_registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {"version": "v5.5-pose-emotion-registry", "assets": []}
    dir_seq = sum(1 for a in reg.get("assets", []) if str(a.get("asset_id", "")).startswith(f"{short}-DIR-")) + 1
    asset_id = f"{short}-DIR-{dir_seq:03d}"

    rdir = IDLE_VAULT_DIR / role_id
    rdir.mkdir(parents=True, exist_ok=True)
    fname = f"{asset_id}_{req_id}.mp4"
    dst = rdir / fname
    if len(files) == 1:
        shutil.copy2(files[0], dst)
    else:
        lst = AUDIO_DIR / f"concat_{req_id}.txt"
        lst.write_text("\n".join(f"file '{str(p)}'" for p in files), encoding="utf-8")
        subprocess.run([FFMPEG_BIN, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(dst)], check=True)

    expr_st = str(body.get("expr_state") or "warm_smile")
    v_def, a_def = EXPR_VA_DEFAULTS.get(expr_st, (0.45, 0.20))
    reg.setdefault("assets", []).append({
        "asset_id": asset_id,
        "role_id": role_id,
        "rel_path": f"{role_id}/{fname}",
        "title_zh": str(body.get("title_zh") or info.get("label") or "导演精选演出")[:24],
        "macro_state": str(body.get("macro_state") or "CHAT_READY"),
        "plate_group": "DIRECTOR_VAULT",
        "family": "signature_charm",
        "action_id": f"dir_{req_id}",
        "start_pose": str(body.get("start_pose") or "P_DESK_FRONT"),
        "end_pose": str(body.get("end_pose") or "P_DESK_FRONT"),
        "valence": round(float(body.get("valence", v_def)), 2),
        "arousal": round(float(body.get("arousal", a_def)), 2),
        "expr_state": expr_st,
        "energy": 1,
        "duration_s": round(float(info.get("duration_s", 5.17)), 2),
        "resolution": f"{config_state['width']}x{config_state['height']}",
        "has_audio": bool(body.get("has_audio", False)),
        "mouth_clear": True,
        "can_interrupt": "immediate",
        "cooldown_s": 30,
        "weight": 1.1,
        "trigger_intent": "",
        "speech_text": "",
        "loop_ssim": 0.96,
        "qc_score": 95.0,
        "tags": ["director_vault", expr_st],
    })
    reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    engine.scan_idle_vault_sync()
    await broadcast(_role_state_payload("graph_ready"))
    return JSONResponse({"ok": True, "asset_id": asset_id, "saved": f"{role_id}/{fname}", "idle_count": len(engine.role_idle_clips.get(role_id, []))})


@app.post("/api/bake_asset")
async def api_bake_asset(body: dict):
    """V5.5 1K Pre-Baking Studio: bakes reusable PREBAKED_STORY / PREBAKED_FAQ assets using local IndexTTS-2 + H3 4-step!"""
    global busy_generating
    if busy_generating:
        return JSONResponse({"ok": False, "error": "GPU busy"}, status_code=409)
    role_id = str(body.get("role_id") or engine.active_role_id)
    asset_id = str(body.get("asset_id") or f"M01-BK-{uuid.uuid4().hex[:4]}").strip()
    title_zh = str(body.get("title_zh") or asset_id)
    speech_text = str(body.get("speech_text") or "").strip()
    if not speech_text:
        return JSONResponse({"ok": False, "error": "speech_text required"}, status_code=400)
    plate_group = str(body.get("plate_group") or "PREBAKED_STORY")
    macro_state = str(body.get("macro_state") or ("READ_STORY" if plate_group == "PREBAKED_STORY" else "CHAT_READY"))
    pose = str(body.get("pose") or ("P_STORY_READ" if macro_state == "READ_STORY" else "P_DESK_FRONT"))
    anchor_img = str(body.get("anchor_img") or (f"pack_anchor_{role_id}_story_read.png" if pose == "P_STORY_READ" else f"pack_anchor_{role_id}.png"))
    if not (COMFY_INPUT_DIR / anchor_img).exists():
        anchor_img = f"pack_anchor_{role_id}.png"
    mood = str(body.get("mood") or ("story" if macro_state == "READ_STORY" else "happy"))
    width = int(body.get("width", 768))
    height = int(body.get("height", 1024))
    steps = int(body.get("steps", 4))
    action_body = str(body.get("action_body") or (
        "remains calmly in her serene downward-gazing reading posture looking softly at her open storybook on the desk, speaking gently and expressively with accurate lip-sync matching the audio track, natural blinking and subtle peaceful nods, returning smoothly to her opening reading posture"
        if pose == "P_STORY_READ"
        else "looks warmly and naturally straight into the camera with bright sincere eyes and gentle welcoming smile, speaking clearly with accurate lip-sync matching the audio track, natural blinking and subtle nods, returning smoothly to her opening desk posture"
    ))

    busy_generating = True
    try:
        tts_info = await asyncio.to_thread(engine.synthesize_indextts_sync, speech_text, mood, role_id)
        if not tts_info.get("ok"):
            return JSONResponse({"ok": False, "error": f"IndexTTS-2 failed: {tts_info.get('error')}"}, status_code=500)
        wins = engine._plan_streaming_windows(tts_info["duration_s"], fps=24, overlap=5)
        total_bake_frames = sum(w["played_f"] for w in wins)
        cid = uuid.uuid4().hex[:6]
        bake_wav = COMFY_INPUT_DIR / f"v55_bake_{cid}.wav"
        await asyncio.to_thread(engine._pad_wav_exact_frames_sync, tts_info["wav_path"], total_bake_frames, bake_wav)
        meta = VIP_ROLES_META.get(role_id, {"subject_desc": "The attractive young Chinese female streamer from <Picture 1>"})
        base_seed = int(time.time() * 1000) % 1_900_000_000
        prev_raw = None
        prev_len = 124
        cum_s = 0.0
        chunk_files: List[Path] = []
        for w in wins:
            wi, wlen, skip_f = w["win_idx"], w["length"], w["play_skip_f"]
            a_start = w["audio_start_f"] / 24.0
            a_dur = wlen / 24.0
            play_dur = w["played_f"] / 24.0
            g = engine.build_tier12_window_graph(
                anchor_img=anchor_img,
                subject_desc=meta["subject_desc"],
                mood=mood,
                seed=base_seed + wi * 19,
                prefix=f"bake_{asset_id}_{cid}_w{wi}",
                width=width,
                height=height,
                length=wlen,
                steps=steps,
                overlap_video_remote_path=prev_raw,
                prev_length=prev_len,
                end_img=anchor_img if w["is_last"] else None,
                external_audio_name=bake_wav.name,
                external_audio_start_s=a_start,
                external_audio_dur_s=a_dur + 0.04,
                custom_action_body=action_body,
                camera_mode="fixed_desk",
            )
            r = await asyncio.to_thread(engine._run_comfy_prompt_sync, g, 300)
            raw_mp4 = r["mp4"]
            prev_raw = str(raw_mp4)
            prev_len = await asyncio.to_thread(engine._probe_video_frame_count_sync, raw_mp4, wlen)
            cf = AUDIO_DIR / f"bake_{asset_id}_{cid}_c{wi}.mp4"
            await asyncio.to_thread(engine._prepare_playable_chunk_sync, raw_mp4, cf, skip_f, bake_wav, cum_s, play_dur)
            chunk_files.append(cf)
            cum_s += play_dur

        rdir = IDLE_VAULT_DIR / role_id
        rdir.mkdir(parents=True, exist_ok=True)
        fname = f"{asset_id}.mp4"
        dst = rdir / fname
        if len(chunk_files) == 1:
            shutil.copy2(chunk_files[0], dst)
        else:
            lst = AUDIO_DIR / f"bake_concat_{cid}.txt"
            lst.write_text("\n".join(f"file '{str(p)}'" for p in chunk_files), encoding="utf-8")
            subprocess.run([FFMPEG_BIN, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(dst)], check=True)
        for cf in chunk_files:
            try:
                cf.unlink()
            except Exception:
                pass

        reg_path = IDLE_VAULT_DIR / "v55_asset_registry.json"
        reg = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {"version": "v5.5-pose-emotion-registry", "assets": []}
        reg["assets"] = [a for a in reg.get("assets", []) if a.get("asset_id") != asset_id]
        expr_st = str(body.get("expr_state") or ("neutral_calm" if macro_state == "READ_STORY" else "warm_smile"))
        v_def, a_def = EXPR_VA_DEFAULTS.get(expr_st, (0.20, -0.15))
        entry = {
            "asset_id": asset_id,
            "role_id": role_id,
            "rel_path": f"{role_id}/{fname}",
            "title_zh": title_zh,
            "macro_state": macro_state,
            "plate_group": plate_group,
            "family": "prebaked_story" if plate_group == "PREBAKED_STORY" else "prebaked_faq",
            "action_id": asset_id,
            "start_pose": pose,
            "end_pose": pose,
            "valence": round(float(body.get("valence", v_def)), 2),
            "arousal": round(float(body.get("arousal", a_def)), 2),
            "expr_state": expr_st,
            "energy": 0 if macro_state == "READ_STORY" else 1,
            "duration_s": round(cum_s, 2),
            "resolution": f"{width}x{height}",
            "has_audio": True,
            "mouth_clear": True,
            "can_interrupt": "immediate" if macro_state == "READ_STORY" else "end_of_clip",
            "cooldown_s": 0 if macro_state == "READ_STORY" else 20,
            "weight": 1.0,
            "trigger_intent": str(body.get("trigger_intent") or ""),
            "speech_text": speech_text,
            "loop_ssim": 0.99,
            "qc_score": 98.0,
            "tags": [plate_group.lower(), pose.lower(), "prebaked_indextts2"],
        }
        reg["assets"].append(entry)
        reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
        engine.scan_idle_vault_sync()
        await broadcast(_role_state_payload("graph_ready"))
        return JSONResponse({"ok": True, "asset": entry, "url": f"/idle/{role_id}/{fname}", "size_kb": round(dst.stat().st_size / 1024, 1)})
    finally:
        busy_generating = False


@app.post("/api/gift")
async def api_gift(body: dict):
    user = str(body.get("user", "小宇")).strip()[:20] or "小宇"
    gift = str(body.get("gift", "🌹 玫瑰花")).strip()[:30]
    rid = await enqueue_event("gift", user, gift, config_state["mode"])
    return JSONResponse({"ok": True, "req_id": rid})


@app.post("/api/switch_role")
async def api_switch_role(body: dict):
    rid = str(body.get("role_id", "")).strip()
    if rid not in VIP_ROLES_META:
        return JSONResponse({"ok": False, "error": f"Unknown role: {rid}"}, status_code=400)
    engine.active_role_id = rid
    has_story = any(c.get("macro_state") == "READ_STORY" for c in engine.role_idle_clips.get(rid, []))
    emotion_va.set_role_baseline(load_soul_card(rid), has_story_pose=has_story)
    payload = _role_state_payload("graph_ready")
    await broadcast(payload)
    return JSONResponse({
        "ok": True,
        "role_id": rid,
        "display_name": payload["display_name"],
        "role_label": payload["role_label"],
        "idle_count": len(payload["idle_clips"]),
        "va_state": emotion_va.snapshot(),
    })


@app.get("/api/memory")
async def api_memory():
    return JSONResponse(mem_db.summary(engine.active_role_id))


@app.post("/api/lore")
async def api_lore(body: dict):
    mem_db.set_persona_text(engine.active_role_id, str(body.get("lore", "")))
    return JSONResponse({"ok": True})


@app.delete("/api/memory/fact/{fact_id}")
async def api_del_fact(fact_id: int):
    mem_db.delete_fact(fact_id)
    return JSONResponse({"ok": True})


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    clients.append(ws)
    try:
        await ws.send_text(json.dumps(_role_state_payload("init"), ensure_ascii=False))
        while True:
            raw = await ws.receive_text()
            d = json.loads(raw)
            t = d.get("type")
            if t == "danmaku":
                txt = str(d.get("text", "")).strip()[:300]
                if txt:
                    extra = {k: d[k] for k in ("target_sec", "dir_steps", "loop_back", "dir_speech") if k in d}
                    user = str(d.get("user", "小宇")).strip()[:20] or "小宇"
                    await enqueue_event("danmaku", user, txt, str(d.get("mode") or config_state["mode"]), extra=extra)
            elif t == "gift":
                await enqueue_event("gift", str(d.get("user", "小宇"))[:20], str(d.get("gift", "🌹 玫瑰花"))[:30], str(d.get("mode") or config_state["mode"]))
            elif t == "config":
                for k in ("mode", "voice_engine", "book_id", "custom_story", "auto_host", "brain_mode", "api_base", "api_model", "api_key", "custom_persona", "playback_mode", "director_target_sec", "director_steps", "director_loop_back", "restraint_mode", "broadcast_show_mode", "public_cooldown_s", "auto_return_story_s"):
                    if k in d:
                        config_state[k] = d[k]
                if "width" in d and "height" in d:
                    config_state["width"] = int(d["width"])
                    config_state["height"] = int(d["height"])
                if "steps" in d:
                    config_state["steps"] = int(d["steps"])
                if "broadcast_show_mode" in d:
                    if d["broadcast_show_mode"]:
                        emotion_va.macro_state = "CHAT_READY"
                        emotion_va.current_pose = "P_DESK_FRONT"
                        emotion_va.last_interaction_ts = time.time()
                    await broadcast({"type": "config_sync", "config": dict(config_state), "va_state": emotion_va.snapshot()})
            elif t == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        if ws in clients:
            clients.remove(ws)


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8795"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
