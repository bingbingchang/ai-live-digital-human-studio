#!/usr/bin/env python3
"""
M01 苏知意 · 「木星环 75」活人感多基态管网扩产工厂 (Strict One-by-One Pipe-Flange Gated Factory v1.0)

核心铁律（绝不盲目批量堆料）：
  每生成 1 条视频（1 根管子），必须当场通过「管身画质 + 首尾真帧法兰对接」双门禁才会入网：
    1. 管身画质 PASS（清晰度 >= 280，静态墙面漂移 <= 2.2，单帧突跳 <= 1.25，色偏 <= 2.8，键盘稳态 >= 0.78）
    2. 管头真帧对接 PASS（至少能被库中 1 条已入网管子的真实尾帧合法接上：SSIM>=0.91, Face>=0.85, dY<=0.65, dE<=3.0, Flow<=2.4px）
    3. 管尾真帧对接 PASS（非新基态铸造管：至少能合法接上库中 1 条已入网管子的真实首帧）
    4. 任意一项不达标 -> 当场拒收并自动换种子重烤（最多 3 轮），达标才写入注册表并进入下一条！

分两波严格验证：
  --wave habits          : 9 条「活生生的人味小动作 / 发呆 / 习惯 + 第 4 低能基态 B0_3 单手托腮小憩」
  --wave events_commerce : 11 条「意外小插曲（喝温水/听见声响张望/害羞捂脸/忍不住敲轴ASMR/发呆回神迎新）+ 键盘展示 + 秒回FAQ + 成交致谢」
"""
import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
FASHION_DIR = BASE.parent / "ecommerce_fashion_m01"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(FASHION_DIR))

import bake_wardrobe_and_ec02 as eng  # noqa: E402
import bake_jupiter_pilot as jp  # noqa: E402
import pipe_inspector as pi  # noqa: E402

REG_PATH = BASE / "registry_jupiter_pilot.json"
ANCHORS_DIR = BASE / "anchors"
CLIPS_DIR = BASE / "pilot_clips_1k"
QC_DIR = BASE / "qc"

BASIN_META = {
    "B0_0": ("基态0 · 自然正坐", "anchors/anchor_M01_jupiter_B0_center.png", "pack_anchor_M01_jupiter_B0_0_center.png"),
    "B0_1": ("基态1 · 轻搭木星旋钮", "anchors/anchor_M01_jupiter_B0_1_keys.png", "pack_anchor_M01_jupiter_B0_1_keys.png"),
    "B0_2": ("基态2 · 微倾聆听弹幕", "anchors/anchor_M01_jupiter_B0_2_listen.png", "pack_anchor_M01_jupiter_B0_2_listen.png"),
    "B0_3": ("基态3 · 单手托腮小憩", "anchors/anchor_M01_jupiter_B0_3_chin.png", "pack_anchor_M01_jupiter_B0_3_chin.png"),
}


# ---------------------------------------------------------------------------
# Wave 1: 9 Living Human Micro-Habits, Daydreams & 4th Basin B0_3 (托腮小憩)
# ---------------------------------------------------------------------------
WAVE_HABITS: List[Dict[str, Any]] = [
    {
        "asset_id": "KBD-ID-01",
        "title_zh": "小习惯01·轻撩耳发温柔看弹幕 (B0→B2)",
        "plate_group": "HUMAN_HABIT",
        "start_pose": "B0_0",
        "end_pose": "B0_2",
        "kind": "silent",
        "frames": 124,
        "seed": 81011,
        "action": (
            "stays calmly seated behind the desk while the Jupiter Ring 75 keyboard rests steadily on the felt desk mat, "
            "lifts her right hand gracefully to gently tuck a stray strand of long dark brown hair behind her right ear, "
            "blinks softly, then lowers her hand to the mat and leans slightly forward with a warm gentle tilted gaze reading viewer comments"
        ),
    },
    {
        "asset_id": "KBD-ID-02",
        "title_zh": "发呆小憩02·望向窗外短暂放空后回神甜笑 (B2→B1)",
        "plate_group": "HUMAN_HABIT",
        "start_pose": "B0_2",
        "end_pose": "B0_1",
        "kind": "silent",
        "frames": 124,
        "seed": 81022,
        "action": (
            "starts from her cozy slightly tilted listening posture, drifts her eyes softly off to the right side of the room in a peaceful two-second daydream, "
            "blinks calmly, then turns her gaze warmly back to the camera with an endearing shy smile and rests her right fingertips gently near the champagne-gold rotary knob on the keyboard"
        ),
    },
    {
        "asset_id": "KBD-ID-03",
        "title_zh": "小习惯03·无意识把玩木星旋钮解压 (B1→B0)",
        "plate_group": "HUMAN_HABIT",
        "start_pose": "B0_1",
        "end_pose": "B0_0",
        "kind": "silent",
        "frames": 124,
        "seed": 81033,
        "action": (
            "starting with her right fingers near the circular champagne-gold rotary knob, absent-mindedly rotates the metallic knob back and forth twice with her fingertips as a relaxing tactile fidget habit, "
            "smiles softly to herself looking down briefly at the knob then back to camera, and calmly slides both hands back beside the keyboard in her centered resting posture"
        ),
    },
    {
        "asset_id": "KBD-ID-04",
        "title_zh": "小动作04·轻松活动肩颈手腕缓一缓 (B0→B0)",
        "plate_group": "HUMAN_HABIT",
        "start_pose": "B0_0",
        "end_pose": "B0_0",
        "kind": "silent",
        "frames": 124,
        "seed": 81044,
        "action": (
            "remains seated comfortably behind the steady Jupiter Ring 75 keyboard, gently rolls her shoulders in a relaxed little breather and softly flexes her wrists just above the grey felt desk mat like a real streamer stretching briefly between chats, "
            "gives a warm relaxed smile to the camera and settles calmly back with both hands resting on the mat"
        ),
    },
    {
        "asset_id": "KBD-ID-05",
        "title_zh": "小习惯05·轻理毛衣袖口与银心锁骨链 (B2→B0)",
        "plate_group": "HUMAN_HABIT",
        "start_pose": "B0_2",
        "end_pose": "B0_0",
        "kind": "silent",
        "frames": 124,
        "seed": 81055,
        "action": (
            "starting from her relaxed forward-tilted posture, straightens gently, casually touches her delicate silver heart necklace with two fingertips and smooths the cuff of her oatmeal knit sweater sleeve naturally, "
            "smiles warmly straight into the lens and rests both hands calmly on either side of the keyboard"
        ),
    },
    {
        "asset_id": "KBD-ID-06",
        "title_zh": "铸造基态B0_3·悠闲单手轻托腮准备发呆 (B0→B3)",
        "plate_group": "HUMAN_HABIT",
        "start_pose": "B0_0",
        "end_pose": "B0_3",
        "kind": "silent",
        "frames": 114,
        "seed": 81066,
        "mint_end_basin": "B0_3",
        "action": (
            "remains calmly seated behind the steady Jupiter Ring 75 keyboard on the desk mat, relaxes her posture and gently brings her right elbow onto the grey desk mat behind the keyboard to lightly prop her right cheek and chin softly in her right hand while her left hand rests calmly beside the left edge of the keyboard, "
            "settling peacefully into a cozy relaxed chin-rest daydreaming posture with a sweet gentle smile facing the camera"
        ),
    },
    {
        "asset_id": "KBD-ID-07",
        "title_zh": "发呆小憩07·单手托腮静静放空微微晃头 (B3→B3)",
        "plate_group": "HUMAN_HABIT",
        "start_pose": "B0_3",
        "end_pose": "B0_3",
        "kind": "silent",
        "frames": 124,
        "seed": 81777,
        "action": (
            "remains peacefully in her cozy chin-rest posture with her cheek lightly supported by her right hand and the Jupiter Ring 75 keyboard completely steady on the desk mat, "
            "blinks softly with dreamy relaxed eyes, sways her head very subtly from side to side as if humming softly inside with a sweet serene closed-lip smile, returning smoothly to the opening chin-rest posture"
        ),
    },
    {
        "asset_id": "KBD-ID-08",
        "title_zh": "活人互动08·托腮看弹幕突然被逗乐笑弯眼 (B3→B2)",
        "plate_group": "HUMAN_HABIT",
        "start_pose": "B0_3",
        "end_pose": "B0_2",
        "kind": "silent",
        "frames": 114,
        "seed": 81088,
        "action": (
            "starting from her cozy chin-rest daydream posture, notices an amusing viewer comment on screen, her eyes crinkle brightly into a genuine amused closed-lip smile as she lowers her right hand smoothly back to the grey desk mat "
            "and leans gently into her warm tilted listening posture facing the camera"
        ),
    },
    {
        "asset_id": "KBD-ID-09",
        "title_zh": "小习惯09·轻敲两下焦糖空格键后转托腮发呆 (B1→B3)",
        "plate_group": "HUMAN_HABIT",
        "start_pose": "B0_1",
        "end_pose": "B0_3",
        "kind": "silent",
        "frames": 114,
        "seed": 81099,
        "action": (
            "starting with her right hand beside the keyboard, reaches gently to give the warm caramel spacebar two casual soft taps with her fingers, "
            "then relaxes comfortably propping her right cheek softly in her right hand with her elbow resting on the grey desk mat into the cozy chin-rest posture"
        ),
    },
]


# ---------------------------------------------------------------------------
# Wave 2: 11 Unexpected Moments + Keyboard Demos + Instant FAQs + Order Reaction
# ---------------------------------------------------------------------------
WAVE_EVENTS_COMMERCE: List[Dict[str, Any]] = [
    {
        "asset_id": "KBD-EV-01",
        "title_zh": "意外事件01·听到窗外动静好奇扭头张望再笑聊 (B0→B2)",
        "plate_group": "SURPRISE_EVENT",
        "start_pose": "B0_0",
        "end_pose": "B0_2",
        "kind": "voiced",
        "mood": "surprised",
        "speech_text": "咦窗外刚才飞过去一只小鸟吗，吓我一跳哈哈！",
        "seed": 82511,
        "action": (
            "remains seated behind the steady Jupiter Ring 75 keyboard, suddenly hears a cute little sound to the right, glances curiously off-frame right with wide bright surprised eyes, "
            "then turns back to the camera laughing warmly while speaking with accurate Chinese lip-sync and gentle amused gestures, settling cleanly into her cozy tilted listening posture"
        ),
    },
    {
        "asset_id": "KBD-EV-02",
        "title_zh": "意外插曲02·悄悄端起奶白陶瓷杯抿一口温水润嗓 (B2→B0)",
        "plate_group": "SURPRISE_EVENT",
        "start_pose": "B0_2",
        "end_pose": "B0_0",
        "kind": "silent",
        "frames": 130,
        "seed": 82022,
        "action": (
            "starting from her tilted listening posture behind the steady Jupiter Ring 75 keyboard, glances warmly at camera with a polite little smile, "
            "reaches smoothly to the right edge of the desk to pick up a minimalist matte cream ceramic mug, takes one dainty small sip of warm water to soothe her throat, "
            "sets the ceramic mug neatly back off-frame right, and settles calmly back upright with both hands resting beside the keyboard"
        ),
    },
    {
        "asset_id": "KBD-EV-03",
        "title_zh": "意外插曲03·被弹幕猛夸颜值害羞捂颊偷笑 (B0→B1)",
        "plate_group": "SURPRISE_EVENT",
        "start_pose": "B0_0",
        "end_pose": "B0_1",
        "kind": "silent",
        "frames": 124,
        "seed": 82033,
        "action": (
            "remains seated behind the steady Jupiter Ring 75 keyboard, reads a sweet flattering comment from viewers, her eyes crinkle happily with genuine shy delight, "
            "lifts her right hand lightly near her rosy cheek with a cute modest giggle and closed-lip smile, then lowers her right fingertips gracefully to rest near the golden rotary knob"
        ),
    },
    {
        "asset_id": "KBD-EV-04",
        "title_zh": "意外插曲04·忍不住现场沉浸式“哒哒哒”敲键盘试音 (B1→B0)",
        "plate_group": "SURPRISE_EVENT",
        "start_pose": "B0_1",
        "end_pose": "B0_0",
        "kind": "voiced",
        "mood": "happy",
        "speech_text": "忍不住给你们敲两下听听，这个木星轴声音超解压！",
        "seed": 82544,
        "action": (
            "starting from her fingers beside the keyboard, smiles playfully speaking with accurate Chinese lip-sync, brings both hands lightly onto the creamy-ivory keycaps to tap a brisk satisfying burst of typing across the keys and caramel spacebar, "
            "looks up grinning brightly at the camera and settles cleanly with both hands resting beside the steady keyboard"
        ),
    },
    {
        "asset_id": "KBD-EV-05",
        "title_zh": "意外插曲05·托腮发呆突然发现新观众进房惊喜挥手 (B3→B0)",
        "plate_group": "SURPRISE_EVENT",
        "start_pose": "B0_3",
        "end_pose": "B0_0",
        "kind": "voiced",
        "mood": "happy",
        "speech_text": "呀刚发了会儿呆，欢迎新进来的宝子们随便逛呀！",
        "seed": 82555,
        "action": (
            "starting from her peaceful chin-rest daydream posture, blinks noticing new viewers just entered the livestream, eyes brighten warmly as she lowers her hand and gives a friendly welcoming wave to the camera while speaking clearly with accurate Chinese lip-sync, "
            "settling smoothly upright with both hands resting calmly beside the steady keyboard"
        ),
    },
    {
        "asset_id": "KBD-SH-01",
        "title_zh": "产品展示01·双手轻快盲打展示按键回弹手感 (B1→B1)",
        "plate_group": "PRODUCT_SHOWCASE",
        "start_pose": "B0_1",
        "end_pose": "B0_1",
        "kind": "silent",
        "frames": 130,
        "seed": 82066,
        "action": (
            "starting with her hand beside the Jupiter Ring 75 keyboard, places both hands naturally over the creamy white and caramel keycaps and types a crisp rhythmic natural burst of keystrokes with flexible five-finger movement while glancing down at the keys then warmly up at the camera with a satisfied closed-lip smile, "
            "returning smoothly to her opening ready posture beside the golden rotary knob"
        ),
    },
    {
        "asset_id": "KBD-SH-02",
        "title_zh": "产品展示02·双手轻托木星环75微倾展示铝坨坨边框与旋钮 (B0→B0)",
        "plate_group": "PRODUCT_SHOWCASE",
        "start_pose": "B0_0",
        "end_pose": "B0_0",
        "kind": "silent",
        "frames": 130,
        "seed": 82077,
        "is_pickup": True,
        "action": (
            "gently grasps both left and right sides of the Jupiter Ring 75 aluminum mechanical keyboard with both hands, smoothly lifts it about 10 centimeters off the grey desk mat tilting it gracefully slightly toward the camera to showcase the champagne-gold metallic bezel and circular golden rotary knob under steady studio lighting, "
            "then carefully sets the keyboard squarely back flat onto its exact opening position on the felt desk mat with both hands resting beside it"
        ),
    },
    {
        "asset_id": "KBD-FQ-01",
        "title_zh": "秒回FAQ01·问打游戏延迟高不高与办公静音效果 (B2→B1)",
        "plate_group": "FAQ_INSTANT",
        "trigger_intent": "faq_gaming_latency",
        "start_pose": "B0_2",
        "end_pose": "B0_1",
        "kind": "voiced",
        "mood": "happy",
        "speech_text": "无线有线都超低延迟，打游戏跟手，办公也不吵舍友！",
        "seed": 82588,
        "action": (
            "starting from her warm forward listening posture behind the steady Jupiter Ring 75 keyboard, nods reassuringly and speaks clearly with accurate Chinese lip-sync using crisp confident hand gestures, "
            "then glides her right fingertips calmly to rest near the golden rotary knob in the ending ready posture"
        ),
    },
    {
        "asset_id": "KBD-FQ-02",
        "title_zh": "秒回FAQ02·问支不支持全键热插拔与自由DIY换键帽 (B0→B2)",
        "plate_group": "FAQ_INSTANT",
        "trigger_intent": "faq_hotswap",
        "start_pose": "B0_0",
        "end_pose": "B0_2",
        "kind": "voiced",
        "mood": "warm",
        "speech_text": "全键支持热插拔哦，想自己换轴换键帽两秒就能搞定！",
        "seed": 82599,
        "action": (
            "seated calmly behind the steady Jupiter Ring 75 keyboard, smiles warmly speaking clearly with accurate Chinese lip-sync while gesturing lightly above the keycaps to illustrate easy hot-swap customization, "
            "and smoothly relaxes into her gentle tilted listening posture facing camera"
        ),
    },
    {
        "asset_id": "KBD-FQ-03",
        "title_zh": "秒回FAQ03·问发货时效、质保与七天无理由试打 (B1→B0)",
        "plate_group": "FAQ_INSTANT",
        "trigger_intent": "faq_shipping_warranty",
        "start_pose": "B0_1",
        "end_pose": "B0_0",
        "kind": "voiced",
        "mood": "warm",
        "speech_text": "今天拍下四十八小时顺丰发出，一年只换不修质保，支持七天无理由放心试手感！",
        "seed": 82110,
        "action": (
            "starting with her hand beside the keyboard, looks sincerely straight into the lens speaking clearly with accurate Chinese lip-sync and warm trustworthy nods, "
            "then settles smoothly upright with both hands resting calmly beside the steady keyboard"
        ),
    },
    {
        "asset_id": "KBD-RE-01",
        "title_zh": "实时成交01·惊喜鼓掌感谢拍下木星环75 (B0→B1)",
        "plate_group": "LIVE_REACTION",
        "trigger_intent": "order_paid",
        "start_pose": "B0_0",
        "end_pose": "B0_1",
        "kind": "voiced",
        "mood": "excited",
        "speech_text": "哇恭喜刚拍下木星环七五的宝子！仓库马上加急发出！",
        "seed": 82521,
        "action": (
            "seated behind the steady Jupiter Ring 75 keyboard, beams with genuine surprised joy, claps her hands lightly twice in celebration while speaking excitedly with accurate Chinese lip-sync, "
            "then gracefully lets her right fingertips come to rest beside the golden rotary knob"
        ),
    },
]


def load_existing_flanges(reg: dict) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, dict]]:
    heads, tails, meta_by_id = {}, {}, {}
    for a in reg.get("assets", []):
        aid = a["asset_id"]
        mp4 = BASE / a["rel_path"]
        if not mp4.exists():
            continue
        cap = cv2.VideoCapture(str(mp4))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok0, f0 = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 1))
        okl, fl = cap.read()
        cap.release()
        if ok0 and okl and f0 is not None and fl is not None:
            heads[aid] = f0
            tails[aid] = fl
            meta_by_id[aid] = a
    return heads, tails, meta_by_id


def check_pipe_admission(
    cand_mp4: Path,
    spec: dict,
    ref_bgr: np.ndarray,
    existing_heads: Dict[str, np.ndarray],
    existing_tails: Dict[str, np.ndarray],
    existing_meta: Dict[str, dict],
) -> Tuple[bool, dict, np.ndarray, np.ndarray, str]:
    """
    Runs strict Body QC + Real-Frame Tail->Head & Head->Tail Flange Weld Check
    against already-admitted pipes in the graph BEFORE accepting this clip!
    """
    is_pickup = bool(spec.get("is_pickup", False))
    bqc, f0, fl = pi.inspect_pipe_body(cand_mp4, ref_bgr, is_pickup=is_pickup)

    # 1. Head flange check: at least 1 already-admitted pipe with matching end_pose must weld onto OUR head!
    in_welds = []
    for eid, etail in existing_tails.items():
        m = pi.evaluate_flange_weld(etail, f0)
        if m["can_connect"]:
            in_welds.append((eid, m))
    in_welds.sort(key=lambda x: x[1]["weld_score"], reverse=True)

    # 2. Tail flange check (skip only when minting a brand-new basin B0_3 that has no outgoing pipe yet!)
    minting_new = bool(spec.get("mint_end_basin")) and not (BASE / BASIN_META[spec["mint_end_basin"]][1]).exists()
    out_welds = []
    if not minting_new:
        for eid, ehead in existing_heads.items():
            m = pi.evaluate_flange_weld(fl, ehead)
            if m["can_connect"]:
                out_welds.append((eid, m))
        # Also allow self-loop check if start_pose == end_pose
        if spec["start_pose"] == spec["end_pose"]:
            m_self = pi.evaluate_flange_weld(fl, f0)
            if m_self["can_connect"]:
                out_welds.append((spec["asset_id"], m_self))
        out_welds.sort(key=lambda x: x[1]["weld_score"], reverse=True)

    reasons = []
    if not bqc["body_pass"]:
        reasons.append(f"BodyFail({bqc['body_issues']})")
    if len(in_welds) == 0:
        # Print best failed candidate to understand why
        best_in = max((pi.evaluate_flange_weld(et, f0) for et in existing_tails.values()), key=lambda m: m["weld_score"], default={})
        reasons.append(f"HeadUnwelded(best:SSIM={best_in.get('seam_ssim')},Face={best_in.get('face_ssim')},dY={best_in.get('seam_wall_dY')},dE={best_in.get('seam_dLab')},Flow={best_in.get('flow_p90_px')})")
    if not minting_new and len(out_welds) == 0:
        best_out = max((pi.evaluate_flange_weld(fl, eh) for eh in existing_heads.values()), key=lambda m: m["weld_score"], default={})
        reasons.append(f"TailUnwelded(best:SSIM={best_out.get('seam_ssim')},Face={best_out.get('face_ssim')},dY={best_out.get('seam_wall_dY')},dE={best_out.get('seam_dLab')},Flow={best_out.get('flow_p90_px')})")

    passed = len(reasons) == 0
    summary = (
        f"PASS body={bqc['body_score']} IN={len(in_welds)}({in_welds[0][0]}:{in_welds[0][1]['grade']})"
        + (f" OUT=MINT({spec['mint_end_basin']})" if minting_new else f" OUT={len(out_welds)}({out_welds[0][0]}:{out_welds[0][1]['grade']})")
        if passed
        else " | ".join(reasons)
    )
    return passed, bqc, f0, fl, summary


def bake_single_candidate(
    comfy_url: str,
    tts_url: str,
    spec: dict,
    basin_bgrs: Dict[str, np.ndarray],
    master_ref_bgr: np.ndarray,
    seed: int,
    tmp_dst: Path,
) -> dict:
    aid = spec["asset_id"]
    sp = spec["start_pose"]
    ep = spec["end_pose"]
    ref_rem = BASIN_META["B0_0"][2]
    s_rem = BASIN_META[sp][2]
    mint_basin = spec.get("mint_end_basin")
    mint_path = (BASE / BASIN_META[mint_basin][1]) if mint_basin else None
    is_minting_unlocked = bool(mint_basin and mint_path and not mint_path.exists())
    e_rem = None if is_minting_unlocked else BASIN_META[ep][2]

    s_bgr = basin_bgrs[sp]
    e_bgr = None if is_minting_unlocked else basin_bgrs[ep]

    if spec["kind"] == "silent":
        qc, _ = jp.bake_silent_clip(
            comfy_url, ref_rem, s_rem, e_rem,
            s_bgr, e_bgr, master_ref_bgr,
            aid, spec["action"], int(spec["frames"]), seed, tmp_dst,
            mint_end_png=None,
        )
        return qc
    else:
        assert e_rem is not None and e_bgr is not None
        return jp.bake_voiced_cross_basin(
            comfy_url, tts_url, ref_rem, s_rem, e_rem,
            s_bgr, e_bgr, master_ref_bgr,
            aid, spec["speech_text"], spec.get("mood", "happy"),
            spec["action"], seed, tmp_dst,
        )


def run_wave(wave_name: str, comfy_url: str, tts_url: str, max_retries: int = 3) -> None:
    specs = WAVE_HABITS if wave_name == "habits" else WAVE_EVENTS_COMMERCE
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    by_id = {a["asset_id"]: a for a in reg.get("assets", [])}

    # Load existing basin anchors & upload to ComfyUI
    basin_bgrs: Dict[str, np.ndarray] = {}
    for bk, (name_zh, rel_p, rem_name) in BASIN_META.items():
        lp = BASE / rel_p
        if lp.exists():
            bgr = cv2.imdecode(np.fromfile(str(lp), dtype=np.uint8), cv2.IMREAD_COLOR)
            assert bgr is not None
            basin_bgrs[bk] = bgr
            eng.upload_multipart(f"{comfy_url}/upload/image", "image", lp, rem_name, "image/png", {"overwrite": "true"})
    assert "B0_0" in basin_bgrs
    master_ref_bgr = basin_bgrs["B0_0"]
    eng.upload_multipart(f"{tts_url}/upload_voice", "file", eng.VOICE_LOCAL, eng.VOICE_LOCAL.name, "audio/wav")

    existing_heads, existing_tails, existing_meta = load_existing_flanges(reg)
    print(f"\n🚀 STARTING WAVE [{wave_name}] ({len(specs)} pipes) | Existing admitted flanges: {len(existing_heads)}", flush=True)

    new_qc_list: List[Tuple[str, Path]] = []

    for idx, spec in enumerate(specs, 1):
        aid = spec["asset_id"]
        sp, ep = spec["start_pose"], spec["end_pose"]
        dst = CLIPS_DIR / f"{aid}_{sp}_to_{ep}.mp4"

        if dst.exists() and aid in by_id and by_id[aid].get("pipe_qc", {}).get("admission_status") == "ADMITTED":
            print(f"[{idx}/{len(specs)}] SKIP ALREADY ADMITTED: {aid}", flush=True)
            new_qc_list.append((aid, dst))
            continue

        print(f"\n==================== [{idx}/{len(specs)}] PIPE {aid} ({sp} -> {ep}) | {spec['title_zh']} ====================", flush=True)
        admitted_ok = False
        best_candidate = None  # (score, tmp_bytes, qc, f0, fl, summary)

        for att in range(max_retries):
            cur_seed = int(spec["seed"]) + att * 211
            with tempfile.TemporaryDirectory() as td:
                tmp_mp4 = Path(td) / f"{aid}_cand_{att}.mp4"
                qc = bake_single_candidate(comfy_url, tts_url, spec, basin_bgrs, master_ref_bgr, cur_seed, tmp_mp4)
                passed, bqc, f0, fl, summary = check_pipe_admission(tmp_mp4, spec, master_ref_bgr, existing_heads, existing_tails, existing_meta)
                print(f"  🔎 [GATE attempt {att+1}/{max_retries}] {summary}", flush=True)
                raw_bytes = tmp_mp4.read_bytes()
                if best_candidate is None or bqc["body_score"] > best_candidate[0]:
                    best_candidate = (bqc["body_score"], raw_bytes, qc, f0, fl, summary)
                if passed:
                    dst.write_bytes(raw_bytes)
                    admitted_ok = True
                    break
                print(f"  ♻️ Pipe {aid} REJECTED by Flange Gate — retrying with fresh seed...", flush=True)

        assert best_candidate is not None
        if not admitted_ok:
            print(f"  ⚠️ WARNING: {aid} did not hit strict gate in {max_retries} attempts; skipping admission to preserve 100% pipe quality!", flush=True)
            continue

        _, _, qc, f0, fl, _ = best_candidate
        # If this pipe minted a brand-new basin (e.g. B0_3), save & upload the mastered basin anchor!
        mint_basin = spec.get("mint_end_basin")
        if mint_basin:
            b_name, b_rel, b_rem = BASIN_META[mint_basin]
            b_path = BASE / b_rel
            if not b_path.exists():
                ok, buf = cv2.imencode(".png", fl)
                assert ok
                b_path.write_bytes(buf.tobytes())
                basin_bgrs[mint_basin] = fl
                eng.upload_multipart(f"{comfy_url}/upload/image", "image", b_path, b_rem, "image/png", {"overwrite": "true"})
                reg.setdefault("basins", {})[mint_basin] = {"name_zh": b_name, "anchor": b_rel}
                print(f"  🌱 MINTED NEW BASIN {mint_basin} -> {b_path.name}", flush=True)

        # Admit into live head/tail cache immediately so the very next pipe can weld onto it!
        existing_heads[aid] = f0
        existing_tails[aid] = fl
        entry = {
            "asset_id": aid,
            "title_zh": spec["title_zh"],
            "plate_group": spec["plate_group"],
            "trigger_intent": spec.get("trigger_intent", ""),
            "is_pickup": bool(spec.get("is_pickup", False)),
            "start_pose": sp,
            "end_pose": ep,
            "has_audio": spec["kind"] == "voiced",
            "speech_text": spec.get("speech_text", ""),
            "rel_path": f"pilot_clips_1k/{dst.name}",
            **qc,
        }
        by_id[aid] = entry
        existing_meta[aid] = entry
        reg["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        reg["assets"] = sorted(by_id.values(), key=lambda x: x["asset_id"])
        REG_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
        new_qc_list.append((aid, dst))
        print(f"  🟢 ADMITTED {aid} into live pipe registry! (Total clips now: {len(by_id)})", flush=True)

    # Generate wave visual QC contact sheet AND run full all-pairs Pipe-Flange Inspector!
    if new_qc_list:
        eng.build_qc_sheet(new_qc_list, QC_DIR / f"jupiter_wave_{wave_name}_qc.jpg")
    print(f"\n🔩 Running full All-Pairs Pipe-Flange Inspector after Wave [{wave_name}]...", flush=True)
    pi.run_inspection(REG_PATH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True, choices=["habits", "events_commerce"])
    ap.add_argument("--comfy-url", default="https://boot-monetary-bible-newcastle.trycloudflare.com")
    ap.add_argument("--tts-url", default="https://forty-complexity-stability-checked.trycloudflare.com")
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()
    run_wave(args.wave, args.comfy_url.rstrip("/"), args.tts_url.rstrip("/"), max_retries=args.retries)


if __name__ == "__main__":
    main()
