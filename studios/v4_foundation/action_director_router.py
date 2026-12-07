"""V4.0.2 Dynamic Action-State Router & Latency-Masking Choreographer.

Turns natural viewer/developer instructions (e.g. "站起来", "站起来转一圈", "比个心", "摘下眼镜")
into a zero-dead-air, state-tree-closed-loop execution plan for Cloud G4:
  1. Checks role's `asset_registry.json` (T0_GOLD / T1_VERIFIED) first -> 0ms instant skill reuse if already learned!
  2. Estimates realistic physical duration & aligns strictly to MiniMax H3 latent frames (`frames % 17 == 5`: 90 / 124 / 158).
  3. Splits overly complex actions (e.g. stand up + full spin + sit back) into 2 non-rushed directed edges
     (`S0_BASE -> S4_TEMP` + `S4_TEMP -> S0_BASE`) so motion never looks sped-up or distorted.
  4. Plans exact frontend latency-masking timeline (pre-transition edge + in-character E=0.5 bridge speech via
     IndexTTS-2.5 + MuseTalk) so the user's ~6-9s G4 MiniMax H3 render finishes right as the bridge ends!
  5. Attaches post-playback `asset_qc_vault` admission metadata so great new actions permanently become learned skills.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from multi_soul_memory import MultiSoulMemoryDB, load_soul_card

STUDIO_DIR = Path(r"e:\AI\科大云宇宙\outputs\g4_live_assets")
PACKS_DIR = STUDIO_DIR / "role_packs"

# Exact G4 empirical latency model (measured on RTX PRO 6000 Blackwell 4-step Ref2VA SparkAttention)
G4_RENDER_SEC = {
    90: 6.4,    # 3.75s video (90 frames % 17 == 5)
    124: 8.8,   # 5.17s video (124 frames % 17 == 5)
    141: 10.2,  # 5.88s video (141 frames % 17 == 5)
}

# Built-in physical action catalog (also extensible dynamically by LLM Director JSON output!)
ACTION_PATTERNS: List[Dict[str, Any]] = [
    {
        "skill_key": "cmd:stand_up_twirl",
        "regex": r"(站起来.{0,8}(转|展示|全身|穿搭|看腿))|((转一圈|转个圈).{0,6}(看|穿搭))",
        "label_zh": "起身展示全身并优雅转身",
        "complexity": "split_two_edges",
        "required_start": "S0_BASE",
        "target_end": "S0_BASE",
        "energy": 2,
        "bridge_speech": "好呀，等我把椅子轻轻往后推一下，马上站起来转一圈给你看～",
        "edge1_prompt": "smiles playfully at the camera, pushes her chair back smoothly, and rises gracefully from her wooden desk into a poised full standing posture showing her stylish outfit and silhouette, warm indoor lighting, stationary camera",
        "edge2_prompt": "gives a graceful slow half-spin smiling charmingly toward the camera to show her outfit, then smoothly sits back down into her exact opening centered desk posture at the end",
        "reply_speech": "怎么样，今天这身穿搭还算合格吧？",
        "mood": "tease",
    },
    {
        "skill_key": "cmd:stand_up",
        "regex": r"(站起来|起立|起身|站一下|站直)",
        "label_zh": "优雅起身再落座",
        "complexity": "medium_124",
        "required_start": "S0_BASE",
        "target_end": "S0_BASE",
        "energy": 2,
        "bridge_speech": "好嘞，等姐姐把椅子推开一点，马上站起来给你看看～",
        "action_prompt": "smiles playfully, pushes her chair back slightly, smoothly stands up tall behind her wooden desk pausing naturally for a second with a confident alluring smile, then gracefully sits back down into her exact opening centered desk posture",
        "reply_speech": "站起来啦，是不是比坐着还好看一点？",
        "mood": "tease",
    },
    {
        "skill_key": "cmd:heart_gesture",
        "regex": r"(比心|比个心|爱心|发射爱心)",
        "label_zh": "双手比心互动",
        "complexity": "micro_90",
        "required_start": "S0_BASE",
        "target_end": "S0_BASE",
        "energy": 1,
        "bridge_speech": "诶，突然要看比心呀，接好咯～",
        "action_prompt": "smiles sweetly with sparkling eyes, raises both graceful hands in front of her chest to form a crisp cute heart gesture toward the camera with a playful head tilt, then smoothly lowers her hands back to her calm centered desk posture",
        "reply_speech": "给你比个大大的心，收到了没呀？",
        "mood": "happy",
    },
    {
        "skill_key": "cmd:blow_kiss",
        "regex": r"(飞吻|亲一个|么么哒)",
        "label_zh": "俏皮飞吻",
        "complexity": "micro_90",
        "required_start": "S0_BASE",
        "target_end": "S0_BASE",
        "energy": 1,
        "bridge_speech": "唔…那这次破例给你发个专属福利～",
        "action_prompt": "gives a teasing alluring wink, brings one slender hand gracefully near her lips to blow a soft playful kiss toward the lens, giggles softly, then settles smoothly back into her calm front-facing smile posture",
        "reply_speech": "接住啦，这可是今天限量版的哦～",
        "mood": "tease",
    },
    {
        "skill_key": "cmd:take_off_glasses",
        "regex": r"(摘眼镜|摘下眼镜|拿下眼镜|不戴眼镜)",
        "label_zh": "轻摘眼镜撩眸再戴回",
        "complexity": "medium_124",
        "required_start": "S0_BASE",
        "target_end": "S0_BASE",
        "energy": 1,
        "bridge_speech": "想看我不戴眼镜的样子呀？那就偷偷给你看两秒～",
        "action_prompt": "gracefully reaches up with slender fingers to gently lift off her thin gold-rimmed glasses, gazes straight into the lens with captivating unobstructed eyes and a subtle knowing smile for a beat, then smoothly slips her glasses back on returning to her exact opening posture",
        "reply_speech": "好啦，看够两秒钟，戴回去咯～",
        "mood": "tease",
    },
    {
        "skill_key": "cmd:stretch_relax",
        "regex": r"(伸懒腰|伸个懒腰|放松一下|活动一下)",
        "label_zh": "慵懒伸懒腰放松",
        "complexity": "medium_124",
        "required_start": "S0_BASE",
        "target_end": "S0_BASE",
        "energy": 1,
        "bridge_speech": "确实坐久了有点酸，刚好一起活动一下～",
        "action_prompt": "lets out a relaxed cozy smile, gently stretches both arms gracefully upward and rolls her shoulders lightly in unhurried relaxation, then smoothly lowers her hands back onto the wooden desk returning to her calm opening posture",
        "reply_speech": "啊，伸个懒腰舒服多了，你也快动动肩膀～",
        "mood": "happy",
    },
]

# Pre-transition edges needed to reach S0_BASE cleanly before an E=2 physical action
POSE_RETURN_EDGES: Dict[str, Dict[str, Any]] = {
    "S2_BOOK":   {"edge_id": "s2_to_s0_close_book",   "label": "轻合书页归位 (S2→S0)", "duration_s": 3.75},
    "S3_COFFEE": {"edge_id": "s3_to_s0_coffee_down",  "label": "轻放咖啡杯归位 (S3→S0)", "duration_s": 3.75},
    "S1_CHAT":   {"edge_id": "s1_to_s0_settle",       "label": "后靠归位基准态 (S1→S0)", "duration_s": 3.75},
}


def align_h3_frames(target_sec: float, fps: int = 24) -> int:
    """Strictly align frame count to MiniMax H3 rule: `frames % 17 == 5` (90 / 107 / 124 / 141 / 158)."""
    raw = max(56, round(target_sec * fps))
    aligned = raw + (5 - (raw % 17)) % 17
    return max(90, min(158, aligned))


def find_vault_skill(role_id: str, skill_key: str) -> Optional[Dict[str, Any]]:
    """Check if this role already has a verified T0_GOLD / T1_VERIFIED clip for this exact skill!"""
    reg_path = PACKS_DIR / role_id / "asset_registry.json"
    if not reg_path.exists():
        return None
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    best = None
    for a in reg.get("assets", []):
        if a.get("tier") not in ("T0_GOLD", "T1_VERIFIED"):
            continue
        st = a.get("state_tree", {})
        if st.get("trigger") == skill_key or skill_key in st.get("tags", []):
            if best is None or a.get("qc", {}).get("score", 0) > best.get("qc", {}).get("score", 0):
                best = a
    return best


def route_user_instruction(
    role_id: str,
    username: str,
    user_text: str,
    current_pose: str = "S0_BASE",
    mem_db: Optional[MultiSoulMemoryDB] = None,
) -> Dict[str, Any]:
    """Classify instruction into:
      - E05_FAST_SPEECH (1.2-1.6s pure speech)
      - VAULT_SKILL_REUSE (0ms instant reuse from T0_GOLD / T1_VERIFIED!)
      - DYNAMIC_H3_ACTION (parallel E=0.5 masking bridge + G4 MiniMax H3 synthesis + post-QC vaulting)
    """
    mem_db = mem_db or MultiSoulMemoryDB()
    soul = load_soul_card(role_id)

    matched = None
    for pat in ACTION_PATTERNS:
        if re.search(pat["regex"], user_text):
            matched = pat
            break

    if not matched:
        tts_cfg = mem_db.map_mood_to_indextts(role_id, "neutral")
        return {
            "route": "E05_FAST_SPEECH",
            "role_id": role_id,
            "display_name": soul["display_name"],
            "current_pose": current_pose,
            "estimated_total_latency_s": 1.5,
            "tts_config": tts_cfg,
            "note": "纯语义聊天/问答，直接走 IndexTTS-2.5 + MuseTalk E=0.5 极速开口（不占用 MiniMax H3）。",
        }

    skill_key = matched["skill_key"]
    # 1. Check T0_GOLD / T1_VERIFIED learned skill vault first!
    cached = find_vault_skill(role_id, skill_key)
    if cached:
        return {
            "route": "VAULT_SKILL_REUSE",
            "role_id": role_id,
            "skill_key": skill_key,
            "asset_id": cached["asset_id"],
            "tier": cached["tier"],
            "file_path": cached.get("abs_path") or cached.get("file_path"),
            "estimated_total_latency_s": 0.2,
            "note": "命中该角色金库已习得技能边！0 秒直接复用（可选叠加 E=0.5 换新台词）。",
        }

    # 2. Plan dynamic MiniMax H3 synthesis + seamless latency masking timeline!
    pre_edges = []
    mask_sec = 0.0
    if current_pose != matched["required_start"] and current_pose in POSE_RETURN_EDGES:
        edge = POSE_RETURN_EDGES[current_pose]
        pre_edges.append(edge)
        mask_sec += edge["duration_s"]

    # Always schedule an in-character E=0.5 bridge speech (~3.8s playback) while G4 renders in parallel
    bridge_tts = mem_db.map_mood_to_indextts(role_id, matched["mood"])
    bridge_play_s = round(max(3.0, len(matched["bridge_speech"]) * 0.19), 2)
    mask_sec += bridge_play_s

    # Check if full-body stand reference exists (optional ref_image_1 for rock-solid stand-up outfits!)
    stand_ref = PACKS_DIR / role_id / "pose_stand_ref.png"
    extra_refs = [str(stand_ref)] if stand_ref.exists() else []

    h3_jobs = []
    if matched["complexity"] == "split_two_edges":
        # Split into S0_BASE -> S4_TEMP (90f) + S4_TEMP -> S0_BASE (90f) so nothing looks rushed!
        f1 = 90
        f2 = 90
        est_first_ready_s = G4_RENDER_SEC[f1]
        h3_jobs.append({
            "step": 1, "start_pose": "S0_BASE", "end_pose": "S4_TEMP", "frames": f1, "duration_s": round(f1 / 24, 2),
            "est_g4_render_s": est_first_ready_s, "extract_end_frame": f"temp_{role_id}_s4.png",
            "extra_ref_images": extra_refs,
            "h3_prompt": matched["edge1_prompt"], "speech_zh": "",
        })
        h3_jobs.append({
            "step": 2, "start_pose": "S4_TEMP", "end_pose": "S0_BASE", "frames": f2, "duration_s": round(f2 / 24, 2),
            "est_g4_render_s": G4_RENDER_SEC[f2], "return_to_hub": True,
            "extra_ref_images": extra_refs,
            "h3_prompt": matched["edge2_prompt"], "speech_zh": matched["reply_speech"],
        })
    else:
        frames = 90 if matched["complexity"] == "micro_90" else 124
        est_first_ready_s = G4_RENDER_SEC[frames]
        h3_jobs.append({
            "step": 1, "start_pose": matched["required_start"], "end_pose": matched["target_end"],
            "frames": frames, "duration_s": round(frames / 24, 2),
            "est_g4_render_s": est_first_ready_s, "return_to_hub": True,
            "extra_ref_images": extra_refs,
            "h3_prompt": matched["action_prompt"], "speech_zh": matched["reply_speech"],
        })

    # If mask_sec < est_first_ready_s, insert 1 quick calm idle beat (e.g. act_08_idle_gaze or act_06_hum_rhythm)
    gap_s = round(est_first_ready_s - mask_sec, 2)
    extra_wait_clip = "act_06_hum_rhythm.mp4" if gap_s > 1.2 else None

    return {
        "route": "DYNAMIC_H3_ACTION",
        "role_id": role_id,
        "display_name": soul["display_name"],
        "skill_key": skill_key,
        "label_zh": matched["label_zh"],
        "complexity": matched["complexity"],
        "frontend_masking_plan": {
            "pre_transition_edges": pre_edges,
            "e05_bridge_speech": matched["bridge_speech"],
            "e05_bridge_play_s": bridge_play_s,
            "e05_bridge_tts": bridge_tts,
            "optional_filler_clip": extra_wait_clip,
            "total_masked_sec": round(mask_sec + (3.5 if extra_wait_clip else 0.0), 2),
            "est_g4_first_clip_ready_s": est_first_ready_s,
            "zero_dead_air": (mask_sec + (3.5 if extra_wait_clip else 0.0)) >= est_first_ready_s - 1.2,
        },
        "backend_h3_jobs": h3_jobs,
        "post_playback_qc_meta": {
            "start_pose": matched["required_start"],
            "end_pose": matched["target_end"],
            "energy": matched["energy"],
            "category": "learned_skill",
            "trigger": skill_key,
            "prop": "none",
            "mouth_busy": True,
            "e05_safe": False,
            "interrupt_mode": "at_end_only",
            "mute_audio": False,
            "tags": ["learned_skill", skill_key, matched["mood"]],
        },
    }


if __name__ == "__main__":
    db = MultiSoulMemoryDB()
    tests = [
        ("06_C06_glasses_intellectual_allure", "S0_BASE", "今晚加班好累呀"),
        ("06_C06_glasses_intellectual_allure", "S2_BOOK", "姐姐站起来给我看看！"),
        ("06_C06_glasses_intellectual_allure", "S0_BASE", "站起来转一圈展示全身穿搭吧"),
        ("01_C01_champagne_silk_cool_yujie", "S0_BASE", "给我比个心！"),
    ]
    for rid, pose, msg in tests:
        plan = route_user_instruction(rid, "开发者", msg, pose, db)
        print(f"\n=== TEST: [{pose}] {msg} -> {plan['route']} ===")
        if plan["route"] == "DYNAMIC_H3_ACTION":
            fm = plan["frontend_masking_plan"]
            jobs = [(j["start_pose"] + "->" + j["end_pose"], f"{j['frames']}f/{j['duration_s']}s", f"G4~{j['est_g4_render_s']}s") for j in plan["backend_h3_jobs"]]
            print("  Masking:", f"pre={len(fm['pre_transition_edges'])}, bridge='{fm['e05_bridge_speech']}' ({fm['e05_bridge_play_s']}s), filler={fm['optional_filler_clip']}, covered={fm['total_masked_sec']}s vs G4={fm['est_g4_first_clip_ready_s']}s | zero_dead_air={fm['zero_dead_air']}")
            print("  H3 Jobs:", jobs)
            print("  Post-QC:", plan["post_playback_qc_meta"]["trigger"], "-> auto vault T1_VERIFIED or discard T3")
        else:
            print(" ", plan["note"])
