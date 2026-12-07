#!/usr/bin/env python3
"""
M01 苏知意 · 7节点女装穿搭实时 AI 直播间服务端 (Live E-Commerce Studio V1.0)
- 100% 本地轻量调度（零本地 GPU 负载），直连 85 条 1K (768x1024) 像素锁母带
- 完整 7 节点物理状态树最短路径桥接（换装必走 TR-EXIT -> P_EMPTY_ROOM -> TR-ENTER，杜绝瞬移穿模）
- 智能电商弹幕 NLU 意图路由（0ms 秒回 12 条高频 FAQ / 3 款物理换装 / 3 大生活感姿态支线 / 17 个展示动作 / 成交收礼催单反应）
- 支持云端 Colab G4 Blackwell (IndexTTS-2 + MiniMax H3 4-step) 实时自定义口型接管（按当前所穿穿搭像素锁首尾帧无缝插播）
- WebSocket 实时同步导演控制台 (/) 与纯净 OBS 推流舞台 (/stage)
"""
import asyncio
import json
import math
import os
import random
import re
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
sys.path.insert(0, str(BASE))
import bake_wardrobe_and_ec02 as eng  # noqa: E402

PORT = int(os.environ.get("EC_LIVE_PORT", "8799"))
COMFY_URL = os.environ.get("EC_COMFY_URL", "https://boot-monetary-bible-newcastle.trycloudflare.com").rstrip("/")
TTS_URL = os.environ.get("EC_TTS_URL", "https://forty-complexity-stability-checked.trycloudflare.com").rstrip("/")

LIVE_GEN_DIR = BASE / "live_generated"
LIVE_GEN_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Pose Normalization & 7-Node State Tree Graph
# ---------------------------------------------------------------------------
POSE_ALIAS = {
    "P_EC_STAND_FRONT": "P_EC01_STAND",
}
SKU_ORDER = ["EC01", "EC02", "EC03"]
POSE_TO_SKU = {
    "P_EC01_STAND": "EC01",
    "P_EC02_STAND": "EC02",
    "P_EC03_STAND": "EC03",
}
SKU_TO_POSE = {v: k for k, v in POSE_TO_SKU.items()}
SUBPOSE_ENTER = {
    "P_RACK_BROWSE": "EC01-BR-RACK-001",
    "P_CLOSEUP_CHAT": "EC01-BR-CLS-001",
    "P_WATER_BREAK": "EC01-BR-WTR-001",
}
SUBPOSE_EXIT = {
    "P_RACK_BROWSE": "EC01-BR-RACK-004",
    "P_CLOSEUP_CHAT": "EC01-BR-CLS-005",
    "P_WATER_BREAK": "EC01-BR-WTR-004",
}
BRANCH_TO_SUBPOSE = {
    "rack_browse": "P_RACK_BROWSE",
    "closeup_chat": "P_CLOSEUP_CHAT",
    "water_break": "P_WATER_BREAK",
}
SKU_PRICES = {"EC01": 159, "EC02": 169, "EC03": 199}

SKU_FALLBACK_META = {
    "EC01": {
        "sku_code": "EC01",
        "link_no": "1号链接",
        "short_name": "鹅黄针织开衫套装",
        "product_title_zh": "法式温柔鹅黄细坑条短款针织开衫 + 奶白高腰垂感A字半身裙",
        "price_demo_zh": "开衫 ¥89 / 整套 ¥159",
        "unit_price": 159,
        "orig_price": 239,
        "size_guide_zh": "S(85-105斤) / M(105-120斤) / L(120-135斤)",
        "color_tag": "奶油鹅黄 + 奶白裙",
        "anchor_local": "anchors/anchor_M01_ec_look01_butter_knit.png",
        "anchor_remote": "pack_anchor_M01_ec_look01_butter_knit.png",
        "badge_color": "#f6c96c",
    },
    "EC02": {
        "sku_code": "EC02",
        "link_no": "2号链接",
        "short_name": "雾霾蓝七分袖套装",
        "product_title_zh": "法式雾霾蓝七分袖细针织开衫（叠穿白T）+ 奶白高腰垂感A字半身裙",
        "price_demo_zh": "开衫 ¥99 / 整套 ¥169",
        "unit_price": 169,
        "orig_price": 259,
        "size_guide_zh": "S(85-105斤) / M(105-120斤) / L(120-135斤)",
        "color_tag": "莫兰迪雾霾蓝 + 奶白裙",
        "anchor_local": "anchors/anchor_M01_ec_look02_misty_blue.png",
        "anchor_remote": "pack_anchor_M01_ec_look02_misty_blue.png",
        "badge_color": "#7ab6ff",
    },
    "EC03": {
        "sku_code": "EC03",
        "link_no": "3号链接",
        "short_name": "燕麦绞花毛衣+直筒牛仔裤",
        "product_title_zh": "韩系燕麦奶杏立体绞花针织毛衣 + 高腰浅复古蓝直筒显瘦牛仔裤",
        "price_demo_zh": "毛衣 ¥109 / 牛仔裤 ¥119 / 整套 ¥199",
        "unit_price": 199,
        "orig_price": 299,
        "size_guide_zh": "S(85-102斤) / M(102-118斤) / L(118-135斤)",
        "color_tag": "燕麦奶杏 + 复古浅蓝丹宁",
        "anchor_local": "anchors/anchor_M01_ec_look03_oat_jeans.png",
        "anchor_remote": "pack_anchor_M01_ec_look03_oat_jeans.png",
        "badge_color": "#e5c39c",
    },
}


def norm_pose(p: Optional[str]) -> str:
    if not p:
        return "P_EC01_STAND"
    return POSE_ALIAS.get(p, p)


class EcommerceLiveEngine:
    def __init__(self) -> None:
        self.skus: Dict[str, Dict[str, Any]] = {}
        self.by_id: Dict[str, Dict[str, Any]] = {}
        self.by_sku: Dict[str, List[Dict[str, Any]]] = {"EC01": [], "EC02": [], "EC03": []}
        self.wardrobe: List[Dict[str, Any]] = []
        self.branches: List[Dict[str, Any]] = []
        self.reactions: List[Dict[str, Any]] = []
        self.live_generated: List[Dict[str, Any]] = []
        self.subjects: Dict[str, str] = {}
        self.anchors_meta: Dict[str, Dict[str, str]] = {}

        # Live room runtime state
        self.current_pose: str = "P_EC01_STAND"
        self.wearing_sku: str = "EC01"
        self.viewers: int = 1286
        self.likes: int = 38420
        self.orders: int = 47
        self.gmv: int = 7933
        self.stock: Dict[str, int] = {"EC01": 28, "EC02": 19, "EC03": 24}
        self.danmaku_log: List[Dict[str, Any]] = []
        self.event_log: List[Dict[str, Any]] = []

        # Cloud G4 live status
        self.g4_online: bool = False
        self.g4_tts_online: bool = False
        self.g4_busy: bool = False
        self.g4_status_text: str = "检测云端 G4 Blackwell 中…"
        self.g4_anchors_uploaded: Set[str] = set()
        self.g4_voice_uploaded: bool = False
        self.g4_lock = threading.Lock()

        # Runtime settings
        self.config: Dict[str, Any] = {
            "g4_auto_fallback": False,  # When True, unmatched custom danmaku triggers live G4 H3 synthesis
            "crowd_sim": False,         # Organic background viewer joins/hearts/sample danmaku
            "comfy_url": COMFY_URL,
            "tts_url": TTS_URL,
            "api_base": "",
            "api_model": "",
            "api_key": "",
        }

        self.load_all_assets()

    def load_all_assets(self) -> None:
        self.by_id.clear()
        self.by_sku = {"EC01": [], "EC02": [], "EC03": []}
        self.wardrobe.clear()
        self.branches.clear()
        self.reactions.clear()

        cat_v3_path = BASE / "fashion_catalog_v3_statetree.json"
        if cat_v3_path.exists():
            cat_v3 = json.loads(cat_v3_path.read_text(encoding="utf-8"))
            self.subjects = cat_v3.get("subjects", {})
            self.anchors_meta = cat_v3.get("anchors", {})

        def ingest(clip: dict, default_sku: str = "") -> dict:
            c = dict(clip)
            c["start_pose"] = norm_pose(c.get("start_pose"))
            c["end_pose"] = norm_pose(c.get("end_pose"))
            if not c.get("sku_code"):
                c["sku_code"] = default_sku or POSE_TO_SKU.get(c["end_pose"], POSE_TO_SKU.get(c["start_pose"], "EC01"))
            self.by_id[c["asset_id"]] = c
            return c

        for sku_code, fn in [("EC01", "registry_EC01.json"), ("EC02", "registry_EC02.json"), ("EC03", "registry_EC03.json")]:
            meta = dict(SKU_FALLBACK_META[sku_code])
            p = BASE / fn
            if p.exists():
                raw = json.loads(p.read_text(encoding="utf-8"))
                if raw.get("sku"):
                    meta.update({k: v for k, v in raw["sku"].items() if v})
                for a in raw.get("assets", []):
                    c = ingest(a, default_sku=sku_code)
                    self.by_sku[sku_code].append(c)
            meta["pose_id"] = SKU_TO_POSE[sku_code]
            self.skus[sku_code] = meta

        for target, fn in [
            (self.wardrobe, "registry_WARDROBE.json"),
            (self.branches, "registry_BRANCHES.json"),
            (self.reactions, "registry_REACTIONS.json"),
        ]:
            p = BASE / fn
            if p.exists():
                raw = json.loads(p.read_text(encoding="utf-8"))
                for a in raw.get("assets", []):
                    target.append(ingest(a))

        # Load any previously live-generated clips on disk
        live_reg = LIVE_GEN_DIR / "live_generated_registry.json"
        if live_reg.exists():
            try:
                items = json.loads(live_reg.read_text(encoding="utf-8"))
                self.live_generated = []
                for a in items:
                    if (BASE / a.get("rel_path", "")).exists():
                        c = ingest(a)
                        self.live_generated.append(c)
            except Exception:
                pass

    def compute_bridge_path(self, from_pose: str, target_pose: str) -> List[Dict[str, Any]]:
        cur = norm_pose(from_pose)
        tgt = norm_pose(target_pose)
        if cur == tgt:
            return []
        path: List[Dict[str, Any]] = []

        # 1) Exit any sub-pose cleanly back to P_EC01_STAND
        if cur in SUBPOSE_EXIT and SUBPOSE_EXIT[cur] in self.by_id:
            path.append(self.by_id[SUBPOSE_EXIT[cur]])
            cur = "P_EC01_STAND"
            if cur == tgt:
                return path

        # 2) Determine desired standing pose before entering a sub-pose
        target_is_sub = tgt in SUBPOSE_ENTER
        desired_stand = "P_EC01_STAND" if target_is_sub else tgt

        # 3) Outfit <-> Empty Room <-> Outfit physical wardrobe transition
        if cur != desired_stand:
            if cur != "P_EMPTY_ROOM" and cur in POSE_TO_SKU:
                ex_id = f"{POSE_TO_SKU[cur]}-TR-EXIT"
                if ex_id in self.by_id:
                    path.append(self.by_id[ex_id])
                    cur = "P_EMPTY_ROOM"
            if cur == "P_EMPTY_ROOM" and desired_stand == "P_EMPTY_ROOM":
                emp = self.by_id.get("EC-EMP-002") or self.by_id.get("EC-EMP-001")
                if emp:
                    path.append(emp)
                return path
            if cur == "P_EMPTY_ROOM" and desired_stand in POSE_TO_SKU:
                emp = self.by_id.get("EC-EMP-002") or self.by_id.get("EC-EMP-001")
                if emp:
                    path.append(emp)
                en_id = f"{POSE_TO_SKU[desired_stand]}-TR-ENTER"
                if en_id in self.by_id:
                    path.append(self.by_id[en_id])
                    cur = desired_stand

        # 4) Enter requested sub-pose
        if target_is_sub and cur == "P_EC01_STAND":
            en_sub = self.by_id.get(SUBPOSE_ENTER[tgt])
            if en_sub:
                path.append(en_sub)
        return path

    def get_group(self, sku_code: str, group: str) -> List[Dict[str, Any]]:
        return [a for a in self.by_sku.get(sku_code, []) if a.get("plate_group") == group]

    def get_branch_arc(self, branch_key: str) -> List[Dict[str, Any]]:
        return [a for a in self.branches if a.get("branch_key") == branch_key]

    def _pick_faq(self, text: str, sku: str) -> Optional[Tuple[Dict[str, Any], str]]:
        # Check explicit cross-SKU mentions first
        if any(k in text for k in ("对比", "纠结", "选哪个", "哪个好看", "黄还是蓝", "蓝还是黄", "两个颜色")):
            return self.by_id.get("EC02-FQ-001"), "双色对比选款 FAQ"
        if any(k in text for k in ("白t", "白T", "内搭", "送不送", "领口", "露不露", "走光", "单穿")):
            return self.by_id.get("EC02-FQ-002"), "内搭白T与领口 FAQ"
        if any(k in text for k in ("手臂", "拜拜肉", "宽肩", "溜肩", "七分袖", "胳膊")):
            return self.by_id.get("EC02-FQ-003"), "七分袖显瘦肩臂 FAQ"
        if any(k in text for k in ("腿粗", "梨形", "o型", "O型", "x型", "X型", "腿直", "腿型", "大腿", "胯宽")) and ("裤" in text or sku == "EC03"):
            return self.by_id.get("EC03-FQ-001"), "直筒牛仔裤修饰腿型 FAQ"
        if any(k in text for k in ("硬不硬", "勒肚子", "勒不勒", "卡裆", "弹性", "软不软", "牛仔布")) and ("裤" in text or sku == "EC03"):
            return self.by_id.get("EC03-FQ-002"), "牛仔裤舒适微弹 FAQ"
        if any(k in text for k in ("裤长", "拖地", "小个子", "高个子", "155", "158", "170", "172")) and ("裤" in text or sku == "EC03"):
            return self.by_id.get("EC03-FQ-003"), "牛仔裤身高裤长 FAQ"
        if any(k in text for k in ("扎人", "扎不扎", "刺挠", "绞花", "毛衣起球", "贴身穿")) and ("毛衣" in text or "燕麦" in text or sku == "EC03"):
            return self.by_id.get("EC03-FQ-004"), "燕麦绞花毛衣亲肤 FAQ"

        # Current-SKU aware general e-commerce FAQs
        if any(k in text for k in ("发货", "几天", "快递", "运费险", "退换", "售后", "包邮", "退货")):
            cid = "EC02-FQ-004" if sku == "EC02" else "EC01-FQ-003"
            return self.by_id.get(cid), "发货时效与运费险保障 FAQ"
        if any(k in text for k in ("缩水", "掉色", "机洗", "手洗", "怎么洗", "洗了")):
            cid = "EC02-FQ-004" if sku == "EC02" else "EC01-FQ-002"
            return self.by_id.get(cid), "洗涤缩水与面料耐穿 FAQ"
        if any(k in text for k in ("起球", "透不透", "透吗", "质量", "面料", "材质", "变形")):
            if sku == "EC03":
                return self.by_id.get("EC03-FQ-004"), "燕麦毛衣面料亲肤不起球 FAQ"
            return self.by_id.get("EC01-FQ-002"), "面料起球与奶白裙防透 FAQ"
        if any(k in text for k in ("显黑", "显白", "黄皮", "黑皮", "冷白皮", "色差", "滤镜", "颜色")):
            if sku == "EC02":
                return self.by_id.get("EC02-SP-002"), "雾霾蓝显白不挑肤色讲解"
            return self.by_id.get("EC01-FQ-004"), "黄黑皮显白与自然光色差 FAQ"
        if any(k in text for k in ("尺码", "多大", "穿什么码", "穿几码", "身高", "体重", "斤", "腰围", "臀围", "160", "165", "155", "158", "170", "微胖", "s码", "m码", "l码", "S码", "M码", "L码")):
            if sku == "EC03":
                return self.by_id.get("EC03-FQ-003") if any(h in text for h in ("155", "158", "170", "高", "矮", "拖地")) else self.by_id.get("EC03-SP-005"), "3号裤装透明选码指导"
            if sku == "EC02":
                return self.by_id.get("EC02-SP-005"), "2号雾霾蓝选码参考"
            return self.by_id.get("EC01-FQ-001"), "身高体重精准选码 FAQ"
        return None

    def route_danmaku(self, user: str, text: str, current_sku: Optional[str] = None) -> Dict[str, Any]:
        """0ms Intelligent E-Commerce State-Tree Intent Router across all 85 pixel-locked clips."""
        sku = current_sku or self.wearing_sku or "EC01"
        t = text.strip()
        tl = t.lower()

        # 1) Explicit Physical Outfit Switching
        ask_switch = any(k in t for k in ("换", "试穿", "看看", "看下", "穿一下", "切换", "展示", "上身"))
        if any(k in t for k in ("2号", "二号", "雾霾蓝", "蓝色", "蓝开衫", "蓝那件")) and (ask_switch or sku != "EC02") and not any(k in t for k in ("对比", "纠结", "选哪个", "黄还是蓝")):
            if sku != "EC02" or ask_switch:
                intro = self.by_id.get("EC02-SP-001")
                return {
                    "matched": True, "route_type": "switch_sku", "target_sku": "EC02",
                    "reason": "物理离场换装 → 2号雾霾蓝套装",
                    "clips": [intro] if intro else [],
                    "host_note": f"收到 {user}！马上走去试衣间换上 2 号莫兰迪雾霾蓝给你看～",
                }
        if any(k in t for k in ("3号", "三号", "燕麦", "牛仔裤", "裤装", "绞花", "毛衣配裤")) and (ask_switch or sku != "EC03") and not any(k in t for k in ("腿粗", "硬不硬", "勒肚子", "拖地", "扎人")):
            if sku != "EC03" or ask_switch:
                intro = self.by_id.get("EC03-SP-001")
                return {
                    "matched": True, "route_type": "switch_sku", "target_sku": "EC03",
                    "reason": "物理离场换装 → 3号燕麦绞花+直筒牛仔裤",
                    "clips": [intro] if intro else [],
                    "host_note": f"好的 {user}！这就去试衣间换 3 号韩系燕麦毛衣+直筒牛仔裤～",
                }
        if any(k in t for k in ("1号", "一号", "鹅黄", "奶油黄", "黄开衫", "换回")) and (ask_switch or sku != "EC01") and not any(k in t for k in ("对比", "纠结", "选哪个", "黄还是蓝", "拍了", "下单")):
            if sku != "EC01" or ask_switch:
                intro = self.by_id.get("EC01-SP-001")
                return {
                    "matched": True, "route_type": "switch_sku", "target_sku": "EC01",
                    "reason": "物理离场换装 → 1号法式鹅黄套装",
                    "clips": [intro] if intro else [],
                    "host_note": f"马上安排 {user}！我去试衣间换回 1 号温柔鹅黄开衫套装～",
                }

        # 2) Sub-Pose Life-Like Theater Branches (Rack / Close-Up / Water Break)
        if any(k in t for k in ("衣架", "挑衣服", "后面挂", "选下一套", "看看衣架")):
            arc = self.get_branch_arc("rack_browse")
            if arc:
                return {
                    "matched": True, "route_type": "branch", "branch_key": "rack_browse",
                    "reason": "触发姿态支线 · 衣架挑款互动剧场",
                    "clips": arc,
                    "host_note": f"走！听 {user} 的，去香槟金衣架旁边给姐妹们挑下一套～",
                }
        if any(k in t for k in ("凑近", "近一点", "微距", "近景", "看针脚", "看纹理", "宠粉", "比心", "亮灯牌")):
            if sku == "EC03" and any(k in t for k in ("纹理", "针脚", "微距", "细节")):
                c = self.by_id.get("EC03-SH-003")
                if c:
                    return {"matched": True, "route_type": "showcase", "reason": "3号燕麦绞花超清微距", "clips": [c], "host_note": "凑近给姐妹看 3 号立体绞花纹理！"}
            arc = self.get_branch_arc("closeup_chat")
            if arc:
                return {
                    "matched": True, "route_type": "branch", "branch_key": "closeup_chat",
                    "reason": "触发姿态支线 · 近景微距宠粉剧场",
                    "clips": arc,
                    "host_note": f"来啦 {user}！走近镜头超清微距给姐妹看细节再比个心～",
                }
        if any(k in t for k in ("喝水", "喝口水", "润润喉", "歇会", "休息一下", "口渴", "嗓子")):
            arc = self.get_branch_arc("water_break")
            if arc:
                return {
                    "matched": True, "route_type": "branch", "branch_key": "water_break",
                    "reason": "触发姿态支线 · 喝温水润喉小憩",
                    "clips": arc,
                    "host_note": f"谢谢 {user} 提醒！端起温水杯润润嗓子跟大家聊两句～",
                }

        # 3) Live Commerce Reactions (Order / Gift / Flash Sale / Praise)
        if any(k in t for k in ("拍了", "已拍", "下单", "买了", "抢到了", "已付款", "买了一套", "冲了")):
            cid = "EC02-RE-001" if sku == "EC02" else "EC01-RE-001"
            c = self.by_id.get(cid)
            if c:
                return {
                    "matched": True, "route_type": "reaction_order", "reason": "实时成交播报 & 鼓掌致谢",
                    "clips": [c], "host_note": f"🎉 恭喜 {user} 成功抢单！安排加急发出～",
                }
        if any(k in t for k in ("礼物", "玫瑰", "比心", "嘉年华", "火箭", "小心心", "打赏")):
            c = self.by_id.get("EC01-RE-002")
            if c:
                return {
                    "matched": True, "route_type": "reaction_gift", "reason": "惊喜收礼 + 双手比心致谢",
                    "clips": [c], "host_note": f"💖 谢谢 {user} 送的礼物！给你大大比心～",
                }
        if any(k in t for k in ("福利", "优惠", "上链接", "便宜", "秒杀", "倒计时", "还有货", "多少钱", "价格", "几号链接")):
            cid = "EC02-RE-002" if sku == "EC02" else "EC01-RE-003"
            c = self.by_id.get(cid)
            if c:
                return {
                    "matched": True, "route_type": "reaction_flash", "reason": "限时上新福利价倒计时催单",
                    "clips": [c], "host_note": f"⏰ {user} 看左下角小黄车！今日上新福利价带运费险～",
                }
        if any(k in t for k in ("好看", "好美", "漂亮", "温柔", "仙女", "好甜", "爱了", "心动", "可爱", "绝了")):
            c = self.by_id.get("EC01-RE-004")
            if c:
                return {
                    "matched": True, "route_type": "reaction_shy", "reason": "被夸害羞抿嘴甜笑微表情",
                    "clips": [c], "host_note": f"嘻嘻谢谢 {user} 夸奖，夸得我都害羞啦～",
                }

        # 4) 12 High-Frequency E-Commerce FAQs (0ms Voice + Lip-Sync!)
        faq_hit = self._pick_faq(t, sku)
        if faq_hit and faq_hit[0]:
            c, reason = faq_hit
            return {
                "matched": True, "route_type": "faq", "reason": reason,
                "clips": [c], "host_note": f"0ms 秒回 {user}：{c['title_zh']}",
            }

        # 5) 17 Outfit Showcase Physical Motions
        if any(k in t for k in ("转一圈", "转身", "侧面", "背面", "版型", "全身", "显瘦")):
            c = self.by_id.get(f"{sku}-SH-001")
            if c:
                return {"matched": True, "route_type": "showcase", "reason": f"{sku} 45度转身版型展示", "clips": [c], "host_note": "转个身给姐妹全方位看看收腰和版型！"}
        if any(k in t for k in ("拉一下", "拉扯", "弹性", "软糯", "回弹", "摸一下")):
            cid = "EC01-SH-002" if sku == "EC01" else ("EC02-SH-004" if sku == "EC02" else "EC03-SH-004")
            c = self.by_id.get(cid)
            if c:
                return {"matched": True, "route_type": "showcase", "reason": f"{sku} 针织软糯回弹展示", "clips": [c], "host_note": "捏起来拉弹给姐妹看，超软糯回弹！"}
        if any(k in t for k in ("裙摆", "甩裙", "A字裙", "a字裙", "飘逸")):
            cid = "EC02-SH-005" if sku == "EC02" else "EC01-SH-004"
            c = self.by_id.get(cid)
            if c:
                return {"matched": True, "route_type": "showcase", "reason": "奶白A字裙摆垂坠展示", "clips": [c], "host_note": "提起来轻晃看垂坠感，特别遮胯显高！"}
        if any(k in t for k in ("插兜", "口袋", "走两步", "迈步", "帅气")):
            cid = "EC03-SH-002" if "兜" in t or "帅" in t else "EC03-SH-005"
            c = self.by_id.get(cid)
            if c:
                return {"matched": True, "route_type": "showcase", "reason": "3号牛仔裤酷甜实穿展示", "clips": [c], "host_note": "插兜迈步给姐妹看直筒牛仔裤的松弛垂顺感！"}
        if any(k in t for k in ("小黄车", "购物车", "在哪买", "怎么拍")):
            cid = "EC01-SH-005" if sku == "EC01" else ("EC02-SH-006" if sku == "EC02" else "EC03-SH-006")
            c = self.by_id.get(cid)
            if c:
                return {"matched": True, "route_type": "showcase", "reason": f"{sku} 引导点击左下角小黄车", "clips": [c], "host_note": "点击左下角小黄车对应链接就能直接拍下哦～"}
        if any(k in t for k in ("来了", "晚上好", "你好", "主播好", "刚进来", "报到", "打卡")):
            c = self.by_id.get(f"{sku}-ID-004")
            if c:
                return {"matched": True, "route_type": "welcome", "reason": "温柔挥手迎新互动", "clips": [c], "host_note": f"欢迎 {user} 来到苏知意的奶油风女装间～"}

        # 6) Unmatched open-ended question -> either G4 live takeover or smart contextual pitch
        return {
            "matched": False,
            "route_type": "open_chat",
            "reason": "开放式自由弹幕",
            "clips": [],
            "host_note": f"已收到 {user} 的弹幕：「{t}」",
        }

    def compose_custom_reply(self, user: str, text: str, sku: str) -> str:
        """Composes a warm, concise live fashion host spoken reply (optional external LLM or smart template)."""
        sku_meta = self.skus.get(sku, SKU_FALLBACK_META["EC01"])
        # Optional OpenAI-compatible external LLM if user configures API key
        if self.config.get("api_key") and self.config.get("api_base"):
            try:
                sys_p = (
                    f"你是女装穿搭主播苏知意，性格温柔甜美、真诚接地气。当前你正穿着【{sku_meta['product_title_zh']}】"
                    f"（售价：{sku_meta['price_demo_zh']}，尺码：{sku_meta['size_guide_zh']}，赠送运费险）。"
                    f"请用真人直播口语直接回复观众弹幕，长度严格控制在 24~48 个汉字，自然亲切，不带任何表情符号或括号舞台提示。"
                )
                payload = {
                    "model": self.config.get("api_model") or "deepseek-chat",
                    "messages": [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": f"观众【{user}】说：{text}"},
                    ],
                    "temperature": 0.75,
                    "max_tokens": 120,
                }
                req = urllib.request.Request(
                    f"{self.config['api_base'].rstrip('/')}/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.config['api_key']}"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=12) as r:
                    out = json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()
                    out = re.sub(r"[（(].*?[）)]", "", out).strip()
                    if len(out) >= 8:
                        return out[:75]
            except Exception as e:
                print(f"[LLM fallback] {e}", flush=True)

        # Smart natural e-commerce live reply fallback (clean, ~32-45 chars -> fits 1 single fast 1K window!)
        uname = user[:4]
        clean_q = re.sub(r"\s+", "", text)[:16]
        if any(k in text for k in ("吃", "晚饭", "午饭", "奶茶", "咖啡")):
            return f"哈哈谢谢{uname}关心呀，我播前喝了杯热燕麦拿铁呢！你吃饭了没呀，顺便看看身上这套{sku_meta['short_name']}是不是超温柔？"
        if any(k in text for k in ("搭配", "鞋子", "包包", "外套", "风衣", "大衣")):
            return f"{uname}问到点子上啦！身上这套{sku_meta['short_name']}配乐福鞋、玛丽珍或者小白鞋都巨好看，天冷外搭大衣也完全不臃肿哦。"
        if any(k in text for k in ("几岁", "哪里", "多高", "体重", "主播")):
            return f"哈哈{uname}好奇啦，我身高一米六五体重九十四斤，身上穿的是S码刚好合身，姐妹们按左下角尺码表拍就行，送运费险的。"
        return f"看到{uname}问的{clean_q}啦，这款{sku_meta['short_name']}我们自己实拍把关的，上身特别显气质，喜欢可以直接点左下角小黄车试试哦。"

    def probe_g4_sync(self) -> Dict[str, Any]:
        comfy_ok = False
        tts_ok = False
        comfy_url = self.config["comfy_url"].rstrip("/")
        tts_url = self.config["tts_url"].rstrip("/")
        try:
            req = urllib.request.Request(f"{comfy_url}/system_stats", headers=eng.HDR)
            with urllib.request.urlopen(req, timeout=6) as r:
                comfy_ok = r.status == 200
        except Exception:
            comfy_ok = False
        try:
            req = urllib.request.Request(f"{tts_url}/health", headers=eng.HDR)
            with urllib.request.urlopen(req, timeout=6) as r:
                d = json.loads(r.read().decode("utf-8"))
                tts_ok = bool(d.get("ok")) and not bool(d.get("loading"))
        except Exception:
            tts_ok = False
        self.g4_online = comfy_ok
        self.g4_tts_online = tts_ok
        if comfy_ok and tts_ok:
            self.g4_status_text = "🟢 Colab G4 Blackwell 实时连线中 (ComfyUI + IndexTTS-2)"
        elif comfy_ok or tts_ok:
            self.g4_status_text = f"🟡 G4 部分在线 (ComfyUI={'OK' if comfy_ok else 'OFF'} / TTS={'OK' if tts_ok else 'OFF'})"
        else:
            self.g4_status_text = "⚪ 0-GPU 离线极速母带模式（85条1K资产零延迟全自动直播）"
        return {"comfy_ok": comfy_ok, "tts_ok": tts_ok, "status_text": self.g4_status_text}

    def synthesize_live_g4_clip_sync(self, speech_text: str, sku: str, mood: str = "happy", title_zh: str = "云端实时回复") -> Dict[str, Any]:
        """Generates a real-time 1K pixel-locked voiced clip on Colab G4 Blackwell locked to the current outfit anchor."""
        with self.g4_lock:
            self.g4_busy = True
            t0 = time.time()
            try:
                comfy_url = self.config["comfy_url"].rstrip("/")
                tts_url = self.config["tts_url"].rstrip("/")
                pose_id = SKU_TO_POSE.get(sku, "P_EC01_STAND")
                sku_meta = self.skus.get(sku, SKU_FALLBACK_META["EC01"])
                anchor_local = BASE / sku_meta["anchor_local"]
                anchor_remote = sku_meta["anchor_remote"]
                subj_key = {"EC01": "ec01", "EC02": "ec02", "EC03": "ec03"}.get(sku, "ec01")
                subj = self.subjects.get(subj_key) or sku_meta.get("subject_desc") or (
                    "The naturally cute young Chinese woman with long dark brown hair and wispy air bangs from <Picture 1>, standing in her clean bright minimalist cream women's fashion boutique livestream studio"
                )

                # Ensure current anchor & voice are present on G4
                if anchor_remote not in self.g4_anchors_uploaded:
                    eng.upload_multipart(f"{comfy_url}/upload/image", "image", anchor_local, anchor_remote, "image/png", {"overwrite": "true"})
                    self.g4_anchors_uploaded.add(anchor_remote)
                if not self.g4_voice_uploaded:
                    eng.upload_multipart(f"{tts_url}/upload_voice", "file", eng.VOICE_LOCAL, eng.VOICE_LOCAL.name, "audio/wav")
                    self.g4_voice_uploaded = True

                cid = f"{sku}-LIVE-{uuid.uuid4().hex[:6].upper()}"
                dst = LIVE_GEN_DIR / f"{cid}.mp4"
                anchor_bgr = cv2.imdecode(np.fromfile(str(anchor_local), dtype=np.uint8), cv2.IMREAD_COLOR)

                action_body = (
                    "looks warmly and sincerely straight into the livestream camera with bright smiling eyes, "
                    "speaking naturally and expressively with accurate lip-sync matching the audio track, "
                    "using gentle graceful feminine hand gestures while standing naturally in her cream boutique studio, "
                    "and returns smoothly back to her opening standing posture at the end"
                )

                with tempfile.TemporaryDirectory() as td:
                    tdir = Path(td)
                    full_wav = tdir / f"{cid}_full.wav"
                    dur_s = eng.synth_tts(tts_url, speech_text, mood, full_wav)

                    win_len = 124
                    ov_frames = 5
                    target_total_s = dur_s + 0.35
                    plan_frames: List[int] = []
                    covered_s = 0.0
                    while True:
                        start_s_est = 0.0 if not plan_frames else (covered_s - ov_frames / float(eng.FPS))
                        rem_s = target_total_s - start_s_est
                        if rem_s <= 6.45:
                            f_need = int(math.ceil(rem_s * eng.FPS))
                            f_aligned = ((max(74, f_need) - 2 + 3) // 4) * 4 + 2
                            f_aligned = max(74, min(158, f_aligned))
                            plan_frames.append(f_aligned)
                            break
                        plan_frames.append(win_len)
                        covered_s = start_s_est + (win_len / float(eng.FPS))

                    n_win = len(plan_frames)
                    win_mp4s: List[Path] = []
                    prev_remote_mp4 = None
                    prev_actual_frames = win_len
                    cum_video_s = 0.0
                    seed_base = int(time.time() * 10) % 900000 + 10000

                    for w, cur_frames in enumerate(plan_frames):
                        start_s = 0.0 if w == 0 else max(0.0, cum_video_s - (ov_frames / float(eng.FPS)))
                        cur_dur = cur_frames / float(eng.FPS)
                        slice_wav = tdir / f"{cid}_w{w}.wav"
                        eng.pad_or_slice_wav(full_wav, start_s, cur_dur, slice_wav)
                        rem_wav = f"live_{cid}_w{w}.wav"
                        eng.upload_multipart(f"{tts_url}/upload_comfy_input", "file", slice_wav, rem_wav, "audio/wav")

                        g = eng.build_h3_graph(
                            anchor_remote,
                            anchor_remote,
                            anchor_remote if (w == n_win - 1) else None,
                            subj,
                            action_body,
                            cur_frames,
                            seed_base + w * 7,
                            f"{cid}_w{w}",
                            ext_audio_remote=rem_wav,
                            overlap_video_remote=prev_remote_mp4,
                            prev_length=prev_actual_frames,
                        )
                        w_local = tdir / f"{cid}_w{w}.mp4"
                        _, prev_remote_mp4 = eng.run_comfy_and_download(comfy_url, g, w_local)
                        prev_actual_frames = max(10, eng._probe_frames(w_local))
                        if w == 0:
                            cum_video_s = prev_actual_frames / float(eng.FPS)
                        else:
                            cum_video_s += max(0, prev_actual_frames - ov_frames) / float(eng.FPS)
                        win_mp4s.append(w_local)

                    eng.stitch_windows_with_lossless_wav(win_mp4s, full_wav, dst, overlap_frames=ov_frames)
                    qc = eng.compute_dual_qc(dst, anchor_bgr, anchor_bgr)

                clip = {
                    "asset_id": cid,
                    "sku_code": sku,
                    "rel_path": f"live_generated/{dst.name}",
                    "title_zh": title_zh[:26],
                    "macro_state": "LIVE_AI_TAKEOVER",
                    "plate_group": "LIVE_GENERATED",
                    "start_pose": pose_id,
                    "end_pose": pose_id,
                    "has_audio": True,
                    "speech_text": speech_text,
                    "gen_sec": round(time.time() - t0, 1),
                    **qc,
                }
                self.by_id[cid] = clip
                self.live_generated.insert(0, clip)
                self.live_generated = self.live_generated[:24]
                (LIVE_GEN_DIR / "live_generated_registry.json").write_text(
                    json.dumps(self.live_generated, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                return {"ok": True, "clip": clip}
            except Exception as e:
                return {"ok": False, "error": str(e)}
            finally:
                self.g4_busy = False

    def snapshot_payload(self) -> Dict[str, Any]:
        return {
            "type": "state_sync",
            "current_pose": self.current_pose,
            "wearing_sku": self.wearing_sku,
            "stats": {
                "viewers": self.viewers,
                "likes": self.likes,
                "orders": self.orders,
                "gmv": self.gmv,
                "stock": self.stock,
                "total_assets": len(self.by_id),
            },
            "g4": {
                "comfy_ok": self.g4_online,
                "tts_ok": self.g4_tts_online,
                "busy": self.g4_busy,
                "status_text": self.g4_status_text,
            },
            "config": {
                "g4_auto_fallback": self.config["g4_auto_fallback"],
                "crowd_sim": self.config["crowd_sim"],
            },
            "skus": self.skus,
            "assets": {
                "EC01": self.by_sku["EC01"],
                "EC02": self.by_sku["EC02"],
                "EC03": self.by_sku["EC03"],
                "WARDROBE": self.wardrobe,
                "BRANCHES": self.branches,
                "REACTIONS": self.reactions,
                "LIVE_GENERATED": self.live_generated,
            },
            "danmaku": self.danmaku_log[-40:],
        }


# ---------------------------------------------------------------------------
# FastAPI App + WebSocket Hub
# ---------------------------------------------------------------------------
engine = EcommerceLiveEngine()
app = FastAPI(title="M01 苏知意 · 7节点女装实时 AI 直播间")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

ws_clients: Set[WebSocket] = set()


async def broadcast(msg: Dict[str, Any]) -> None:
    dead: List[WebSocket] = []
    raw = json.dumps(msg, ensure_ascii=False)
    for ws in list(ws_clients):
        try:
            await ws.send_text(raw)
        except Exception:
            dead.append(ws)
    for d in dead:
        ws_clients.discard(d)


def push_danmaku(user: str, text: str, kind: str = "viewer", badge: str = "") -> Dict[str, Any]:
    item = {
        "id": uuid.uuid4().hex[:8],
        "ts": time.strftime("%H:%M:%S"),
        "user": user,
        "text": text,
        "kind": kind,
        "badge": badge,
    }
    engine.danmaku_log.append(item)
    engine.danmaku_log = engine.danmaku_log[-80:]
    return item


@app.on_event("startup")
async def on_startup():
    asyncio.create_task(_bg_g4_health_loop())
    asyncio.create_task(_bg_crowd_simulator_loop())


async def _bg_g4_health_loop():
    while True:
        try:
            info = await asyncio.to_thread(engine.probe_g4_sync)
            await broadcast({"type": "g4_status", "g4": {**info, "busy": engine.g4_busy}})
        except Exception:
            pass
        await asyncio.sleep(45)


SAMPLE_VIEWERS = ["林小鹿", "奶茶不加糖", "晴天娃娃", "草莓甜筒", "阿梨爱穿搭", "晚风微凉", "苏打气泡水", "云朵软糖", "小橘子", "早八打工人"]
SAMPLE_COMMENTS = [
    ("viewer", "160cm 108斤穿什么码呀？"),
    ("viewer", "鹅黄这件黄皮穿显黑吗？"),
    ("viewer", "主播转一圈看看版型呀～"),
    ("viewer", "主播好温柔好好看呀！！"),
    ("viewer", "可以看看2号雾霾蓝吗？"),
    ("viewer", "起不起球呀？白裙子透不透？"),
    ("viewer", "发货快吗，有运费险吗？"),
    ("viewer", "想看3号燕麦毛衣和牛仔裤！"),
    ("viewer", "主播去衣架旁边挑一件看看嘛"),
    ("viewer", "主播辛苦了喝口水歇会儿呀"),
]


async def _bg_crowd_simulator_loop():
    tick = 0
    while True:
        await asyncio.sleep(3.5)
        tick += 1
        if not engine.config.get("crowd_sim"):
            continue
        engine.viewers = max(680, engine.viewers + random.randint(-9, 18))
        engine.likes += random.randint(15, 95)
        await broadcast({
            "type": "stats_update",
            "stats": {
                "viewers": engine.viewers,
                "likes": engine.likes,
                "orders": engine.orders,
                "gmv": engine.gmv,
                "stock": engine.stock,
                "total_assets": len(engine.by_id),
            },
            "burst_hearts": random.randint(2, 6),
        })
        if tick % 3 == 0:
            u = random.choice(SAMPLE_VIEWERS)
            if random.random() < 0.35:
                d = push_danmaku(u, "进入了直播间", kind="join", badge="新粉")
                await broadcast({"type": "danmaku_new", "item": d})
            else:
                _, txt = random.choice(SAMPLE_COMMENTS)
                d = push_danmaku(u, txt, kind="viewer", badge="粉丝")
                await broadcast({"type": "danmaku_new", "item": d})


@app.get("/")
async def index_page():
    return FileResponse(BASE / "live_ecommerce_studio.html")


@app.get("/stage")
async def stage_page():
    return FileResponse(BASE / "live_ecommerce_stage.html")


@app.get("/api/health")
async def api_health():
    return JSONResponse({
        "ok": True,
        "total_assets": len(engine.by_id),
        "current_pose": engine.current_pose,
        "wearing_sku": engine.wearing_sku,
        "g4_online": engine.g4_online,
        "g4_tts_online": engine.g4_tts_online,
        "g4_busy": engine.g4_busy,
    })


@app.get("/api/bootstrap")
async def api_bootstrap():
    return JSONResponse(engine.snapshot_payload())


@app.post("/api/config")
async def api_config(body: dict):
    for k in ("g4_auto_fallback", "crowd_sim", "comfy_url", "tts_url", "api_base", "api_model", "api_key"):
        if k in body:
            engine.config[k] = body[k]
    if "comfy_url" in body or "tts_url" in body:
        info = await asyncio.to_thread(engine.probe_g4_sync)
        await broadcast({"type": "g4_status", "g4": {**info, "busy": engine.g4_busy}})
    await broadcast({
        "type": "config_update",
        "config": {
            "g4_auto_fallback": engine.config["g4_auto_fallback"],
            "crowd_sim": engine.config["crowd_sim"],
        },
    })
    return JSONResponse({"ok": True, "config": engine.config})


@app.post("/api/pose_sync")
async def api_pose_sync(body: dict):
    pose = norm_pose(body.get("pose"))
    sku = body.get("sku") or POSE_TO_SKU.get(pose) or engine.wearing_sku
    engine.current_pose = pose
    if sku in SKU_ORDER:
        engine.wearing_sku = sku
    return JSONResponse({"ok": True, "current_pose": engine.current_pose, "wearing_sku": engine.wearing_sku})


@app.post("/api/enqueue")
async def api_enqueue(body: dict):
    """Director direct clip / node / branch trigger broadcast to both Studio & OBS Stage."""
    clip_ids = body.get("clip_ids") or []
    clear_queue = bool(body.get("clear_queue", True))
    immediate = bool(body.get("immediate", False))
    clips = [engine.by_id[cid] for cid in clip_ids if cid in engine.by_id]
    if not clips:
        return JSONResponse({"ok": False, "error": "no valid clip_ids"}, status_code=400)
    await broadcast({
        "type": "play_directive",
        "clips": clips,
        "clear_queue": clear_queue,
        "immediate": immediate,
        "reason": body.get("reason", f"导演排播 {clips[0]['asset_id']}"),
    })
    return JSONResponse({"ok": True, "count": len(clips)})


@app.post("/api/switch_sku")
async def api_switch_sku(body: dict):
    sku = str(body.get("sku", "EC01")).upper()
    if sku not in SKU_ORDER:
        return JSONResponse({"ok": False, "error": "invalid sku"}, status_code=400)
    pitches = engine.get_group(sku, "BROADCAST_SHOW")
    first = pitches[0] if pitches else (engine.by_sku[sku][0] if engine.by_sku[sku] else None)
    if not first:
        return JSONResponse({"ok": False, "error": "no assets for sku"}, status_code=404)
    d = push_danmaku("系统播控", f"已触发物理离场换装 → {engine.skus[sku]['link_no']} · {engine.skus[sku]['short_name']}", kind="system", badge="换装")
    await broadcast({"type": "danmaku_new", "item": d})
    await broadcast({
        "type": "play_directive",
        "clips": [first],
        "clear_queue": True,
        "immediate": False,
        "reason": f"物理离场换装 → {engine.skus[sku]['short_name']}",
    })
    return JSONResponse({"ok": True, "target_sku": sku})


@app.post("/api/branch")
async def api_branch(body: dict):
    bkey = str(body.get("branch_key", "rack_browse"))
    arc = engine.get_branch_arc(bkey)
    if not arc:
        return JSONResponse({"ok": False, "error": "unknown branch_key"}, status_code=404)
    names = {"rack_browse": "衣架挑款互动", "closeup_chat": "近景微距宠粉", "water_break": "喝温水润喉小憩"}
    d = push_danmaku("系统播控", f"开启姿态支线剧场 · {names.get(bkey, bkey)}（共 {len(arc)} 段）", kind="system", badge="支线")
    await broadcast({"type": "danmaku_new", "item": d})
    await broadcast({
        "type": "play_directive",
        "clips": arc,
        "clear_queue": True,
        "immediate": False,
        "reason": f"姿态支线 · {names.get(bkey, bkey)}",
    })
    return JSONResponse({"ok": True, "clips": len(arc)})


@app.post("/api/order")
async def api_order(body: dict):
    user = str(body.get("user", "草莓甜筒")).strip()[:16] or "草莓甜筒"
    sku = str(body.get("sku") or engine.wearing_sku or "EC01").upper()
    if sku not in SKU_ORDER:
        sku = "EC01"
    size = str(body.get("size", "M")).upper()
    price = SKU_PRICES.get(sku, 159)
    engine.orders += 1
    engine.gmv += price
    engine.stock[sku] = max(1, engine.stock.get(sku, 20) - 1)
    engine.likes += random.randint(20, 60)

    sku_name = engine.skus[sku]["short_name"]
    d = push_danmaku(user, f"刚刚拍下了【{engine.skus[sku]['link_no']} {sku_name} ({size}码)】¥{price}！", kind="order", badge="已下单")
    await broadcast({"type": "danmaku_new", "item": d})
    await broadcast({
        "type": "order_toast",
        "user": user,
        "sku": sku,
        "sku_name": sku_name,
        "size": size,
        "price": price,
        "stats": {
            "viewers": engine.viewers,
            "likes": engine.likes,
            "orders": engine.orders,
            "gmv": engine.gmv,
            "stock": engine.stock,
            "total_assets": len(engine.by_id),
        },
    })
    # Trigger matching paid-order celebration clip on current wearing SKU
    re_id = "EC02-RE-001" if engine.wearing_sku == "EC02" else "EC01-RE-001"
    c = engine.by_id.get(re_id)
    if c:
        await broadcast({
            "type": "play_directive",
            "clips": [c],
            "clear_queue": True,
            "immediate": False,
            "reason": f"🎉 实时成交播报 · 感谢 {user} 下单",
        })
    return JSONResponse({"ok": True, "orders": engine.orders, "gmv": engine.gmv})


@app.post("/api/gift")
async def api_gift(body: dict):
    user = str(body.get("user", "榜一大姐·林小鹿")).strip()[:18] or "热心姐妹"
    gift = str(body.get("gift", "浪漫花海")).strip()[:16] or "小心心"
    engine.likes += 188
    d = push_danmaku(user, f"送出礼物【{gift}】×1 💖", kind="gift", badge="礼物")
    await broadcast({"type": "danmaku_new", "item": d})
    await broadcast({"type": "burst_hearts", "count": 14})
    c = engine.by_id.get("EC01-RE-002")
    if c:
        await broadcast({
            "type": "play_directive",
            "clips": [c],
            "clear_queue": True,
            "immediate": False,
            "reason": f"🎁 惊喜收礼 · 感谢 {user} 送出 {gift}",
        })
    return JSONResponse({"ok": True})


async def _run_g4_live_task(speech: str, sku: str, mood: str, title_zh: str, reply_user: str = ""):
    await broadcast({
        "type": "g4_status",
        "g4": {
            "comfy_ok": engine.g4_online,
            "tts_ok": engine.g4_tts_online,
            "busy": True,
            "status_text": f"⚡ G4 Blackwell 正在实时合成 1K 口型视频（{sku}）…",
        },
    })
    # Queue calm "listening to danmaku" clip while cloud renders so live room feels super natural
    listen_c = engine.by_id.get(f"{sku}-ID-002")
    if listen_c:
        await broadcast({
            "type": "play_directive",
            "clips": [listen_c],
            "clear_queue": False,
            "immediate": False,
            "reason": "👀 倾听弹幕（G4 云端实时合成中…）",
        })

    res = await asyncio.to_thread(engine.synthesize_live_g4_clip_sync, speech, sku, mood, title_zh)
    if res.get("ok"):
        clip = res["clip"]
        d = push_danmaku(
            "苏知意·云端实拍",
            f"（G4 1K 实时合成 {clip['gen_sec']}s）{speech}",
            kind="host",
            badge="G4实时",
        )
        await broadcast({"type": "danmaku_new", "item": d})
        await broadcast({"type": "live_asset_added", "clip": clip})
        await broadcast({
            "type": "play_directive",
            "clips": [clip],
            "clear_queue": True,
            "immediate": False,
            "reason": f"⚡ G4 实时口型接管{(' · 回复 ' + reply_user) if reply_user else ''}",
        })
    else:
        d = push_danmaku("系统提示", f"G4 实时合成失败（已自动保持 0-GPU 母带播控）：{res.get('error', '')[:90]}", kind="system", badge="回退")
        await broadcast({"type": "danmaku_new", "item": d})

    await broadcast({
        "type": "g4_status",
        "g4": {
            "comfy_ok": engine.g4_online,
            "tts_ok": engine.g4_tts_online,
            "busy": False,
            "status_text": engine.g4_status_text,
        },
    })


@app.post("/api/live_speak")
async def api_live_speak(body: dict):
    """Director Live Takeover: make 苏知意 speak ANY custom sentence in her currently worn outfit via Colab G4 Blackwell!"""
    speech = str(body.get("speech", "")).strip()[:160]
    if not speech:
        return JSONResponse({"ok": False, "error": "speech required"}, status_code=400)
    sku = str(body.get("sku") or engine.wearing_sku or "EC01").upper()
    if sku not in SKU_ORDER:
        sku = "EC01"
    mood = str(body.get("mood", "happy"))
    if not (engine.g4_online and engine.g4_tts_online):
        await asyncio.to_thread(engine.probe_g4_sync)
    if not (engine.g4_online and engine.g4_tts_online):
        return JSONResponse({"ok": False, "error": "Colab G4 隧道当前离线，请使用 85 条 0-GPU 极速母带播控"}, status_code=503)
    if engine.g4_busy:
        return JSONResponse({"ok": False, "error": "G4 正在渲染上一条实时语音，请稍候几秒"}, status_code=409)

    d = push_danmaku("导演直控", f"下发实时口播：「{speech}」（{sku} 像素锁）", kind="system", badge="G4直拍")
    await broadcast({"type": "danmaku_new", "item": d})
    asyncio.create_task(_run_g4_live_task(speech, sku, mood, f"导演直拍·{speech[:10]}"))
    return JSONResponse({"ok": True, "status": "rendering_on_g4", "sku": sku})


@app.post("/api/danmaku")
async def api_danmaku(body: dict):
    user = str(body.get("user", "热心姐妹")).strip()[:16] or "热心姐妹"
    text = str(body.get("text", "")).strip()[:160]
    force_g4 = bool(body.get("force_g4", False))
    sku = str(body.get("sku") or engine.wearing_sku or "EC01").upper()
    if not text:
        return JSONResponse({"ok": False, "error": "empty text"}, status_code=400)

    d = push_danmaku(user, text, kind="viewer", badge="弹幕")
    await broadcast({"type": "danmaku_new", "item": d})

    if force_g4:
        if not (engine.g4_online and engine.g4_tts_online):
            await asyncio.to_thread(engine.probe_g4_sync)
        if engine.g4_online and engine.g4_tts_online and not engine.g4_busy:
            speech = await asyncio.to_thread(engine.compose_custom_reply, user, text, sku)
            asyncio.create_task(_run_g4_live_task(speech, sku, "happy", f"实时回@{user}", reply_user=user))
            return JSONResponse({"ok": True, "route": "g4_live", "speech": speech})

    res = engine.route_danmaku(user, text, current_sku=sku)
    if res["matched"] and res["clips"]:
        if res["route_type"] == "reaction_order":
            engine.orders += 1
            engine.gmv += SKU_PRICES.get(sku, 159)
            await broadcast({
                "type": "stats_update",
                "stats": {
                    "viewers": engine.viewers, "likes": engine.likes,
                    "orders": engine.orders, "gmv": engine.gmv,
                    "stock": engine.stock, "total_assets": len(engine.by_id),
                },
                "burst_hearts": 10,
            })
        sys_msg = push_danmaku("智能播控", f"⚡ 0ms 命中 [{res['reason']}] → {res['clips'][0]['asset_id']}", kind="host", badge="秒回")
        await broadcast({"type": "danmaku_new", "item": sys_msg})
        await broadcast({
            "type": "play_directive",
            "clips": res["clips"],
            "clear_queue": True,
            "immediate": False,
            "reason": f"{res['reason']}（回应 @{user}）",
        })
        return JSONResponse({"ok": True, "route": res["route_type"], "reason": res["reason"], "clip_ids": [c["asset_id"] for c in res["clips"]]})

    # Unmatched open-ended danmaku: use G4 live takeover if enabled & available, else warm listen + contextual pitch
    if engine.config.get("g4_auto_fallback") and engine.g4_online and engine.g4_tts_online and not engine.g4_busy:
        speech = await asyncio.to_thread(engine.compose_custom_reply, user, text, sku)
        asyncio.create_task(_run_g4_live_task(speech, sku, "happy", f"AI回@{user}", reply_user=user))
        return JSONResponse({"ok": True, "route": "g4_live_auto", "speech": speech})

    # Gentle 0-GPU fallback: nod/read danmaku clip + hint that G4 real-time reply is 1 click away
    listen = engine.by_id.get(f"{sku}-ID-002")
    if listen:
        await broadcast({
            "type": "play_directive",
            "clips": [listen],
            "clear_queue": False,
            "immediate": False,
            "reason": f"👀 微笑看弹幕倾听 @{user}",
        })
    return JSONResponse({"ok": True, "route": "listen_idle", "hint": "可开启『云端G4实时接管』让主播真人语音口型自由作答"})


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    ws_clients.add(ws)
    try:
        await ws.send_text(json.dumps(engine.snapshot_payload(), ensure_ascii=False))
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
                if msg.get("type") == "pose_report":
                    p = norm_pose(msg.get("pose"))
                    engine.current_pose = p
                    if p in POSE_TO_SKU:
                        engine.wearing_sku = POSE_TO_SKU[p]
                elif msg.get("type") == "like":
                    engine.likes += int(msg.get("count", 1))
                    await broadcast({"type": "burst_hearts", "count": min(12, int(msg.get("count", 3)))})
            except Exception:
                pass
    except WebSocketDisconnect:
        ws_clients.discard(ws)
    except Exception:
        ws_clients.discard(ws)


# Mount static directories cleanly so all 85 MP4s, anchors, live_generated, and legacy preview work seamlessly
for sub in ("assets_EC01_1k", "assets_EC02_1k", "assets_EC03_1k", "assets_WARDROBE_1k", "assets_BRANCHES_1k", "assets_REACTIONS_1k", "anchors", "qc", "live_generated"):
    d = BASE / sub
    d.mkdir(parents=True, exist_ok=True)
    app.mount(f"/{sub}", StaticFiles(directory=str(d)), name=sub)


@app.get("/{filename:path}")
async def fallback_files(filename: str):
    p = (BASE / filename).resolve()
    if str(p).startswith(str(BASE.resolve())) and p.is_file():
        return FileResponse(p)
    return JSONResponse({"error": "not found"}, status_code=404)


if __name__ == "__main__":
    print(f"🌸 M01 苏知意 · 7节点女装实时 AI 直播间 启动于 http://127.0.0.1:{PORT}/ (OBS 舞台: /stage)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
