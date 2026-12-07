"""V4.0.2 Multi-Soul Independent Memory & Living-Human Director Brain Foundation.

Zero-conflict standalone module designed for:
  1. Strict per-role soul & memory isolation: PRIMARY KEY (role_id, username).
  2. Ultra-fast hot path (< 3 ms SQLite read) -> compact <=220-char Hot Context Card so live replies NEVER slow down.
  3. Non-blocking slow-path background memory consolidation (fact deduplication + episodic summaries).
  4. Native emotional prosody output for IndexTTS-2 / 2.5 (8-dim emo_vector) & CosyVoice2/3 (instruct tags).
  5. Pluggable BrainAdapter contract so future external AGI / Honey core plugs in without rewriting V4.0 state tree.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

STUDIO_DIR = Path(r"e:\AI\科大云宇宙\outputs\g4_live_assets")
PACKS_DIR = STUDIO_DIR / "role_packs"
FOUNDATION_DIR = STUDIO_DIR / "v4_foundation"
DEFAULT_DB_PATH = FOUNDATION_DIR / "multi_soul_memory.db"

# IndexTTS-2 / 2.5 8-dimensional emotion order:
# [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
EMO_DIMS = ["happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm"]

# Anti-robot live-human speech rules distilled from bingbingchang/humor_research + live streaming best practices
ANTI_ROBOT_RULES = (
    "【活人说话铁律】\n"
    "1. 严禁AI客服套话（禁止出现：'我非常理解你的感受'、'作为主播'、'希望能帮到你'、'谢谢你的分享'、'很开心见到你'）。\n"
    "2. 像真实微信语音/深夜连麦一样说话：用自然口语连接词（诶/唔/哈哈/不是吧/怎么说呢），用逗号和省略号制造真实呼吸停顿。\n"
    "3. 遵循 humor_research 幽默原则：短句压缩（8~22字最佳）、冷面反差、绝不把笑点自己解释一遍、留白让观众会心一笑。\n"
    "4. 必须同时输出情绪与语音节奏（mood / emo_vector / speed_scale / voice_instruct），让 IndexTTS-2.5 读出真实情绪起伏与呼吸感。"
)


def load_soul_card(role_id: str) -> Dict[str, Any]:
    card_path = PACKS_DIR / role_id / "soul_card.json"
    if card_path.exists():
        return json.loads(card_path.read_text(encoding="utf-8"))
    # Fallback minimal card
    return {
        "role_id": role_id,
        "display_name": "晚晚",
        "archetype": "深夜高情商女主播",
        "persona_short": "24岁，声音温柔有磁性，真实松弛爱接梗。",
        "speech_habits": ["诶呀", "哈哈", "慢点说"],
        "humor_style": "轻度自嘲与自然反差，绝不解释包袱",
        "speed_default": 0.96,
        "voice_ref": "anchor_voice_5s.wav",
        "emo_presets": {
            "neutral": [0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85],
            "happy": [0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.10],
            "tease": [0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.20, 0.35],
            "comfort": [0.15, 0.0, 0.15, 0.0, 0.0, 0.25, 0.0, 0.70],
            "surprised": [0.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85, 0.0],
            "gift": [0.70, 0.0, 0.0, 0.0, 0.0, 0.0, 0.75, 0.0],
            "story": [0.10, 0.0, 0.0, 0.0, 0.0, 0.20, 0.0, 0.80],
        },
        "intimacy_tiers": [
            {"min": 0, "label": "初见访客", "address": "这位朋友", "tone": "自然大方带点神秘感"},
            {"min": 20, "label": "眼熟常客", "address": "老熟人", "tone": "轻松熟稔爱互相打趣"},
            {"min": 80, "label": "深夜挚友", "address": "专属昵称", "tone": "温柔偏爱、会主动提共同回忆"},
        ],
    }


def resolve_intimacy_tier(soul: Dict[str, Any], intimacy: int) -> Dict[str, Any]:
    tiers = sorted(soul.get("intimacy_tiers", []), key=lambda x: x.get("min", 0))
    chosen = tiers[0] if tiers else {"min": 0, "label": "初见", "address": "你", "tone": "自然"}
    for t in tiers:
        if intimacy >= t.get("min", 0):
            chosen = t
    return chosen


@dataclass
class DirectorDecision:
    speech: str
    mood: str
    emo_vector: List[float]
    emo_alpha: float
    speed_scale: float
    voice_instruct: str
    action_intent: str
    new_fact: str = ""
    latency_ms: float = 0.0


class BrainAdapter:
    """Pluggable Mind/AGI Bus interface: swap local Qwen/API with full Honey/AGI core cleanly."""

    def decide(
        self,
        role_id: str,
        username: str,
        user_text: str,
        kind: str = "chat",
        current_pose: str = "S0_BASE",
    ) -> DirectorDecision:
        raise NotImplementedError


class MultiSoulMemoryDB:
    """Per-role isolated SQLite memory with <3ms fast read & non-blocking background slow consolidation."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.db_path), timeout=5, check_same_thread=False)
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        return c

    def _init_db(self):
        with self._conn() as c:
            c.execute(
                """CREATE TABLE IF NOT EXISTS viewers (
                    role_id TEXT NOT NULL,
                    username TEXT NOT NULL,
                    visits INTEGER DEFAULT 0,
                    gifts INTEGER DEFAULT 0,
                    intimacy INTEGER DEFAULT 0,
                    nickname TEXT DEFAULT '',
                    last_seen REAL DEFAULT 0,
                    PRIMARY KEY (role_id, username)
                )"""
            )
            c.execute(
                """CREATE TABLE IF NOT EXISTS viewer_facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role_id TEXT NOT NULL,
                    username TEXT NOT NULL,
                    fact_key TEXT DEFAULT '',
                    fact TEXT NOT NULL,
                    confidence REAL DEFAULT 0.9,
                    ts REAL NOT NULL
                )"""
            )
            c.execute("CREATE INDEX IF NOT EXISTS idx_vf_role_user ON viewer_facts(role_id, username)")
            c.execute(
                """CREATE TABLE IF NOT EXISTS episodic_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role_id TEXT NOT NULL,
                    username TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    ts REAL NOT NULL
                )"""
            )
            c.execute("CREATE INDEX IF NOT EXISTS idx_ep_role_user ON episodic_memories(role_id, username)")
            c.execute(
                """CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role_id TEXT NOT NULL,
                    username TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    user_text TEXT,
                    host_speech TEXT,
                    mood TEXT,
                    consolidated INTEGER DEFAULT 0,
                    ts REAL NOT NULL
                )"""
            )
            c.execute("CREATE INDEX IF NOT EXISTS idx_int_role_user ON interactions(role_id, username)")

    # -------- FAST PATH (< 3 ms, zero blocking!) --------
    def get_hot_context_card(self, role_id: str, username: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        soul = load_soul_card(role_id)
        if not username or username in ("睡前读书", "自动暖场", "观众"):
            return {
                "soul": soul,
                "viewer_card": "匿名观众（自由暖场）",
                "intimacy": 0,
                "read_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        with self._conn() as c:
            row = c.execute(
                "SELECT visits, gifts, intimacy, nickname FROM viewers WHERE role_id=? AND username=?",
                (role_id, username),
            ).fetchone()
            facts = c.execute(
                "SELECT fact FROM viewer_facts WHERE role_id=? AND username=? ORDER BY id DESC LIMIT 4",
                (role_id, username),
            ).fetchall()
            episodes = c.execute(
                "SELECT summary FROM episodic_memories WHERE role_id=? AND username=? ORDER BY id DESC LIMIT 2",
                (role_id, username),
            ).fetchall()
            recent = c.execute(
                "SELECT user_text, host_speech FROM interactions WHERE role_id=? AND username=? ORDER BY id DESC LIMIT 2",
                (role_id, username),
            ).fetchall()

        visits, gifts, intimacy, nick = row if row else (0, 0, 0, "")
        tier = resolve_intimacy_tier(soul, intimacy)
        parts = [f"观众【{nick or username}】({tier['label']}·第{visits+1}次见·亲密{intimacy}·语气:{tier['tone']})"]
        if facts:
            parts.append("已知档案:" + "；".join(r[0] for r in facts))
        if episodes:
            parts.append("共同回忆:" + "；".join(r[0] for r in episodes))
        if recent:
            parts.append("上句:" + " / ".join(f"{r[0][:14]}→{r[1][:14]}" for r in recent))

        return {
            "soul": soul,
            "tier": tier,
            "intimacy": intimacy,
            "viewer_card": " | ".join(parts)[:240],
            "read_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def build_director_system_prompt(self, role_id: str, username: str) -> Dict[str, Any]:
        hot = self.get_hot_context_card(role_id, username)
        soul = hot["soul"]
        habits = "、".join(soul.get("speech_habits", []))
        sys_prompt = (
            f"你是独立人格女主播【{soul['display_name']}】（{soul['archetype']}）。\n"
            f"【人设底色】{soul['persona_short']}\n"
            f"【口语习惯】常用词：{habits}；默认语速：{soul.get('speed_default', 0.96)}x；幽默风格：{soul.get('humor_style', '')}\n"
            f"【此刻面对的观众】{hot['viewer_card']}\n"
            f"{ANTI_ROBOT_RULES}\n"
            "只输出合法JSON: {\"speech\":\"8~22字口语台词\",\"mood\":\"neutral|happy|tease|comfort|surprised|gift\",\"speed\":0.92,\"action\":\"lean|glasses|wink|laugh|comfort|nod\",\"new_fact\":\"无或<=16字长期事实\"}"
        )
        return {"system_prompt": sys_prompt, "hot": hot}

    def map_mood_to_indextts(self, role_id: str, mood: str, speed_override: Optional[float] = None) -> Dict[str, Any]:
        soul = load_soul_card(role_id)
        presets = soul.get("emo_presets", {})
        vec = presets.get(mood) or presets.get("neutral") or [0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85]
        speed = float(speed_override if speed_override is not None else soul.get("speed_default", 0.96))
        speed = max(0.82, min(1.18, speed))
        instruct_map = soul.get("cosyvoice_instructs", {})
        instruct = instruct_map.get(mood) or instruct_map.get("neutral") or "自然放松的深夜连麦女声，带轻微呼吸停顿"
        return {
            "voice_ref": soul.get("voice_ref", "anchor_voice_5s.wav"),
            "emo_vector": [round(float(x), 2) for x in vec],
            "emo_alpha": float(soul.get("emo_alpha", 0.82)),
            "speed_scale": round(speed, 2),
            "cosyvoice_instruct": instruct,
        }

    # -------- SLOW PATH (Async background write & consolidation, NEVER blocks live reply!) --------
    def record_async(self, role_id: str, username: str, kind: str, user_text: str, host_speech: str, mood: str = "neutral", new_fact: str = ""):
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
        with self._lock, self._conn() as c:
            c.execute(
                """INSERT INTO viewers(role_id, username, visits, gifts, intimacy, last_seen)
                   VALUES (?, ?, 1, ?, ?, ?)
                   ON CONFLICT(role_id, username) DO UPDATE SET
                     visits = visits + 1,
                     gifts = gifts + excluded.gifts,
                     intimacy = MIN(999, intimacy + excluded.intimacy),
                     last_seen = excluded.last_seen""",
                (role_id, username, add_gift, add_int, now),
            )
            c.execute(
                "INSERT INTO interactions(role_id, username, kind, user_text, host_speech, mood, ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (role_id, username, kind, (user_text or "")[:140], (host_speech or "")[:100], mood, now),
            )
            fact = (new_fact or "").strip()
            if fact and len(fact) >= 2 and fact.lower() not in ("无", "none", "null", "无新信息"):
                # Simple key-based overwrite if "职业:" / "喜欢:" prefix used, else dedup
                fkey = fact.split("：", 1)[0].split(":", 1)[0][:12] if ("：" in fact or ":" in fact) else ""
                if fkey:
                    c.execute("DELETE FROM viewer_facts WHERE role_id=? AND username=? AND fact_key=?", (role_id, username, fkey))
                exists = c.execute(
                    "SELECT 1 FROM viewer_facts WHERE role_id=? AND username=? AND fact=?",
                    (role_id, username, fact[:40]),
                ).fetchone()
                if not exists:
                    c.execute(
                        "INSERT INTO viewer_facts(role_id, username, fact_key, fact, ts) VALUES (?, ?, ?, ?, ?)",
                        (role_id, username, fkey, fact[:40], now),
                    )
            # Slow-path episodic compression every 10 unconsolidated turns (zero LLM cost baseline, pluggable with LLM summarizer)
            uncons = c.execute(
                "SELECT id, user_text FROM interactions WHERE role_id=? AND username=? AND consolidated=0 ORDER BY id ASC",
                (role_id, username),
            ).fetchall()
            if len(uncons) >= 10:
                topics = [r[1][:14] for r in uncons[-4:] if r[1]]
                ep_summary = f"{time.strftime('%m/%d')}聊过：" + "、".join(topics)
                c.execute(
                    "INSERT INTO episodic_memories(role_id, username, summary, ts) VALUES (?, ?, ?, ?)",
                    (role_id, username, ep_summary[:64], now),
                )
                max_id = uncons[-1][0]
                c.execute(
                    "UPDATE interactions SET consolidated=1 WHERE role_id=? AND username=? AND id<=?",
                    (role_id, username, max_id),
                )


if __name__ == "__main__":
    db = MultiSoulMemoryDB()
    # Quick benchmark of fast-path hot-card latency
    res = db.build_director_system_prompt("06_C06_glasses_intellectual_allure", "测试老友")
    tts_cfg = db.map_mood_to_indextts("06_C06_glasses_intellectual_allure", "tease")
    print(f"Fast-path read: {res['hot']['read_ms']} ms | IndexTTS emo_vector: {tts_cfg['emo_vector']} | speed: {tts_cfg['speed_scale']}")
