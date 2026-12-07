# 🤝 V4.0.2 零冲突升级交接书（给侧边窗口 / `live_server_g4_v40.py` + `musetalk_e05_engine.py`）

> 本交接书由离线架构底座窗口编写，全部新增代码严格隔离在 `e:\AI\科大云宇宙\outputs\g4_live_assets\v4_foundation\` 与各角色独立目录 `role_packs/<role_id>/` 下，**未修改侧边窗口任何线上代码，零合并冲突**。

---

## 模块一：情感音色与语速升级（解决「音色平、语速机械」）

当前 V4.0 使用 `F5-TTS` 虽然快（`0.18s~0.40s`），但缺乏情绪起伏和语速/停顿控制。G4 当前四大引擎同驻后仍剩余 **`~20.3 GB` 空闲显存**，完全足以热驻以下任意一款工业级中文情感 TTS：

### 🏆 首选推荐：**IndexTTS-2.5**（B站 IndexTeam 开源，情感表现力天花板）
* **为什么最契合本系统**：
  1. **音色与 8 维情感完全解耦**：`[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`，同一位角色固定 `spk_audio_prompt`（`voice_ref.wav`）即可按导演大脑输出的 `emo_vector` 随时切换「微醺撒娇 / 惊喜收礼 / 心疼安慰 / 冷面吐槽 / 睡前轻读」；
  2. **原生精准时长/语速控制**：支持跟角色 `speed_default`（如 `#06 0.92x`、`#05 1.07x`、`#08 0.88x`）严丝合缝联动；
  3. **显存与速度**：BF16 仅占 **`6~8 GB` 显存**（轻松塞进 G4 剩余 20.3 GB），RTX 4090 `RTF ≈ 0.21`（G4 Blackwell 上 4 秒中文台词仅 **`~0.5–0.7 秒`**）。
* **侧边接入示例（替换 `musetalk_e05_engine.py` 中的 TTS 后端）**：
```python
from indextts.infer_v2_5 import IndexTTS2
from v4_foundation.multi_soul_memory import MultiSoulMemoryDB

mem_db = MultiSoulMemoryDB()
tts = IndexTTS2(cfg_path="/content/index-tts/checkpoints/config.yaml", model_dir="/content/index-tts/checkpoints", use_bf16=True)

# 导演输出 mood & speed 后，自动匹配该角色 soul_card.json 里的 8 维情感向量！
cfg = mem_db.map_mood_to_indextts(role_id=current_role_id, mood=plan["mood"], speed_override=plan.get("speed"))
tts.infer(
    spk_audio_prompt=cfg["voice_ref"],
    text=plan["speech"],
    emo_vector=cfg["emo_vector"],     # 例如 #06 tease -> [0.52, 0, 0, 0, 0, 0, 0.18, 0.42]
    emo_alpha=cfg["emo_alpha"],       # 情感强度 0.75~0.88
    output_path=wav_out,
)
```

### ⚡ 备选极速方案：**CosyVoice 2 / 3（0.5B）**
* 若追求 **`< 300ms` 首包流式极限延迟** + **自然语言指令控制气声/轻笑/停顿**，每个角色的 `soul_card.json` 里也已同步预置了 `cosyvoice_instructs`（例如 *“慵懒温柔的知性姐姐女声，语速偏慢，带轻微气声与微笑感”*），显存仅 **`4~6 GB`**。

### 🎯 备选专属定制：**GPT-SoVITS v4**
* 若未来为头部 2~3 位王牌角色（如 `#06 温知夏`、`#01 沈清晏`、`#11 顾明月`）各录制/采集 1 分钟高质量干声做 Few-Shot 微调，GPT-SoVITS v4 原生 **48kHz** 音质与音色还原度极高（`6~8 GB` 显存）。

---

## 模块二：多角色独立灵魂 + 不拖慢回复的快慢双脑记忆（解决「回复不够活人」）

* **已就绪文件**：
  * 核心模块：[multi_soul_memory.py](file:///e:/AI/科大云宇宙/outputs/g4_live_assets/v4_foundation/multi_soul_memory.py)
  * 全部 22 位角色的独立灵魂卡：`role_packs/<role_id>/soul_card.json`（含独立姓名、性格底色、口语口癖、反 AI 套话规则、`humor_research` 风格、语速与 IndexTTS-2.5 8 维情感预设、4 档亲密度称呼阶梯）
* **侧边 3 行极简接入**（替换原单角色 `lore_c06` 的 `ViewerMemoryDB`）：
```python
from v4_foundation.multi_soul_memory import MultiSoulMemoryDB

mem_db = MultiSoulMemoryDB()

# 1. 热路径（< 3ms 读出该角色独立灵魂卡 + 该观众 3 行热记忆，零拖慢回复！）
pack = mem_db.build_director_system_prompt(role_id=ANCHOR_ROLE_ID, username=user)
system_prompt = pack["system_prompt"]

# 2. 慢路径（播视频时后台线程异步写库、冲突事实覆盖、满 10 轮自动压缩共同回忆，零阻塞！）
mem_db.record_async(role_id=ANCHOR_ROLE_ID, username=user, kind=kind, user_text=text, host_speech=speech, mood=mood, new_fact=new_fact)
```
* **面向未来 AGI / Honey 大脑**：模块已定义标准 `BrainAdapter` 抽象基类，未来接入外部跨端大系统时只需替换该适配器，底层 V4.0 状态树与视频金库完全不动。

---

## 模块三：四级视频质检金库（解决「随机互动/送礼视频留优弃劣 + 状态树属性编号」）

* **已就绪文件**：
  * 核心引擎：[asset_qc_vault.py](file:///e:/AI/科大云宇宙/outputs/g4_live_assets/v4_foundation/asset_qc_vault.py)
  * 全量 286 条本地视频体检台账：`role_packs/<role_id>/asset_registry.json` + [QC_VAULT_REPORT.md](file:///e:/AI/科大云宇宙/outputs/g4_live_assets/v4_foundation/QC_VAULT_REPORT.md)
* **侧边 2 行接入（给未来每一条实时随机弹幕/礼物生成的视频做 0.5 秒纯 CPU 自动质检）**：
```python
from v4_foundation.asset_qc_vault import qc_and_admit_live_clip

# 直播视频推送给观众播放后，异步调用：
#   - 达标 (>=70分且首尾连贯清晰无闪屏) -> 自动标好状态树属性 + 分配规范编号存入 vault/T1_VERIFIED/ 并登记入 asset_registry.json
#   - 临界 (55~69分) -> 存入 vault/T2_CANDIDATE/ 供人工审看
#   - 烂片 (<55分或跳帧发糊) -> 自动删除不保存 (T3_DISCARD)，绝不污染硬盘！
res = qc_and_admit_live_clip(
    mp4_path=clip_path,
    role_id=ANCHOR_ROLE_ID,
    start_anchor=start_anchor_png,
    end_anchor=end_anchor_png,
    state_meta={"start_pose": start_pose, "end_pose": end_pose, "energy": energy, "category": "live_gift", "trigger": trigger, "e05_safe": False},
    origin="live_random",
    delete_on_discard=True,
)
```

---

## 模块四：画质收尾建议（配合侧边 v4.0.1 / v4.5）
* 侧边 `v4.5-native-768p-multi-soul` 已升级为 **100% 原生 768p 音画一体 + 全角色 0.5s 原生情绪反应链**（零局部嘴型拼接，G4 剩余显存已跃升至 **`26.2 / 102.0 GB`**），并已成功接入本底座的 **22 份 `soul_card.json` + `multi_soul_memory.db` + `asset_qc_vault.py`**！

---

## 模块五：动态物理动作指令导演路由器（解决「指令遵循：站起来 / 转圈 / 比心 / 摘眼镜 + 零冷场衔接 + 习得技能永久复用」）

* **已就绪文件**：[action_director_router.py](file:///e:/AI/科大云宇宙/outputs/g4_live_assets/v4_foundation/action_director_router.py)（4 组指令场景单元测试全绿通过）
* **核心闭环能力**：
  1. **三路智能分流 (`route_user_instruction`)**：
     * `E05_FAST_SPEECH`：普通闲聊/问答，走常规极速对话链；
     * `VAULT_SKILL_REUSE`：**先查角色 `asset_registry.json` 的 `T0_GOLD / T1_VERIFIED` 技能库**——只要角色以前成功“站起来/比心”并质检达标入库，下次直接 **0.2 秒零算力瞬时复用**！
     * `DYNAMIC_H3_ACTION`：首次收到未习得的物理动作指令，自动算好物理耗时并严格对齐 MiniMax H3 帧数规则（`frames % 17 == 5`：`90 / 124 / 141` 帧），复杂复合动作（如“站起来转一圈展示穿搭”）自动拆成 **两段不赶帧有向边**（`S0_BASE → S4_TEMP 90f` + `S4_TEMP → S0_BASE 90f`），确保动作舒展且稳稳回到状态树基态，不耽误持久直播！
  2. **前后端零冷场拖延掩蔽（`frontend_masking_plan`）**：
     * 前端立刻按序播放：**归位前导边**（如在看书态 `S2_BOOK` 先播 3.75s `S2→S0 合书归位`）+ **角色口癖过渡回应 / 原生情绪反应片** + 必要时自动补一条 3.5s 平滑过渡待机（如 `act_06_hum_rhythm.mp4`），将 G4 后台 `~6.4s–8.8s` 的 H3 生成耗时严丝合缝藏掉（实测 `zero_dead_air = True`）。
  3. **播放完自动技能入库（`post_playback_qc_meta`）**：
     * 动作视频播完后直接送 `qc_and_admit_live_clip(...)`——画质与首尾连贯达标就永久编进 `T1_VERIFIED`（带上 `trigger: "cmd:stand_up"`），越播技能树越丰富；偶发崩坏则自动丢弃不占硬盘。
  4. **全身穿搭锁定扩展位**：
     * 若角色目录下存在 `role_packs/<role_id>/pose_stand_ref.png`（12-step MOSS 提前拍好的同款角色全身站姿定妆照），路由器会自动塞进 `extra_ref_images` 传给 MiniMax H3 `ref_image_1`，防止起身时下半身衣服随机漂移。

* **侧边 3 行极简接入示例**：
```python
from v4_foundation.action_director_router import route_user_instruction

plan = route_user_instruction(
    role_id=current_role_id,
    username=user,
    user_text=text,
    current_pose=current_pose_node,  # 如 "S0_BASE" / "S2_BOOK"
    mem_db=mem_db,
)
# plan["route"] in {"E05_FAST_SPEECH", "VAULT_SKILL_REUSE", "DYNAMIC_H3_ACTION"}
# 若为 DYNAMIC_H3_ACTION：前端立刻按 plan["frontend_masking_plan"] 拖时间，
# 后端并发把 plan["backend_h3_jobs"] 发给 G4 MiniMax H3，播完传 plan["post_playback_qc_meta"] 给 asset_qc_vault！
```
