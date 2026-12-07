# 🌸 Live Studio V5.5 线上运行态与主对话交接文档（Handoff State）

> 更新时间：2026-12-03（由 V5.5 专项推进线程同步至工作区，供主对话随时无缝衔接）

## 1. 实时云端服务（Colab G4 Blackwell RTX PRO 6000 96GB）
- **V5.5 导演中控台（端口 8795）**：`https://sean-pic-intimate-solving.trycloudflare.com/`
- **V5.5 纯净 OBS 舞台**：`https://sean-pic-intimate-solving.trycloudflare.com/stage?subs=1`
- **ComfyUI 推理后端（端口 8188）**：`https://mark-russia-trainers-baking.trycloudflare.com`
- **Colab Notebook**：`https://colab.research.google.com/drive/<REDACTED_COLAB_NOTEBOOK_DRIVE_ID>`（防回收心跳格 `单元格 5` 持续运行中）
- **常驻引擎**：`DasiwaMinimaxH3_dasiwaREF2VAHybridV1.safetensors` + `Spark-H3 SM120` + `qwen3-vl-4b-heretic_fp8_e4m3fn + mmh3-4b-ClipProj-v3.1` + `IndexTTS-2 (8796)` + `Qwen3-14B-4bit`

## 2. 默认主角与 6 姿态 124 条 1K (`768×1024`) 永久编号资产库
- **默认主角**：`M01_A05_sweet_butter_knit`（**苏知意 · 清纯鹅黄针织温柔邻家妹**），完整保留 `#A10 林晚意` 及 5 位旧 VIP 角色（全 7 角色总计 **257 条**切片）。
- **六姿态像素锁锚点**（均已归档至 `USTC_LiveStudio_v55_Snapshot.zip` 及本地 `role_M01/`）：
  1. `P_DESK_FRONT`：`pack_anchor_M01_A05_sweet_butter_knit.png`（镜头正坐聊天/长发呆/扭头/直播内容主线）
  2. `P_STORY_READ`：`pack_anchor_M01_A05_sweet_butter_knit_story_read.png`（低头翻书伴读）
  3. `P_CAT_DESK`：`pack_anchor_M01_A05_sweet_butter_knit_cat_desk.png`（🐱 小白布偶猫跳上书桌番外）
  4. `P_TEA_CUP`：`pack_anchor_M01_A05_sweet_butter_knit_tea_cup.png`（🍵 深夜热桂花花茶番外）
  5. `P_JOURNAL_WRITE`：`pack_anchor_M01_A05_sweet_butter_knit_journal.png`（✍️ 灵感写晚安手账番外）
  6. `P_HEADPHONE_VIBE`：`pack_anchor_M01_A05_sweet_butter_knit_headphones.png`（🎧 戴奶白色头戴耳机听歌番外）
- **124 条编号资产分布**（详见 `v55_m01_registry.json`）：
  - `M01-LIVE-001..007`（**7 段 1K 4-step IndexTTS-2 直播内容主线，共 114.0s**；`M01-LIVE-008..012` 待下次 G4 启动后运行 `bake_m01_wave6_broadcast_show.py` 断点续烤 5 段即齐！）
  - `M01-ST-001..024`（**24 章 0-GPU IndexTTS-2 原声伴读**）：**《朱自清·荷塘月色》12 章无删减完整全篇**（`007..012` + `019..024`）+ 《安徒生·夜莺》6 章（`001..006`）+ 《王尔德·快乐王子》6 章（`013..018`）
  - `M01-FAQ-001..012`（**12 条 0 秒预烤 FAQ**）：5 大高频意图各配 2–3 套不同动作变体，随机轮播
  - `M01-TR-S2C-001..008`（**8 条多情绪读书→聊天过渡桥**） & `M01-TR-C2S-001..006`（**6 条多情绪聊天→回书过渡桥**）
  - `M01-RD-001..008`（**8 条伴读呼吸/翻页/望窗发呆切片**） & `M01-S0-001..011`（**11 条 S0 基础与 6.6s 长发呆/扭头切片**）
  - `M01-EX-001..012`（12 条 8 态微表情）、`M01-AC-001..012`（12 条动作）、`M01-FB-001..007`（7 条口型保底）
  - **4 大完整 0-GPU 番外剧场支线（共 17 条，均含像素锁进出过渡 + 6.6s 核心演出 + IndexTTS-2 真人原声）**：
    - `M01-EV-CAT-001..005`（🐱 小白猫跳桌 · 5 段）
    - `M01-EV-TEA-001..004`（🍵 桂花热花茶 · 4 段）
    - `M01-EV-JRN-001..004`（✍️ 灵感写手账 · 4 段）
    - `M01-EV-MUS-001..004`（🎧 戴耳机听歌 · 4 段）

## 3. 核心能力与 API 端点
- **服务端**：`e:\AI\科大云宇宙\outputs\g4_live_assets\v55_broadcast_studio\live_server_v55.py`
- **前端 / OBS**：`static/index_v55.html`、`static/stage_v55.html`（含情绪意图感知过渡桥 `pickBridgeClip`、完整篇目顺序播放 `sortStoriesBySeries`、一键 `🐱 小猫番外` + 闲暇稀有机率随机触发、在线编号库试播与 `(V,A)` 编辑器）
- **新增 API**：`GET /api/assets`、`POST /api/assets/update`、`POST /api/attention`、`POST /api/viewer_join`、`POST /api/trigger_event`（`{"event":"cat_visit"}`）、`POST /api/bake_asset`、`POST /api/save_to_vault`（自动编号 `M01-DIR-001+`）

## 4. 持久化备份
- **本地母包**：`e:\AI\科大云宇宙\outputs\g4_live_assets\USTC_LiveStudio_v55_Snapshot.zip`（1493.7 MB，全 7 角色 240+ 切片，含 M01 全部 117 条 1K 资产 + 6 姿态锚点 + V5.5 连续性修复后完整代码）
- **Google Drive 云端冷备（`Colab Notebooks`）**：`USTC_LiveStudio_v55_Snapshot.zip` — ID: `<REDACTED_V55_SNAPSHOT_DRIVE_ID>`

## 5. V5.5 生产连续性大修复（已热更上线至 G4 并真机 E2E PASS）
- **根治「1 条弹幕看似回 3 遍」**：后端新增 `_partition_chunk_speech` 逐窗切片字幕（`chunk_speech`）+ 全非导演弹幕防抖（公域 `2.5s` / VIP `1.5s`）；前端 `replyPin` 按 `req_id` 去重常驻，不再每窗重复刷新。
- **根治「多窗接力中途插播待机视频」**：
  - 后端将首窗 `w0_len` 强制提升至 `124f (5.17s)` 并行合成尾段 IndexTTS-2，同时在异常中断时兜底发出 `stream_complete`。
  - 前端双端（`index_v55.html` & `stage_v55.html`）实装 **RTF 动态原子抖动缓冲 (`stagedByReq`)** + **`activeStreamReqId` 绝对反插播硬锁** + 末 0.55s `0.82x` 温和缓冲 + 尾帧定格等待与 6.5s 防死锁看门狗。
  - **G4 真机 4 窗 E2E 实测（18.63s 连续回应）**：窗 1 `5.17s` → 窗 2 `gen=4.73s (RTF 0.954)` → 窗 3 `gen=4.50s (RTF 0.908)` → 窗 4 `gen=4.03s`（全程正余量，0 插播待机）。
- **根治「弹幕 ↔ 读书 ↔ 待机切换画面跳变」**：
  - 后端所有常规回复（及 `loop_back=True` 导演直拍）末窗强制 `end_img = anchor_img` 收敛回 `P_DESK_FRONT`，每发出一段即刷新 `emotion_va.last_interaction_ts`，且队列非空时禁止 `va_heartbeat_loop` 误切 `READ_STORY`。
  - 前端全面取消 `listen_cue` / `attention_shift` / `enqueueWithPoseBridge` 的中途硬切，改为精确等到当前切片播放至像素锁 `end_pose` 边界再衔接唯一桥接切片（先清理可替换 `preloadedClip` 再计算 `tailPose`，杜绝双桥叠加）。
- **声学丝滑度**：双端 WebAudio 新增 `-46 dB` 温暖低通室内底噪床（`ensureRoomTone`），消除静默待机与说话切片之间的声音门控断层感。
- **单元测试**：`test_v55_bugfixes.py`（由 Codex `gpt-6.2-astra` 编写验证）10/10 PASS。
