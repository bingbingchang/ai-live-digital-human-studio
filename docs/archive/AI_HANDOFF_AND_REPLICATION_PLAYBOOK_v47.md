# 📘 USTC 元宇宙 AI 直播系统 · 跨 AI 交接与完整复现手册（Master Playbook）

> **给正在阅读本手册的新 AI / 协作 Agent**：
> 你接手的是 `e:\AI\科大云宇宙` 项目下的 **实时 768p 原生音画 AI 主播直播系统（v4.7 神秘人金手指无限动作导演版 + Tier-2 实时流待机金库）**。本手册包含全部已验证架构、精确模型仓库地址、本地文件地图、关键技术突破与已踩坑记录，请严格遵守下述铁律并直接基于现有成果续做，**不要从零造轮子**。

---

## 1. 铁律与硬约束（Hard Constraints — 必守！）

1. **云端 GPU 唯一原则（严禁本地重推理）**：
   - 用户本地 Windows PC 严禁跑本地 PyTorch / Diffusion / 视频生成 / ComfyUI 重推理（极易卡死或崩溃）。
   - 所有 AI 视频/大模型推理必须在云端执行（主力：**Google Colab Pro+ G4 `RTX PRO 6000 Blackwell 96GB`**，备选 `H100`）；本地仅允许轻量 Python 编排、OpenCV 纯 CPU 质检、HTTP 调度与代码编辑。
2. **严禁绕过人机验证**：
   - Colab 重连如弹出 reCAPTCHA / 登录验证，**必须立刻停下让用户手动操作**，严禁尝试点击、绕过或脚本破解。
3. **Colab 显卡防降级规则**：
   - Colab 无原生“禁止降级”开关；所有云端开机脚本顶部必须先检查 `torch.cuda.get_device_name(0)`，若被暗降为 `A100 / L4 / T4`（尤其是 `Spark-H3 sm120` 仅支持 Blackwell G4），应立即调用 `google.colab.runtime.unassign()` 自动退卡止损，且不要短时间高频刷连以免触发验证码冷却。
4. **MiniMax H3 硬技术规则**：
   - 视频帧数必须严格对齐 **`frames % 17 == 5`**（如 `90` = 3.75s、`107` = 4.46s、`124` = 5.17s、`141` = 5.88s、`158` = 6.58s、`192` = 8.0s、`226` = 9.42s、`260` = 10.83s）。
   - 原生中文口播必须使用 `<d>[Mandarin] ... </d>` + `<Audio 1>` 音色参考 + `<Picture 1>` 主体锚定。
   - **28 GB 大权重不要从 Google Drive 挂载拷贝**（慢且限流），必须用 `HF_HUB_ENABLE_HF_TRANSFER=1` 并行从 HuggingFace 直拉（Colab 内网 ~60–90 秒）；只有小体积资产（角色底图、灵魂卡、记忆库、金库视频）存 Google Drive。
5. **界面与多窗口协作纪律**：
   - 除非用户明确要求，否则暂不动前端 UI 布局（`index_v45.html` / `stage_v45.html` 已原生支持状态树 BFS 路由与全部 WS 协议）。
   - 修改线上服务时新建版本号文件（如 `live_server_g4_v48.py`），避免覆盖其他并行窗口正在操作的文件。

---

## 2. 60~90 秒一键云端复现指南（$0 额外存储费）

### 方式 A：直接使用 Google Drive 现成一键开机 Notebook（最推荐）
- **Colab 直达链接**：`https://colab.research.google.com/drive/<REDACTED_COLAB_NOTEBOOK_DRIVE_ID>`
- **本地镜像备份**：`e:\AI\科大云宇宙\outputs\g4_live_assets\USTC_G4_OneClick_CloudBoot.ipynb`
- **配套快照（已上传 Google Drive `Colab Notebooks`）**：`USTC_LiveStudio_v47_Snapshot.zip`（`30.73 MB`，Drive ID `<REDACTED_V47_SNAPSHOT_DRIVE_ID>`，含 `deploy_live_studio_v47_on_g4.py`、全部 22 角色锚点底图、`#06` 站姿参考图、`anchor_voice_5s.wav`、记忆库种子）
- **运行顺序**：
  1. **Step 0**：严格 GPU 门卫（只放行 G4 Blackwell / H100，降级自动 `runtime.unassign()`）；
  2. **Step 1**：90 秒并行装齐 `ComfyUI` + `ComfyUI-piFlow` + `ComfyUI-VideoHelperSuite` + `Spark-H3 sm120`（仅 Blackwell 安装）+ `Tier2RealtimeNodes` + **全部 7 个核心权重**，启动 `127.0.0.1:8188` 并弹出 `trycloudflare.com` HTTP/2 隧道；
  3. **Step 2（可选，5 秒）**：挂载 Drive 解压快照 + 自动恢复上次备份的 `multi_soul_memory.db` 和 `vault/` + 拉起 **`v4.7` 神秘人直播间（端口 `8795` + 公网隧道）**；
  4. **Step 3（关机前点一下）**：把本轮新攒的记忆库与金库视频备份回 `MyDrive/USTC_LiveStudio_Backup/`。

### 方式 B：从零复现的精确依赖与权重清单（100% 实测可用）
- **核心代码仓库**：
  - `https://github.com/comfyanonymous/ComfyUI.git`
  - `https://github.com/Lakonik/ComfyUI-piFlow.git`
  - `https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git`
  - Blackwell G4 专属加速核：`https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.0/ComfyUI-Spark-H3-0.2.0-linux-x86_64-sm120-cu130.zip`
- **全部 7 个精确 HuggingFace 权重**（`HF_HUB_ENABLE_HF_TRANSFER=1` 并行下载）：
  1. `Comfy-Org/MiniMax-H3` → `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`
  2. `Comfy-Org/MiniMax-H3` → `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`
  3. `Comfy-Org/MiniMax-H3` → `vae/minimax_h3_video_vae_fp16.safetensors`
  4. `Comfy-Org/MiniMax-H3` → `vae/minimax_h3_audio_vae_fp32.safetensors`
  5. `Lakonik/pi-H3` → `pi_h3_2step_dwd_adapter_int8_convrot.safetensors`（放入 `models/loras/`）
  6. `Lakonik/pi-H3` → `pi_h3_4step_dwd_adapter_int8_convrot.safetensors`（放入 `models/loras/`）
  7. `lightx2v/Minimax-h3-Turbo` → `minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`（放入 `models/loras/`，`v4.7` 直播间主力 `hq768` LoRA！）
- **本地导演大模型（与 ComfyUI 同驻 G4 96GB，加载完仍余 ~25.8 GB 空闲显存）**：
  - `Qwen/Qwen3-14B`（NF4 4-bit `bitsandbytes` 量化，关闭 thinking 模式，单次推理 ~1.9–2.5s）。

---

## 3. 本地工程文件地图（Verified Asset & Code Map）

根目录：`e:\AI\科大云宇宙\outputs\g4_live_assets\`

| 路径 | 作用与当前状态 |
| :--- | :--- |
| `live_server_g4_v47.py` | **当前最新旗舰线上服务端（v4.7）**：100% 原生 768p 音画一体 + 四节点状态树（`S0_BASE / S1_CHAT / S2_BOOK / S3_COFFEE`）+ 22 独立灵魂 + 快慢双脑角色隔离记忆 + 纯 CPU 四级质检技能金库 + **`神秘人` 金手指无限自由动作导演** + `/api/vip`、`/api/skills`、`/api/health` |
| `deploy_live_studio_v47_on_g4.py` | 自解压一键部署脚本（内嵌 `live_server_g4_v47.py` + `static/index_v45.html` + `static/stage_v45.html` + 22 份 `soul_card.json`，保持 ComfyUI 与公网 URL 不变） |
| `USTC_G4_OneClick_CloudBoot.ipynb` | `$0` 一键防降级云启动 Notebook（已上传至 Google Drive） |
| `USTC_LiveStudio_v47_Snapshot.zip` | `30.73 MB` v4.7 轻量资产快照（已上传至 Google Drive） |
| `static/index_v45.html` & `stage_v45.html` | 互动导演台 + 纯净 OBS 舞台前端（内置双 `<video>` 交叉淡化 + 状态树 BFS 合法路径规划 + 0.5s 原生反应链零冷场拖时间） |
| `v4_foundation/multi_soul_memory.py` | 多角色独立灵魂 & 快慢双脑记忆模块（`PRIMARY KEY (role_id, username)` 严格隔离，热路径 `<3ms`，含 8 维 IndexTTS-2.5 情感向量预设与 `BrainAdapter` 抽象接口） |
| `v4_foundation/asset_qc_vault.py` | 纯 CPU 四级视频自动质检与编号引擎（`T0_GOLD / T1_VERIFIED / T2_CANDIDATE / T3_DISCARD`） |
| `v4_foundation/action_director_router.py` | 独立动作路由与零冷场时间预算编排器原型（逻辑已融合进 `live_server_g4_v47.py`） |
| `v4_foundation/V402_SIDE_WINDOW_HANDOFF.md` | IndexTTS-2.5 / CosyVoice / 双脑记忆 / 质检金库 / 动作路由交接规范 |
| `role_packs/<22个角色目录>/` | **22 套完整角色包**（共 286 条已质检 MP4、22 份 `soul_card.json`、22 份 `asset_registry.json`；`06_C06_glasses_intellectual_allure/pose_stand_ref.png` 为 `#06 温知夏` 全身站姿定妆图） |
| `h3_tier2_lab/g4_fresh_bootstrap.py` | Tier-2 实时流极速重装脚本（含 `FastH264VideoSave` 与 `FastLabColorMatch` 自定义节点） |
| `h3_tier2_lab/idle_vault_768p/` | **768p 电影级待机金库**：Pack A（159/160）+ Pack B 已抢出 13 条 = **172 条 `T0_GOLD`（579.5 MB）**，支持 `idle_asset_factory_packB_768p.py` 断点续跑补齐剩余 124 条 |
| `outputs/streamer_casting/g4_batch/` | 24 位 12-step MOSS-Image-SFT 东亚女主播定妆照原图与三张选角总览板 |

---

## 4. 已验证核心技术突破（避免后续 AI 走弯路）

1. **三点关键帧链式锚定（解决“站起来”不离座/下半身衣服漂移）**：
   - ComfyUI 的 `MiniMaxH3AddGuide` 支持多节点串联锚定任意帧！对有 `pose_stand_ref_<role_id>.png` 的角色（当前 `#06 温知夏` 已拍好），单条 `124f (5.17s)` 视频同时链式锚定 **`frame_idx=0 (S0坐姿) → frame_idx=62 (全身站姿参考图) → frame_idx=-1 (S0坐姿)`** + `ref_images.ref_image_1` (`<Picture 2>`)，实测 `start_ssim=0.959 / end_ssim=0.959 / 100.0分`，物理 100% 优雅起身再落座！
2. **复合指令防正则劫持 + `神秘人` 金手指绝对服从（v4.7）**：
   - `VIP_GOD_USERS` 默认含 `["神秘人", "开发者", "导演", "神秘嘉宾", "gm", "admin"]`（可通过 `GET/POST /api/vip` 免重启热改）。
   - `神秘人` 发话自动插队到最前、关闭去重冷却、向 `Qwen3-14B` 注入绝对服从法则，并把英文分镜 + 中文原指令双语喂给 MiniMax H3 的 `Qwen3-VL-32B` 文本编码器；实测 `#20 蓝汐夜` 执行*“假装生气鼓起腮帮子扭过头，再偷偷笑出来”*拿到 `100.0 分`！
   - 单动作正则仅匹配纯单一指令；一旦出现复合动作（如*“站起来给我比个大大的心”*），自动绕过死板单动作缓存、取消 `mid_guide_img` 硬锁（保留 `<Picture 2>` 穿搭参考），交给 AI 自由编排。
3. **大动作质检防误杀**：
   - 起身露出深色裙装会导致稀疏采样帧整体亮度变化 `~28.6`，必须对 `energy >= 2` 大动作改用**首尾相邻帧防闪烁检测 (`adj_flicker <= 16.0`)** 并放宽 `mid_stab` 分母至 `0.36`，同时严格守住 `start_ssim / end_ssim / sharpness`。
4. **Windows 本地开发已踩坑速查**：
   - Windows `urllib` 访问 `trycloudflare.com` 易报 `SSL: UNEXPECTED_EOF_WHILE_READING`，一律改用 **`curl.exe -sS`** 并剥离 UTF-8 BOM（`.lstrip("\ufeff")`）。
   - Windows `cv2.imread()` 读取含中文路径（如 `科大云宇宙`）会静默返回 `None`，一律改用 **`cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)`**。
   - PowerShell 5.1 不支持 `&&`（改用 `;`），不要在 `python -c` 里写复杂转义双引号，优先写独立 `.py` 脚本执行。

---

## 5. 待推进的高价值下一步（Backlog）

1. **`v4.7.1` 无站姿图角色的两段式无束缚全身起身**：
   - 已通过实测发现：没有 `pose_stand_ref.png` 的角色（如 `#20 蓝汐夜`）在单段 `f0=S0 + f-1=S0` 下执行“站起来比心”时，会被两头坐姿帧拉回座椅。解法：凡无站姿参考图且 `full_body=True` 的动作，自动走两段拼接——**第一段 `end_img=None`（彻底释放坐姿束缚，自由起身/转身并提取末帧 `temp_s4.png`）→ 第二段 `start_img=temp_s4.png, end_img=S0_BASE` 边说边优雅归位**，再 `ffmpeg` 无损拼成单条 `S0→S0` 闭环片！
2. **IndexTTS-2.5 情感音色升级**（利用 G4 剩余 `~25.8 GB` 显存）：
   - 22 份 `soul_card.json` 里已经全部预置好了 **IndexTTS-2.5 8 维情感向量 `emo_presets`** 和 `speed_default`，只需在云端加载 IndexTTS-2.5（6~8 GB 显存）并将合成的情感干声作为 MiniMax H3 外部音轨或实时语音驱动即可彻底解决“音色平、语速机械”。
3. **Pack B 768p 金库断点续跑**：
   - 新 G4 开机拿到 ComfyUI 8188 新隧道后，跑 `h3_tier2_lab/idle_asset_factory_packB_768p.py` 自动跳过已完成 172 条、补齐剩余 124 条 768p 电影级待机片。
