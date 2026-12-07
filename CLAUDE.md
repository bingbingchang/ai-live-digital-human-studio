# AGENTS.md — AI-to-AI 工程上下文与交接铁律

> **致接手本仓库的 AI 助手（Claude Code / Cursor / Codex / Antigravity / Gemini）**：
> 你正在接手一套已经历 **V1 → V4.7 → V5.0 → V5.5（情感陪聊实时流）→ 女装 85 片电商试点 → 木星环 75 机械键盘 V2.1（零闪光 4 基态管子法兰直播间）** 多轮真机验证的 **AI 实时交互数字人直播工程体系**。
> 请在动手写任何代码或设计任何方案前，**先完整阅读本文件**，并按需查阅 `docs/01` ~ `docs/05`。**严禁重复尝试我们已证实走不通的路线，也严禁破坏已验证通过的硬工程约束！**

---

## 1. 当前主线目标与所处阶段

- **真实目标场景**：商业级 1K (`768×1024 @ 24fps`) **AI 电商直播带货（当前验证 SKU：虚拟机械键盘「木星环 75 / Jupiter Ring 75」，主播：M01 苏知意）**，兼顾 **极强“活生生的真人呼吸感”**（静默发呆、小习惯、喝水、害羞、突发插曲与专业讲品/FAQ 穿插）+ **0-GPU 离线管网秒回** + **云端 G4 实时定制回复与 P0 导演直拍**。
- **当前最新旗舰代码目录**：`studios/jupiter75_pipe_v21/`
  - 服务端：`studios/jupiter75_pipe_v21/jupiter_pilot_server.py`（V2.1，端口 `8800`）
  - 导演中控台：`studios/jupiter75_pipe_v21/jupiter_pilot_studio.html`
  - 纯净 OBS 推流舞台：`studios/jupiter75_pipe_v21/jupiter_stage.html`
  - 管子质检与真帧法兰验焊门禁：`studios/jupiter75_pipe_v21/pipe_inspector.py`
  - 零闪光烘烤管线：`studios/jupiter75_pipe_v21/bake_jupiter_pilot.py` & `bake_jupiter_living_pipes.py`
  - 已验管网注册表：`studios/jupiter75_pipe_v21/registry_jupiter_pilot.json`（**24/24 入网，123 条真帧焊缝，主强连通环 SCC = 24/24，墙面亮差 `0.55–1.17`**）
- **历史情感陪聊旗舰代码目录**（含 5 帧滑窗无限实时流、多灵魂记忆、RTF 抖动缓冲等可复用组件）：
  - `studios/v55_companion_studio/live_server_v55.py`
  - `studios/v4_foundation/`（`multi_soul_memory.py`, `asset_qc_vault.py`, `action_director_router.py`）

---

## 2. 不可违背的 8 条工程铁律（Hard Rules）

1. **云端 GPU 唯一原则**：严禁在普通开发机/笔记本本地跑重型 PyTorch 扩散/视频/TTS/LLM 推理；所有重推理统一跑云端（已验证主力：`Google Colab Pro+ G4 RTX PRO 6000 Blackwell 96GB SM120` 或同级 A100/H100 云卡）。本地仅运行 FastAPI 编排、OpenCV 纯 CPU 质检与浏览器前端。
2. **禁止盲目批量产片 — 先验管子再扩容（管子理论）**：
   - 每一条待机/交互视频都是一段“管子”，必须同时通过 **管身质检（Body QC）** 与 **首尾真帧法兰对接（Real-Frame Tail→Head Flange Weld：`Full SSIM >= 0.91`, `Face SSIM >= 0.85`, `seam_wall_dY <= 0.65`, 真 CIE76 `dLab <= 3.0`, `Farneback 光流 P90 <= 2.4px`）** + **Tarjan 强连通分量 (SCC) 闭环检**，才能标记 `valid_predecessors` / `valid_successors` 并入网！
   - **绝对禁止使用 Pearson `np.corrcoef` 作为切镜连贯指标**（高亮墙面上头偏 60px 依然会虚高到 `0.97`）。
3. **禁止单一 `Base0` 雕塑复位**：低能基态 `S0` 必须是一个多点流形（如 `S0 = {B0_0 正坐, B0_1 搭旋钮, B0_2 微倾听弹幕, B0_3 托腮发呆}`），切片在 `B0_i → B0_j` 间自然流转。
4. **零闪光三层防线不可拆**：
   - 生成层：**纯正向光影描述**，**严禁在 MiniMax H3 Prompt 里出现 `RGB / strobe / flicker / neon / rainbow / zoom / pan` 等负向词**（写 `"zero RGB strobes"` 反而会召唤满墙彩虹灯！）；
   - 母带层：`FastLabColorMatch(0.45)` + **静态墙面 ROI 曝光/白平衡逐帧锁**（注意 `WALL_MASK` 必须避开托腮/挥手时的头发遮挡；起身自由运镜改用极角落 `max_gain_dev=0.07` 防过曝）+ 统一 `BT.709 TV-Range H.264 (CRF 17, GOP 24)`；
   - 播放层：底层 `<video>` 永远 `zIndex:1, opacity:1` 垫底（严禁两层同时降透明露黑底），在结束前 `0.24s` 预触发，等顶层 `requestVideoFrameCallback` 首帧绘制后再做 `210ms` 顶层叠化 + `-45dB` WebAudio 室内底噪。
5. **MiniMax H3 硬技术参数**：
   - 推荐底座：`DasiwaMinimaxH3_dasiwaREF2VAHybridV1.safetensors` + `qwen3-vl-4b-heretic_fp8_e4m3fn.safetensors` + `mmh3-4b-ClipProj-v3.1.safetensors` + LakonLab `pi_h3_2step_dwd_adapter_int8_convrot` (`max_raw_t=0.93`) / `pi_h3_4step_dwd_adapter_int8_convrot` (`max_raw_t=0.96`) + `Spark-H3 SM120`。
   - 帧数需严格对齐模型要求（经典 `17k+5` 如 `90 / 107 / 124 / 141 / 158`，DWD 末窗 `4k+2`）；单窗双端锁定切片控制在 **`≤ 5.5–6.0s`（18–25 汉字）** 一次过检率最高。
   - **静音切片绝对不能传 `ref_audio_0`**（否则会乱码呓语）。
   - **重跑同一种子会触发 LakonLab `DWD Decode` 缓存报错（`No DWD pixels for this latent`）**，重试必须更换 seed。
6. **导演直拍台必须尊重字面提示词**：
   - 当用户指令包含起身/转圈/退后等大动作时，**严禁拼接 `seated calmly` 和 `locked identically to <Picture 1> framing`**，且默认释放坐姿尾帧锁（`end_basin="free"`）；
   - 未配置外接 LLM 时，**严禁吞掉未命中词典的中文原话** —— `qwen3-vl-4b-heretic` 原生懂中文，必须忠实透传！
7. **不要走已经证伪的弯路**：
   - 不要退回 `MuseTalk 1.5`（嘴脸割裂）或 `LatentSync 1.6`（耗时与全图原生 H3 打平且只动下半脸）；
   - 不要在 Colab CUDA 13 环境直接 `pip install facenet-pytorch`（会把 PyTorch 2.14 降级摧毁），`IndexTTS-2` 必须装在独立 `uv` Python 3.11 venv 中走本地 HTTP 微服务（`:8796`）；
   - Cloudflare Quick Tunnel 必须加 `--protocol http2`；Windows 读中文路径图片必用 `cv2.imdecode(np.fromfile(...))`；Windows 调 tunnel 若遇 `urllib` SSL EOF 改用 `curl.exe`。
8. **活人感优先于纯卖货复读**：默认播控节奏应穿插大量静默小动作/发呆/意外插曲（喝水/害羞/突发敲轴），避免主播像销售机器人一样嘴不停。

---

## 3. 已验证模型栈速查

| 组件 | 实测最佳配置 | 备注 |
| :--- | :--- | :--- |
| 视频 Diffusion 底座 | `DasiwaMinimaxH3_dasiwaREF2VAHybridV1.safetensors` | 相比原版官模人脸/手部/动态更自然 |
| 文本编码器 | `qwen3-vl-4b-heretic_fp8_e4m3fn.safetensors` + `mmh3-4b-ClipProj-v3.1.safetensors` | 原生中英双语，`ClipProjLoader` 常驻显存 |
| 加速适配器 | LakonLab `pi_h3_2step_dwd_adapter_int8_convrot` / `pi_h3_4step_dwd_adapter_int8_convrot` | 2步用于实时流 (`net_RTF=0.895`)，4步用于 1K 电影母带 |
| 语音合成 | `IndexTTS-2`（独立 `uv` venv，端口 `8796`） | 音色克隆 + 8 维情感向量解耦，经 `MiniMaxH3AddGuide` 锁入外部音轨 |
| 导演大脑 LLM | 云端 `Qwen/Qwen3-14B` (NF4 4-bit, ~9.5GB VRAM) 或外接 OpenAI 兼容 API（如 DeepSeek） | 负责多灵魂口语回复与中→英分镜直译 |
| 角色底图生成 | `MOSS-Image-SFT` (12-step DMD) 或 Codex ImageGen (`gpt-6.2-sol/astra`) | 物理真机光学词条，零 3D CG 塑料感 |

---

## 4. 下一步高价值开发 Backlog（供公司继续推进）

1. **站姿闭环新基态 `B1_0`**：目前 V2.1 已跑通单向 `B0_0 → 站起挥手 (FREE)`（`KBD-DIR-25BCB`）；下一步可铸造稳定站姿锚点 `B1_0`，并烘烤 `B0_0 → B1_0`（起身）、`B1_0 → B1_0`（站姿展示全身/产品）、`B1_0 → B0_0`（优雅落座）进入强连通管网。
2. **电商直播高频管子扩容**：补齐之前被严苛门禁筛掉的 `KBD-EV-01`（轻咳小插曲）、`KBD-FQ-01`（Mac/Win/iPad 三模秒切），新增赠品展示（防尘罩/拔轴器）、逼单库存提醒、礼盒开箱等管子。
3. **接入公司真实 LLM / 商品知识库 / 真实弹幕流（抖音/快手/视频号/淘宝）**：
   - 将 `jupiter_pilot_server.py` 的 `_call_external_llm` 接入公司内部 LLM 或 DeepSeek，同时复用 `studios/v4_foundation/multi_soul_memory.py` 做观众长期记忆；
   - 将 `studios/v55_companion_studio/live_server_v55.py` 的 **5 帧滑窗逐窗推送 + RTF 抖动缓冲** 能力合入 `jupiter_pilot_server.py`，实现电商场景下的超低延迟多窗长语音直播回答。
4. **公司私有云 GPU 替代 Colab G4**：将 `infra/scripts/g4_fresh_bootstrap.py` 与 `g4_v50_env_setup.py` 迁至公司常驻 `RTX PRO 6000 / H100 / H20 / A100` 节点（告别 Colab 休眠断连与 Cloudflare 临时隧道）。

---

## 5. 文档阅读导航

- 技术全景与路线对比：[`docs/01_TECH_EVOLUTION_AND_DECISIONS.md`](./docs/01_TECH_EVOLUTION_AND_DECISIONS.md)
- 零闪光 + 4基态 + 管子法兰理论 + 导演台详解：[`docs/02_ZERO_FLASH_AND_PIPE_THEORY.md`](./docs/02_ZERO_FLASH_AND_PIPE_THEORY.md)
- 避坑圣经（开发前必扫）：[`docs/03_PITFALLS_AND_HARD_RULES.md`](./docs/03_PITFALLS_AND_HARD_RULES.md)
- 模型权重与云端 90s 复现指南：[`docs/04_MODELS_AND_CLOUD_INFRA.md`](./docs/04_MODELS_AND_CLOUD_INFRA.md)
- 木星环 75 全部 24 条母带与焊缝台账：[`docs/05_JUPITER75_ASSET_LEDGER.md`](./docs/05_JUPITER75_ASSET_LEDGER.md)
