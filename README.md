# 🪐 AI Live Digital Human Studio — 全栈技术沉淀与跨端交接库

> **仓库定位**：本仓库系统性沉淀了我们在 **AI 实时交互数字人直播（情感陪聊 + 商业电商带货）** 方向趟过的全部技术路线、实测对比结论、已解决的工程大坑、核心生产级代码与云端一键复现基建。  
> **给公司 AI / 新协作 Agent**：请先阅读根目录下的 [`AGENTS.md`](./AGENTS.md)（或 [`CLAUDE.md`](./CLAUDE.md)），再按需查阅 [`docs/`](./docs/) 中的 5 篇专项技术圣经，即可在 1 分钟内 100% 掌握团队已有积累并无缝接力开发，**切勿重复踩已踩过的坑**。

---

## 🎯 一图看懂我们已经趟过的 7 层核心技术栈

| 层级 | 已趟通的核心技术 | 关键工程结论 / 实测基线 | 对应文档与源码 |
| :---: | :--- | :--- | :--- |
| **L1 角色与超写实定妆** | **MOSS-Image-SFT (12-step DMD)** + **Codex ImageGen** 物理真机光学写实配方 | 禁用 `Unreal Engine / 3D CG / HDR`；绑定真实相机镜头（iPhone 16 Pro / Contax T2 / Sony A7RV / Hasselblad）+ 7 维正交防雷同矩阵；已沉淀 22 位独立灵魂角色 + M01 苏知意全套多场景锚点 | [codex_photorealism_playbook.md](./docs/archive/codex_photorealism_playbook.md) |
| **L2 云端算力与网络基建** | **Colab G4 Blackwell (`RTX PRO 6000 96GB SM120`)** 90s 冷启 + `IndexTTS-2` 独立 `uv` 隔离 + HTTP/2 跨境隧道 | 严禁本地重推理；28GB 大权重用 `HF_HUB_ENABLE_HF_TRANSFER=1` 直拉（不从 Drive 拷）；Cloudflare 必加 `--protocol http2`（提速 5× 至 `670 KB/s`）；ComfyUI (`CUDA 13`) 与 `IndexTTS-2` (`Python 3.11 uv`) 进程解耦零冲突 | [04_MODELS_AND_CLOUD_INFRA.md](./docs/04_MODELS_AND_CLOUD_INFRA.md)<br>[infra/](./infra/) |
| **L3 音画同步模型路线选型** | **MiniMax H3 Ref2VA（大师蛙混合版）** vs `MuseTalk 1.5` vs `LatentSync 1.6` 正面实测 | 彻底淘汰 2D 换口型（嘴脸割裂）与 512p 局部扩散（慢且性价比低）；定型 **大师蛙 H3 + `qwen3-vl-4b-heretic` + `ClipProj v3.1` + LakonLab 2-step/4-step DWD + `Spark-H3 SM120` + `IndexTTS-2`**；单卡实现 **`net_RTF = 0.895 ≤ 1.0` 无限实时流** + 60 秒 12 滑窗零油腻 | [01_TECH_EVOLUTION_AND_DECISIONS.md](./docs/01_TECH_EVOLUTION_AND_DECISIONS.md)<br>[infra/workflows/](./infra/workflows/) |
| **L4 情感陪聊与连续播控 (V4–V5.5)** | **多灵魂隔离记忆 (`MultiSoulMemoryDB`)** + **6 姿态 124 条 1K 番外剧场** + 生产级反插播实时流 | SQLite WAL 按 `(role_id, username)` 隔离（热读 `<3ms`）；攻克「1 条弹幕回 3 遍」「多窗中途插播待机」「切态跳变」「静默断声」4 大直播连贯性难题；单元测试 10/10 PASS | [studios/v55_companion_studio/](./studios/v55_companion_studio/)<br>[studios/v4_foundation/](./studios/v4_foundation/) |
| **L5 商业电商零闪光革命** | 从女装 85 片切镜闪光法医定位 → **木星环 75 机械键盘三层零闪光母带管线** | 根治 3D-VAE 首帧暗陷、中段墙面曝光漂移、负向词爆彩灯与前端露黑底；**静态墙面 ROI 物理曝光/白平衡逐帧锁** + `BT.709 TV-Range` + 底层常驻 `requestVideoFrameCallback` 210ms 叠化；全库墙面亮差压至 **`0.55–1.17`** | [02_ZERO_FLASH_AND_PIPE_THEORY.md](./docs/02_ZERO_FLASH_AND_PIPE_THEORY.md)<br>[bake_jupiter_pilot.py](./studios/jupiter75_pipe_v21/bake_jupiter_pilot.py) |
| **L6 多基态流形 `S0` + 管子理论** | **4 低能基态流形 `S0 = {B0_0..B0_3}`** + **首尾真帧法兰验焊门禁 (`pipe_inspector.py`)** + **Tarjan 强连通图** | 打破机械回单一 `Base0` 雕塑假人感；摒弃虚高的 Pearson 相关系数，改用 **Body QC + All-Pairs Tail→Head (`SSIM + Face-SSIM + CIE76 ΔE + Farneback 光流 P90`) + SCC 闭环门禁**；产出 **24/24 入网 1K 管子、123 条真帧焊缝、16 条活人小动作/发呆 + 8 条原声讲品/FAQ** | [pipe_inspector.py](./studios/jupiter75_pipe_v21/pipe_inspector.py)<br>[05_JUPITER75_ASSET_LEDGER.md](./docs/05_JUPITER75_ASSET_LEDGER.md) |
| **L7 V2.1 导演直拍台与验焊入库** | **文字即镜头直拍台**（回复策略 3 档 / 画质 5 档 / `👑 神秘人` / 纯净 OBS `/stage` / 一键验焊入库） | 解除 `seated calmly` 坐姿锁与构图锁，自动切换 `stand_back / lean_in / free_motion`；原生中文透传给双语 `qwen3-vl-4b-heretic` 绝不吞词；顶部极角落防过曝锁 + 卡片透明展示 `📝 实发提示词`；实拍 `KBD-DIR-25BCB` 丝滑完成起身站立挥手 | [jupiter_pilot_server.py](./studios/jupiter75_pipe_v21/jupiter_pilot_server.py)<br>[jupiter_pilot_studio.html](./studios/jupiter75_pipe_v21/jupiter_pilot_studio.html) |

---

## 📸 实测效果一览（木星环 75 零闪光管网 & V2.1 导演起身实拍）

### 1. 首尾真帧法兰 `5×` 放大像素差热力图（全网 123 条验证焊缝）
![首尾真帧法兰热力图](./docs/assets/jupiter_flange_welds.jpg)

### 2. V2.1 导演直拍台「起身站立挥手」实测抽帧（`KBD-DIR-25BCB`）
![导演直拍起身站立实测](./docs/assets/director_standup_verify.jpg)

*(更多活人小习惯、喝水、害羞、托举展示键盘抽帧见 [`docs/05_JUPITER75_ASSET_LEDGER.md`](./docs/05_JUPITER75_ASSET_LEDGER.md))*

---

## 🗂️ 仓库目录结构

```text
ai-live-digital-human-studio/
├── README.md                                    # 本总览文档
├── AGENTS.md / CLAUDE.md                        # ⭐ 给公司 AI 自动读取的全局交接规范（必读！）
├── examples/
│   └── COMPANY_AI_ONBOARDING_PROMPT.md          # ⭐ 一键复制发给公司 AI 的交接开场白
├── docs/
│   ├── 01_TECH_EVOLUTION_AND_DECISIONS.md       # 完整技术演进史与路线选型实测结论
│   ├── 02_ZERO_FLASH_AND_PIPE_THEORY.md         # 零闪光三层根治 + 4基态流形 + 管子法兰理论 + V2.1 导演台
│   ├── 03_PITFALLS_AND_HARD_RULES.md            # 全套工程避坑清单（模型 / 算力 / 隧道 / 前端 / Windows）
│   ├── 04_MODELS_AND_CLOUD_INFRA.md             # 精确权重地址、节点配置与 90s 云端复现 SOP
│   ├── 05_JUPITER75_ASSET_LEDGER.md             # 木星环 75 全部 24 条 1K 零闪光管子与 123 条焊缝台账
│   ├── assets/                                  # 轻量 JPG 质检抽帧与法兰热力图
│   └── archive/                                 # V4.0 → V5.5 历史原始交接圣经归档
├── studios/
│   ├── jupiter75_pipe_v21/                      # ⭐ 最新商业电商旗舰（零闪光 4 基态管网 + V2.1 导演直拍台）
│   ├── v55_companion_studio/                    # 情感陪聊旗舰（V5.5 实时 5 帧滑窗流 + 6 姿态番外剧场）
│   ├── v4_foundation/                           # 通用底座（多灵魂 SQLite 记忆 / 4 级 CPU 质检 / 动作路由）
│   └── fashion_ec_archive/                      # 女装电商 7 节点实验代码 & 共用 Comfy/TTS 工具库
└── infra/
    ├── notebooks/                               # Colab G4 Blackwell / A100 一键启动防降级 Notebook
    ├── scripts/                                 # G4 3分钟冷启脚本、IndexTTS-2 独立 uv 脚本、MuseTalk 归档引擎
    └── workflows/                               # 大师蛙 MiniMax H3 参考工作流 JSON
```

> **关于大体积资产说明**：为保持 GitHub 仓库轻量秒克隆（`< 5 MB`），所有 1K `.mp4` 母带视频（如木星环 75 的 24 条母带、`USTC_LiveStudio_v55_Snapshot.zip` 1.6 GB、女装 86 条 MP4）与 28 GB 模型权重均保存在本地工作站与 Google Drive / HuggingFace，仓库内完整保留所有**代码、注册表 JSON、焊缝图谱、Notebook、工作流 JSON 与可视化质检图**。

---

## ⚡ 在公司如何让 AI 立即接手干活？

1. 在公司电脑克隆本仓库（或直接把私有仓库授权给公司 AI 工具）。
2. 复制 [`examples/COMPANY_AI_ONBOARDING_PROMPT.md`](./examples/COMPANY_AI_ONBOARDING_PROMPT.md) 里的提示词发给公司 AI。
3. 公司 AI 会自动读完 `AGENTS.md` 与 `docs/01~05`，**直接站在 V2.1 零闪光管网 + V5.5 实时流的肩膀上继续开发**！
