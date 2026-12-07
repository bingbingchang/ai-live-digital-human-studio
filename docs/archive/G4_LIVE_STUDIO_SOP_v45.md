# 🎬 Cloud G4 广播级实时交互 AI 直播间 — 可复用技能、架构沉淀与避坑 SOP（v2.1 → v4.5）

> **适用环境**：Google Colab G4（`NVIDIA RTX PRO 6000 Blackwell`, `102 GB / 95 GB` 可用显存, `sm_120`, `CUDA 13.0`, `PyTorch 2.14`）+ Windows 本地轻控制端（**严格零本地重度推理**，所有 AI 计算均在云端 G4 运行，外接 API 费用 `$0`）。
> **当前最终定型版本**：**v4.5 原生 768p 多灵魂旗舰版**（已与主对话 `v4_foundation` 22 张独立灵魂卡、快慢双脑记忆与纯 CPU 质检金库 100% 零冲突融合）。

---

## 1. 最终定型架构总览（v4.5）

```mermaid
flowchart LR
    U["观众浏览器 / OBS /stage\n双 Video 内存 Blob 无缝叠化 (0ms卡顿)"] <-->|"HTTP/2 + WebSocket\n(~550-670 KB/s)"| CF["Cloudflare Tunnel\n(--protocol http2)"]
    CF <--> API["G4 FastAPI\nlive_server.py :8795"]
    API --> MEM["MultiSoulMemoryDB\n按 (role_id, username) 隔离\nSQLite WAL (<3ms热读 + 异步压缩)"]
    API --> SOUL["22 张独立灵魂卡\nsoul_cards/<role_id>.json\n4档亲密度 + humor_research 反套话"]
    API --> LLM["Qwen3-14B-4bit NF4\n(~9.5 GB VRAM · 导演+记忆)"]
    API --> COMFY["ComfyUI :8188\nMiniMax H3 Ref2VA 768p\n+ FP16 VAE (~55 GB VRAM)"]
    COMFY --> ENC["h264_nvenc Faststart\nCQ19 / 1.5-2.0Mbps\n压完即删 raw 防爆盘"]
    ENC --> VAULT["LiveAssetQCVault\n纯 CPU 0.35s 四级自动质检\nT1_VERIFIED / T2 / T3淘汰"]
    ENC --> API
```

### 核心实测指标（G4 Blackwell 实测基线）
| 指标 | 实测数据 | 说明 |
| :--- | :--- | :--- |
| **画质与原生音画** | `576×768` 768p + `FP16 VAE` | 全图原生音画一体，0% 局部拼接、0 抖动 |
| **G4 显存共驻余量** | **空闲 `26.2 / 102.0 GB`** | `Ref2VA` + `Qwen3-14B-4bit` 同驻极稳零 OOM |
| **实时单条生成耗时** | `84f (3.5s)` 约 `9~10s`；`120f (5s)` 约 `13~14s` | 配合 0.5s 原生情绪反应链 + 3 句睡前读书预缓冲 |
| **跨境拉流耗时（日本）** | `~1.1–1.25s`（`750 KB`~`1 MB`） | `--protocol http2` 达 `537–670 KB/s` |
| **角色资产规模** | `22` 位独立灵魂 · `286` 条预烘视频 | 每角色 `13` 条（含 4 条原生情绪口播反应） |
| **自动质检精度** | 首条实测 `100.0 分`（`SSIM 0.964`） | 纯 CPU `~0.35s`，0% GPU 占用 |

---

## 2. 核心架构选型结论（下次不用重复试错！）

### 结论 A：为什么最终坚定选择「路线二：MiniMax H3 768p 全链路原生」而非局部换口型？
我们在 G4 上完整实测并逐帧对比了三条路线，结论极其清晰：

| 方案 | 实测速度（G4） | 显存开销 | 真实动态观感 | 最终定位 |
| :--- | :---: | :---: | :--- | :--- |
| **MuseTalk 1.5 + F5-TTS**（`E = 0.5` 2D 单帧贴片） | **`1.5–2.2s`**（TTS `0.18s` + 唇 `0.8s`） | `+4.8 GB` | 256×256 单帧下脸补丁，无眉眼/苹果肌联动；哪怕加上亚像素仿射、确定性 `mode()` 与护下巴遮罩，严格动态审看仍能看出轻微嘴脸割裂 | 仅适合极速原型或对画质要求宽松的轻量场景 |
| **ByteDance LatentSync 1.6**（512p 3D 时序扩散） | `8–15s`（20 步扩散） | `+18 GB` | 512p 清晰且时序稳，但**耗时已与 H3 全身原生打平**，显存极挤且依然只动下半张脸 | 性价比低于直接原生 H3，不推荐用于实时直播 |
| **MiniMax H3 768p 全图原生**（v4.5 定型方案） | `~9–10s`（弹幕） / **`0s` 等待**（预缓冲读书） | 共用主模型（余 `26.2 GB`） | **10/10 电影级浑然一体**：眼神、眨眼、笑纹、手势、眼镜反光、口型呼吸完全同步 | **主力直播旗舰方案** |

> [!TIP]
> **用体验工程藏掉原生 10 秒延迟的两把钥匙**：
> 1. **睡前读书 / 长内容**：后台 `story_ready_buffer` 始终提前预渲染 **3 句原生 768p**（`~15s` 储备），观众端 **0 秒等待** 连续电影级朗读。
> 2. **实时弹幕互动**：利用全员 22 个角色自带的 **原生情绪反应片**（轻撩/大笑/好奇/安慰）在 **0.5 秒内开口接戏**，自然覆盖后台 ~9 秒专属渲染时间。

### 结论 B：MiniMax H3 与 Wan 2.2 的边界与定位
- **单换 Text Encoder（`Qwen3-VL-32B`）不能解锁 DiT 未学过的视觉分布**：MiniMax H3 的 DiT 与原配编码器隐空间强耦合，乱换只会掉提示词准确度；真正决定画面能力边界的是 **DiT 权重本身（或针对 DiT 训练的 LoRA）**。
- **分工建议**：
  - **原生音画同步、对话口播、特写微表情** → **MiniMax H3 (`Ref2VA`)**；
  - **丰富社区风格/运镜/动作 LoRA、低显存多镜抽卡** → **Wan 2.2 (14B MoE I2V + 4 步加速 LoRA)**（需注意 G4 磁盘余量，避免两套大模型同时塞满 `/content`）。

---

## 3. 可直接复用的工程 SOP 清单

### SOP 1：768p 无乱码高清生成标准（ComfyUI + MiniMax H3）
1. **画质铁律**：绝不用 `448×576 + int8 VAE + Spark topk=0.2`（会发糊）；统一使用 **`576×768` + `minimax_h3_video_vae_fp16.safetensors` + 4 步 Turbo LoRA（100% Full Dense Attention）**。
2. **静音片段 0.00% 胡言乱语铁律**：
   - 当 `speech == ""`（待机/喝咖啡/翻书等纯动作片段）时，**绝对不要给 `MiniMaxH3ReferenceToVideo` 传 `ref_audios.ref_audio_0`**！
   - 去掉 `ref_audio_0` 后会生成极其自然的翻书/杯盏/房间环境 ASMR，**0% 乱码呓语**；只有真正需要说话时才绑定 `anchor_voice_5s.wav` + `<d>[Mandarin] ...</d>`。
3. **单 UNET 防 OOM 铁律**：严禁在同一个 ComfyUI 实例里混用 `FL2VA` 和 `Ref2VA`（会反复换载导致 OOM）；全链路统一用 **`Ref2VA` + `MiniMaxH3AddGuide(frame_idx=0 / -1)`** 锚定首尾帧。
4. **LLM 加载铁律**：在 `102 GB` G4 上与 H3 共驻时，直接用 `BitsAndBytesConfig` 加载 **`Qwen3-14B` 4-bit NF4（`~9.5 GB`）**，**不要先尝试 FP8 回退**（会留下碎片或拉爆显存）；启动环境变量必加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。

### SOP 2：Pose-Space Motion Graph 状态树与零黑屏播放规范
1. **姿态能量分级与拓扑约束**：
   - `S0_BASE (E=0, quick)`：中心基准呼吸/微动；
   - `S1_CHAT (E=1, at_end_only)`：前倾看弹幕与口播；
   - `S2_BOOK (E=1, at_end_only)`：桌面翻书阅读；
   - `S3_COFFEE (E=2, at_end_only, mouth_busy=True)`：远距持杯大动作，**严禁直接切到发言或待机，必须按 BFS 最短合法路径 `S3 → S0` 放下杯子归位后再转场**。
2. **全角色动态状态兼容**：前端通过 `getChatPose()` 自动检测当前角色是否有 `S1_CHAT` 节点（`#06` 用完整 4 态树，其余 21 个角色在 `S0_BASE` 上挂载全部 13 条含 4 情绪口播片），1 秒热切零报错；`/stage` OBS 页面收到 `graph_ready` 时必须清空 `cur/pre/transQ/storyQ` 完成同步热切。
3. **浏览器零卡顿渲染**：所有静态状态边预拉入内存 `Blob URL`；双 `<video>` 叠层在结束前 `0.45~0.52s` 触发 `380~450ms` 透明度与音量交叉淡入淡出（cross-dissolve）。

### SOP 3：Cloud G4 网络传输、热更新与防爆盘标准
1. **Cloudflare Tunnel 必须强制 HTTP/2**：
   ```bash
   cloudflared tunnel --protocol http2 --url http://127.0.0.1:8795 --no-autoupdate
   ```
   > 默认 QUIC 在日本跨境会被限速到 `~116 KB/s`（播一条片卡 10 秒）；切 `--protocol http2` 后实测 `537–670 KB/s`（`~1.1s` 拉完一条高清 768p）。
2. **原地热更新保留公网网址不变**：
   - 只杀旧服务：`pkill -9 -f '/content/live_studio/live_server.py' || true`
   - **绝不杀 `cloudflared.*8795` 和 ComfyUI**，复用 `/content/live_studio/tunnel.log` 里的原网址即可无缝热更。
3. **本地向 G4 传输脚本防坑**：
   - 本地 IP 容易触发 Cloudflare Quick Tunnel `429`，临时传输改用：
     ```powershell
     python -m http.server 18945 --bind 127.0.0.1 --directory "<dir>"
     ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=15 -R 80:127.0.0.1:18945 nokey@localhost.run
     ```
   - G4 端下载务必加 **`-f`（`curl -fsSL`）**：`localhost.run` 免费域名约 10 分钟会过期吐出 `"no tunnel"`，加 `-f` 遇到非 200 会直接中止，避免把报错文本当 Python 跑。传输完成立刻关闭本地 `http.server` 与 `ssh` 进程。
4. **Colab 磁盘防爆盘铁律**：
   - 每次 `h264_nvenc` 压完 `+faststart` 后立刻 `delete_raw_src=True` 删掉 ComfyUI `output/video/live_*.mp4` 未压缩大原件；
   - 限制 `clips/` 保留最近 45 条、`vault/` 每角色上限 40 条，并定期清理 `/root/.cache/pip` 与废弃 HF 模型缓存。

### SOP 4：PyTorch 2.14 + CUDA 13 (Blackwell `sm_120`) 装包避坑（若未来装 TTS / 对口型）
1. **严禁直接 `pip install facenet-pytorch`**：其元数据写死了 `torch<2.3.0`，会直接把 Colab 的 PyTorch 2.14 CUDA 13 降级摧毁！必须先生成 `/tmp/torch_constraints.txt` 锁死 `torch/torchvision/torchaudio`，再对旧包用 `--no-deps` 安装。
2. **跳过 `mmcv/mmpose`**：CUDA 13 上编译极易失败；`MuseTalk 1.5` 核心（`VAE` / `UNet2DConditionModel` / `PositionalEncoding` / `AudioProcessor` / `BiSeNet`）100% 纯 PyTorch，完全不需要 `mmcv`。
3. **PyTorch 2.6+/2.14 两个高频兼容点**：
   - `torch.load(..., weights_only=False)`（加载 legacy `.pth` 权重必加）；
   - `torchaudio.load` 在无 `torchcodec` 时会报错，启动时用 `soundfile.read` 做 5 行轻量 shim 即可解决。
4. **若未来调试 MuseTalk 1.5 对口型，直接沿用我们验证过的 6 条 VFX 修复**：
   - 官方 `vae.decode_latents()` 返回的就是 **BGR**（不要重复转 BGR 变蓝嘴）；
   - 严格按 `preprocessing.py` **鼻梁中点（`landmark[29]`）紧裁框**，绝不扩成带头发脖子的大方框；
   - 必须用 **`latent_dist.mode()`** 替换官方 `.sample()` 消灭 24Hz 随机噪声；
   - 用**亚像素 `cv2.warpAffine` + Savitzky-Golay 平滑**替代整数切片消除阶梯抖动；
   - 下巴轮廓线向内收缩保护 + CIELAB 边缘环肤色匹配 + 静音 RMS 门限回退原片。

---

## 4. 本地已沉淀的可复用资产清单

所有生产级代码、备份角色包与主对话底座均已完整保存在本地硬盘 `e:\AI\科大云宇宙\outputs\g4_live_assets\`：

| 路径 | 用途 |
| :--- | :--- |
| [deploy_live_studio_v45_on_g4.py](file:///e:/AI/科大云宇宙/outputs/g4_live_assets/deploy_live_studio_v45_on_g4.py) | **⭐ 一键部署/热更 v4.5 旗舰版**（内嵌服务端、UI 与全部 22 张独立灵魂卡，自带 SSD 清理） |
| [live_server_g4_v45.py](file:///e:/AI/科大云宇宙/outputs/g4_live_assets/live_server_g4_v45.py) | v4.5 完整后端（MiniMax H3 768p + 22 灵魂 + 角色隔离 WAL 记忆 + 纯 CPU 质检金库） |
| [index_v45.html](file:///e:/AI/科大云宇宙/outputs/g4_live_assets/static/index_v45.html) & [stage_v45.html](file:///e:/AI/科大云宇宙/outputs/g4_live_assets/static/stage_v45.html) | v4.5 互动导演台 & OBS 纯净舞台（支持全部 22 角色 1 秒热切 + 0.5s 原生情绪反应） |
| [musetalk_e05_engine.py](file:///e:/AI/科大云宇宙/outputs/g4_live_assets/musetalk_e05_engine.py) & [deploy_live_studio_v40_on_g4.py](file:///e:/AI/科大云宇宙/outputs/g4_live_assets/deploy_live_studio_v40_on_g4.py) | 归档备用的 v4.1 VFX 去抖版 `MuseTalk 1.5 + F5-TTS` 双引擎方案 |
| [v4_foundation/](file:///e:/AI/科大云宇宙/outputs/g4_live_assets/v4_foundation/V402_SIDE_WINDOW_HANDOFF.md) | 主对话沉淀的 22 灵魂卡生成器、离线质检金库与 `IndexTTS-2.5` 升级交接书 |
| `role_packs/`（`22` 套目录） | 全部 22 位角色的高清锚点图、`soul_card.json`、`asset_registry.json` 与 286 条预烘视频备份 |

---

## 5. 下次新开 Colab G4 实例 3 步快速复原 SOP
1. **启动 ComfyUI**（端口 `8188`，放好 MiniMax H3 权重、`anchor_voice_5s.wav` 及角色包锚点/视频）。
2. **用本地临时 HTTP + `localhost.run` 推送** [deploy_live_studio_v45_on_g4.py](file:///e:/AI/科大云宇宙/outputs/g4_live_assets/deploy_live_studio_v45_on_g4.py) 到 Colab 并执行 `python3 /content/deploy_live_studio_v45_on_g4.py`（自动建好 HTTP/2 隧道、解包 22 张灵魂卡、拉起 `Qwen3-14B-4bit`）。
3. **验证闭环**：检查 `/api/health`（确认 `llm_ready=true`, `soul_cards_count=22`）→ 发送一条测试弹幕 → 确认 `/api/vault` 自动打分入库 `T1_VERIFIED` 且 `VRAM_free >= 24 GB`。
