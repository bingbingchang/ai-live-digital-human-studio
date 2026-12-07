# 03 · 工程踩坑血泪避雷针（Pitfalls & Hard Rules）

> **给公司 AI**：下面每一条坑都是我们在真机跑了上百条 1K 视频后实打实踩出来的，**开发前务必逐条扫过，省掉至少 2 周排错时间！**

---

## 一、 MiniMax H3 视频模型专属大坑

| # | 踩过的坑 | 现象 | 永久解法 |
| :---: | :--- | :--- | :--- |
| 1 | **负向光影提示词反噬（Negative Prompt Poisoning）** | 在 Prompt 中写了 `"zero RGB strobes"` / `"no flickering"` / `"no neon"`，结果 MiniMax H3 反而被 `RGB / neon` 关键词激活，在墙面上凭空召唤出满屏闪烁彩虹灯！ | **严禁使用负向词**；100% 改用正面肯定句描述恒定柔光（`"steady uniform diffused daylight-white softbox illumination, clean flat warm-beige matte plaster wall"`），并在代码中正则清洗 `rgb/strobe/flicker/neon/rainbow`。 |
| 2 | **LakonLab `DWD Decode` 缓存命中崩溃** | 用完全相同的 `seed` 和图重试时，`SamplerCustomAdvanced` 命中 ComfyUI 节点缓存，`DWD Decode` 报错 `No DWD pixels for this latent`。 | 每次重试**必须递增更换 `noise_seed`**（如 `seed + attempt * 1009`）。 |
| 3 | **静音片段乱码呓语** | 烘烤纯静默待机动作时，顺手把 `ref_audio_0` 传给了 `MiniMaxH3ReferenceToVideo`，导致主播嘴巴莫名张合冒出外星语呓语。 | **静音切片严禁传入 `ref_audio_0`**；同时加上闭唇正向描述（但在导演要求打哈欠/喝水/大笑/飞吻时需动态放开闭唇锁）。 |
| 4 | **帧数未对齐导致截断/音画错位** | 任意帧数传给 MiniMax H3 导致尾帧崩坏或 5 帧重叠滑窗音画错位。 | 经典滑窗严格对齐 **`frames % 17 == 5`**（`90 / 107 / 124 / 141 / 158`）；DWD 单窗尾帧对齐 `4k+2`。**单窗双端锁定切片控制在 `≤ 5.5–6.0s`（18–25 汉字）** 一次过焊率最高，清晰度稳定 `500–800`。 |
| 5 | **长视频多窗接力越接越油（Oiliness / 色偏累加）** | 连续滑窗超过 3–4 窗后，画面皮肤反光越来越油腻、对比度过饱和、逐渐偏色。 | **仅对作为引导帧的 5 帧重叠帧** 施加 `ImageBlur(radius=1, sigma=0.55–0.60)` + `FastLabColorMatch(strength=0.75–0.85 to B0_0)`，并在末窗/周期窗锚定低能基态。经 60 秒 12 滑窗极限测试 `max_spec=0.59%, se_ssim=0.9311` 零油腻！ |
| 6 | **同实例混载 `FL2VA` 和 `Ref2VA` 触发 OOM** | 在同一个 ComfyUI 进程里交替调用两个不同 H3 UNET，显存碎片拉爆。 | 单 ComfyUI 实例**全局只用 `Ref2VA` + `MiniMaxH3AddGuide(frame_idx=0 / -1)`** 统一完成 I2V 与首尾帧锁定。 |
| 7 | **导演指令“站起来”不执行** | 没接外部 LLM 时词典吞掉未匹配中文；Prompt 硬编码 `seated calmly` + 构图锁；尾帧 `frame_idx=-1` 又锁死在坐姿。 | 见 `studios/jupiter75_pipe_v21/jupiter_pilot_server.py` V2.1：自动识别 `stand_back` 切去坐姿描述 + 自动释放尾帧锁 + **原文透传给双语 `qwen3-vl-4b-heretic`**。 |

---

## 二、 视觉质检与曝光锁定大坑

| # | 踩过的坑 | 现象 | 永久解法 |
| :---: | :--- | :--- | :--- |
| 8 | **迷信 Pearson `np.corrcoef` 评估首尾连贯** | 浅色高亮背景占大面积时，哪怕主播头偏了 60 像素，整图 `corrcoef` 依然虚高达 `0.97`！ | 彻底废弃 `corrcoef` 门禁，全面使用 `pipe_inspector.py` 五指标：**Full SSIM + Face SSIM + Wall ΔY + CIE76 ΔE + Farneback 光流 P90**。 |
| 9 | **OpenCV 8-bit Lab 直接算欧氏距离导致 $\Delta E$ 误杀** | OpenCV `cv2.COLOR_BGR2LAB` 的 `L` 通道是 `0..255`（放大了 `2.55×`），直接算差值导致合格焊缝被误报 `dLab=4.5` 拒收。 | 必须显式转换：`L = lab[:,:,0] * (100.0/255.0)`，`a = lab[:,:,1] - 128.0`，`b = lab[:,:,2] - 128.0`，再求标准 CIE76 $\Delta E$。 |
| 10 | **`WALL_MASK` 采样区过大被头发/身体遮挡** | 最初 `WALL_MASK` 取 `x=15..180`，在 `B0_3` 托腮左倾时黑发扫入采样区，曝光锁误以为“墙变暗了”疯狂提亮，导致与其它管子产生 `16.4` 阶亮度断层！ | 坐姿管子收紧至纯背景死角（`y=20..280, x=12..115` & `y=20..220, x=645..755`）；起身/自由运镜切至极角落 `y=8..95` 且 `max_gain_dev=0.07`。 |
| 11 | **键盘 ROI 误杀合法触键动作** | 用整个键盘对比 `B0_0`，导致 `B0_1` 手指搭旋钮或打字遮挡顶排键帽时误报“键盘变形”。 | 键盘稳定区收紧至下沿机身 `y=895..995, x=155..615`，且对比本片自身 `f0/fEnd`（举起片仅对比首尾归位 `f0 ↔ fEnd`）。 |

---

## 三、 云端 GPU（Colab G4 Blackwell SM120 / CUDA 13）与网络大坑

| # | 踩过的坑 | 现象 | 永久解法 |
| :---: | :--- | :--- | :--- |
| 12 | **`pip install facenet-pytorch` 摧毁 CUDA 13** | 元数据写死 `torch<2.3.0`，直接把 Colab `PyTorch 2.14 + cu130` 降级报废。 | 先锁死 `/tmp/torch_constraints.txt`，旧包一律 `--no-deps`；**`IndexTTS-2` 必须用独立 `uv` Python 3.11 虚拟环境**跑在 `:8796` 与 ComfyUI 完全进程隔离。 |
| 13 | **Colab 暗降 GPU 导致 `Spark-H3 sm120` 崩溃** | Colab 配额波动时可能静默给到 A100/L4/T4。 | 开机脚本第一格先查 `torch.cuda.get_device_name(0)`，非目标卡直接 `runtime.unassign()` 自动止损（或用自适应 Notebook 按卡切分支）。 |
| 14 | **从 Google Drive 挂载拷 28GB 模型权重** | 极慢且触发 Google Drive I/O 限流。 | 权重一律 `HF_HUB_ENABLE_HF_TRANSFER=1` 从 HuggingFace 并行直拉（Colab 内网 60–90 秒）；Google Drive 只存小体积资产包（底图/灵魂卡/记忆库/母带）。 |
| 15 | **Cloudflare Tunnel 默认 QUIC 跨境限速** | 日本/国内跨境拉流掉到 `~116 KB/s`，播 1 条 768p 卡 10 秒。 | 强制加参数：`cloudflared tunnel --protocol http2 --url http://127.0.0.1:PORT --no-autoupdate`，速度直接飙至 `537–670 KB/s`。 |
| 16 | **PyTorch 2.6+/2.14 遗留权重 & 音频报错** | `torch.load` 报 `weights_only` 安全错；`torchaudio.load` 缺 `torchcodec`。 | 显式 `weights_only=False`；启动时用 `soundfile.read` 挂 5 行 `torchaudio.load` shim。 |

---

## 四、 前端播放 & Windows 本地开发大坑

| # | 踩过的坑 | 现象 | 永久解法 |
| :---: | :--- | :--- | :--- |
| 17 | **双 `<video>` 同时掉透明度露黑底** | 旧层从 `1→0`、新层从 `0→1` 同时渐变，中间时刻合成不透明度 `< 1`，透出黑色底板产生黑闪。 | 底层旧 `<video>` 永远 `zIndex:1, opacity:1` 纹丝不动；仅顶层新 `<video>`（`zIndex:2`）等 `requestVideoFrameCallback` 首帧绘制后再从 `opacity: 0 → 1` 覆盖，结束后静默互换角色。 |
| 18 | **浏览器缓存旧版 Studio HTML** | 后端重启更新 UI 后，浏览器仍加载旧缓存页面。 | FastAPI 返回 HTML 路由必须带 `headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"}`。 |
| 19 | **Windows `cv2.imread()` 静默读不到中文路径** | 路径含 `科大云宇宙` 等中文时 `cv2.imread` 直接返回 `None` 不报错。 | 全项目读写图片一律用 `cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)` 与 `cv2.imencode(...)[1].tofile(path)`。 |
| 20 | **Windows `urllib` 调 `trycloudflare.com` 偶发 `SSL EOF`** | 长连接或 TLS 握手被拦截报 `UNEXPECTED_EOF_WHILE_READING`。 | 关键请求可用 `curl.exe -sS` 兜底并 `.lstrip("\ufeff")`；PowerShell 5.1 严禁用 `&&`（改用 `;`）。 |
