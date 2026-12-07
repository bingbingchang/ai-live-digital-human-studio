# 01 · 技术演进全史与路线选型实测结论（V1 → V5.5 → 商业电商 V2.1）

本文档完整记录了团队从 0 到 1 趟过的每一条技术路线、正面 A/B 实测数据与最终定型依据，方便新接手的 AI 快速对齐架构共识。

---

## 1. 演进路线时间线

```mermaid
flowchart TD
    S1["Phase 1: 超写实角色选角与定妆\nMOSS-Image-SFT 12-step DMD + Codex ImageGen\n物理真机光学去 3D CG 塑料感 (24选角 / 22独立灵魂)"]
    S2["Phase 2: 音画同步三路线正面实测 (V2.1 → V4.5)\n淘汰 MuseTalk 1.5 与 LatentSync 1.6\n定型 MiniMax H3 768p 全图原生音画一体"]
    S3["Phase 3: 多灵魂情感陪聊底座 (V4.5 → V4.7)\nMultiSoulMemoryDB (SQLite WAL) + 22灵魂卡\n纯CPU四级质检金库 + 神秘人金手指 + 三点锚定起身"]
    S4["Phase 4: 单卡无限实时流突破 (V5.0 → V5.5)\n大师蛙 H3 + Qwen3-VL-4B-Heretic + LakonLab 2/4-step DWD\nIndexTTS-2 独立进程 + 5帧重叠滑窗 (net_RTF = 0.895)\n60s 12窗零油腻 + 6姿态 124条 1K 番外剧场"]
    S5["Phase 5: 电商试点与闪光法医定位 (女装 EC01-EC03)\n7节点 85条 1K 换装库上线 -> 暴露切镜亮度闪光痛点\n定位 3D-VAE f0暗陷 / 墙面漂移 / 双video露黑底"]
    S6["Phase 6: 木星环 75 零闪光管子法兰革命 (V2.0 → V2.1)\n三层零闪光母带 + 4低能基态流形 S0 + pipe_inspector 真帧验焊\n24/24入网 123条焊缝 + 活人呼吸感 + V2.1 自由直拍起身"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

---

## 2. 关键技术路线对比与定型结论

### 2.1 音画同步引擎三路线正面实测（Colab G4 Blackwell 96GB）

| 方案 | 实测耗时 (G4) | 显存开销 | 画面真实感评估 | 最终裁决 |
| :--- | :---: | :---: | :--- | :--- |
| **MuseTalk 1.5 + F5-TTS** (`E=0.5` 2D 贴片) | `1.5–2.2s` | `+4.8 GB` | 即使打满 6 条 VFX 补丁（BGR 修正、鼻梁紧裁框、`latent_dist.mode()` 去 24Hz 噪点、亚像素 `warpAffine` + Savitzky-Golay 平滑、护下巴遮罩、CIELAB 肤色匹配），256×256 下脸贴片依然缺乏眉眼/苹果肌联动，动态审看存在嘴脸割裂 | **淘汰**（代码归档于 `infra/scripts/musetalk_e05_engine.py`） |
| **LatentSync 1.6**（512p 3D 扩散） | `8–15s` | `+18 GB` | 清晰且时序较稳，但耗时已与 MiniMax H3 全图原生打平，却仍只动下半张脸且吃满显存 | **淘汰** |
| **MiniMax H3 Ref2VA 全图原生**（大师蛙混合版 + LakonLab DWD + IndexTTS-2） | **2步实时流：`4.4–5.0s / 5s窗` (`net_RTF=0.895`)**<br>**4步1K母带：`~22–39s`** | 共驻 `Qwen3-14B-4bit` + `IndexTTS-2` 后仍稳运行 | **10/10 电影级浑然一体**：口型、眼神、眨眼、笑纹、呼吸、手势与桌面商品光影 100% 原生联动 | **🏆 最终定型旗舰路线** |

### 2.2 语音合成引擎选型（F5-TTS → H3 原声 → IndexTTS-2）

| 方案 | 优势 | 局限 | 最终角色 |
| :--- | :--- | :--- | :--- |
| **F5-TTS** | 极快（`0.18–0.4s`） | 情绪起伏平淡、语速机械 | 已替换 |
| **MiniMax H3 原生语音 (`<d>[Mandarin]</d>`)** | 单模型零外部依赖、环境拟音极强（适合喜剧短片） | 偶发吞字/语调漂移；长直播多窗接力音色不如专业 TTS 稳定 | 保留用于喜剧短片 & 备选降级 |
| **IndexTTS-2（独立 `uv` 微服务 `:8796`）** | 音色与 **8 维情感向量 `[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`** 完全解耦，真人呼吸与气声极自然；直接经 `MiniMaxH3AddGuide` 锁为外部音轨，省去 `VAEDecodeAudio` 且 100% 无损封装 | 需与 ComfyUI CUDA 13 做 Python 3.11 `uv` 隔离 | **🏆 直播间主力语音引擎** |

### 2.3 MiniMax H3 权重家族演进

1. **第一代（V4.5–V4.7）**：官模 `minimax_h3_ref2va_pruned_int8_convrot` + `qwen3vl_32b_minimax_h3_nvfp4_awq` + `lightx2v 4-step Turbo LoRA`。
2. **第二代（V5.0 实时流突破）**：引入 `Lakonik/pi-H3` 的 **2-step / 4-step DWD 适配器** + **`Spark-H3 SM120` 稀疏注意力** + `FastH264VideoSave` + `FastLabColorMatch`，首次在单张 G4 上突破 **`net_RTF = 0.895 ≤ 1.0`**！
3. **第三代（V5.5 → 木星环 75 现役终极栈）**：升级为社区实测人像/手部/微表情最优的 **大师蛙混合版 `DasiwaMinimaxH3_dasiwaREF2VAHybridV1.safetensors`** + 轻量常驻双语编码器 **`qwen3-vl-4b-heretic_fp8_e4m3fn.safetensors` + `mmh3-4b-ClipProj-v3.1.safetensors`**（对比参考工作流 `H3_dasiwa_ref2va_reference.json` 中的 `tap24`，升级到 `v3.1` 投影层并搭配 LakonLab 2/4 步 DWD，兼得高速与极高质感）。

### 2.4 状态机拓扑演进（解决“AI 雕塑感”与“切镜跳变”）

1. **V4.x 星型状态树 (`S0_BASE` 中心辐射)**：所有切片都必须回归同一个静止 `S0` 点，切多几次观众一眼看出“每次都弹回同一张定妆照”。
2. **V5.5 六姿态像素锁树 + 生产连续性 4 大修复**：引入 6 个场景锚点（正坐/读书/布偶猫/花茶/手账/耳机），攻克了多窗接力中途插播待机（`activeStreamReqId` 硬锁 + RTF 动态抖动缓冲）、逐窗切片字幕（`_partition_chunk_speech`）与 `-46dB` 室内底噪床。
3. **电商 V2.1 多低能基态流形 `S0 = {B0_0, B0_1, B0_2, B0_3}` + 管子首尾法兰理论**：
   - 彻底放弃“单一中心点”，把低能休息态扩充为 4 个自然连贯的呼吸姿态；
   - 放弃主观肉眼抽查或虚高 Pearson 系数，用 **`pipe_inspector.py` 全自动真帧首尾法兰验焊 + Tarjan 强连通闭环** 保证任意一次切镜都 100% 经过实测验证！

---

## 3. 其它已验证并行分支技术

- **超写实角色摄影配方（Codex / MOSS-Image-SFT）**：沉淀 196 张实拍感验证经验（禁用 `Unreal Engine / 3D CG / HDR`，锚定真实相机光学 + 皮肤微毛孔与碎发），详见 [`docs/archive/codex_photorealism_playbook.md`](./archive/codex_photorealism_playbook.md)。
- **A100 喜剧短片分镜工厂**：利用 `MOSS-Image-SFT (12-step)` + `MiniMax H3 FL2VA (8-step Turbo)` + `<d>[Chinese]` + `[Overall Soundscape]` + `[Non-Diegetic Music]` 生产多角色爆笑短剧，详见 [`docs/archive/director_comedy_bible.md`](./archive/director_comedy_bible.md)。
- **多角色独立灵魂与快慢双脑记忆 (`MultiSoulMemoryDB`)**：支持 22 位主播严格隔离的 SQLite WAL 观众记忆（热读 `<3ms` + 后台异步压缩事实冲突），代码位于 [`studios/v4_foundation/multi_soul_memory.py`](../studios/v4_foundation/multi_soul_memory.py)。
