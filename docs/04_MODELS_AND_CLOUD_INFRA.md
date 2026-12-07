# 04 · 精确模型权重清单与云端复现 SOP（Colab G4 / 公司私有 GPU 通用）

本文档提供 **100% 实测跑通** 的现役模型栈、ComfyUI 自定义节点与 90–188 秒极速复现方法，方便在公司常驻 GPU 服务器或新 Colab G4 实例上零试错复刻。

---

## 1. 现役生产模型栈（V5.5 & 木星环 75 V2.1 统一栈）

### 1.1 ComfyUI 视频扩散与音画同步核心
| 模块 | 文件名 / 仓库 | 放置目录 | 用途与关键参数 |
| :--- | :--- | :--- | :--- |
| **Diffusion 底座（现役首选）** | `DasiwaMinimaxH3_dasiwaREF2VAHybridV1.safetensors` | `models/diffusion_models/` | 大师蛙 H3 混合版（人脸自然度、手部与口型表现显著优于官模原版） |
| **Diffusion 底座（官模备选）** | `Comfy-Org/MiniMax-H3` → `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | `models/diffusion_models/` | 官模 INT8 ConvRot 剪枝版（显存更省） |
| **文本编码器（现役首选）** | `qwen3-vl-4b-heretic_fp8_e4m3fn.safetensors` | `models/text_encoders/` | 轻量双语多模态编码器，原生懂中英文动作指令，配 `ClipProjLoader(mode="resident")` 常驻显存 |
| **文本投影层（现役升级版）** | `mmh3-4b-ClipProj-v3.1.safetensors` | `models/clip_vision/` 或 `ClipProj` 指定目录 | 对比参考工作流里的 `h3_qwen3vl_4b_tap24.safetensors` 升级为 `v3.1` |
| **文本编码器（官模备选）** | `Comfy-Org/MiniMax-H3` → `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `models/text_encoders/` | 32B 原配编码器（显存占用更大） |
| **视频 VAE** | `Comfy-Org/MiniMax-H3` → `minimax_h3_video_vae_fp16.safetensors` | `models/vae/` | 必须用 FP16（绝不用 int8 VAE，会糊） |
| **音频 VAE** | `Comfy-Org/MiniMax-H3` → `minimax_h3_audio_vae_fp32.safetensors` | `models/vae/` | 用于将 IndexTTS-2 外部音频编码进 `MiniMaxH3AddGuide` |
| **2 步极速适配器** | `Lakonik/pi-H3` → `pi_h3_2step_dwd_adapter_int8_convrot.safetensors` | `models/loras/` | `pi-Flow Scheduler` (`steps=2, max_raw_t=0.93, final_step_size_scale=0.6`)；单卡实时流 `net_RTF = 0.895` |
| **4 步电影适配器** | `Lakonik/pi-H3` → `pi_h3_4step_dwd_adapter_int8_convrot.safetensors` | `models/loras/` | `pi-Flow Scheduler` (`steps=4, max_raw_t=0.96, final_step_size_scale=0.6`)；1K 零闪光母带主力 |
| **Turbo 备选 LoRA** | `lightx2v/Minimax-h3-Turbo` → `minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` | `models/loras/` | V4.7 经典 4 步 768p LoRA（与 `H3_dasiwa_ref2va_reference.json` 兼容） |

### 1.2 ComfyUI 必需自定义节点
- `https://github.com/comfyanonymous/ComfyUI.git`
- `https://github.com/Lakonik/ComfyUI-piFlow.git`（提供 `Load LakonLab Adapter`、`pi-Flow Scheduler`、`DWD Decode`）
- `https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git`（提供 `VHS_LoadVideoPath` 用于 5 帧重叠滑窗）
- **Blackwell G4 (`sm_120`) 专属加速核**：`https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.0/ComfyUI-Spark-H3-0.2.0-linux-x86_64-sm120-cu130.zip`（提供 `MiniMaxH3SparkAttentionSM120`；非 Blackwell 卡自动走 Dense Attention，详见 `infra/notebooks/USTC_A100_G4_Adaptive_CloudBoot.ipynb`）
- **自研极速后处理节点**（内嵌在 `infra/scripts/g4_fresh_bootstrap.py`）：
  - `FastH264VideoSave`（低开销直出 MP4）
  - `FastLabColorMatch`（GPU/高速 Lab 色彩锚点对齐，同时用于 5 帧重叠防油腻与单窗防色偏）
- **参考工作流 JSON**：已归档至 [`infra/workflows/H3_dasiwa_ref2va_reference.json`](../infra/workflows/H3_dasiwa_ref2va_reference.json)。

### 1.3 语音与大脑模型
- **IndexTTS-2（独立 `uv` Python 3.11 微服务，监听 `127.0.0.1:8796`）**：
  - 安装部署脚本：[`infra/scripts/g4_v50_env_setup.py`](../infra/scripts/g4_v50_env_setup.py)
  - 暴露核心接口：`/health`、`/upload_voice`、`/tts`（支持 `emo_vector` + `emo_alpha`）、`/upload_comfy_input`
- **导演与聊天大脑 LLM（二选一）**：
  - 本地/云端同驻：`Qwen/Qwen3-14B`（4-bit NF4 `bitsandbytes`，占 ~9.5 GB VRAM，关 thinking 模式，单次推理 ~1.9–2.5s）；
  - 或在直播间界面直接接入任意 OpenAI 兼容 API（如 DeepSeek / 公司内部大模型）。

---

## 2. 90~188 秒云端一键复现步骤

### 方式 A：Colab Pro+ G4 Blackwell (`96GB`)
1. 打开并运行 [`infra/notebooks/USTC_G4_OneClick_CloudBoot.ipynb`](../infra/notebooks/USTC_G4_OneClick_CloudBoot.ipynb)（或支持 A100/G4 自适应的 `USTC_A100_G4_Adaptive_CloudBoot.ipynb`）。
2. 自动完成 GPU 防降级检查 → `HF_HUB_ENABLE_HF_TRANSFER=1` 并行直拉权重 → 拉起 ComfyUI (`:8188`) + IndexTTS-2 (`:8796`) → 输出两条 `--protocol http2` 的 `trycloudflare.com` 公网隧道地址。
3. 在本地控制机配置环境变量后启动木星环 75 直播间服务端：
   ```powershell
   $env:EC_COMFY_URL = "https://<你的新comfy隧道>.trycloudflare.com"
   $env:EC_TTS_URL   = "https://<你的新tts隧道>.trycloudflare.com"
   python studios/jupiter75_pipe_v21/jupiter_pilot_server.py
   ```
4. 打开 `http://127.0.0.1:8800/`（导演中控台）或 `http://127.0.0.1:8800/stage`（纯净 OBS 舞台）。

### 方式 B：迁移到公司常驻 GPU 服务器（强烈推荐！）
相比 Colab，迁到公司常驻 GPU（如单张 H100 80GB / H20 96GB / RTX PRO 6000 96GB / A100 80GB）可以带来 3 倍稳定度提升：
1. 在 GPU 机上直接跑 `infra/scripts/g4_fresh_bootstrap.py`（注意非 Blackwell 卡跳过 `Spark-H3 sm120` zip）与 `infra/scripts/g4_v50_env_setup.py`；
2. 用公司内网 IP 直接连通 `EC_COMFY_URL=http://<gpu-ip>:8188` 和 `EC_TTS_URL=http://<gpu-ip>:8796`，**彻底省掉 Cloudflare 隧道与 90 分钟 Colab 休眠断连**！
3. 如果想跑纯 **0-GPU 离线零闪光母带推流测试**，只需将本地备份的 24 条 1K `.mp4` 放入 `pilot_clips_1k/`、4 张基态图放入 `anchors/`，无需任何 GPU 即可直接运行 `jupiter_pilot_server.py`！
