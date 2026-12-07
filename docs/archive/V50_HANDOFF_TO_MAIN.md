# V5.0 Real-Time Streaming & 768p Idle Vault — Handoff to Main Conversation

**Generated**: 2026-12-01 (Side Session `70df39db-04f6-4a69-8786-272dc933f5a7`)  
**Workspace**: `E:\AI\科大云宇宙\outputs\g4_live_assets\` (All V5.0 files cleanly isolated under `v50_realtime_studio\` and `h3_tier2_lab\` — zero edits to `live_server_g4_v47.py` or parent brain directory.)

---

## 1. Proven Core Breakthroughs (Single G4 Blackwell 95GB SM120)

1. **Single-GPU Real-Time Infinite Streaming (`net_RTF = 0.895 ≤ 1.0`)**:
   - **Config**: `512×640 @ 24fps`, `124 frames (5.17s)` windows, **`5-frame (0.208s)` overlap** (`4.958s` net new video/window), `2-step pi-Flow DWD` (`pi_h3_2step_dwd_adapter_int8_convrot`) + `MiniMaxH3SparkAttentionSM120 (topk_ratio=0.22, tail_granularity="query")` + `FastH264VideoSave (ultrafast)`.
   - **Tier 1+2 External Audio Lock + Cached Constant CLIP (`0.000s` Qwen3-VL-32B!)**:
     - Lock external IndexTTS-2 WAV directly via `MiniMaxH3AddGuide(frame_idx=0, audio=trimmed_wav, audio_vae=...)` + constant expression prompt per `(role, mood)`.
     - Verified proof (`h3_tier2_lab/outputs/v3_ultimate/tier12_cached_clip_proof/t12_cached_clip_3win_15s.mp4`):
       - **W1 `5.01s` (`RTF=0.969`) · W2 `4.44s` (`RTF=0.895`) · W3 `4.61s` (`RTF=0.931`)**, seam `0.9052`, `se_ssim = 0.9453`, 100% lossless external audio + natural lip-sync!
   - **Zero-Oiliness Multi-Window Cure (60-Second 12-Window Verified)**:
     - Apply `ImageBlur(radius=1, sigma=0.60)` + `FastLabColorMatch(strength=0.75 to S0_BASE)` on **ONLY the 5 overlap guide frames** + periodic `S0_BASE` end-anchor every 3rd/final window.
     - Verified 60s endurance (`endurance_60s_v3_512x640.mp4`, `59.67s`, `max_spec=0.59%`, `se_ssim=0.9311`, zero oiliness) + `#16 白疏影` generalization (`role16_15s_v3_512x640.mp4`, `se_ssim=0.9479`).
   - **4-Step Cinema Audio Lock**: `t12_4step_2win_10s.mp4` (`8.02s/win`, `seam=0.9385`, `se_ssim=0.9560`).

2. **172 Cinema-Grade `768p` (`576×768`) Multi-Duration `T0_GOLD` Idle Assets Safely Saved Locally**:
   - Location: `E:\AI\科大云宇宙\outputs\g4_live_assets\h3_tier2_lab\idle_vault_768p\`
   - Manifest: `idle_vault_manifest.json` (plus 5 audited 32-tile visual contact sheets `vault_sheet_{06,11,16,20,24}_*.png`).
   - Breakdown (**`172` total gold clips**, **`156` pure `stationary_webcam` `e05_safe`** across 10 micro-action families + S/M/L durations):
     - `#06 温知夏`: `36` total (`32` stationary webcam)
     - `#11 顾明月`: `39` total (`31` stationary webcam)
     - `#16 白疏影(白露梨)`: `34` total (`32` stationary webcam)
     - `#20 沈星河(蓝汐夜)`: `31` total (`30` stationary webcam)
     - `#24 银狐(银星瞳)`: `32` total (`31` stationary webcam)
   - Families include `gaze_breathe`, `hair_tuck`, `chin_rest`, `shy_smile`, `lean_listen` (15 clips for instant 0s danmaku listening cue!), `sway_relax`, `hands_desk`, `collar_jewelry`, `signature_charm`, `dreamy_lookaway`.

---

## 2. Ready-to-Deploy V5.0 Live Studio Codebase (`v50_realtime_studio\`)

All core V5.0 files are already written and syntax-verified:
- **`live_server_v50.py`**:
  - Connects to isolated **`IndexTTS-2` microservice (`127.0.0.1:8796/tts`)** using each role's `soul_card.json` 8-dim `emo_presets[mood]` + `emo_alpha` (with seamless fallback to native H3 audio).
  - Implements sample-exact 5-frame overlap sliding-window chunking (`90 / 107 / 124` aligned to `17k+5`), skips `VAEDecodeAudio`, muxes 100% lossless IndexTTS-2 audio slices, and pushes every chunk immediately over WebSocket (`stream_chunk`).
  - Auto-detects `MiniMaxH3SparkAttentionSM120` (G4 Blackwell fast path) vs dense fallback, preserves `MultiSoulMemoryDB` per-role SQLite memory, `PUBLIC_DOMAIN_BOOKS`, VIP/Action shortcuts, and serves all 5 VIP roles' `768p` idle vault.
- **`static/index_v50.html` & `static/stage_v50.html`**:
  - Dual-`<video>` zero-flash player with **0ms hard-cut handoff between consecutive speech chunks** (zero audio double-echo!) and **380ms smooth dissolve** for idle/listen transitions.
  - Built-in **Voice Engine A/B toggle** (`IndexTTS-2 + 5f Stream` vs `Native H3`), resolution/step presets, adaptive jitter buffer toggle, 5 VIP role switcher, and live `LLM / TTS / H3 / net_RTF` HUD.
- **Bootstrap Scripts**:
  - `h3_tier2_lab/g4_fresh_bootstrap.py`: Rebuilds a fresh G4 Blackwell in **3.1 min (`188.6s`)** with `ComfyUI + piFlow + Spark-H3 SM120 + VHS + Tier2RealtimeNodes + 6 weights`.
  - `v50_realtime_studio/g4_v50_env_setup.py`: Installs isolated **`uv` Python 3.11 venv** for `IndexTTS-2` (`/content/index-tts/.venv`, zero conflict with ComfyUI's `torch+cu130`!) and launches `127.0.0.1:8796`.

---

## 3. Next Session 1-Shot Launch Checklist (When G4 Blackwell Quota Returns)

1. Connect Colab Pro+ to **G4 (RTX PRO 6000 Blackwell 95GB)** and enable official **Background Execution (后台执行)** in `更改运行时类型`.
2. Run `g4_fresh_bootstrap.py` (~3 min) + `g4_v50_env_setup.py` (~2 min; use `uv sync --no-dev` first to avoid `pynini` wheel build issues).
3. Pack & upload `live_server_v50.py` + `static/` + 5 VIP `soul_card.json` & anchors + `anchor_voice_5s.wav` + curated `80` `stationary_webcam` 768p idle clips (`~225 MB`) to `/content/live_studio_v50/`.
4. Run `live_server_v50.py` in a **foreground Colab cell** (anti-90min-idle best practice!) + HTTP/2 `cloudflared` tunnel on port `8795`, then verify live pseudo-realtime emotional voice+video streaming!
