# 🏢 发给公司 AI 的一键交接提示词（复制即用）

把下面这段话连同本 GitHub 仓库地址（或本地克隆目录）直接发给公司的 AI（Cursor / Claude Code / Codex / Antigravity / 内部 Copilot），它就能立刻理解我们此前全部技术积累并直接接手干活：

---

```text
请先完整阅读本仓库根目录的 `AGENTS.md` 和 `README.md`，再快速浏览 `docs/01_TECH_EVOLUTION_AND_DECISIONS.md`、`docs/02_ZERO_FLASH_AND_PIPE_THEORY.md` 和 `docs/03_PITFALLS_AND_HARD_RULES.md`。

这是我们之前在个人环境已经跑通并实测验证过的「AI 实时交互数字人直播（情感陪聊 V5.5 + 商业电商零闪光 4 基态管子法兰直播间 V2.1）」完整技术沉淀与核心代码库。

读完后请你：
1. 用 5 条要点确认你已掌握：我们的最终模型栈（大师蛙 MiniMax H3 + Qwen3-VL-4B-Heretic + LakonLab DWD + IndexTTS-2）、已淘汰路线（MuseTalk 1.5 / LatentSync 1.6）、零闪光三层根治方案、4 基态流形 S0 + 管子首尾法兰验焊理论（pipe_inspector.py），以及所有已踩过的硬坑；
2. 不要推翻现有架构从零重写，直接基于 `studios/jupiter75_pipe_v21/`（最新旗舰）与 `studios/v55_companion_studio/`、`studios/v4_foundation/` 的已有模块继续推进；
3. 准备好后告诉我，我接下来会给你安排在公司环境要做的具体任务（例如迁到公司常驻 GPU、接公司大模型/弹幕源、或扩建新的商品直播管网）。
```
