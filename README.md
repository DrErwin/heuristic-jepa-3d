# Heuristic-JEPA 3D

**Pure-vision 14-DOF dual-arm 3D MuJoCo control via extreme-compression heuristic learning — zero neural networks, zero demonstrations, zero simulator state leakage.**

[Live 3D Interactive Demo (jepa.erwinwu.cc)](https://jepa.erwinwu.cc) · [Releases & Full 720p Videos](https://github.com/DrErwin/heuristic-jepa-3d/releases) · [Chinese Summary / 中文简介](#-中文简介)

Inspired by [`@Trinkle23897`](https://github.com/Trinkle23897)'s *Beating Neural Nets with Code* and INTACT-Zero, this repository ships two frozen, pure-Python 3D tabletop manipulation policies running in MuJoCo:

1. **Minimal (`3,664 B` / `3.58 KB`)** — [`mj_demo/policy_color_3kb.py`](mj_demo/policy_color_3kb.py): **0 bytes** of external weights. Controls two 6-DOF arms + parallel grippers (14 joints total) on the vivid 4-color `J/E/P/A` tabletop with real-time human perturbation recovery.
2. **Generalized (`19,345 B` / `18.9 KB` + `511 B` visual brain)** — [`mj_demo/policy_mj.py`](mj_demo/policy_mj.py) + [`models/proto_bin_r2_s16_ans.bin`](models/proto_bin_r2_s16_ans.bin): adds an integer-ANS-compressed 26-letter binary prototype model (**511 bytes**) to read uniform maple-wood (or random pastel) blocks across arbitrary words, heavy clutter, rail blockers, and human perturbations.

| Minimal 3.58 KB (`4-Color + Perturbation`) | Generalized 18.9 KB + 511 B (`3-Stage Blind Test`) |
| :---: | :---: |
| ![Minimal 3.58 KB keyframes](media/mj_color_3kb_keyframes.jpg) | ![Generalized 18.9 KB + 511 B keyframes](media/mj_viral_keyframes.jpg) |

---

## Strict `VisionOnlyObs` Firewall

Every control step runs through a hard firewall defined in [`mj_demo/eval_mj.py`](mj_demo/eval_mj.py):

```python
@dataclass(frozen=True)
class VisionOnlyObs:
    overhead: object     # 320x240 overhead RGB camera
    wrist_l: object      # left wrist RGB camera
    wrist_r: object      # right wrist RGB camera
    target_word: str     # e.g. "JEPA", "KNIGHT", "TRINKLE"
```

- **Zero privileged state**: No `qpos`, no `qvel`, no `grip_force`, no `step`, no block poses, and no MuJoCo handle ever cross into the policy.
- **AST anti-cheat audit**: Both frozen policy files pass `check_ast_anti_cheat()` with **0 violations** (forbids `mujoco`, `torch`, `tensorflow`, `jax`, `zlib`, `lzma`, `base64`, `PIL`, `eval`, `exec`, and simulator attribute reads).
- **Exact output**: Each step returns 14 joint position targets `ctrl[0..13]` via closed-form analytical 6-DOF IK with dual-arm Hungarian matching, center-zone handoff, blocker clearing, and visual abort-and-recover on perturbation.

---

## Honest 3D Blind-Test Scorecard

All numbers below are from the frozen results checked into [`results/`](results/) (full per-episode logs included).

### Minimal Policy — `3,664 B` (`0 B` external weights)

| Split | Seeds | Passed | Success Rate | Mean Steps (Pass) |
| :--- | :---: | :---: | :---: | :---: |
| Clean 4-Color Tabletop | `70000–70024` | `20 / 25` | **80.0%** | `319.6` |
| 4-Color + 3D Human Perturbation | `70100–70124` | `16 / 25` | **64.0%** | `361.5` |
| **Overall (50 Held-Out Episodes)** | — | **`36 / 50`** | **72.0%** | — |

Mean per-slot accuracy across all 50 episodes: **91.5%**.

### Generalized Policy — `19,345 B` + `511 B` Visual Brain (`8,748 B` compressed with `zstd-19`)

| Benchmark | Seeds / Sample | Passed | Full-Word Rate | Mean Slot Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **511 B Brain Zero-Shot (Maple Wood)** | `160` 3D crops | `160 / 160` | **100.0%** | — |
| **511 B Brain Zero-Shot (Random Pastel)** | `104` 3D crops | `101 / 104` | **97.1%** | — |
| Stage 1 · `JEPA` + 3D Perturbation | `60000–60019` | `19 / 20` | **95.0%** | **98.8%** |
| Stage 2 · `JEPA` + Heavy Clutter + Blocker | `61000–61019` | `13 / 20` | **65.0%** | **90.0%** |
| Stage 3 · Unseen Words + Unseen Font (`verdanab`) | `62000–62019` | `4 / 20` | **20.0%** | **67.5%** |
| **Overall (60 Held-Out Episodes)** | — | **`36 / 60`** | **60.0%** | **85.4%** |

> **Honest note on failure modes**: On unseen words with a *held-out* bold typeface (`verdanab`), glyph stroke width shifts drop full-word completion from ~90% (seen-font dev words) to **20.0%** (while still placing **67.5%** of individual letters correctly). In addition, tight clutter, aggressive multi-factor camera degradation (noise + dimming + defocus blur stacked together), and rapid human flings remain challenging stress cases — try them live in the interactive playground!

---

## Frozen Artifact Checksums

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `mj_demo/policy_color_3kb.py` | `3,664 B` | `b07943e8c3c3d3cc6d2ae0a3018e47180ecf46eddf7c66c6aa8ac1bc565644f5` |
| `mj_demo/policy_mj.py` | `19,345 B` | `ee98f0070e8db64a244af3167d480b950e6d8efbb0efcc64ee468a8548c7c072` |
| `models/proto_bin_r2_s16_ans.bin` | `511 B` | `f4e55aa39c02ebd4feb06962fb561a0ef7a2d2c89910e6d3090ef25bb9bd7f8c` |

---

## Architecture

```text
heuristic-jepa-3d/
├── models/
│   └── proto_bin_r2_s16_ans.bin   # Frozen 511 B integer-ANS 26-letter prototype model
├── mj_demo/
│   ├── policy_color_3kb.py        # Frozen 3,664 B pure-vision 4-color 14-DOF policy
│   ├── policy_mj.py               # Frozen 19,345 B generalized pure-vision 14-DOF policy
│   ├── mjcf_builder.py            # Procedural 14-DOF dual-arm MJCF generator (3 studio cameras)
│   ├── textures.py                # Cross-platform maple / pastel texture cache & font resolver
│   ├── env_mujoco.py              # DualArmMuJoCoEnv + camera degradation helper
│   ├── env_color_jepa.py          # Vivid 4-color INTACT-Zero tabletop environment
│   ├── eval_color_3kb.py          # 50-episode blind eval + optional 720p MP4 generator
│   ├── eval_mj.py                 # 60-episode blind eval + VisionOnlyObs + AST audit
│   ├── make_viral_video.py        # 3-act 720p H.264 showcase renderer
│   ├── playground_server.py       # Local real-time HTTP/MJPEG interactive server + MP4 recorder
│   └── web/                       # Zero-CDN studio UI (English default + EN/中文 switch)
├── results/                       # Verified 3D blind-test JSON logs
├── media/                         # Compressed README preview sheets
├── start_playground.bat           # Windows one-click launcher
└── start_playground.sh            # macOS / Linux launcher
```

---

## Quickstart

### 1. Install Dependencies

Requires Python 3.10+ (and optional `ffmpeg` on `PATH` if you want MP4 video recording).

```bash
git clone https://github.com/DrErwin/heuristic-jepa-3d.git
cd heuristic-jepa-3d
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch the Local Live 3D MuJoCo Playground

```bash
# macOS / Linux
./start_playground.sh

# Windows
start_playground.bat

# Or directly
python -m mj_demo.playground_server --open-browser
```

Features included in the local playground:
- Switch live between **Minimal 3.58 KB** and **Generalized 18.9 KB + 511 B**
- Top studio **Environment & Noise** bar: Maple vs. Random Pastel blocks, 14 mm vs. Tight Clutter spacing, live Noise / Light / Blur sliders
- Arbitrary custom words & unbroken one-shot multi-word queues (e.g. `JEPA, CODE, TRINKLE`)
- Drag any 3D block directly on the overhead pad or 3D viewport to trigger real-time visual recovery
- 3 camera presets (`Cinema`, `Close-Up`, `Top-Down`), live pure-vision **AI Vision** overlay, 14-joint motion bars, and in-browser 720p MP4 recording

Generated procedural textures are cached under `.cache/mj_assets/` (override with `HJEPA_DATA_DIR`).

### 3. Reproduce the Blind Evaluations

```bash
# Minimal 3.58 KB (50 held-out episodes)
python -m mj_demo.eval_color_3kb

# Generalized 18.9 KB + 511 B (60 held-out episodes)
python -m mj_demo.eval_mj

# Quick dev smoke tests (fast)
python -m mj_demo.eval_color_3kb --dev
python -m mj_demo.eval_mj --dev --limit 3
```

### 4. Render Full 720p Showcase MP4s (Requires `ffmpeg`)

```bash
python -m mj_demo.eval_color_3kb --video-only
python -m mj_demo.make_viral_video
```

Pre-rendered 720p MP4s are also attached to the [GitHub Release (`v1.0`)](https://github.com/DrErwin/heuristic-jepa-3d/releases/tag/v1.0).

---

## Credits & Acknowledgments

- Inspired by [`@Trinkle23897`](https://github.com/Trinkle23897)'s *Beating Neural Nets with Code* and INTACT-Zero dual-arm tabletop benchmarks.
- Built on [MuJoCo](https://mujoco.org/) for rigid-body 3D physics and offscreen rendering.

## License

[MIT License](LICENSE) — Copyright (c) 2026 Erwin Wu (DrErwin).

---

## 中文简介

这是一个**纯视觉、零神经网络、零演示数据**的 3D 双臂 14 关节 MuJoCo 操控开源仓库。每一帧控制指令都只通过严格隔离的视觉接口（顶视 + 左右手腕 3 路 RGB 画面 + 目标单词）输出 14 个关节目标位置，源码通过静态检查确认零模拟器状态泄露。

- **在线 3D 体验**：[https://jepa.erwinwu.cc](https://jepa.erwinwu.cc)（纯浏览器实时运行，免安装）
- **极简版（`3,664 B` / 零外部参数）**：50 局全新盲测常规 **80%** / 扰动 **64%** / 总计 **72%**（格子到位 **91.5%**）
- **泛化版（`19,345 B` + `511 B` 视觉大脑）**：511 字节视觉大脑零样本认 3D 原木字母 **100%**（随机马卡龙多色 **97.1%**）；60 局盲测第一关抗扰动 **95%**、第二关杂乱堆 **65%**（到位 **90%**）、第三关未见新词+未见字体 **20%**（到位 **67.5%**）
- **本地运行**：安装 `requirements.txt` 后执行 `start_playground.bat`（Windows）或 `./start_playground.sh`（macOS / Linux），即可启动带实时拖拽扰动、顶部环境与画质压测条、多词连续队列与 720p MP4 录制的完整 3D 操控台。
