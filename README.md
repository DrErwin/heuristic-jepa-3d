# Heuristic-JEPA 3D

**Pure-vision 14-DOF dual-arm 3D MuJoCo control via extreme-compression heuristic learning — zero neural networks, zero demonstrations, zero simulator state leakage.**

[Live 3D Interactive Demo (jepa.erwinwu.cc)](https://jepa.erwinwu.cc) · [Release v2.0 & Full 720p Videos](https://github.com/DrErwin/heuristic-jepa-3d/releases/tag/v2.0) · [Chinese Summary / 中文简介](#-中文简介)

Inspired by [`@Trinkle23897`](https://github.com/Trinkle23897)'s *Beating Neural Nets with Code* and INTACT-Zero, **v2.0** ships two upgraded, frozen, pure-Python 3D tabletop manipulation policies verified across **500 held-out blind episodes** in MuJoCo:

1. **Minimal (`4,489 B` / `4.38 KB`, 49 lines)** — [`mj_demo/policy_color_3kb.py`](mj_demo/policy_color_3kb.py): **0 bytes** of external weights. Controls two 6-DOF arms + parallel grippers (14 joints total) on the vivid 4-color `J/E/P/A` tabletop — **`199 / 200 (99.5%)`** blind overall and **`100 / 100 (100.0%)`** on 3D human perturbation recovery.
2. **Generalized (`23,609 B` / `23.1 KB` + `511 B` visual brain)** — [`mj_demo/policy_mj.py`](mj_demo/policy_mj.py) + [`models/proto_bin_r2_s16_ans.bin`](models/proto_bin_r2_s16_ans.bin) (`9,996 B` total compressed with `zstd-19`): adds an integer-ANS-compressed 26-letter binary prototype model (**511 bytes**) to read uniform maple-wood (or random pastel) blocks across arbitrary words, heavy clutter, rail blockers, and human perturbations — **`95 / 100 (95.0%)`** S1 Perturb, **`91 / 100 (91.0%)`** S2 Heavy Clutter, and **`45 / 100 (45.0%)`** S3 Unseen Bold Font `verdanab` + 20 Unseen Words (**`81.2%`** per-slot accuracy).

| Minimal 4.38 KB (`4-Color + Perturbation`) | Generalized 23.1 KB + 511 B (`3-Stage Blind Test`) |
| :---: | :---: |
| ![Minimal 4.38 KB keyframes](media/mj_color_3kb_keyframes.jpg) | ![Generalized 23.1 KB + 511 B keyframes](media/mj_viral_keyframes.jpg) |

<details>
<summary><strong>View all 49 lines of the Minimal 4,489 B policy (HD code card)</strong></summary>

![Minimal 4,489 B pure-Python policy code card](media/minimal_4kb_code_card.png)

</details>

---

## Strict `VisionOnlyObs` Firewall

Every control step runs through a hard firewall defined in [`mj_demo/eval_mj.py`](mj_demo/eval_mj.py):

```python
@dataclass(frozen=True)
class VisionOnlyObs:
    overhead: object     # 320x240 overhead RGB camera
    wrist_l: object      # left wrist RGB camera
    wrist_r: object      # right wrist RGB camera
    target_word: str     # e.g. "JEPA", "VORTEX", "TRINKLE"
```

- **Zero privileged state**: No `qpos`, no `qvel`, no `grip_force`, no `step`, no block poses, and no MuJoCo handle ever cross into the policy.
- **AST anti-cheat audit**: Both frozen policy files pass `check_ast_anti_cheat()` with **0 violations** (forbids `mujoco`, `torch`, `tensorflow`, `jax`, `zlib`, `lzma`, `base64`, `PIL`, `eval`, `exec`, and simulator attribute reads).
- **Exact output**: Each step returns 14 joint position targets `ctrl[0..13]` via closed-form analytical 6-DOF IK with dual-arm Hungarian matching, center-zone handoff, blocker clearing, and visual abort-and-recover on perturbation.

---

## 500-Episode Held-Out Blind Scorecard (v2.0)

All numbers below come directly from the sanitized per-episode logs checked into [`results/`](results/). Confidence bounds are exact **Clopper-Pearson 95%** lower bounds (`1-sided` / `2-sided`).

### Minimal Policy — `4,489 B` (`4.38 KB`, `0 B` external weights)

Log: [`results/mj_color_3kb_results.json`](results/mj_color_3kb_results.json) (`200` episodes, MuJoCo `4.2.0`, 4-worker parallel eval).

| Split | Seeds | Passed | Success Rate | 95% CP LB (1s / 2s) | Mean Steps (Pass) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Clean 4-Color Tabletop | `70000–70099` | `99 / 100` | **99.0%** | `95.34%` / `94.55%` | `426.2` |
| 4-Color + 3D Human Perturbation | `70100–70199` | `100 / 100` | **100.0%** | `97.05%` / `96.38%` | `466.5` |
| **Overall (200 Held-Out Episodes)** | — | **`199 / 200`** | **99.5%** | **`97.65%` / `97.25%`** | `446.5` |

Per-slot accuracy across all 200 episodes: **`799 / 800 (99.88%)`** (`J`: 99.5%, `E`: 100%, `P`: 100%, `A`: 100%). Single failure: `color_clean` seed `70094` (`slots_ok: [False, True, True, True]`).

### Generalized Policy — `23,609 B` + `511 B` Visual Brain (`9,996 B` `zstd-19`)

Log: [`results/mj_eval_results.json`](results/mj_eval_results.json) (`300` episodes, dual-machine sharded eval: `225` desktop + `75` laptop, `0` frozen-hash mismatches).

| Benchmark | Seeds / Sample | Passed | Full-Word Rate | 95% CP LB (1s / 2s) | Slot Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **511 B Brain Zero-Shot (Maple Wood)** | `160` 3D crops | `160 / 160` | **100.0%** | — | — |
| **511 B Brain Zero-Shot (Random Pastel)** | `104` 3D crops | `101 / 104` | **97.1%** | — | — |
| Stage 1 · `JEPA` + 3D Perturbation | `60000–60099` | `95 / 100` | **95.0%** | `89.77%` / `88.72%` | **`395 / 400` (98.8%)** |
| Stage 2 · `JEPA` + 10–16 Distractors + Blocker | `61000–61099` | `91 / 100` | **91.0%** | `84.82%` / `83.60%` | **`388 / 400` (97.0%)** |
| Stage 3 · 20 Unseen Words + Unseen Serifed Font (`verdanab`) | `62000–62099` | `45 / 100` | **45.0%** | `36.52%` / `35.03%` | **`422 / 520` (81.2%)** |
| **Overall (300 Held-Out Episodes)** | — | **`231 / 300`** | **77.0%** | **`72.65%` / `71.82%`** | **`1,205 / 1,320` (91.3%)** |

> **Honest note on Stage 3 failure modes**: The Stage 3 blind test shifts *both* vocabulary (20 unseen 4–7 letter words) *and* typography to the held-out font **`verdanab`** (distinct glyph proportions and serifed strokes on letters like `I`). In a separate known-font control run on unseen words, the policy scored **`20 / 20`** — confirming the remaining Stage 3 gap is primarily font-shift glyph matching (`I`, `M`, `R`, `Z`, `C`) rather than manipulation failure.

---

## Before vs. After (Identical Original 50 & 60 Seeds)

Comparing `v1.0` and `v2.0` head-to-head on the exact same original held-out seeds (`70000–70024` / `70100–70124` and `60000–60019` / `61000–61019` / `62000–62019`):

| Split (Identical Seeds) | v1.0 | v2.0 | Delta |
| :--- | :---: | :---: | :---: |
| Minimal · Clean (`70000–70024`) | `20 / 25` (80.0%) | **`25 / 25` (100.0%)** | **`+20.0 pp`** |
| Minimal · Perturb (`70100–70124`) | `16 / 25` (64.0%) | **`25 / 25` (100.0%)** | **`+36.0 pp`** |
| **Minimal · Original 50 Subtotal** | **`36 / 50` (72.0%)** | **`50 / 50` (100.0%)** | **`+28.0 pp`** |
| Generalized · Stage 1 Perturb (`60000–60019`) | `19 / 20` (95.0%) | **`19 / 20` (95.0%)** | `0.0 pp` |
| Generalized · Stage 2 Clutter (`61000–61019`) | `13 / 20` (65.0%) | **`17 / 20` (85.0%)** | **`+20.0 pp`** |
| Generalized · Stage 3 Unseen (`62000–62019`) | `4 / 20` (20.0%) | **`12 / 20` (60.0%)** | **`+40.0 pp`** |
| **Generalized · Original 60 Subtotal** | **`36 / 60` (60.0%)** | **`48 / 60` (80.0%)** | **`+20.0 pp`** |

---

## Frozen Artifact Checksums & Verification

| File | Size | Lines | SHA-256 |
| :--- | ---: | ---: | :--- |
| `mj_demo/policy_color_3kb.py` | `4,489 B` | `49` | `e849fdf0e3a51a9bdc44cc044e4354db7643a553ae7f71d337b8b5197e44ac6e` |
| `mj_demo/policy_mj.py` | `23,609 B` | `335` | `587b4440191e51ba6ad46ffdd2278e10e8f78d616938d0cfeef46e7e29f26575` |
| `models/proto_bin_r2_s16_ans.bin` | `511 B` | — | `f4e55aa39c02ebd4feb06962fb561a0ef7a2d2c89910e6d3090ef25bb9bd7f8c` |

Verify locally after cloning:

```bash
# macOS / Linux
sha256sum mj_demo/policy_color_3kb.py mj_demo/policy_mj.py models/proto_bin_r2_s16_ans.bin
```

```powershell
# Windows (PowerShell)
Get-FileHash mj_demo/policy_color_3kb.py, mj_demo/policy_mj.py, models/proto_bin_r2_s16_ans.bin -Algorithm SHA256
```

Cross-platform AST & hash audit:

```bash
python -c "
import hashlib
from pathlib import Path
from mj_demo.eval_mj import check_ast_anti_cheat
expected = {
    'mj_demo/policy_color_3kb.py': 'e849fdf0e3a51a9bdc44cc044e4354db7643a553ae7f71d337b8b5197e44ac6e',
    'mj_demo/policy_mj.py': '587b4440191e51ba6ad46ffdd2278e10e8f78d616938d0cfeef46e7e29f26575',
    'models/proto_bin_r2_s16_ans.bin': 'f4e55aa39c02ebd4feb06962fb561a0ef7a2d2c89910e6d3090ef25bb9bd7f8c',
}
for rel, exp in expected.items():
    got = hashlib.sha256(Path(rel).read_bytes()).hexdigest()
    assert got == exp, f'{rel}: {got} != {exp}'
    ast_v = check_ast_anti_cheat(Path(rel)) if rel.endswith('.py') else []
    assert ast_v == [], f'{rel}: AST {ast_v}'
    print('OK', rel, len(Path(rel).read_bytes()), 'B', 'AST=[]')
"
```

---

## Architecture

```text
heuristic-jepa-3d/
├── models/
│   └── proto_bin_r2_s16_ans.bin   # Frozen 511 B integer-ANS 26-letter prototype model
├── mj_demo/
│   ├── policy_color_3kb.py        # Frozen 4,489 B (49 lines) pure-vision 4-color policy
│   ├── policy_mj.py               # Frozen 23,609 B generalized pure-vision 14-DOF policy
│   ├── mjcf_builder.py            # Procedural 14-DOF dual-arm MJCF generator (3 studio cameras)
│   ├── textures.py                # Cross-platform maple / pastel texture cache & font resolver
│   ├── env_mujoco.py              # DualArmMuJoCoEnv + camera degradation helper
│   ├── env_color_jepa.py          # Vivid 4-color INTACT-Zero tabletop environment
│   ├── eval_color_3kb.py          # Held-out color blind eval + optional 720p MP4 generator
│   ├── eval_mj.py                 # 3-stage blind eval + VisionOnlyObs + AST audit
│   ├── make_viral_video.py        # 3-act 720p H.264 showcase renderer (smooth 2-phase retreat)
│   ├── playground_server.py       # Local real-time HTTP/MJPEG interactive server + MP4 recorder
│   └── web/                       # Zero-CDN studio UI (English default + EN/中文 switch)
├── results/                       # Verified 500-ep blind-test JSON logs (sanitized paths)
├── media/                         # Compressed README keyframes + HD 4,489 B code card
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
- Switch live between **Minimal 4.38 KB** and **Generalized 23.1 KB + 511 B**
- Top studio **Environment & Noise** bar: Maple vs. Random Pastel blocks, 14 mm vs. Tight Clutter spacing, live Noise / Light / Blur sliders
- Arbitrary custom words & unbroken one-shot multi-word queues (e.g. `JEPA, CODE, TRINKLE`)
- Drag any 3D block directly on the overhead pad or 3D viewport to trigger real-time visual recovery
- 3 camera presets (`Cinema`, `Close-Up`, `Top-Down`), live pure-vision **AI Vision** overlay, 14-joint motion bars, and in-browser 720p MP4 recording

Generated procedural textures are cached under `.cache/mj_assets/` (override with `HJEPA_DATA_DIR`).

### 3. Reproduce the Blind Evaluations

```bash
# Minimal 4.38 KB (held-out eval)
python -m mj_demo.eval_color_3kb

# Generalized 23.1 KB + 511 B (held-out eval)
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

Pre-rendered **v2.0** 720p MP4s (`color_jepa_3kb_demo.mp4` and `heuristic_jepa_mujoco_viral.mp4`) plus the HD code-card PNG (`minimal_4kb_code_card.png`) are attached to [GitHub Release `v2.0`](https://github.com/DrErwin/heuristic-jepa-3d/releases/tag/v2.0).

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
- **极简版（`4,489 B` / 49 行 / 零外部参数）**：200 局全新盲测常规 **99/100 (99.0%)**、3D 人工扰动 **100/100 (100.0%)**、总计 **199/200 (99.5%)**（95% 单侧下界 **97.65%**，格子到位率 **99.88%**；在原 50 局同种子上从 **72% → 100%**）
- **泛化版（`23,609 B` + `511 B` 视觉大脑，`zstd-19` 共 `9,996 B`）**：511 字节视觉大脑零样本认 3D 原木字母 **100%**（随机马卡龙多色 **97.1%**）；300 局全新盲测第一关抗扰动 **95/100 (95.0%)**、第二关杂乱堆+障碍块 **91/100 (91.0%)**（到位 **97.0%**）、第三关未见新词+未见字体 `verdanab` **45/100 (45.0%)**（到位 **81.2%**，已知字体新词对照 **20/20**；在原 60 局同种子上从 **60% → 80%**）
- **本地运行**：安装 `requirements.txt` 后执行 `start_playground.bat`（Windows）或 `./start_playground.sh`（macOS / Linux），即可启动带实时拖拽扰动、顶部环境与画质压测条、多词连续队列与 720p MP4 录制的完整 3D 操控台。
