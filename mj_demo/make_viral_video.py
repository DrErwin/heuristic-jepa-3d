"""Viral 3-Act 1280x720 30fps H.264 MP4 generator for X/Twitter."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataclasses import dataclass
from mj_demo.textures import MODELS_DIR, RECORDINGS_DIR, RESULTS_DIR, TEST_FONTS, TRAIN_FONTS, load_pil_font
from mj_demo.env_mujoco import DualArmMuJoCoEnv, MjScenario
from mj_demo.policy_mj import MO, load_policy


@dataclass(frozen=True)
class VisionOnlyObs:
    overhead: object
    wrist_l: object
    wrist_r: object
    target_word: str

W, H = 1280, 720
FPS = 30
CYAN = (14, 165, 233)
ORANGE = (249, 115, 22)
GREEN = (34, 197, 94)
AMBER = (245, 158, 11)
RED = (239, 68, 68)
BG_DARK = (11, 14, 20)
PANEL = (18, 22, 30)
TEXT_W = (241, 245, 249)
TEXT_DIM = (148, 163, 184)

DEFAULT_MP4 = RECORDINGS_DIR / "heuristic_jepa_mujoco_viral.mp4"
KEYFRAMES_PNG = RECORDINGS_DIR / "mj_viral_keyframes.png"
EVAL_JSON = RESULTS_DIR / "mj_eval_results.json"
POLICY_FILE = ROOT / "mj_demo" / "policy_mj.py"
DEFAULT_MODEL = MODELS_DIR / "proto_bin_r2_s16_ans.bin"
REFIT_MODEL = MODELS_DIR / "proto_mj_511b.bin"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return load_pil_font("segoeuib" if bold else "ui_regular", size)


F_TITLE = _load_font(17, True)
F_MED = _load_font(14, True)
F_SM = _load_font(12, False)
F_XS = _load_font(11, True)
F_BIG = _load_font(34, True)
F_SUB = _load_font(18, False)
F_MONO = _load_font(12, True)


def _draw_overlay(
    showcase: np.ndarray,
    obs,
    info: dict,
    policy,
    act_badge: str,
    act_sub: str,
    word: str,
    code_kb: float,
    model_b: int,
    solved_flash: bool = False,
    closing_stats: dict | None = None,
) -> np.ndarray:
    img = Image.fromarray(showcase).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)

    # 1. Top Studio Header Bar (48 px)
    dr.rectangle((0, 0, W, 48), fill=(11, 14, 20, 222))
    dr.line((0, 48, W, 48), fill=(48, 56, 72, 255), width=1)

    # Act badge
    dr.rounded_rectangle((14, 10, 96, 38), radius=6, fill=(14, 165, 233, 230))
    dr.text((55, 24), act_badge, font=F_MED, fill=(255, 255, 255, 255), anchor="mm")
    dr.text((108, 24), act_sub, font=F_MED, fill=TEXT_W, anchor="lm")

    # Center target-word slot progress pills
    slots_ok = list(info.get("slots_ok", [False] * len(word)))
    pill_w, pill_gap = 28, 5
    tot_w = len(word) * pill_w + (len(word) - 1) * pill_gap
    px0 = (W - tot_w) // 2 + 10
    for k, ch in enumerate(word):
        ok = slots_ok[k] if k < len(slots_ok) else False
        x0 = px0 + k * (pill_w + pill_gap)
        bg = (22, 163, 74, 235) if ok else (30, 36, 48, 235)
        bd = (74, 222, 128, 255) if ok else (71, 85, 105, 255)
        dr.rounded_rectangle((x0, 10, x0 + pill_w, 38), radius=5, fill=bg, outline=bd, width=1)
        dr.text((x0 + pill_w // 2, 24), ch, font=F_TITLE, fill=(255, 255, 255, 255) if ok else TEXT_DIM, anchor="mm")

    # Right compact spec badge
    spec = f"Vision-Only · 0 NN · 0 Demos · {model_b} B Zero-Shot · {code_kb:.1f} KB Code · 14-DOF"
    dr.text((W - 16, 24), spec, font=F_SM, fill=(203, 213, 225, 255), anchor="rm")

    # Perturbation alert pulse
    if info.get("perturb_active"):
        dr.rounded_rectangle((W // 2 - 140, 58, W // 2 + 140, 94), radius=8, fill=(220, 38, 38, 230), outline=(252, 165, 165, 255), width=2)
        dr.text((W // 2, 76), "HUMAN PERTURBATION", font=F_TITLE, fill=(255, 255, 255, 255), anchor="mm")
    elif solved_flash:
        dr.rounded_rectangle((W // 2 - 120, 58, W // 2 + 120, 94), radius=8, fill=(22, 163, 74, 232), outline=(134, 239, 172, 255), width=2)
        dr.text((W // 2, 76), f"{word}  SOLVED", font=F_TITLE, fill=(255, 255, 255, 255), anchor="mm")

    # 2. Top-Right PIPs: OVERHEAD (200x150) + WRIST L (96x96) + WRIST R (96x96)
    pip_x = W - 216
    pip_y = 60
    wy = pip_y + 162
    if closing_stats is None:
        dr.rounded_rectangle((pip_x - 3, pip_y - 3, pip_x + 203, pip_y + 153), radius=6, fill=(11, 14, 20, 238), outline=(71, 85, 105, 255), width=1)
        for idx, col in enumerate((CYAN, ORANGE)):
            wx = pip_x + idx * 104
            dr.rounded_rectangle((wx - 2, wy - 2, wx + 98, wy + 98), radius=5, fill=(11, 14, 20, 240), outline=col + (255,), width=2)

    # 3. Bottom Telemetry Bar (68 px): Live 14-DOF Joint Bars
    by0 = H - 68
    dr.rectangle((0, by0, W, H), fill=(11, 14, 20, 228))
    dr.line((0, by0, W, by0), fill=(48, 56, 72, 255), width=1)
    qp = np.asarray(obs.qpos, np.float32)
    j_ranges = [(-math.pi, math.pi), (-0.6, 1.65), (0.15, 2.95), (-0.5, 2.8), (-1.57, 1.57), (-math.pi, math.pi), (0.004, 0.036)]
    labels_l = ("q1", "q2", "q3", "q4", "q5", "q6", "gL")
    labels_r = ("q8", "q9", "q10", "q11", "q12", "q13", "gR")

    for arm, (x_start, col, labs, title) in enumerate(((16, CYAN, labels_l, "LEFT ARM JOINT RESPONSE (q1..q6+gL)"), (656, ORANGE, labels_r, "RIGHT ARM JOINT RESPONSE (q8..q13+gR)"))):
        dr.text((x_start, by0 + 13), title, font=F_XS, fill=col + (255,), anchor="lm")
        bw, gap = 78, 8
        for j in range(7):
            val = float(qp[arm * 7 + j])
            lo, hi = j_ranges[j]
            frac = max(0.0, min(1.0, (val - lo) / max(hi - lo, 1e-6)))
            bx = x_start + j * (bw + gap)
            by = by0 + 28
            dr.rounded_rectangle((bx, by, bx + bw, by + 16), radius=3, fill=(30, 36, 48, 255))
            if frac > 0.02:
                dr.rounded_rectangle((bx, by, bx + int(bw * frac), by + 16), radius=3, fill=col + (235,))
            txt = f"{val*1000:.0f}mm" if j == 6 else f"{val:+.2f}"
            dr.text((bx, by + 26), f"{labs[j]} {txt}", font=F_XS, fill=TEXT_DIM, anchor="lm")

    # Optional Closing Scoreboard Card overlaid cleanly on the completed 3D scene
    if closing_stats is not None:
        cx0, cy0, cx1, cy1 = 180, 114, 1100, 568
        dr.rounded_rectangle((cx0, cy0, cx1, cy1), radius=16, fill=(11, 14, 20, 236), outline=(56, 189, 248, 230), width=2)
        dr.text((640, 162), "VISION-ONLY 14-DOF IN 3D MUJOCO", font=F_BIG, fill=TEXT_W, anchor="mm")
        ba_ = closing_stats.get("byte_audit", {})
        zb_ = ba_.get("compressed_bytes", 0) / 1024.0
        dr.text((640, 202), f"0 NN  ·  0 Demos  ·  {code_kb:.1f} KB Code + {model_b} B Vision ({zb_:.1f} KB zstd-19)", font=F_SUB, fill=(125, 211, 252, 255), anchor="mm")
        sm_ = closing_stats.get("summary", {})
        ov_ = closing_stats.get("overall", {})
        rows = [
            ("Stage 1 + Perturbation (JEPA)", sm_.get("stage1_perturb")),
            ("Stage 2 Clutter (JEPA, 10-16 dist.)", sm_.get("stage2_clutter")),
            ("Stage 3 Unseen Words + Font (verdanab)", sm_.get("stage3_unseen")),
        ]
        y_row = 272
        for name, st_ in rows:
            if st_:
                sa = st_.get("mean_slot_acc")
                sa_txt = f"  ·  slot {sa*100:.1f}%" if sa is not None else ""
                pct = f"{st_['passed']}/{st_['total']}  ({st_['rate']*100:.1f}%){sa_txt}"
            else:
                pct = "—"
            dr.rounded_rectangle((230, y_row - 24, 1050, y_row + 24), radius=8, fill=(24, 30, 42, 242))
            dr.text((255, y_row), name, font=F_SUB, fill=TEXT_W, anchor="lm")
            dr.text((1025, y_row), pct, font=F_SUB, fill=(74, 222, 128, 255), anchor="rm")
            y_row += 62
        ov_lb = ov_.get("cp95_lb_1s")
        ov_sa = ov_.get("mean_slot_acc")
        extra = ""
        if ov_lb is not None:
            extra += f"  ·  95% LB {ov_lb*100:.1f}%"
        if ov_sa is not None:
            extra += f"  ·  slot {ov_sa*100:.1f}%"
        tot_txt = f"Blind Held-Out: {ov_['passed']}/{ov_['total']} ({ov_['rate']*100:.1f}%){extra}" if ov_ else ""
        dr.text((640, 474), tot_txt, font=F_TITLE, fill=(250, 204, 21, 255), anchor="mm")
        dr.text((640, 516), "Input: 3 RGB cameras + target word only  ·  Output: ctrl[0..13] every step", font=F_MED, fill=TEXT_DIM, anchor="mm")

    out = Image.alpha_composite(img, ov)
    if closing_stats is None:
        # Paste crisp un-dimmed PIP cameras + sharp corner labels AFTER background alpha_composite!
        ov_rgb = cv2.resize(obs.overhead, (200, 150), interpolation=cv2.INTER_LINEAR)
        ov_im = Image.fromarray(ov_rgb)
        ov_dr = ImageDraw.Draw(ov_im)
        for wz, ch in getattr(policy, "ld", []):
            u = int(round((159.5 + wz.real / MO) * (200 / 320)))
            v = int(round((119.5 - wz.imag / MO) * (150 / 240)))
            if 8 <= u < 192 and 8 <= v < 142:
                col = GREEN if ch in word else (226, 232, 240)
                ov_dr.rectangle((u - 7, v - 7, u + 7, v + 7), outline=col, width=1)
                ov_dr.text((u, v - 11), ch, font=F_XS, fill=col, anchor="mm")
        out.paste(ov_im, (pip_x, pip_y))
        tdr = ImageDraw.Draw(out)
        tdr.rectangle((pip_x, pip_y, pip_x + 74, pip_y + 16), fill=(11, 14, 20, 210))
        tdr.text((pip_x + 4, pip_y + 8), "OVERHEAD", font=F_XS, fill=TEXT_W, anchor="lm")
        for idx, (label, w_img, col) in enumerate((("WRIST L", obs.wrist_l, CYAN), ("WRIST R", obs.wrist_r, ORANGE))):
            wx = pip_x + idx * 104
            wi = Image.fromarray(cv2.resize(w_img, (96, 96), interpolation=cv2.INTER_NEAREST))
            out.paste(wi, (wx, wy))
            tdr.rectangle((wx, wy, wx + 58, wy + 15), fill=(11, 14, 20, 210))
            tdr.text((wx + 4, wy + 8), label, font=F_XS, fill=col + (255,), anchor="lm")
    return np.asarray(out.convert("RGB"), dtype=np.uint8)


def _record_act(
    env: DualArmMuJoCoEnv,
    policy,
    sc: MjScenario,
    act_badge: str,
    act_sub: str,
    code_kb: float,
    model_b: int,
    proc: subprocess.Popen,
    keyframes: dict[str, np.ndarray],
    kf_prefix: str,
    stride: int = 2,
    hold_end: int = 36,
) -> tuple[int, bool, np.ndarray, object, dict]:
    obs = env.reset(sc)
    policy.reset(sc.target_word)
    done = False
    info: dict = {"slots_ok": [False] * len(sc.target_word), "perturb_active": False}
    frames_written = 0
    saw_perturb = False
    mid_saved = False
    last_raw = env.render_showcase()
    last_frame = None
    while not done and obs.step < sc.max_steps:
        v_obs = VisionOnlyObs(obs.overhead, obs.wrist_l, obs.wrist_r, obs.target_word)
        ctrl = policy.act(v_obs)
        obs, done, info = env.step(ctrl)
        p_act = bool(info.get("perturb_active"))
        keep = p_act or obs.step <= 4 or (obs.step % stride == 0) or done
        if not keep:
            continue
        raw = env.render_showcase()
        last_raw = raw
        fr = _draw_overlay(raw, obs, info, policy, act_badge, act_sub, sc.target_word, code_kb, model_b, solved_flash=done)
        proc.stdin.write(fr.tobytes())
        frames_written += 1
        last_frame = fr
        if obs.step == 2:
            keyframes[f"{kf_prefix}_start"] = fr
        if p_act and not saw_perturb:
            saw_perturb = True
            keyframes[f"{kf_prefix}_perturb"] = fr
        if not mid_saved and sum(info.get("slots_ok", [])) >= max(1, len(sc.target_word) // 2):
            mid_saved = True
            keyframes[f"{kf_prefix}_mid"] = fr
    if done and info.get("success"):
        # Smooth 2-phase arm-home retreat (vertical lift to z=0.22 FIRST, then glide home)
        # so the gripper NEVER sweeps completed blocks off the rail!
        from mj_demo.policy_mj import fk, ih, ik
        q_cur = np.asarray(policy.q, np.float32).copy()
        lift_parts = []
        for a in (0, 1):
            qa = q_cur[a * 7:(a + 1) * 7]
            ex, ey, ez, _ = fk(a, qa)
            if ez < 0.18:
                lift_parts.append(ik(a, complex(ex, ey), 0.22, float(qa[5]), 0.034))
            else:
                lift_parts.append(qa.copy())
        lift_ctrl = np.concatenate(lift_parts)
        home_ctrl = np.concatenate([ih(0), ih(1)])
        phases = []
        if float(np.max(np.abs(lift_ctrl - q_cur))) > 0.02:
            phases.append((q_cur, lift_ctrl, 10))
        phases.append((lift_ctrl, home_ctrl, 12))
        for p_from, p_to, n_st in phases:
            for r_i in range(1, n_st + 1):
                u = r_i / float(n_st)
                alpha = u * u * (3.0 - 2.0 * u)
                cmd = (1.0 - alpha) * p_from + alpha * p_to
                obs, _, _ = env.step(cmd)
                raw = env.render_showcase()
                last_raw = raw
                info_show = dict(info)
                info_show["perturb_active"] = False
                fr = _draw_overlay(raw, obs, info_show, policy, act_badge, act_sub, sc.target_word, code_kb, model_b, solved_flash=True)
                proc.stdin.write(fr.tobytes())
                frames_written += 1
                last_frame = fr
    if last_frame is not None:
        keyframes[f"{kf_prefix}_end"] = last_frame
        for _ in range(hold_end):
            proc.stdin.write(last_frame.tobytes())
            frames_written += 1
    return frames_written, bool(info.get("success")), last_raw, obs, info


def _save_contact_sheet(keyframes: dict[str, np.ndarray], out_path: Path) -> None:
    keys = [
        ("act1_start", "Act 1: Start"),
        ("act1_perturb", "Act 1: Human Perturbation"),
        ("act1_end", "Act 1: JEPA Recovered"),
        ("act2_mid", "Act 2: Stage 2 Clutter"),
        ("act3_end", "Act 3: VORTEX Final"),
        ("closing_card", "Closing Scoreboard"),
    ]
    tw, th = 640, 360
    sheet = np.zeros((th * 3, tw * 2, 3), np.uint8)
    for idx, (k, fallback_label) in enumerate(keys):
        r, c = divmod(idx, 2)
        im = keyframes.get(k)
        if im is None:
            # fall back to any available key
            im = next(iter(keyframes.values()))
        tile = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=str(DEFAULT_MODEL))
    ap.add_argument("--out", type=str, default=str(DEFAULT_MP4))
    args = ap.parse_args()

    model_path = Path(args.model)
    code_kb = POLICY_FILE.stat().st_size / 1024.0
    model_b = model_path.stat().st_size
    stats = json.loads(EVAL_JSON.read_text(encoding="utf-8")) if EVAL_JSON.is_file() else {}

    out_mp4 = Path(args.out)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    policy = load_policy(model_path)
    env = DualArmMuJoCoEnv()
    keyframes: dict[str, np.ndarray] = {}
    t0 = time.perf_counter()
    total_frames = 0
    try:
        acts = [
            ("ACT 1", "Stage 1 + Perturbation · JEPA (s60000)", MjScenario("stage1_perturb", 60000, "JEPA", 0, 0, True, 1, TRAIN_FONTS, 750), "act1", 2, 30),
            ("ACT 2", "Stage 2 Clutter · 20 Blocks (s61013)", MjScenario("stage2_clutter", 61013, "JEPA", 16, 1, False, 0, TRAIN_FONTS, 1000), "act2", 2, 30),
            ("ACT 3", "Unseen Word + Font · VORTEX (s62057)", MjScenario("stage3_unseen", 62057, "VORTEX", 12, 1, False, 0, TEST_FONTS, 1300), "act3", 2, 30),
        ]
        last_raw = last_obs = last_info = None
        for badge, sub, sc, pref, stride, hold in acts:
            nf, ok, last_raw, last_obs, last_info = _record_act(
                env, policy, sc, badge, sub, code_kb, model_b, proc, keyframes, pref, stride=stride, hold_end=hold
            )
            total_frames += nf
            print(f"{badge} ({sc.target_word} s{sc.seed}): ok={ok} frames={nf} ({nf/FPS:.1f}s)")
        # 3s closing scoreboard card over completed unobstructed VORTEX 3D scene
        if last_raw is not None:
            tot_ep = int((stats.get("overall") or {}).get("total", 300))
            card = _draw_overlay(
                last_raw, last_obs, last_info, policy, "DONE", f"{tot_ep}-Ep Blind (60000+)", "VORTEX", code_kb, model_b, closing_stats=stats
            )
            keyframes["closing_card"] = card
            for _ in range(90):
                proc.stdin.write(card.tobytes())
                total_frames += 1
    finally:
        env.close()
        if proc.stdin:
            proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {rc}")

    _save_contact_sheet(keyframes, KEYFRAMES_PNG)
    print(f"Rendered {out_mp4} ({total_frames} frames, {total_frames/FPS:.1f}s, {out_mp4.stat().st_size/1e6:.2f} MB) in {time.perf_counter()-t0:.1f}s")
    print(f"Keyframes -> {KEYFRAMES_PNG}")


if __name__ == "__main__":
    main()
