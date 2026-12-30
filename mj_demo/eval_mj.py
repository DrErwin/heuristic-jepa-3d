"""Honest 60-episode held-out verification sweep + AST anti-cheat + byte/hash audit."""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataclasses import dataclass
import zlib
from mj_demo.textures import MODELS_DIR, RESULTS_DIR, TEST_FONTS, TRAIN_FONTS
from mj_demo.env_mujoco import DualArmMuJoCoEnv, MjScenario
from mj_demo.policy_mj import load_policy


@dataclass(frozen=True)
class VisionOnlyObs:
    """Strict firewall: ZERO simulator parameters (no qpos/qvel/grip_force/step/env)!"""
    overhead: object
    wrist_l: object
    wrist_r: object
    target_word: str


@dataclass(frozen=True)
class _ByteAuditReport:
    code_bytes: int
    model_bytes: int
    total_raw_bytes: int
    compressed_info_total_bytes: int
    compression_codec: str


def _audit_deployed_standalone(code_paths: list[Path], model_paths: list[Path]) -> _ByteAuditReport:
    code_bytes = sum(p.stat().st_size for p in code_paths if p.is_file())
    model_bytes = sum(p.stat().st_size for p in model_paths if p.is_file())
    code_blob = b"".join(p.read_bytes() for p in code_paths if p.is_file())
    try:
        import zstandard as zstd  # type: ignore
        cctx = zstd.ZstdCompressor(level=19)
        comp_code = len(cctx.compress(code_blob))
        codec = "zstd-19"
    except Exception:
        comp_code = len(zlib.compress(code_blob, level=9))
        codec = "zlib-9"
    return _ByteAuditReport(
        code_bytes=code_bytes,
        model_bytes=model_bytes,
        total_raw_bytes=code_bytes + model_bytes,
        compressed_info_total_bytes=comp_code + model_bytes,
        compression_codec=codec,
    )


POLICY_FILE = ROOT / "mj_demo" / "policy_mj.py"
DEFAULT_MODEL = MODELS_DIR / "proto_bin_r2_s16_ans.bin"
REFIT_MODEL = MODELS_DIR / "proto_mj_511b.bin"
FROZEN_RESULTS = RESULTS_DIR / "frozen_final_results.json"
OUT_JSON = RESULTS_DIR / "mj_eval_results.json"

DEV_WORDS: tuple[str, ...] = ("CODE", "PLAY", "DATA", "SORT", "PLAN")
DEV_LONG_WORDS: tuple[str, ...] = ("HEURISTIC", "LEARN", "APPLE", "ROBOT", "GLASS")
STAGE3_WORDS: tuple[str, ...] = (
    "TRINKLE", "CODE", "ROBOT", "ASTRA", "PIXEL",
    "STACK", "WORLD", "MODEL", "AGENT", "LOGIC",
    "MANGO", "ZEBRA", "QUEEN", "BLOCK", "LEARN",
    "SEARCH", "PUZZLE", "VORTEX", "KNIGHT", "MIND",
)

FORBIDDEN_IMPORTS = {
    "mujoco", "envs", "torch", "tensorflow", "jax", "zlib", "lzma", "gzip", "bz2", "base64", "PIL", "Pillow",
}
FORBIDDEN_CALLS = {"exec", "eval", "compile", "__import__", "putText", "ImageFont"}
FORBIDDEN_ATTRS = {"qpos", "qvel", "grip_force", "step", "sim", "data", "model"}


def check_ast_anti_cheat(py_path: Path) -> list[str]:
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(py_path))
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in FORBIDDEN_IMPORTS:
                    violations.append(f"L{node.lineno}: forbidden import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in FORBIDDEN_IMPORTS:
                violations.append(f"L{node.lineno}: forbidden from-import {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                violations.append(f"L{node.lineno}: forbidden call {node.func.id}()")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALLS:
                violations.append(f"L{node.lineno}: forbidden attr call .{node.func.attr}()")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            violations.append(f"L{node.lineno}: forbidden sim attr .{node.attr}")
    return violations


def check_frozen_hashes() -> dict:
    if not FROZEN_RESULTS.is_file():
        return {"checked": 0, "unique_files": 0, "mismatches": [], "note": "2.5D archive omitted in 3D-only repo"}
    data = json.loads(FROZEN_RESULTS.read_text(encoding="utf-8"))
    cfgs = data.get("manifest", {}).get("configs", {})
    mismatches = []
    checked = 0
    seen: set[str] = set()
    for cfg in cfgs.values():
        pairs = []
        if cfg.get("model_path") and cfg.get("model_sha256"):
            pairs.append((cfg["model_path"], cfg["model_sha256"]))
        for entry in cfg.get("code_files", []):
            pairs.append((entry["path"], entry["sha256"]))
        for rel, expected in pairs:
            p = Path(rel)
            if not p.is_absolute():
                p = ROOT / rel
            checked += 1
            if not p.is_file():
                mismatches.append(f"missing: {rel}")
                continue
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            if actual != expected:
                mismatches.append(f"mismatch: {rel}")
            seen.add(str(p.resolve()))
    return {"checked": checked, "unique_files": len(seen), "mismatches": mismatches}


def build_scenarios(dev: bool = False, dev23: bool = False, seed_base: int = 60000) -> list[MjScenario]:
    scenarios: list[MjScenario] = []
    if dev or dev23:
        for i in range(5):
            scenarios.append(MjScenario("stage1_perturb", 1000 + i, "JEPA", 0, 0, True, 1, TRAIN_FONTS, 750))
        if dev23:
            for i in range(3):
                scenarios.append(MjScenario("stage1_perturb", 1005 + i, "JEPA", 0, 0, True, 2, TRAIN_FONTS, 850))
        for i in range(5):
            scenarios.append(MjScenario("stage2_clutter", 1020 + i, "JEPA", 14, 1, False, 0, TRAIN_FONTS, 950))
        for i in range(5):
            scenarios.append(MjScenario("stage3_unseen", 1040 + i, DEV_WORDS[i], 14, 1, False, 0, TRAIN_FONTS, 1100))
        if dev23:
            for i in range(5):
                w = DEV_LONG_WORDS[i]
                scenarios.append(MjScenario("stage3_unseen", 1045 + i, w, max(10, 18 - len(w)), 1, False, 0, TRAIN_FONTS, 1300))
        return scenarios
    for i in range(20):
        scenarios.append(MjScenario("stage1_perturb", seed_base + i, "JEPA", 0, 0, True, 1 + (i % 2), TRAIN_FONTS, 750))
    for i in range(20):
        scenarios.append(MjScenario("stage2_clutter", seed_base + 1000 + i, "JEPA", 10 + (i % 7), 1, False, 0, TRAIN_FONTS, 1000))
    for i in range(20):
        w = STAGE3_WORDS[i]
        # Held-out Stage 3 includes unseen font verdanab (TEST_FONTS)!
        scenarios.append(MjScenario("stage3_unseen", seed_base + 2000 + i, w, max(10, 18 - len(w)), 1, False, 0, TEST_FONTS, 1300))
    return scenarios


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=str(DEFAULT_MODEL))
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--dev23", action="store_true")
    ap.add_argument("--seed-base", type=int, default=60000)
    ap.add_argument("--stage", type=str, default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=str, default=str(OUT_JSON))
    args = ap.parse_args()

    model_path = Path(args.model)
    ast_violations = check_ast_anti_cheat(POLICY_FILE)
    byte_rep = _audit_deployed_standalone([POLICY_FILE], [model_path])
    hash_rep = check_frozen_hashes()

    print(f"AST anti-cheat violations: {len(ast_violations)} {ast_violations}")
    print(f"Bytes: code={byte_rep.code_bytes} B + model={byte_rep.model_bytes} B = {byte_rep.total_raw_bytes} B raw ({byte_rep.compression_codec}={byte_rep.compressed_info_total_bytes} B)")
    print(f"Frozen SHA-256: checked={hash_rep['checked']} mismatches={len(hash_rep['mismatches'])}")

    scenarios = build_scenarios(dev=args.dev, dev23=args.dev23, seed_base=args.seed_base)
    if args.stage:
        scenarios = [s for s in scenarios if s.stage == args.stage]
    if args.limit > 0:
        scenarios = scenarios[: args.limit]

    policy = load_policy(model_path)
    env = DualArmMuJoCoEnv()
    results = []
    t_all = time.perf_counter()
    try:
        for idx, sc in enumerate(scenarios):
            t0 = time.perf_counter()
            obs = env.reset(sc)
            policy.reset(sc.target_word)
            done = False
            info = {}
            perturb_hits = 0
            while not done and obs.step < sc.max_steps:
                v_obs = VisionOnlyObs(obs.overhead, obs.wrist_l, obs.wrist_r, obs.target_word)
                ctrl = policy.act(v_obs)
                obs, done, info = env.step(ctrl)
                if info.get("perturb_active"):
                    perturb_hits += 1
            ok = bool(info.get("success", False))
            dt = time.perf_counter() - t0
            rec = {
                "stage": sc.stage,
                "seed": sc.seed,
                "word": sc.target_word,
                "n_distractors": sc.n_distractors,
                "n_blockers": sc.n_blockers,
                "perturb": sc.perturb_enabled,
                "success": ok,
                "steps": int(obs.step),
                "max_steps": sc.max_steps,
                "slots_ok": [bool(x) for x in info.get("slots_ok", [])],
                "perturb_frames": perturb_hits,
                "wall_sec": round(dt, 2),
            }
            results.append(rec)
            mark = "PASS" if ok else "FAIL"
            print(f"[{idx+1:2d}/{len(scenarios)}] {sc.stage:14s} s{sc.seed} {sc.target_word:9s} -> {mark} step={obs.step:4d}/{sc.max_steps} slots={''.join('.' if x else 'X' for x in rec['slots_ok'])} ({dt:.1f}s)")
            gc.collect()
    finally:
        env.close()

    summary = {}
    for stg in ("stage1_perturb", "stage2_clutter", "stage3_unseen"):
        sub = [r for r in results if r["stage"] == stg]
        if sub:
            passed = sum(1 for r in sub if r["success"])
            summary[stg] = {
                "passed": passed,
                "total": len(sub),
                "rate": round(passed / len(sub), 4),
                "mean_steps": round(sum(r["steps"] for r in sub if r["success"]) / max(passed, 1), 1),
            }
    overall_ok = sum(1 for r in results if r["success"])
    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k:16s}: {v['passed']}/{v['total']} ({v['rate']*100:.1f}%) mean_steps={v['mean_steps']}")
    print(f"  OVERALL         : {overall_ok}/{len(results)} ({overall_ok/max(len(results),1)*100:.1f}%) in {time.perf_counter()-t_all:.1f}s")

    payload = {
        "dev": bool(args.dev),
        "seed_base": int(args.seed_base),
        "vision_only_firewall": True,
        "zero_shot_model": True,
        "model_path": str(model_path),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "policy_path": str(POLICY_FILE),
        "policy_sha256": hashlib.sha256(POLICY_FILE.read_bytes()).hexdigest(),
        "ast_violations": ast_violations,
        "byte_audit": {
            "code_bytes": byte_rep.code_bytes,
            "model_bytes": byte_rep.model_bytes,
            "total_raw_bytes": byte_rep.total_raw_bytes,
            "compressed_bytes": byte_rep.compressed_info_total_bytes,
            "codec": byte_rep.compression_codec,
        },
        "frozen_hashes": hash_rep,
        "summary": summary,
        "overall": {"passed": overall_ok, "total": len(results), "rate": round(overall_ok / max(len(results), 1), 4)},
        "episodes": results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
