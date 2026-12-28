#!/usr/bin/env python3
"""Offline, CPU-only verification gate for the frozen LuaJIT oracle fixtures.

The vendored ``jackdaw-balatro`` snapshot is read-only. This script:
  1. verifies SHA-256 digests of every frozen fixture under
     ``vendor/jackdaw-balatro/tests/fixtures``;
  2. runs the real Rust engine gate in ``crates/balatro-core/tests/luajit_oracles.rs``
     against the fixtures (no vendor files are modified; Cargo runs offline with a
     worktree-local target directory):
       - ``--mode fast`` (PR CI): all 2,260 hand-evaluation cases, all core RNG oracle
         sections, a parity tape sample from ``parity_specs.json``/``golden_v2.json``,
         and an ``rng_luajit_bulk.json`` run sample;
       - ``--mode full`` (release/engine patch): same hand/RNG checks plus all 111
         ``golden_v2`` parity specs and all 215 bulk RNG runs (5,097,220 values);
  3. re-checks the fixture manifest after the run to confirm vendor fixtures stayed unchanged.

Exit codes: 0 pass, 1 failure/mismatch, 2 invalid CLI arguments.
Standard library only; no network, GPU, or Python ML stack required.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIXTURES_REL = Path("vendor") / "jackdaw-balatro" / "tests" / "fixtures"
FIXTURES = REPO / FIXTURES_REL

# Pinned expected SHA-256 digests of the frozen vendor fixture files. These are hardcoded
# expected values (not a before/after self-comparison): any pre-execution tampering fails
# immediately with exit code 1 before the Rust engine gate runs.
FIXTURE_MANIFEST = {
    "env_fuzz.json": "0045cdc82503e0ac89bb1aa577ad0ab255c77b7a07c13b77ee142820ea032045",
    "env_runs.json": "fcf0bbd09669a07f6a406ee66101df91506a08b06fe5e74a00d3e028483179ba",
    "env_states.json": "fc4b3e69b2888694d80957f3ae64f10e506de2cbd17eb564c9f79f986c9ef8ba",
    "fuzz_cases.json": "97de7218ba7b138cb4fe5345ccd9e88827ea3486f1ff60e9402f1970752b62b2",
    "fuzz_regressions.json": "b9aa47059134567dd74d7ad15cd4f8eebad8da66676c0f1e218956dd9abf407b",
    "golden_env.json": "ae4861d4bee93fa3780afc9cf44880bc01a37d9056ac1e7eb3eef7477bfcea61",
    "golden_v2.json": "8a6b941980e45c8fc6354c2ae5e3f9cb6bb39cf31dca9bfeafd2303a2851ae4a",
    "hand_eval_luajit.json": "b9684642c77adccc6fea460b2b6901efbdb683af7cc09498626791b2697f233b",
    "joker_scenarios.json": "8232e4aa6b985ff35bad0b841cf3e44329ca871f88e92b192df381d5119902fd",
    "new_runs.json": "32a8fbe8daaa68bbfaa4da35bc57209f073150d9123a0869172da7a09ce2c2f7",
    "parity_cases.json": "c7b52c9280c8d044ebdbbce398f14a7b6cf03ea20835b05170f86b5335f604ca",
    "parity_specs.json": "77b66f2f804956aae5b63336285ae008eb6653737ae70810fb43ff4e2acdb90f",
    "rng_luajit.json": "54c7fcff5989f736a7780e78f1e74d84e805e804c05aba96d5788a3a0d60c445",
    "rng_luajit_bulk.json": "8a46b11b19b2355ac62313d608a47448bf8076d3d749c83e7fba0cf5a807ba8a",
    "setup_boards.json": "424dc46fc2cd06dc9d84a5e8d5b4ef0376a9debab11b2000dc1ab97d80fc8b1d",
}


def verify_manifest(label: str) -> bool:
    """Check every frozen fixture's SHA-256, printing each verified digest."""
    print(f"[manifest:{label}] {len(FIXTURE_MANIFEST)} fixtures under {FIXTURES_REL.as_posix()}")
    for name in sorted(FIXTURE_MANIFEST):
        path = FIXTURES / name
        expected = FIXTURE_MANIFEST[name]
        if not path.is_file():
            print(f"[FAIL] fixture {name}: missing ({path.relative_to(REPO).as_posix()})")
            return False
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            print(
                f"[FAIL] fixture {name}: SHA-256 mismatch expected={expected} actual={actual}"
            )
            return False
        print(f"  OK {name} sha256={actual}")
    print(
        f"[PASS] manifest:{label} {len(FIXTURE_MANIFEST)}/{len(FIXTURE_MANIFEST)} "
        "pinned SHA-256 match"
    )
    return True


def run_engine_gate(mode: str) -> int:
    cargo = shutil.which("cargo")
    if cargo is None:
        print("[FAIL] cargo executable not found in PATH", file=sys.stderr)
        return 1
    env = os.environ.copy()
    env.setdefault("CARGO_BUILD_JOBS", "4")
    env["CARGO_NET_OFFLINE"] = "true"
    env.setdefault("CARGO_TARGET_DIR", str(REPO / "target"))
    env["LUAIJIT_ORACLE_MODE"] = mode
    command = [
        cargo,
        "test",
        "--quiet",
        "--offline",
        "--locked",
        "-p",
        "balatro-core",
        "--test",
        "luajit_oracles",
        "frozen_luajit_oracle_gate",
        "--",
        "--exact",
        "--nocapture",
        "--test-threads=1",
    ]
    print(
        "[engine] cargo test --offline --locked -p balatro-core --test luajit_oracles "
        f"frozen_luajit_oracle_gate -- --exact --nocapture --test-threads=1 (mode={mode})"
    )
    started = time.monotonic()
    try:
        proc = subprocess.run(
            command,
            cwd=REPO,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        print(f"[FAIL] could not launch cargo: {exc}", file=sys.stderr)
        return 1
    elapsed = time.monotonic() - started
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    for line in stdout.splitlines():
        if line.startswith(("[PASS]", "[SUMMARY]", "[FAIL]")):
            print(line)
    if proc.returncode != 0:
        print(
            f"[FAIL] frozen LuaJIT oracle gate failed (exit={proc.returncode}, mode={mode}, "
            f"elapsed_s={elapsed:.3f})",
            file=sys.stderr,
        )
        if stdout.strip():
            print("--- cargo test stdout ---", file=sys.stderr)
            print(stdout.rstrip(), file=sys.stderr)
        if stderr.strip():
            print("--- cargo test stderr ---", file=sys.stderr)
            print(stderr.rstrip(), file=sys.stderr)
        return 1
    print(f"[PASS] frozen LuaJIT oracle gate mode={mode} elapsed_s={elapsed:.3f}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify frozen LuaJIT oracle fixtures against the real Rust engine "
            "(offline, CPU-only, stdlib Python)."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("fast", "full"),
        default="fast",
        help="fast: PR CI sample/all hand-eval; full: all parity tapes and bulk RNG runs",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(f"[start] verify_luajit_oracles mode={args.mode}")
    if not verify_manifest("before"):
        return 1
    rc = run_engine_gate(args.mode)
    if rc != 0:
        return rc
    if not verify_manifest("after"):
        return 1
    print(f"[PASS] verify_luajit_oracles mode={args.mode} all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
