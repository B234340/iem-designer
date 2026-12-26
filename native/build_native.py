"""Compile native/iem_fast_core.cpp into src/iem_designer/engine/_iem_fast_core.dll via ziglang."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "native" / "iem_fast_core.cpp"
OUT = ROOT / "src" / "iem_designer" / "engine" / ("_iem_fast_core_v6.dll" if sys.platform == "win32" else "_iem_fast_core_v6.so")


def main() -> None:
    cache_dir = ROOT / "native" / ".zig_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    tmp_dir = cache_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env["ZIG_GLOBAL_CACHE_DIR"] = str(cache_dir / "global")
    env["ZIG_LOCAL_CACHE_DIR"] = str(cache_dir / "local")
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    cmd = [
        sys.executable,
        "-m",
        "ziglang",
        "c++",
        "-O3",
        "-ffast-math",
        "-fno-finite-math-only",
        "-std=c++20",
        "-fno-math-errno",
        "-shared",
    ]
    if sys.platform != "win32":
        cmd.append("-fPIC")
    cmd.extend([str(SRC), "-o", str(OUT)])
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)
    print(f"Built native kernel: {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
