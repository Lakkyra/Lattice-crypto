"""Coarse 3D Lyapunov spectrum sweep for the CSQM map using ``tests/chaos_tests.py``.

Identifies a conservative hyperchaotic box ``(a, b, c)`` where both Lyapunov exponents
are strongly positive (``LE1 > 0``, ``LE2 > 0``) for safe PQC-to-CSQM parameter mapping.

Run from repo root:
    .\\.venv\\Scripts\\python.exe scripts\\study_csqm_range.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = ROOT / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import chaos_tests  # noqa: E402


def main() -> int:
    # 1. Probe low-end boundary transitions along each axis independently
    print("=== Axis low-end sweep (N=1500) ===")
    for name, vals in [
        ("a (b=15.7,c=3.1)", np.linspace(0.5, 10.0, 20)),
        ("b (a=20.3,c=3.1)", np.linspace(0.5, 10.0, 20)),
        ("c (a=20.3,b=15.7)", np.linspace(0.1, 10.0, 20)),
    ]:
        non_hc = []
        min_le2 = float("inf")
        for v in vals:
            p = (
                (float(v), 15.7, 3.1)
                if name.startswith("a")
                else (20.3, float(v), 3.1)
                if name.startswith("b")
                else (20.3, 15.7, float(v))
            )
            le = np.sort(chaos_tests.lyapunov(p, N=1500))[::-1]
            min_le2 = min(min_le2, float(le[1]))
            if le[0] <= 0.0 or le[1] <= 0.0:
                non_hc.append((round(float(v), 3), round(float(le[0]), 3), round(float(le[1]), 3)))
        print(f"  {name}: min(LE2)={min_le2:.4f}, non-hyperchaotic={non_hc}")

    # 2. Coarse 3D sweep across candidate conservative box a in [10, 50], b in [8, 40], c in [1, 15]
    a_vals = np.linspace(10.0, 50.0, 7)
    b_vals = np.linspace(8.0, 40.0, 7)
    c_vals = np.linspace(1.0, 15.0, 6)

    le1_all: list[float] = []
    le2_all: list[float] = []
    min_pair = (float("inf"), None)
    for a in a_vals:
        for b in b_vals:
            for c in c_vals:
                le = np.sort(chaos_tests.lyapunov((float(a), float(b), float(c)), N=1200))[::-1]
                le1_all.append(float(le[0]))
                le2_all.append(float(le[1]))
                if le[1] < min_pair[0]:
                    min_pair = (float(le[1]), (float(a), float(b), float(c), float(le[0]), float(le[1])))

    hyper_cnt = sum(1 for x, y in zip(le1_all, le2_all) if x > 0.0 and y > 0.0)
    strong_cnt = sum(1 for x, y in zip(le1_all, le2_all) if x > 1.5 and y > 1.0)
    print("\n=== 3D Grid a in [10,50], b in [8,40], c in [1,15] (294 points, N=1200) ===")
    print(f"  Hyperchaotic (LE1>0, LE2>0): {hyper_cnt}/{len(le1_all)}")
    print(f"  Strongly hyperchaotic (LE1>1.5, LE2>1.0): {strong_cnt}/{len(le1_all)}")
    print(f"  LE1 range: [{min(le1_all):.4f}, {max(le1_all):.4f}]")
    print(f"  LE2 range: [{min(le2_all):.4f}, {max(le2_all):.4f}]")
    print(f"  Lowest LE2 point: {min_pair[1]}")

    # 3. Also check random initial conditions (x0, y0) inside [0.01, 0.99]^2 at corner/mid points
    rng = np.random.default_rng(12345)
    min_ic_le2 = float("inf")
    for _ in range(30):
        a = float(rng.uniform(10.0, 50.0))
        b = float(rng.uniform(8.0, 40.0))
        c = float(rng.uniform(1.0, 15.0))
        x0, y0 = float(rng.uniform(0.01, 0.99)), float(rng.uniform(0.01, 0.99))
        le = np.sort(chaos_tests.lyapunov((a, b, c), N=1000, x0=x0, y0=y0))[::-1]
        min_ic_le2 = min(min_ic_le2, float(le[1]))
    print(f"\n=== 30 random (a,b,c,x0,y0) samples inside box: min(LE2)={min_ic_le2:.4f} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
