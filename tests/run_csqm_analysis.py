"""Comprehensive evaluation & diagram generator for the CSQM 2D chaotic map.

Map equations:
    x_{n+1} = [ b * x_n * (1 - x_n) + a * sin(pi * y_n)   + c * y_n ] mod 1
    y_{n+1} = [ b * y_n * (1 - y_n) + a * sin(2*pi * x_n) + c * x_n ] mod 1

Imports the map definition from ``chaos_tests.py`` without modifying it.
Saves all generated diagrams and a numeric summary report into
``tests/csqm_diagrams/``.

Run from repository root:
    .venv\\Scripts\\python.exe tests\\run_csqm_analysis.py
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import special, stats

# Allow importing chaos_tests cleanly from repo root or tests/
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import chaos_tests  # noqa: E402  (kept unmodified)


OUT_DIR = TESTS_DIR / "csqm_diagrams"


# ==============================================================================
# Fast Scalar Map & Analytical Jacobian (matches chaos_tests.step identically)
# ==============================================================================
def step_csqm(x: float, y: float, a: float, b: float, c: float) -> tuple[float, float]:
    xn = (b * x * (1.0 - x) + a * math.sin(math.pi * y) + c * y) % 1.0
    yn = (b * y * (1.0 - y) + a * math.sin(2.0 * math.pi * x) + c * x) % 1.0
    return xn, yn


def generate_orbit(
    n: int,
    x0: float = 0.3141,
    y0: float = 0.2718,
    params: tuple[float, float, float] = (20.3, 15.7, 3.1),
    burn: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    a, b, c = params
    x, y = float(x0), float(y0)
    for _ in range(burn):
        x, y = step_csqm(x, y, a, b, c)
    xs = np.empty(n, dtype=np.float64)
    ys = np.empty(n, dtype=np.float64)
    for i in range(n):
        x, y = step_csqm(x, y, a, b, c)
        xs[i] = x
        ys[i] = y
    return xs, ys


# ==============================================================================
# 1. Lyapunov Exponents & Kaplan-Yorke Dimension
# ==============================================================================
def compute_lyapunov(
    params: tuple[float, float, float],
    n_iter: int = 5000,
    n_burn: int = 500,
    x0: float = 0.3141,
    y0: float = 0.2718,
) -> tuple[float, float, float]:
    a, b, c = params
    x, y = float(x0), float(y0)
    Q = np.eye(2, dtype=np.float64)
    s = np.zeros(2, dtype=np.float64)
    for i in range(n_iter + n_burn):
        J = np.array(
            [
                [b * (1.0 - 2.0 * x), a * math.pi * math.cos(math.pi * y) + c],
                [2.0 * a * math.pi * math.cos(2.0 * math.pi * x) + c, b * (1.0 - 2.0 * y)],
            ],
            dtype=np.float64,
        )
        Q, R = np.linalg.qr(J @ Q)
        if i >= n_burn:
            diag = np.maximum(np.abs(np.diag(R)), 1e-300)
            s += np.log(diag)
        x, y = step_csqm(x, y, a, b, c)
    le = np.sort(s / n_iter)[::-1]
    if le[0] <= 0.0:
        dky = 0.0
    elif le[1] > 0.0:
        dky = 2.0
    elif le[0] + le[1] > 0.0:
        dky = 1.0 + le[0] / abs(le[1])
    else:
        dky = le[0] / abs(le[1])
    return float(le[0]), float(le[1]), float(dky)


# ==============================================================================
# 2. 0-1 Gottwald-Melbourne Test
# ==============================================================================
def zero_one_test_detailed(
    seq: np.ndarray, n_trials: int = 100, seed: int = 42
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s = np.asarray(seq, dtype=np.float64)
    N = len(s)
    n_cut = N // 10
    j = np.arange(1, N + 1, dtype=np.float64)
    n_vec = np.arange(1, n_cut + 1, dtype=np.float64)
    mean_s = float(np.mean(s))
    rng = np.random.default_rng(seed)
    c_vals = rng.uniform(np.pi / 5.0, 4.0 * np.pi / 5.0, size=n_trials)
    Ks = np.empty(n_trials, dtype=np.float64)
    rep_p, rep_q, rep_M = None, None, None
    for idx, c_val in enumerate(c_vals):
        p = np.cumsum(s * np.cos(j * c_val))
        q = np.cumsum(s * np.sin(j * c_val))
        M = np.empty(n_cut, dtype=np.float64)
        for n in range(1, n_cut + 1):
            dp = p[n:] - p[:-n]
            dq = q[n:] - q[:-n]
            M[n - 1] = np.mean(dp * dp + dq * dq)
        D = M - (mean_s ** 2) * (1.0 - np.cos(n_vec * c_val)) / (1.0 - np.cos(c_val))
        Ks[idx] = np.corrcoef(n_vec, D)[0, 1]
        if idx == 0:
            rep_p, rep_q, rep_M = p, q, M
    return float(np.median(Ks)), rep_p, rep_q, n_vec, rep_M


# ==============================================================================
# 3. Entropy & Complexity Measures
# ==============================================================================
def permutation_entropy(seq: np.ndarray, m: int = 5, tau: int = 1) -> float:
    s = np.asarray(seq, dtype=np.float64)
    N = len(s) - (m - 1) * tau
    idx = np.arange(m) * tau + np.arange(N)[:, None]
    perms = np.argsort(s[idx], axis=1, kind="mergesort")
    weights = m ** np.arange(m)
    codes = perms @ weights
    _, counts = np.unique(codes, return_counts=True)
    probs = counts / counts.sum()
    H = -np.sum(probs * np.log2(probs))
    return float(H / math.log2(math.factorial(m)))


def sample_entropy(seq: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    x = np.asarray(seq, dtype=np.float64)
    N = len(x)
    r = r_factor * float(np.std(x))

    def count_matches(dim: int) -> int:
        T = np.lib.stride_tricks.sliding_window_view(x[: N - (1 if dim == m else 0)], dim)
        T = T[: N - m]
        cnt = 0
        chunk = 250
        for i in range(0, len(T), chunk):
            diff = np.max(np.abs(T[i : i + chunk, None, :] - T[None, :, :]), axis=2)
            cnt += int(np.sum(diff <= r)) - min(chunk, len(T) - i)
        return cnt

    B = count_matches(m)
    A = count_matches(m + 1)
    if A == 0 or B == 0:
        return 0.0
    return float(-math.log(A / B))


def approximate_entropy_continuous(seq: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    x = np.asarray(seq, dtype=np.float64)
    N = len(x)
    r = r_factor * float(np.std(x))

    def phi(dim: int) -> float:
        T = np.lib.stride_tricks.sliding_window_view(x, dim)
        M = len(T)
        counts = np.empty(M, dtype=np.float64)
        chunk = 250
        for i in range(0, M, chunk):
            diff = np.max(np.abs(T[i : i + chunk, None, :] - T[None, :, :]), axis=2)
            counts[i : i + chunk] = np.sum(diff <= r, axis=1) / float(M)
        return float(np.mean(np.log(np.maximum(counts, 1e-12))))

    return float(phi(m) - phi(m + 1))


def lempel_ziv_complexity(seq: np.ndarray) -> float:
    """Normalized Lempel-Ziv complexity (LZ76) on median-binarized sequence."""
    med = float(np.median(seq))
    bits = "".join("1" if v >= med else "0" for v in seq)
    n = len(bits)
    c = 1
    l = 1
    i = 0
    k = 1
    k_max = 1
    while True:
        if bits[i + k - 1] == bits[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i = 0
                k = 1
                k_max = 1
            else:
                k = 1
    b_norm = n / math.log2(n)
    return float(c / b_norm)


def shannon_entropy_8bit(byte_seq: np.ndarray) -> float:
    counts = np.bincount(byte_seq, minlength=256)
    probs = counts[counts > 0] / float(len(byte_seq))
    return float(-np.sum(probs * np.log2(probs)))


# ==============================================================================
# 4. NIST SP 800-22 Statistical Randomness Suite (All 15 Tests)
# ==============================================================================
def _igamc(a: float, x: float) -> float:
    return float(special.gammaincc(a, x))


def nist_monobit(bits: np.ndarray) -> float:
    n = len(bits)
    s = np.sum(2 * bits.astype(np.int64) - 1)
    return float(math.erfc(abs(s) / math.sqrt(n) / math.sqrt(2.0)))


def nist_block_frequency(bits: np.ndarray, M: int = 128) -> float:
    n = len(bits)
    N = n // M
    blocks = bits[: N * M].reshape(N, M)
    pi_i = np.mean(blocks, axis=1)
    chi2 = 4.0 * M * np.sum((pi_i - 0.5) ** 2)
    return _igamc(N / 2.0, chi2 / 2.0)


def nist_runs(bits: np.ndarray) -> float:
    n = len(bits)
    pi = float(np.mean(bits))
    if abs(pi - 0.5) >= 2.0 / math.sqrt(n):
        return 0.0
    v_obs = int(np.sum(bits[1:] != bits[:-1])) + 1
    num = abs(v_obs - 2.0 * n * pi * (1.0 - pi))
    den = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
    return float(math.erfc(num / den))


def nist_longest_run(bits: np.ndarray) -> float:
    n = len(bits)
    M = 10000
    N = n // M
    blocks = bits[: N * M].reshape(N, M)
    v = np.zeros(7, dtype=np.int64)
    pi_probs = np.array([0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727])
    for b in blocks:
        padded = np.empty(M + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:-1] = b
        padded[-1] = 0
        diffs = np.diff(padded)
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        max_run = int(np.max(ends - starts)) if len(starts) > 0 else 0
        if max_run <= 10:
            v[0] += 1
        elif max_run >= 16:
            v[6] += 1
        else:
            v[max_run - 10] += 1
    chi2 = np.sum((v - N * pi_probs) ** 2 / (N * pi_probs))
    return _igamc(3.0, chi2 / 2.0)


def _gf2_rank(mat: np.ndarray) -> int:
    A = mat.copy()
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        pivot = -1
        for i in range(r, rows):
            if A[i, c]:
                pivot = i
                break
        if pivot == -1:
            continue
        if pivot != r:
            A[[r, pivot]] = A[[pivot, r]]
        mask = A[r + 1 :, c] == 1
        if np.any(mask):
            A[r + 1 :][mask] ^= A[r]
        r += 1
        if r == rows:
            break
    return r


def nist_matrix_rank(bits: np.ndarray) -> float:
    n = len(bits)
    N = n // 1024
    mats = bits[: N * 1024].reshape(N, 32, 32)
    fm = fm1 = 0
    for mat in mats:
        rk = _gf2_rank(mat)
        if rk == 32:
            fm += 1
        elif rk == 31:
            fm1 += 1
    f_rem = N - fm - fm1
    p32, p31, p30 = 0.2888, 0.5776, 0.1336
    chi2 = (
        ((fm - p32 * N) ** 2) / (p32 * N)
        + ((fm1 - p31 * N) ** 2) / (p31 * N)
        + ((f_rem - p30 * N) ** 2) / (p30 * N)
    )
    return float(math.exp(-chi2 / 2.0))


def nist_dft(bits: np.ndarray) -> float:
    n = len(bits)
    X = 2.0 * bits.astype(np.float64) - 1.0
    S = np.fft.rfft(X)
    mags = np.abs(S[1 : n // 2])
    T = math.sqrt(math.log(1.0 / 0.05) * n)
    N0 = 0.95 * n / 2.0
    N1 = int(np.sum(mags < T))
    d = (N1 - N0) / math.sqrt(n * 0.95 * 0.05 / 4.0)
    return float(math.erfc(abs(d) / math.sqrt(2.0)))


def nist_non_overlapping_template(bits: np.ndarray, template=(0, 0, 0, 0, 0, 0, 0, 0, 1)) -> float:
    m = len(template)
    n = len(bits)
    N = 8
    M = n // N
    mu = (M - m + 1) / (2.0 ** m)
    sigma2 = M * (1.0 / (2.0 ** m) - (2.0 * m - 1.0) / (2.0 ** (2 * m)))
    W = np.zeros(N, dtype=np.int64)
    blocks = bits[: N * M].reshape(N, M)
    for i, blk in enumerate(blocks):
        wins = np.lib.stride_tricks.sliding_window_view(blk, m)
        idx = np.where(np.all(wins == template, axis=1))[0]
        cnt = 0
        last_end = -1
        for pos in idx:
            if pos >= last_end:
                cnt += 1
                last_end = pos + m
        W[i] = cnt
    chi2 = np.sum((W - mu) ** 2) / sigma2
    return _igamc(N / 2.0, chi2 / 2.0)


def nist_overlapping_template(bits: np.ndarray, m: int = 9) -> float:
    n = len(bits)
    M = 1032
    N = n // M
    tmpl = np.ones(m, dtype=np.uint8)
    pi_p = np.array([0.364091, 0.185659, 0.139381, 0.100571, 0.0704323, 0.139865])
    v = np.zeros(6, dtype=np.int64)
    blocks = bits[: N * M].reshape(N, M)
    for blk in blocks:
        wins = np.lib.stride_tricks.sliding_window_view(blk, m)
        cnt = int(np.sum(np.all(wins == tmpl, axis=1)))
        v[min(cnt, 5)] += 1
    chi2 = np.sum((v - N * pi_p) ** 2 / (N * pi_p))
    return _igamc(2.5, chi2 / 2.0)


def nist_universal(bits: np.ndarray) -> float:
    n = len(bits)
    L, Q = (7, 1280) if n >= 904960 else (6, 640)
    expected_val, variance = (6.1962507, 3.125) if L == 7 else (5.2177052, 2.954)
    K = n // L - Q
    blocks = bits[: (Q + K) * L].reshape(Q + K, L)
    powers = 1 << np.arange(L - 1, -1, -1)
    vals = blocks @ powers
    T = np.zeros(1 << L, dtype=np.int64)
    for i in range(Q):
        T[vals[i]] = i + 1
    sum_log2 = 0.0
    for i in range(Q, Q + K):
        v = vals[i]
        sum_log2 += math.log2((i + 1) - T[v])
        T[v] = i + 1
    fn = sum_log2 / K
    c = 0.7 - 0.8 / L + (4.0 + 32.0 / L) * (K ** (-3.0 / L)) / 15.0
    sigma = c * math.sqrt(variance / K)
    return float(math.erfc(abs(fn - expected_val) / (math.sqrt(2.0) * sigma)))


def _berlekamp_massey(block: np.ndarray) -> int:
    n = len(block)
    c = np.zeros(n, dtype=np.uint8)
    b = np.zeros(n, dtype=np.uint8)
    c[0] = 1
    b[0] = 1
    L, m = 0, -1
    for N in range(n):
        d = int(block[N])
        if L > 0:
            d ^= int(np.bitwise_xor.reduce(c[1 : L + 1] & block[N - L : N][::-1]))
        if d == 1:
            t = c.copy()
            shift = N - m
            if shift < n:
                c[shift:] ^= b[: n - shift]
            if L <= N // 2:
                L = N + 1 - L
                m = N
                b = t
    return L


def nist_linear_complexity(bits: np.ndarray, M: int = 500) -> float:
    n = len(bits)
    N = min(n // M, 400)
    mu = M / 2.0 + (9.0 + (-1.0) ** (M + 1)) / 36.0 - (M / 3.0 + 2.0 / 9.0) / (2.0 ** M)
    v = np.zeros(7, dtype=np.int64)
    pi_p = np.array([0.010417, 0.03125, 0.125, 0.5, 0.25, 0.0625, 0.020833])
    blocks = bits[: N * M].reshape(N, M)
    sign = (-1.0) ** M
    for blk in blocks:
        L = _berlekamp_massey(blk)
        T = sign * (L - mu) + 2.0 / 9.0
        if T <= -2.5:
            v[0] += 1
        elif T <= -1.5:
            v[1] += 1
        elif T <= -0.5:
            v[2] += 1
        elif T <= 0.5:
            v[3] += 1
        elif T <= 1.5:
            v[4] += 1
        elif T <= 2.5:
            v[5] += 1
        else:
            v[6] += 1
    chi2 = np.sum((v - N * pi_p) ** 2 / (N * pi_p))
    return _igamc(3.0, chi2 / 2.0)


def _psi2(bits: np.ndarray, m: int) -> float:
    if m == 0:
        return 0.0
    n = len(bits)
    ext = np.concatenate([bits, bits[: m - 1]])
    wins = np.lib.stride_tricks.sliding_window_view(ext, m)
    powers = 1 << np.arange(m - 1, -1, -1)
    codes = wins @ powers
    counts = np.bincount(codes, minlength=1 << m)
    return float((2.0 ** m) / n * np.sum(counts.astype(np.float64) ** 2) - n)


def nist_serial(bits: np.ndarray, m: int = 16) -> tuple[float, float]:
    psi_m = _psi2(bits, m)
    psi_m1 = _psi2(bits, m - 1)
    psi_m2 = _psi2(bits, m - 2)
    p1 = _igamc(2.0 ** (m - 2), (psi_m - psi_m1) / 2.0)
    p2 = _igamc(2.0 ** (m - 3), (psi_m - 2.0 * psi_m1 + psi_m2) / 2.0)
    return p1, p2


def nist_approximate_entropy(bits: np.ndarray, m: int = 10) -> float:
    n = len(bits)

    def phi(k: int) -> float:
        ext = np.concatenate([bits, bits[: k - 1]])
        wins = np.lib.stride_tricks.sliding_window_view(ext, k)
        powers = 1 << np.arange(k - 1, -1, -1)
        codes = wins @ powers
        counts = np.bincount(codes, minlength=1 << k)
        probs = counts[counts > 0] / float(n)
        return float(np.sum(probs * np.log(probs)))

    apen = phi(m) - phi(m + 1)
    chi2 = 2.0 * n * (math.log(2.0) - apen)
    return _igamc(2.0 ** (m - 1), chi2 / 2.0)


def nist_cusum(bits: np.ndarray, reverse: bool = False) -> float:
    n = len(bits)
    X = 2 * bits.astype(np.int64) - 1
    if reverse:
        X = X[::-1]
    S = np.cumsum(X)
    z = float(np.max(np.abs(S)))
    k_start = int(math.floor((-n / z + 1.0) / 4.0))
    k_end = int(math.floor((n / z - 1.0) / 4.0))
    s1 = sum(
        stats.norm.cdf((4 * k + 1) * z / math.sqrt(n)) - stats.norm.cdf((4 * k - 1) * z / math.sqrt(n))
        for k in range(k_start, k_end + 1)
    )
    k_start2 = int(math.floor((-n / z - 3.0) / 4.0))
    k_end2 = int(math.floor((n / z - 1.0) / 4.0))
    s2 = sum(
        stats.norm.cdf((4 * k + 3) * z / math.sqrt(n)) - stats.norm.cdf((4 * k + 1) * z / math.sqrt(n))
        for k in range(k_start2, k_end2 + 1)
    )
    return float(1.0 - s1 + s2)


def nist_random_excursions(bits: np.ndarray) -> dict[int, float] | None:
    X = 2 * bits.astype(np.int64) - 1
    S = np.concatenate(([0], np.cumsum(X), [0]))
    zeros = np.where(S == 0)[0]
    J = len(zeros) - 1
    if J < 500:
        return None
    states = [-4, -3, -2, -1, 1, 2, 3, 4]
    pi_table = {
        1: [0.5000, 0.2500, 0.1250, 0.0625, 0.0312, 0.0312],
        2: [0.7500, 0.0625, 0.0469, 0.0352, 0.0264, 0.0791],
        3: [0.8333, 0.0278, 0.0231, 0.0193, 0.0161, 0.0804],
        4: [0.8750, 0.0156, 0.0137, 0.0120, 0.0105, 0.0733],
    }
    v_counts = {s: np.zeros(6, dtype=np.int64) for s in states}
    for i in range(J):
        cyc = S[zeros[i] + 1 : zeros[i + 1]]
        if len(cyc) == 0:
            for s in states:
                v_counts[s][0] += 1
            continue
        for s in states:
            c = int(np.sum(cyc == s))
            v_counts[s][min(c, 5)] += 1
    pvals = {}
    for s in states:
        pi_p = np.array(pi_table[abs(s)])
        chi2 = np.sum((v_counts[s] - J * pi_p) ** 2 / (J * pi_p))
        pvals[s] = _igamc(2.5, chi2 / 2.0)
    return pvals


def nist_random_excursions_variant(bits: np.ndarray) -> dict[int, float] | None:
    X = 2 * bits.astype(np.int64) - 1
    S = np.concatenate(([0], np.cumsum(X), [0]))
    J = int(np.sum(S == 0)) - 1
    if J < 500:
        return None
    states = list(range(-9, 0)) + list(range(1, 10))
    return {
        s: float(math.erfc(abs(int(np.sum(S[1:-1] == s)) - J) / math.sqrt(2.0 * J * (4.0 * abs(s) - 2.0))))
        for s in states
    }


def run_all_nist(bits: np.ndarray) -> dict[str, float | None]:
    res: dict[str, float | None] = {
        "Frequency (Monobit)": nist_monobit(bits),
        "Block Frequency (m=128)": nist_block_frequency(bits, 128),
        "Cumulative Sums (Fwd)": nist_cusum(bits, False),
        "Cumulative Sums (Rev)": nist_cusum(bits, True),
        "Runs": nist_runs(bits),
        "Longest Run of Ones": nist_longest_run(bits),
        "Binary Matrix Rank": nist_matrix_rank(bits),
        "DFT (Spectral)": nist_dft(bits),
        "Non-Overlapping Template": nist_non_overlapping_template(bits),
        "Overlapping Template": nist_overlapping_template(bits),
        "Maurer's Universal": nist_universal(bits),
        "Approximate Entropy": nist_approximate_entropy(bits),
    }
    p_re = nist_random_excursions(bits)
    res["Random Excursions (min)"] = min(p_re.values()) if p_re else None
    p_rev = nist_random_excursions_variant(bits)
    res["Random Excursions Var (min)"] = min(p_rev.values()) if p_rev else None
    p1, p2 = nist_serial(bits)
    res["Serial (p1)"] = p1
    res["Serial (p2)"] = p2
    res["Linear Complexity"] = nist_linear_complexity(bits)
    return res


# ==============================================================================
# Main Test & Diagram Pipeline
# ==============================================================================
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        report_lines.append(msg)

    # Verify step_csqm matches chaos_tests.step identically
    tx, ty = chaos_tests.step(0.3141, 0.2718, 20.3, 15.7, 3.1)
    sx, sy = step_csqm(0.3141, 0.2718, 20.3, 15.7, 3.1)
    assert math.isclose(tx, sx, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(ty, sy, rel_tol=0.0, abs_tol=1e-15)

    p_def = (20.3, 15.7, 3.1)
    x0, y0 = 0.3141, 0.2718

    log("=================================================================")
    log("CSQM 2D Chaotic Map - Comprehensive Test & Diagram Report")
    log(f"Default Parameters: a={p_def[0]}, b={p_def[1]}, c={p_def[2]}")
    log(f"Initial Conditions: x0={x0}, y0={y0}")
    log("=================================================================")

    # ------------------------------------------------------------------
    # 1. Lyapunov Exponents & 2D Heatmap
    # ------------------------------------------------------------------
    log("\n[1] Lyapunov Exponent Analysis")
    le1, le2, dky = compute_lyapunov(p_def, n_iter=10000, n_burn=1000, x0=x0, y0=y0)
    log(f"  Default (20.3, 15.7, 3.1): LE1={le1:.6f}, LE2={le2:.6f}, D_KY={dky:.4f}")

    a_grid = np.linspace(1.0, 50.0, 120)
    b_grid = np.linspace(1.0, 50.0, 120)
    c_grid = np.linspace(0.1, 20.0, 80)

    le_a = np.array([compute_lyapunov((float(av), p_def[1], p_def[2]), n_iter=2000, n_burn=300)[:2] for av in a_grid])
    le_b = np.array([compute_lyapunov((p_def[0], float(bv), p_def[2]), n_iter=2000, n_burn=300)[:2] for bv in b_grid])
    le_c = np.array([compute_lyapunov((p_def[0], p_def[1], float(cv)), n_iter=2000, n_burn=300)[:2] for cv in c_grid])

    log(f"  Sweep a in [1, 50] (120 pts): LE1 in [{le_a[:,0].min():.4f}, {le_a[:,0].max():.4f}], LE2 in [{le_a[:,1].min():.4f}, {le_a[:,1].max():.4f}], hyperchaotic={int(np.sum(le_a[:,1] > 0))}/{len(a_grid)}")
    log(f"  Sweep b in [1, 50] (120 pts): LE1 in [{le_b[:,0].min():.4f}, {le_b[:,0].max():.4f}], LE2 in [{le_b[:,1].min():.4f}, {le_b[:,1].max():.4f}], hyperchaotic={int(np.sum(le_b[:,1] > 0))}/{len(b_grid)}")
    log(f"  Sweep c in [0.1, 20] (80 pts): LE1 in [{le_c[:,0].min():.4f}, {le_c[:,0].max():.4f}], LE2 in [{le_c[:,1].min():.4f}, {le_c[:,1].max():.4f}], hyperchaotic={int(np.sum(le_c[:,1] > 0))}/{len(c_grid)}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=180)
    for ax, grid, vals, label in [
        (axes[0], a_grid, le_a, "Control Parameter $a$ ($b=15.7, c=3.1$)"),
        (axes[1], b_grid, le_b, "Control Parameter $b$ ($a=20.3, c=3.1$)"),
        (axes[2], c_grid, le_c, "Coupling Parameter $c$ ($a=20.3, b=15.7$)"),
    ]:
        ax.plot(grid, vals[:, 0], color="#c53030", linewidth=1.5, label="$\\lambda_1$")
        ax.plot(grid, vals[:, 1], color="#2b6cb0", linewidth=1.5, label="$\\lambda_2$")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_xlabel(label)
        ax.set_ylabel("Lyapunov Exponent")
        ax.set_title("Lyapunov Spectrum")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "lyapunov_spectra.png", dpi=180)
    plt.close(fig)

    # 2D Hyperchaos Heatmap over (a, b) in [5, 100]^2
    hm_grid = np.linspace(5.0, 100.0, 30)
    Z = np.array(
        [[compute_lyapunov((float(av), float(bv), 3.1), n_iter=1500, n_burn=300)[1] for av in hm_grid] for bv in hm_grid]
    )
    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=180)
    im = ax.imshow(Z, origin="lower", extent=[hm_grid[0], hm_grid[-1], hm_grid[0], hm_grid[-1]], aspect="auto", cmap="viridis")
    plt.colorbar(im, ax=ax, label="Smaller Lyapunov Exponent $\\lambda_2$")
    ax.set_xlabel("Parameter $a$")
    ax.set_ylabel("Parameter $b$")
    ax.set_title(f"2D Hyperchaos Region ($c=3.1$, $\\min\\,\\lambda_2 = {Z.min():.3f} > 0$)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "lyapunov_heatmap.png", dpi=180)
    plt.close(fig)
    log(f"  2D Heatmap (a,b in [5,100], 30x30): min(LE2)={Z.min():.4f}, max(LE2)={Z.max():.4f}, hyperchaotic={int(np.sum(Z > 0))}/{Z.size}")

    # ------------------------------------------------------------------
    # 2. Bifurcation Diagrams + Phase Portrait & Uniformity
    # ------------------------------------------------------------------
    log("\n[2] Bifurcation, Phase Portrait & Histogram Uniformity")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=180)
    for ax, idx, rng, coord_idx, xlabel, title in [
        (axes[0], 0, np.linspace(1.0, 100.0, 500), 0, "Parameter $a$", "Bifurcation of $x_n$ vs $a$"),
        (axes[1], 1, np.linspace(1.0, 100.0, 500), 1, "Parameter $b$", "Bifurcation of $y_n$ vs $b$"),
        (axes[2], 2, np.linspace(0.1, 20.0, 400), 0, "Parameter $c$", "Bifurcation of $x_n$ vs $c$"),
    ]:
        V, Xv = [], []
        for val in rng:
            prm = list(p_def)
            prm[idx] = float(val)
            ox, oy = generate_orbit(120, x0, y0, tuple(prm), burn=300)
            pts = ox if coord_idx == 0 else oy
            Xv.extend(pts)
            V.extend([val] * len(pts))
        ax.scatter(V, Xv, s=0.12, alpha=0.45, color="#1a365d")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("$x_n$" if coord_idx == 0 else "$y_n$")
        ax.set_title(title)
        ax.set_ylim(0.0, 1.0)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "bifurcation_diagrams.png", dpi=180)
    plt.close(fig)

    xs_50k, ys_50k = generate_orbit(50000, x0, y0, p_def, burn=1000)
    H2, _, _ = np.histogram2d(xs_50k, ys_50k, bins=16, range=[[0, 1], [0, 1]])
    chi2_2d = float(np.sum((H2 - 50000 / 256.0) ** 2 / (50000 / 256.0)))
    c8x = np.bincount(np.floor(xs_50k * 256).astype(np.int64), minlength=256)
    c8y = np.bincount(np.floor(ys_50k * 256).astype(np.int64), minlength=256)
    chi2_1dx = float(np.sum((c8x - 50000 / 256.0) ** 2 / (50000 / 256.0)))
    chi2_1dy = float(np.sum((c8y - 50000 / 256.0) ** 2 / (50000 / 256.0)))
    log(f"  Phase space (N=50,000): mean(x)={xs_50k.mean():.5f}, mean(y)={ys_50k.mean():.5f}")
    log(f"  Uniformity chi2 (crit alpha=0.05: 293.25): 2D={chi2_2d:.2f}, 1D_x={chi2_1dx:.2f}, 1D_y={chi2_1dy:.2f}")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9), dpi=180)
    axes[0, 0].scatter(xs_50k[:25000], ys_50k[:25000], s=0.35, alpha=0.5, color="#1f4e79")
    axes[0, 0].set_title(f"Phase Portrait ($N=25,000, \\chi^2_{{2D}}={chi2_2d:.1f}$)")
    axes[0, 0].set_xlabel("$x_n$")
    axes[0, 0].set_ylabel("$y_n$")
    axes[0, 0].set_xlim(0, 1)
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].grid(True, alpha=0.2)

    axes[0, 1].scatter(xs_50k[:20000], xs_50k[1:20001], s=0.35, alpha=0.5, color="#2f855a")
    axes[0, 1].set_title("Return Map ($x_n$ vs $x_{n+1}$)")
    axes[0, 1].set_xlabel("$x_n$")
    axes[0, 1].set_ylabel("$x_{n+1}$")
    axes[0, 1].set_xlim(0, 1)
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].grid(True, alpha=0.2)

    axes[1, 0].bar(np.arange(256), c8x, width=1.0, color="#2b6cb0", alpha=0.85)
    axes[1, 0].axhline(50000 / 256.0, color="#c53030", linestyle="--", linewidth=1.2, label="Ideal Uniform (195.3)")
    axes[1, 0].set_title(f"256-Bin Histogram of $x_n$ ($\\chi^2={chi2_1dx:.2f}$)")
    axes[1, 0].set_xlabel("Bin Index")
    axes[1, 0].set_ylabel("Count")
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].bar(np.arange(256), c8y, width=1.0, color="#2f855a", alpha=0.85)
    axes[1, 1].axhline(50000 / 256.0, color="#c53030", linestyle="--", linewidth=1.2, label="Ideal Uniform (195.3)")
    axes[1, 1].set_title(f"256-Bin Histogram of $y_n$ ($\\chi^2={chi2_1dy:.2f}$)")
    axes[1, 1].set_xlabel("Bin Index")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "phase_portrait_and_uniformity.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. 0-1 Gottwald-Melbourne Chaos Test
    # ------------------------------------------------------------------
    log("\n[3] 0-1 Gottwald-Melbourne Test for Chaos")
    K_x, rep_p, rep_q, n_vec, rep_M = zero_one_test_detailed(xs_50k[:3500], n_trials=100, seed=42)
    K_y, _, _, _, _ = zero_one_test_detailed(ys_50k[:3500], n_trials=100, seed=43)
    log(f"  Default (20.3, 15.7, 3.1): K_x = {K_x:.6f}, K_y = {K_y:.6f} (ideal chaos ~ 1.0)")

    a_01_grid = np.linspace(1.0, 50.0, 50)
    K_vs_a = []
    for av in a_01_grid:
        ox, _ = generate_orbit(2500, x0, y0, (float(av), p_def[1], p_def[2]), burn=500)
        k_val, _, _, _, _ = zero_one_test_detailed(ox, n_trials=40, seed=42)
        K_vs_a.append(k_val)
    K_vs_a_arr = np.array(K_vs_a)
    log(f"  0-1 Test across a in [1, 50] (50 pts): min K={K_vs_a_arr.min():.4f}, median K={np.median(K_vs_a_arr):.4f}, max K={K_vs_a_arr.max():.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=180)
    axes[0].plot(rep_p, rep_q, linewidth=0.75, color="#2b6cb0")
    axes[0].set_title(f"Translation Variables $(p_n, q_n)$ ($K_x={K_x:.4f}$)")
    axes[0].set_xlabel("$p_n$")
    axes[0].set_ylabel("$q_n$")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(n_vec, rep_M, linewidth=1.4, color="#c53030")
    axes[1].set_title("Mean-Square Displacement $M(n)$ Growth")
    axes[1].set_xlabel("Time Lag $n$")
    axes[1].set_ylabel("$M(n)$")
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(a_01_grid, K_vs_a_arr, marker="o", markersize=3, linewidth=1.3, color="#2f855a")
    axes[2].axhline(1.0, color="black", linestyle="--", linewidth=0.9, label="Ideal Chaos ($K=1$)")
    axes[2].set_ylim(0.0, 1.08)
    axes[2].set_title("0-1 Test Median $K$ vs Parameter $a$")
    axes[2].set_xlabel("Parameter $a$")
    axes[2].set_ylabel("Asymptotic Growth Rate $K$")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "zero_one_test.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Entropy & Complexity Measures
    # ------------------------------------------------------------------
    log("\n[4] Entropy & Complexity Measures")
    pe_x = permutation_entropy(xs_50k[:10000], m=5, tau=1)
    pe_y = permutation_entropy(ys_50k[:10000], m=5, tau=1)
    se_x = sample_entropy(xs_50k[:2500], m=2, r_factor=0.2)
    se_y = sample_entropy(ys_50k[:2500], m=2, r_factor=0.2)
    apen_x = approximate_entropy_continuous(xs_50k[:2500], m=2, r_factor=0.2)
    lz_x = lempel_ziv_complexity(xs_50k[:10000])
    ks_50k = ((xs_50k * (2 ** 32)).astype(np.uint64) % 256).astype(np.uint8)
    shannon_8 = shannon_entropy_8bit(ks_50k)

    log(f"  Permutation Entropy (m=5): PE_x = {pe_x:.6f}, PE_y = {pe_y:.6f} (ideal 1.0)")
    log(f"  Sample Entropy (m=2):      SampEn_x = {se_x:.6f}, SampEn_y = {se_y:.6f}")
    log(f"  Approximate Entropy (m=2): ApEn_x = {apen_x:.6f}")
    log(f"  Lempel-Ziv Complexity:     LZ_x (norm) = {lz_x:.6f}")
    log(f"  8-bit Shannon Entropy:     H = {shannon_8:.6f} bits/byte (ideal 8.0)")

    a_ent_grid = np.linspace(1.0, 50.0, 40)
    pe_sweep, se_sweep, lz_sweep = [], [], []
    for av in a_ent_grid:
        ox, _ = generate_orbit(6000, x0, y0, (float(av), p_def[1], p_def[2]), burn=500)
        pe_sweep.append(permutation_entropy(ox, m=5, tau=1))
        se_sweep.append(sample_entropy(ox[:2000], m=2, r_factor=0.2))
        lz_sweep.append(lempel_ziv_complexity(ox))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=180)
    axes[0].plot(a_ent_grid, pe_sweep, marker="o", markersize=3, linewidth=1.4, label="Permutation Entropy (PE)", color="#2f855a")
    axes[0].plot(a_ent_grid, se_sweep, marker="s", markersize=3, linewidth=1.4, label="Sample Entropy (SampEn)", color="#dd6b20")
    axes[0].plot(a_ent_grid, lz_sweep, marker="^", markersize=3, linewidth=1.4, label="Normalized Lempel-Ziv ($C_{LZ}$)", color="#2b6cb0")
    axes[0].set_title("Complexity & Entropy vs Parameter $a$")
    axes[0].set_xlabel("Control Parameter $a$")
    axes[0].set_ylabel("Entropy / Complexity Value")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    metrics_labels = ["Perm.\nEntropy", "Norm. LZ\nComplexity", "Norm. 8-bit\nShannon ($H/8$)", "Approx.\nEntropy", "Sample\nEntropy"]
    metrics_vals = [pe_x, lz_x, shannon_8 / 8.0, apen_x, se_x]
    colors = ["#2f855a", "#2b6cb0", "#805ad5", "#d69e2e", "#dd6b20"]
    bars = axes[1].bar(metrics_labels, metrics_vals, color=colors, alpha=0.9)
    for bar, val in zip(bars, metrics_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, val + 0.04, f"{val:.4f}", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_ylim(0.0, max(metrics_vals) + 0.35)
    axes[1].set_title("CSQM Entropy & Complexity Profile ($a=20.3, b=15.7, c=3.1$)")
    axes[1].set_ylabel("Measured Value")
    axes[1].grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "entropy_complexity.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 5. Sensitivity & Autocorrelation
    # ------------------------------------------------------------------
    log("\n[5] Perturbation Sensitivity (10^-14) & Autocorrelation")
    perturb_cases = [
        ("$\\Delta x_0 = 10^{-14}$", (x0 + 1e-14, y0), p_def),
        ("$\\Delta y_0 = 10^{-14}$", (x0, y0 + 1e-14), p_def),
        ("$\\Delta a = 10^{-14}$", (x0, y0), (p_def[0] + 1e-14, p_def[1], p_def[2])),
        ("$\\Delta b = 10^{-14}$", (x0, y0), (p_def[0], p_def[1] + 1e-14, p_def[2])),
        ("$\\Delta c = 10^{-14}$", (x0, y0), (p_def[0], p_def[1], p_def[2] + 1e-14)),
    ]
    bx, _ = generate_orbit(40, x0, y0, p_def, burn=0)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=180)
    for lbl, (px, py), prm in perturb_cases:
        ax_tr, _ = generate_orbit(40, px, py, prm, burn=0)
        diff = np.maximum(np.abs(bx - ax_tr), 1e-16)
        axes[0].semilogy(np.arange(1, 41), diff, marker="o", markersize=2.5, linewidth=1.2, label=lbl)
        sat = int(np.argmax(diff >= 0.1)) + 1 if np.any(diff >= 0.1) else -1
        # NPCR/UACI of 10,000-byte keystreams after 1000 burn-in
        s1, _ = generate_orbit(10000, x0, y0, p_def, burn=1000)
        s2, _ = generate_orbit(10000, px, py, prm, burn=1000)
        k1 = ((s1 * (2 ** 32)).astype(np.uint64) % 256).astype(np.uint8)
        k2 = ((s2 * (2 ** 32)).astype(np.uint64) % 256).astype(np.uint8)
        npcr, uaci = chaos_tests.npcr_uaci(k1, k2)
        bdiff = float(np.mean(np.unpackbits(k1 ^ k2)) * 100.0)
        log(f"  {lbl:28s}: iter_to_0.1={sat:2d}, NPCR={npcr:.2f}%, UACI={uaci:.2f}%, BitDiff={bdiff:.2f}%")

    axes[0].set_title("Trajectory Sensitivity ($10^{-14}$ Perturbation)")
    axes[0].set_xlabel("Iteration $n$")
    axes[0].set_ylabel("$|x_n - x'_n|$ (log scale)")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(True, alpha=0.25)

    lags = np.arange(1, 21)
    ac_x = [float(np.corrcoef(xs_50k[:-k], xs_50k[k:])[0, 1]) for k in lags]
    ac_y = [float(np.corrcoef(ys_50k[:-k], ys_50k[k:])[0, 1]) for k in lags]
    cc_xy = float(np.corrcoef(xs_50k, ys_50k)[0, 1])
    conf = 1.96 / math.sqrt(len(xs_50k))
    axes[1].stem(lags - 0.15, ac_x, linefmt="C0-", markerfmt="C0o", basefmt=" ", label="$x_n$")
    axes[1].stem(lags + 0.15, ac_y, linefmt="C2-", markerfmt="C2s", basefmt=" ", label="$y_n$")
    axes[1].axhline(conf, color="red", linestyle="--", linewidth=0.9, label="$\\pm 1.96/\\sqrt{N}$ (95% CI)")
    axes[1].axhline(-conf, color="red", linestyle="--", linewidth=0.9)
    axes[1].set_title(f"Autocorrelation Lags 1–20 ($\\rho(x,y)={cc_xy:+.4f}$)")
    axes[1].set_xlabel("Lag $k$")
    axes[1].set_ylabel("Correlation")
    axes[1].set_ylim(-0.02, 0.02)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "sensitivity_and_autocorrelation.png", dpi=180)
    plt.close(fig)
    log(f"  Max |AC(x)| lags 1..20: {max(abs(v) for v in ac_x):.5f}; Max |AC(y)|: {max(abs(v) for v in ac_y):.5f}; Cross-corr(x,y): {cc_xy:.5f}")

    # ------------------------------------------------------------------
    # 6. NIST SP 800-22 Statistical Randomness Tests (1,000,000 bits)
    # ------------------------------------------------------------------
    log("\n[6] NIST SP 800-22 Statistical Randomness Tests (1,000,000 bits, 5 streams)")
    # Stream 1 uses chaos_tests.keystream() directly for exact consistency
    t0 = time.perf_counter()
    ks_default = chaos_tests.keystream(125000, p=p_def, x0=x0, y0=y0)
    dt_ks = time.perf_counter() - t0
    log(f"  Generated 125,000 bytes (1,000,000 bits) via chaos_tests.keystream in {dt_ks:.3f} s ({125000 / dt_ks:,.0f} states/s)")

    stream_configs = [
        ("Canonical (20.3, 15.7, 3.1)", x0, y0, p_def, ks_default),
        ("Stream 2 (25.1, 18.4, 4.2)", 0.1415, 0.7182, (25.1, 18.4, 4.2), None),
        ("Stream 3 (33.7, 22.9, 5.5)", 0.6180, 0.4142, (33.7, 22.9, 5.5), None),
        ("Stream 4 (41.2, 29.8, 3.9)", 0.7320, 0.2360, (41.2, 29.8, 3.9), None),
        ("Stream 5 (17.6, 35.3, 6.1)", 0.5772, 0.6931, (17.6, 35.3, 6.1), None),
    ]

    all_nist: list[dict[str, float | None]] = []
    for label, sx0, sy0, sprm, pre_ks in stream_configs:
        ks = pre_ks if pre_ks is not None else chaos_tests.keystream(125000, p=sprm, x0=sx0, y0=sy0)
        bits = np.unpackbits(ks)
        res = run_all_nist(bits)
        all_nist.append(res)
        fails = [k for k, v in res.items() if v is not None and v < 0.01]
        log(f"  {label:30s}: fails={fails}")

    log("\n  Canonical Stream (20.3, 15.7, 3.1) Detailed NIST p-values (alpha = 0.01):")
    canon_res = all_nist[0]
    plot_names, plot_pvals = [], []
    for k in canon_res.keys():
        vals = [r[k] for r in all_nist if r[k] is not None]
        passes = sum(1 for v in vals if v >= 0.01)
        mean_p = float(np.mean(vals)) if vals else float("nan")
        cp = canon_res[k]
        status = "N/A" if cp is None else ("PASS" if cp >= 0.01 else "FAIL")
        cp_str = f"{cp:.6f}" if cp is not None else "None    "
        log(f"    {k:30s} | canon_p={cp_str} [{status}] | 5-stream pass={passes}/{len(vals)} | mean_p={mean_p:.4f}")
        if cp is not None:
            plot_names.append(k)
            plot_pvals.append(cp)

    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=180)
    y_pos = np.arange(len(plot_names))
    bar_colors = ["#2f855a" if p >= 0.01 else "#c53030" for p in plot_pvals]
    bars = ax.barh(y_pos, plot_pvals, color=bar_colors, alpha=0.88)
    ax.axvline(0.01, color="#c53030", linestyle="--", linewidth=1.3, label="$\\alpha = 0.01$ Pass Threshold")
    for bar, pv in zip(bars, plot_pvals):
        ax.text(pv + 0.012, bar.get_y() + bar.get_height() / 2.0, f"{pv:.4f}", va="center", fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("$p$-value")
    ax.set_title("NIST SP 800-22 Statistical Randomness Test Results ($10^6$ bits, CSQM Default Key)")
    ax.legend(fontsize=8.5)
    ax.grid(True, axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "nist_randomness_results.png", dpi=180)
    plt.close(fig)

    report_path = OUT_DIR / "csqm_test_report.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    log(f"\nSaved diagrams & report to: {OUT_DIR}")


if __name__ == "__main__":
    main()
