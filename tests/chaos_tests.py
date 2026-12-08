"""Test suite for the CSQM map. Run:  python chaos_tests.py
Needs: numpy, matplotlib, scipy"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2

# ---------------- the map ----------------
def step(x, y, a, b, c):
    xn = (b*x*(1-x) + a*np.sin(np.pi*y)   + c*y) % 1.0
    yn = (b*y*(1-y) + a*np.sin(2*np.pi*x) + c*x) % 1.0
    return xn, yn

def orbit(n, x0=0.3141, y0=0.2718, p=(20.3, 15.7, 3.1), burn=1000):
    a, b, c = p; x, y = x0, y0
    out = np.empty((n, 2))
    for i in range(n + burn):
        x, y = step(x, y, a, b, c)
        if i >= burn: out[i-burn] = (x, y)
    return out

# ---------------- 1. Lyapunov spectrum ----------------
def lyapunov(p, N=5000, x0=0.3141, y0=0.2718):
    a, b, c = p; x, y = x0, y0
    Q = np.eye(2); s = np.zeros(2)
    for i in range(N + 500):
        J = np.array([[b*(1-2*x), a*np.pi*np.cos(np.pi*y)+c],
                      [2*a*np.pi*np.cos(2*np.pi*x)+c, b*(1-2*y)]])
        Q, R = np.linalg.qr(J @ Q)
        if i >= 500: s += np.log(np.abs(np.diag(R)))
        x, y = step(x, y, a, b, c)
    return s / N

def lyapunov_heatmap(fix_c=3.1, grid=np.linspace(5, 100, 25)):
    Z = np.array([[lyapunov((a, b, fix_c), 1500).min() for a in grid] for b in grid])
    plt.figure(); plt.imshow(Z, origin="lower", extent=[grid[0], grid[-1]]*2, aspect="auto")
    plt.colorbar(label="smaller Lyapunov exponent"); plt.xlabel("a"); plt.ylabel("b")
    plt.title("Both exponents > 0  => hyperchaos"); plt.savefig("lyap_heatmap.png", dpi=200)

# ---------------- 2. Bifurcation diagram ----------------
def bifurcation(param="a", rng=np.linspace(1, 100, 600), base=(20.3, 15.7, 3.1)):
    idx = {"a": 0, "b": 1, "c": 2}[param]
    X, V = [], []
    for v in rng:
        p = list(base); p[idx] = v
        o = orbit(150, p=p, burn=300)
        X.extend(o[:, 0]); V.extend([v]*len(o))
    plt.figure(); plt.plot(V, X, ",k", alpha=.5)
    plt.xlabel(param); plt.ylabel("x"); plt.savefig(f"bifurcation_{param}.png", dpi=200)

# ---------------- 3. Phase portrait ----------------
def phase_portrait():
    o = orbit(50000)
    plt.figure(figsize=(5, 5)); plt.plot(o[:, 0], o[:, 1], ",k")
    plt.xlabel("x"); plt.ylabel("y"); plt.savefig("phase_portrait.png", dpi=200)

# ---------------- 4. Sensitivity ----------------
def sensitivity(delta=1e-14, n=60, p=(20.3, 15.7, 3.1)):
    a, b, c = p; x, y = .3141, .2718; x2, y2 = x+delta, y
    d = []
    for _ in range(n):
        x, y = step(x, y, a, b, c); x2, y2 = step(x2, y2, a, b, c)
        d.append(np.hypot(x-x2, y-y2))
    plt.figure(); plt.semilogy(np.maximum(d, 1e-17)); plt.xlabel("iteration")
    plt.ylabel("|difference|"); plt.savefig("sensitivity.png", dpi=200)
    # also: parameter sensitivity -> change a by 1e-14 the same way

# ---------------- 5. 0-1 test (Gottwald-Melbourne), K ~ 1 => chaos ----------------
def zero_one_test(s, ntrials=50, seed=0):
    s = np.asarray(s, float); N = len(s); rng = np.random.default_rng(seed)
    Ks = []; j = np.arange(1, N+1); nmax = N // 10
    for _ in range(ntrials):
        c = rng.uniform(np.pi/5, 4*np.pi/5)
        p = np.cumsum(s*np.cos(j*c)); q = np.cumsum(s*np.sin(j*c))
        M = np.empty(nmax)
        for n in range(1, nmax+1):
            M[n-1] = np.mean((p[n:]-p[:-n])**2 + (q[n:]-q[:-n])**2)
        n = np.arange(1, nmax+1)
        D = M - np.mean(s)**2 * (1-np.cos(n*c))/(1-np.cos(c))
        Ks.append(np.corrcoef(n, D)[0, 1])
    return np.median(Ks)

# ---------------- 6. Entropies ----------------
def permutation_entropy(s, m=5, tau=1):
    s = np.asarray(s); n = len(s) - (m-1)*tau
    idx = np.array([s[i*tau:i*tau+n] for i in range(m)]).T
    perms = np.argsort(idx, axis=1)
    _, counts = np.unique(perms, axis=0, return_counts=True)
    pr = counts / counts.sum()
    return -(pr*np.log(pr)).sum() / np.log(np.math.factorial(m)) if hasattr(np, "math") \
        else -(pr*np.log(pr)).sum() / np.log(float(np.prod(range(1, m+1))))

def sample_entropy(s, m=2, r_factor=0.2):
    s = np.asarray(s, float); r = r_factor*np.std(s); N = len(s)
    def count(mm):
        X = np.array([s[i:N-m+i] for i in range(mm)]).T   # same number of templates for m, m+1
        cnt = 0
        for i in range(len(X)-1):
            cnt += np.sum(np.max(np.abs(X[i+1:]-X[i]), axis=1) <= r)
        return cnt
    B, A = count(m), count(m+1)
    return -np.log(A/B)

# ---------------- 7. Keystream + NIST export ----------------
def keystream(n, p=(20.3, 15.7, 3.1), x0=.3141, y0=.2718):
    o = orbit(n, x0, y0, p)
    return ((o[:, 0]*2**32).astype(np.uint64) % 256).astype(np.uint8)

def export_for_nist(nbits=10**7, fname="keystream.bin"):
    ks = keystream(nbits//8 + 1)
    ks.tofile(fname)   # then: ./assess 1000000  ->  choose [0] input file keystream.bin, binary format

# ---------------- 8. Image-quality metrics ----------------
def entropy(img):
    h = np.bincount(img.ravel(), minlength=256)/img.size
    h = h[h > 0]; return -(h*np.log2(h)).sum()

def chi_square(img, alpha=0.05):
    h = np.bincount(img.ravel(), minlength=256); e = img.size/256
    stat = ((h-e)**2/e).sum(); crit = chi2.ppf(1-alpha, 255)
    return stat, crit, stat < crit        # pass if stat < 293.25

def adjacent_corr(img, n=5000, seed=0):
    rng = np.random.default_rng(seed); H, W = img.shape; r = {}
    for name, (dy, dx) in {"horizontal": (0, 1), "vertical": (1, 0), "diagonal": (1, 1)}.items():
        ys = rng.integers(0, H-dy, n); xs = rng.integers(0, W-dx, n)
        a = img[ys, xs].astype(float); b = img[ys+dy, xs+dx].astype(float)
        r[name] = np.corrcoef(a, b)[0, 1]
    return r

def npcr_uaci(c1, c2):
    npcr = np.mean(c1 != c2)*100
    uaci = np.mean(np.abs(c1.astype(float)-c2.astype(float))/255)*100
    return npcr, uaci   # ideal ~99.61 and ~33.46

# ---------------- 9. Demo cipher (replace with YOUR ROI scheme) ----------------
def demo_encrypt(img, key=(20.3, 15.7, 3.1, .3141, .2718), roi=None):
    a, b, c, x0, y0 = key; out = img.copy()
    mask = np.ones(img.shape, bool) if roi is None else roi
    px = img[mask]; n = px.size
    o = orbit(n, x0, y0, (a, b, c))
    perm = np.argsort(o[:, 0]); ks = ((o[:, 1]*2**32).astype(np.uint64) % 256).astype(np.uint8)
    p = px[perm]; cip = np.empty_like(p); prev = np.uint8(0)
    for i in range(n):                               # diffusion chained => plaintext sensitivity
        cip[i] = p[i] ^ ks[i] ^ prev; prev = cip[i]
    out[mask] = cip; return out

if __name__ == "__main__":
    p = (20.3, 15.7, 3.1)
    print("Lyapunov:", lyapunov(p))
    s = orbit(5000)[:, 0]
    print("0-1 test K:", zero_one_test(s, 20))
    print("PermEn (m=5):", permutation_entropy(s))
    print("SampEn:", sample_entropy(s[:1500]))
    phase_portrait(); sensitivity(); bifurcation("a"); lyapunov_heatmap()
    export_for_nist(10**6)
    # synthetic "medical image" with a square ROI so the demo runs without files
    yy, xx = np.mgrid[0:256, 0:256]
    img = (127+100*np.sin(xx/20)*np.cos(yy/30)).astype(np.uint8)
    roi = np.zeros_like(img, bool); roi[80:180, 80:180] = True
    cip = demo_encrypt(img, roi=roi)
    print("Entropy ROI plain/cipher:", entropy(img[roi]), entropy(cip[roi]))
    print("Chi-square (ROI cipher):", chi_square(cip[roi]))
    print("Corr plain:", adjacent_corr(img)); print("Corr cipher:", adjacent_corr(cip))
    img2 = img.copy(); img2[100, 100] ^= 1                    # 1-pixel change in ROI
    print("NPCR/UACI:", npcr_uaci(cip[roi], demo_encrypt(img2, roi=roi)[roi]))
    k2 = (20.3+1e-14, 15.7, 3.1, .3141, .2718)                # key sensitivity
    print("Key-sens NPCR/UACI:", npcr_uaci(cip[roi], demo_encrypt(img, k2, roi)[roi]))
    print("Outside ROI unchanged:", np.array_equal(cip[~roi], img[~roi]))