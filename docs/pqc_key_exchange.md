# Post-Quantum Key Exchange (`pqc`) — ML-KEM (FIPS 203)

This document specifies the post-quantum key-establishment module (`pqc/`) for **Selective Medical Image Cryptography Using Chaos and Reversible Cellular Automata**. It establishes a fresh session secret between a medical sender (e.g., hospital PACS node) and a recipient (e.g., radiologist) using **ML-KEM (NIST FIPS 203)** and deterministically derives all symmetric subkeys, authentication keys, and validated **2D CSQM** chaotic map parameters.

---

## 1. End-to-End Key Exchange Flow

```text
Recipient (Radiologist)                       Sender (Hospital Workstation)
-----------------------                       -----------------------------
1. keygen(ML-KEM-768)
   -> (PublicKey ek, PrivateKey dk)
   --- publish/verify ek fingerprint ----------->
                                              2. establish_session(ek):
                                                 - ML-KEM.Encaps(ek) -> (ss, ct)
                                                 - random 16 B salt (OS CSPRNG)
                                                 - HKDF-SHA256(ss, salt, param_id || H(ct))
                                                   -> DerivedKeys (perm, diffuse, ca,
                                                                   mac, stego_order, csqm_seed)
                                                 - derive_csqm_key(csqm_seed) [rejection sampled]
                                                   -> CsqmKey(a, b, c, x0, y0, transient=1000)
                                                 - build & HMAC-SHA256-sign KeyExchangeHeader
   <-- transmit image + header_bytes ------------
       (embedded in border LSBs or sidecar ct)

3. recover_session(dk, header_bytes, sidecar_ct=None):
   - KeyExchangeHeader.parse() [validates framing before secrets]
   - resolve embedded or sidecar ct (checks SHA-256(ct) if out-of-band)
   - ML-KEM.Decaps(dk, ct) -> ss  [FIPS 203 implicit rejection on bad ct]
   - HKDF-SHA256(ss, salt, param_id || H(ct)) -> DerivedKeys
   - verify_mac(keys.mac) via constant-time compare -> raises HeaderAuthError on mismatch
   - derive_csqm_key(csqm_seed) -> identical CsqmKey -> ready for decryption
```

---

## 2. Why ML-KEM (FIPS 203)

- **Quantum resistance:** Classical public-key key exchange (RSA, ECDH) is broken in polynomial time by Shor's algorithm on a fault-tolerant quantum computer. ML-KEM rests on the **Module Learning With Errors (M-LWE)** lattice problem, standardized by NIST in **FIPS 203** (August 2024).
- **Compact & fast:** Key encapsulation/decapsulation takes only ~`2–7 ms` even in pure Python, and ciphertext sizes (`768–1,568 B`) fit tightly alongside compressed ROI polygons inside a medical image border or small sidecar.
- **Implicit rejection:** Per FIPS 203, decapsulating a modified ciphertext returns a pseudorandom fallback secret (`J(z || ct)`) without raising. Our authenticated header MAC (`HMAC-SHA256` with `keys.mac`) catches any tampered ciphertext, header field, or mismatched private key and raises `HeaderAuthError` before keys are ever returned.

### Parameter Sets, Sizes, and Measured Benchmarks

Default parameter set: **`ML-KEM-768`**.
Measured with `python -m pqc bench --iters 20 --warmup 2 --out eval_results/pqc_bench.csv` (`kyber-py==1.2.0`, Python `3.12.10` on Windows):

| Parameter Set | `param_id` | NIST Security Level | `ek` (B) | `dk` (B) | `ct` (B) | `ss` (B) | Header (Embedded / Sidecar) | KeyGen (ms) | Encaps (ms) | Decaps (ms) | KDF + CSQM (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ML-KEM-512` | `1` | Level 1 (~AES-128) | 800 | 1,632 | 768 | 32 | 825 B / 89 B | 1.78 ± 0.05 | 2.51 ± 0.07 | 3.59 ± 0.08 | 8.03 ± 0.37 |
| **`ML-KEM-768`** *(default)* | **`2`** | **Level 3 (~AES-192)** | **1,184** | **2,400** | **1,088** | **32** | **1,145 B / 89 B** | **3.05 ± 0.06** | **3.95 ± 0.12** | **5.33 ± 0.14** | **8.06 ± 0.12** |
| `ML-KEM-1024` | `3` | Level 5 (~AES-256) | 1,568 | 3,168 | 1,568 | 32 | 1,625 B / 89 B | 4.56 ± 0.12 | 5.59 ± 0.05 | 7.30 ± 0.08 | 8.05 ± 0.07 |

*(Optional native backend `LibOqsBackend` using `liboqs-python` is supported when `oqs` and its native DLL/shared library are available.)*

---

## 3. Binary Header Format (`pqc/header.py`)

Big-endian, self-framing wire layout (`57 B` fixed overhead + payload):

```text
+------------+---------+--------------+-------+----------+-------------+------------------+----------------+
| magic (4B) | ver (1B)| param_id (1B)| flags | salt(16B)| pay_len(2B) | payload (N B)    | header_mac(32B)|
|   "LCPQ"   |    1    |   1 / 2 / 3  | 0 / 1 |  CSPRNG  | ct or 32    | ct or SHA256(ct) |  HMAC-SHA256   |
+------------+---------+--------------+-------+----------+-------------+------------------+----------------+
```

- `flags & 0x01 == 0`: `payload` is the embedded ML-KEM ciphertext `ct` (`768 / 1088 / 1568 B`).
- `flags & 0x01 == 1` *(out-of-band / sidecar `ct`)*: `payload` is `SHA-256(ct)` (`32 B`), shrinking the embedded header to **`89 B`** for all parameter sets. At recovery, `resolve_ciphertext(sidecar_ct)` checks `SHA-256(sidecar_ct) == payload` in constant time.
- `header_mac`: `HMAC-SHA256(keys.mac, body_bytes)` verified via `hmac.compare_digest` -> raises `HeaderAuthError` on any mismatch.

---

## 4. HKDF-SHA256 Key Schedule (`pqc/kdf.py`)

All 32-byte subkeys are derived independently using `cryptography`'s `HKDF(SHA256, length=32, salt=salt_16B, info=label + b"\x00" + transcript_ctx)` where `transcript_ctx = param_id(1B) || SHA-256(ct)(32B)`:

| Subkey Field | Domain Separation `info` Label | Purpose |
| :--- | :--- | :--- |
| `keys.perm` | `lattice-crypto/v1/csqm-perm` | CSQM permutation key material |
| `keys.diffuse` | `lattice-crypto/v1/csqm-diffuse` | Diffusion chaining / XOR masking subkey |
| `keys.ca` | `lattice-crypto/v1/ca` | Reversible Cellular Automata (RCA) rule / state key |
| `keys.mac` | `lattice-crypto/v1/mac` | Header `HMAC-SHA256` authentication key |
| `keys.stego_order` | `lattice-crypto/v1/stego-order` | Key-dependent LSB pixel permutation seed |
| `keys.csqm_seed` | `lattice-crypto/v1/csqm-seed` | Input seed for CSQM `(a, b, c, x0, y0)` rejection sampling |

---

## 5. CSQM Parameter Mapping (`pqc/csqm_key.py`)

The 2D Coupled Sine-Quadratic Map (`tests/chaos_tests.py`) evolves by:

```text
x_{n+1} = (b * x_n * (1 - x_n) + a * sin(pi * y_n)     + c * y_n) mod 1
y_{n+1} = (b * y_n * (1 - y_n) + a * sin(2 * pi * x_n) + c * x_n) mod 1
```

### Validated Hyperchaotic Range
Evaluated using `scripts/study_csqm_range.py` (`tests/chaos_tests.py::lyapunov`, QR decomposition):
- Coarse 3D sweep across `a ∈ [10.0, 50.0]`, `b ∈ [8.0, 40.0]`, `c ∈ [1.0, 15.0]` (**`294` grid points**, `N = 1,200`) + `30` random initial-condition samples `(x0, y0) ∈ [0.01, 0.99]^2`:
  - **294 / 294 points strictly hyperchaotic** (`LE1 ∈ [3.2216, 4.8868]`, `LE2 ∈ [2.6934, 4.6342]`; random IC `min(LE2) = 2.9501`).
  - Canonical `(20.3, 15.7, 3.1)` sits well inside this validated region.

### Deterministic Rejection Sampling
1. Expand `40` bytes per attempt `i = 0..63` via HKDF-SHA256 with `info = b"lattice-crypto/v1/csqm-cand\x00" + pack(">BI", param_id, i) + ct_sha256`.
2. Split into 5 `uint64` chunks, shift `>> 11` to 53-bit uniform integers `[0, 2^53)`, and map linearly to `a ∈ [10, 50]`, `b ∈ [8, 40]`, `c ∈ [1, 15]`, `x0 ∈ [0.01, 0.99]`, `y0 ∈ [0.01, 0.99]`.
3. Run fast QR Lyapunov check (`n_iter=200, n_burn=80`) requiring `LE1 >= 1.5` and `LE2 >= 1.0`. If violated, increment `i` and retry deterministically; raise `ChaosKeyDerivationError` if `max_attempts` (`64`) is exceeded.
4. Discard `transient = 1000` initial iterations when streaming (`generate_csqm_keystream`).

---

## 6. Border Steganography Capacity Budget (`512x512`, `border_px=8`)

Outer border pixel count: `512*512 - 496*496 = 16,128` pixels -> **`2,016 B` @ 1 LSB/px** (`4,032 B` @ `2 LSB/px`).
Assuming typical `per_component` zlib-compressed ROI polygon payload `250 B` + SHA-256 image hash `32 B` (`282 B`):

| Param | Mode | Header (B) | Poly + Hash (B) | Total (B) | `1-LSB` Headroom | Fits `1 LSB` / `2 LSB` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ML-KEM-512` | `embedded_ct` | 825 | 282 | 1,107 | +909 B | YES / YES |
| `ML-KEM-768` | `embedded_ct` | 1,145 | 282 | 1,427 | **+589 B** | **YES / YES** |
| `ML-KEM-1024` | `embedded_ct` | 1,625 | 282 | 1,907 | **+109 B** *(tight)* | YES / YES |
| Any (`512/768/1024`) | `out_of_band_ct` | **89** | 282 | **371** | **+1,645 B** | **YES / YES** |

For `ML-KEM-1024` when multi-lobe polygon payloads exceed ~`359 B`, use `embed_ct=False` (out-of-band `.ct` sidecar) or `bits_per_px=2` in the border stego layer.

---

## 7. Threat Model & Known Limitations

1. **Unauthenticated Sender (KEM-only):** ML-KEM guarantees confidentiality against passive adversaries and quantum computers (with respect to the holder of `ek`), but **does not authenticate the sender**. An active MitM could substitute `ek` unless the recipient's `short_fingerprint` (`SHA-256(ek)`) is verified out-of-band, or sender **ML-DSA (FIPS 204)** signatures are added in future work.
2. **Symmetric Cipher Scope:** The post-quantum security proof covers **ML-KEM key establishment and HKDF subkey derivation**. The CSQM + RCA image cipher is an experimental chaotic design, not a standardized reduction-backed primitive. For production confidentiality, derive an additional 32-byte `aes-256-gcm` key from `ss` to wrap an authenticated AEAD envelope around the ROI or RCA ciphertext.
3. **Pure-Python Reference Timing (`kyber-py`):** `kyber-py` is a pure-Python implementation and is **not constant-time** (vulnerable to timing side channels in adversarial multi-tenant setups). Use `LibOqsBackend` (`liboqs`) or a hardened native FIPS 203 implementation outside academic prototyping.
4. **Cross-Platform Floating-Point Determinism:** `generate_csqm_keystream` and `tests/chaos_tests.py::keystream` rely on IEEE-754 double-precision `math.sin` / FMA execution. While verified bit-identical across repeated calls on the same platform/build, different CPU architectures, OS `libm`, or NumPy SIMD code paths can diverge by 1 ULP inside `sin(pi*y)` and amplify exponentially across chaotic iterations (`LE1 ~ 4.0`). **Recommended future mitigation for the encryption/decryption modules:** quantize `(x, y)` after every iteration to fixed-point integers (e.g., Q0.52 / `int64` CORDIC or integer-indexed sine lookup table) instead of hardware `libm sin`.
5. **Memory Zeroization & Windows Keyfile ACLs:** Python immutable `bytes` objects cannot be reliably scrubbed from RAM. On POSIX, `.pqkey` files are saved with `0600` permissions; on Windows NTFS, `os.chmod` does not enforce ACL isolation, so use passphrase encryption (`--passphrase`, scrypt + AES-256-GCM) and user-restricted directories.

---

## 8. Python Integration & CLI Reference

### Encryption Module Contract (`pqc`)
```python
from roi import RoiConfig, roi_mask_with_polygons, serialize_polygons
from pqc import establish_session, recover_session, fits_in_border

# Sender
session = establish_session(recipient_pub_key, param="ML-KEM-768", embed_ct=True)
mask, polys = roi_mask_with_polygons(img, RoiConfig(organ="lungs"))
# session.keys.{perm, diffuse, ca, mac, stego_order}, session.csqm.{a,b,c,x0,y0,transient}
# embed `session.header_bytes` (+ compressed `polys` + image SHA-256) in border frame

# Receiver
recovered = recover_session(recipient_priv_key, header_bytes, sidecar_ct=session.sidecar_ct)
assert recovered.keys == session.keys and recovered.csqm == session.csqm
```

### CLI Examples
```bash
python -m pqc keygen --param ML-KEM-768 --out-dir keys/
python -m pqc encapsulate --pub keys/recipient.pqpub --out header.bin
python -m pqc decapsulate --priv keys/recipient.pqkey --header header.bin
python -m pqc info --header header.bin --budget
python -m pqc bench --iters 20 --out eval_results/pqc_bench.csv
```
