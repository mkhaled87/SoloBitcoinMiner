# ⛏️ SoloBitcoinMiner — Architecture & Design Notes

A portable, zero-compile-dependency **OpenCL GPU + Hybrid CPU Bitcoin Solo Miner** written in Python + OpenCL 1.2, carrying forward the high-throughput GPU/TUI architecture pioneered in `DormantBitcoinHunter`.

---

## 1. Why Build This? (Perspective & Goals)

* **Educational & Lottery Solo Mining:** Modern SHA-256 ASICs (200–400 TH/s) dominate industrial mining, so GPU mining is not economically profitable against electricity. However, as an educational project and hardware lottery miner, a GPU hitting **~1–3 GH/s** has roughly **$3.7 \times 10^{20}\times$ better odds** of finding a valid Bitcoin block in a year (~1 in 7.6M at 2 GH/s vs. ~800 EH/s network) than brute-forcing a dormant private key — and produces **real, verifiable Proof-of-Work shares** with live best-difficulty tracking!
* **Core Design Goals:**
  1. **Zero compile friction:** Drive OpenCL 1.2 directly via Python's built-in `ctypes` (no `pyopencl` C++ build failures). Works out-of-the-box on **Apple Silicon (macOS)**, **NVIDIA/AMD/Intel (Linux & Windows)**, and **NVIDIA Jetson Orin (PoCL/CUDA)**.
  2. **Graceful CPU fallback & Hybrid mode:** Runs on CPU-only machines (e.g., Raspberry Pi, VPS) and supports `--gpu`, `--cpu`, and `--hybrid` modes.
  3. **Real Bitcoin Network Integration:** Connect directly to solo-mining **Stratum v1** servers (e.g., `solo.ckpool.org:3333`) or a local **Bitcoin Core node** via `getblocktemplate` RPC.
  4. **Rich Sticky Terminal Dashboard (TUI):** Live hashrate (MH/s or GH/s), GPU/CPU utilization, block height, network difficulty, **Best Share Difficulty** ever hit, accepted/rejected shares, and graceful `q` / `Ctrl+C` shutdown.

---

## 2. What Transfers from `DormantBitcoinHunter` (and What Changes)

| Component | `DormantBitcoinHunter` | `SoloBitcoinMiner` |
| :--- | :--- | :--- |
| **Core Crypto** | `secp256k1` EC math + `SHA-256` + `RIPEMD-160` | **Pure Double `SHA-256`** (`SHA256(SHA256(Header_80B)) < Target`) |
| **EC Tricks (GLV-6x, $P+G$, Montgomery Inv)** | Essential for key derivation | **Not applicable** (no elliptic curves in PoW) |
| **OpenCL `ctypes` Loader** | `gpu_opencl.py` (macOS/Linux/Win) | **Directly reusable** (`OpenCL.framework` / `libOpenCL.so.1` / `OpenCL.dll`) |
| **Zero-Sync Batch GPU Loop** | ~200 ms batches, 4-byte `hit_count` readback | **Directly reusable** — upload 32-byte midstate + 12-byte tail once per job; GPU sweeps nonces in ~150–250 ms batches; read back only 4 bytes (`found_count`) |
| **Register-Only SHA-256 Kernel** | Single/dual block SHA-256 in registers | **Directly reusable & massively faster** with midstate + partial round precomputation + early exit |
| **ANSI TUI & Signal Handling** | Sticky dashboard, `psutil`, `q`/`Ctrl+C` clean exit | **Directly reusable**, adapted for mining metrics |

---

## 3. High-Performance Mining Kernel Optimizations (`sha256_miner.cl`)

An 80-byte Bitcoin block header consists of:
* **Bytes 0–63 (Chunk 1):** `version (4B) || prev_block_hash (32B) || merkle_root[0:28] (28B)`
* **Bytes 64–79 (Chunk 2):** `merkle_root[28:32] (4B) || timestamp (4B) || nBits (4B) || nonce (4B)`

### Five Mining-Specific SHA-256 Speedups
1. **CPU-Computed Midstate (Eliminates 50% of First SHA-256):**
   * Chunk 1 (bytes 0–63) **never changes** while rolling the 32-bit `nonce`.
   * Compute `midstate[8]` (`sha256_transform(IV, chunk1)`) **once on the CPU** when a new job/extraNonce arrives and pass it as kernel scalar/constant args.
   * Each GPU thread skips Chunk 1 completely!

2. **Precomputed First 3 Rounds of Chunk 2 (`W[0..2]` Constant):**
   * In Chunk 2, words `W[0]` (last 4 bytes of merkle root), `W[1]` (`timestamp`), and `W[2]` (`nBits`) are identical for every nonce in the job, and `W[4] = 0x80000000`, `W[5..14] = 0`, `W[15] = 640` (80 × 8 bits).
   * Only **`W[3]` (`nonce`)** varies per thread!
   * Rounds `0, 1, 2` of Chunk 2 (and partial message schedule terms independent of `W[3]`) can be precomputed **once on the CPU** and passed to the kernel — cutting Chunk 2 from 64 rounds down to **61 rounds**!

3. **Early-Exit / Partial Second SHA-256 (Rounds 61–63 Skipped on Misses):**
   * Bitcoin checks if the double-SHA256 hash (interpreted as a 256-bit little-endian integer) is below the share/block target.
   * Since valid pool shares/blocks always require at least 32 leading zero bits (i.e., `BSWAP32(H2[7]) == 0` or `<= target_hi`), the final 3 rounds of the 2nd SHA-256 only update `a, b, c, d` while `h` (`H2[7]`) is already determined at round 61 (`e_60 + IV[7] == 0` check!).
   * Rejecting non-matches right after round 61 saves ~5% across billions of hashes; only the rare candidate with `H2[7] == 0` completes the remaining check and records its winning `nonce` via `atomic_inc`.

4. **Multi-Nonce Per Work-Item & Vectorization (`uint4` / `uint2`):**
   * Each GPU thread processes e.g. `NONCES_PER_THREAD = 64` or `256` consecutive nonces (or 4-way SIMD `uint4` lanes on GPUs where SIMD ALU packing helps) per launch, amortizing kernel launch overhead.
   * Full 32-bit nonce space ($2^{32} \approx 4.29 \times 10^9$ nonces) takes only ~1.5–4 seconds at 1–3 GH/s, after which the host increments `extraNonce2` (or rolls `nTime` / BIP320 `version` bits!) and refreshes the midstate.

5. **Best-Difficulty Tracking (Zero-Cost Fun Metric):**
   * In addition to checking the pool share target, optionally track the **lowest `H2[7]` / leading zero count** per batch so the TUI can show the user's live **Best Difficulty Hit** (e.g., `Best Diff: 14.2K` or `1.8M`) even between accepted shares!

---

## 4. Networking & Mining Protocols

### Mode A: Stratum v1 Solo Pool (Easiest — Zero Disk Space Required)
* Connects over raw TCP JSON-RPC (`socket`) to solo pools like:
  * **CKPool Solo:** `solo.ckpool.org:3333` (user = `<your_btc_address>.<worker_name>`, pass = `x`)
  * **Public Pool / Self-Hosted Umbrel / Start9 Public Pool:** `<local_ip>:3333`
* **Protocol flow:**
  1. `mining.subscribe` → receives `extranonce1` and `extranonce2_size`.
  2. `mining.authorize` → authenticates payout BTC address.
  3. `mining.set_difficulty` → receives share target difficulty (e.g., `1000` or `10000`).
  4. `mining.notify` → receives `job_id`, `prevhash`, `coinb1`, `coinb2`, `merkle_branch`, `version`, `nbits`, `ntime`, `clean_jobs`.
     * Immediately interrupts current GPU batch when `clean_jobs == true` (new block found on network!) so zero hashpower is wasted on stale work.
  5. Host builds coinbase tx (`coinb1 + extranonce1 + extranonce2 + coinb2`), computes Merkle root + 80-byte header + SHA-256 midstate, dispatches to GPU/CPU.
  6. On share hit: submits `mining.submit(worker, job_id, extranonce2, ntime, nonce)` and tracks `Accepted` / `Rejected` counts.
  7. *(Optional)* Support **BIP320 Version Rolling** (`mining.configure` with `version-rolling`) so workers can roll version bits in addition to `extraNonce2` without rebuilding the Merkle tree!

### Mode B: Direct Bitcoin Core Node (`getblocktemplate` RPC — True 100% Solo)
* Connects to a local `bitcoind` via HTTP JSON-RPC (`getblocktemplate` with `{"rules": ["segwit"]}`).
* Constructs the coinbase transaction directly paying the user's own Bech32/P2PKH payout address (including BIP34 block height scriptSig and SegWit witness commitment).
* Submits valid blocks directly via `submitblock`.

### Mode C: Offline Benchmark / Regtest / Testnet Mode (`--benchmark`)
* Runs a fixed test block header (e.g., Bitcoin Genesis Block #0 header!) with zero network dependency to:
  1. **Unit-verify** that the GPU kernel finds Satoshi's exact Genesis Block nonce (`2083236893`, `0x7c2bac1d`)!
  2. Benchmark sustained MH/s or GH/s across Apple Silicon, NVIDIA Orin, AMD, Intel, and CPU fallback.

---

## 5. Proposed Project Structure

```text
SoloBitcoinMiner/
├── DESIGN.md              # This architecture & kickoff plan
├── readme.md              # User guide, TUI preview, CLI flags, solo pool setup
├── pyproject.toml         # Project metadata (zero mandatory C extensions)
├── requirements.txt       # Minimal deps: psutil (optional)
├── env.example            # Payout BTC address, pool host/port, GPU/CPU settings
├── mine.py                # CLI entry point, TUI dashboard, graceful shutdown, coordinator
├── stratum.py             # Stratum v1 TCP client (subscribe, notify, submit, reconnect)
├── block_builder.py       # Header assembly, Merkle root, midstate, target/difficulty math
├── gpu_opencl.py          # Zero-dependency ctypes OpenCL 1.2 host driver
├── sha256_miner.cl        # Register-only midstate + early-exit OpenCL mining kernel
├── cpu_miner.py           # Multi-process CPU fallback / hybrid worker (hashlib / C helper)
└── tests/
    └── test_genesis.py    # Verifies GPU + CPU kernels recover Genesis Block nonce 2083236893
```

---

## 6. Suggested TUI Dashboard Layout

```text
╔════════════════════════════════════════════════════════════════════╗
║                       ⛏️  SOLO BITCOIN MINER                        ║
╚════════════════════════════════════════════════════════════════════╝

  Status:  ● MINING (Stratum v1)    Engine: OpenCL GPU + 16 CPU
  Pool:    solo.ckpool.org:3333     Block Height: #928,412
  Payout:  bc1q...9x4k              Controls: [q] or [Ctrl+C] to stop

  ┌─ HARDWARE UTILIZATION ────────────────────────────────────────────┐
  │  GPU Device: Apple M4 Max (40 CUs, 185ms/batch) ● ACTIVE          │
  │  CPU Usage:  [████████████████████████]  96.4% (16 Cores)         │
  │  RAM Usage:  [██████████░░░░░░░░░░░░░░]  41.2% (52.0G / 128.0G)   │
  └───────────────────────────────────────────────────────────────────┘

  ┌─ MINING PERFORMANCE ──────────────────────────────────────────────┐
  │  Hashrate:        2.41 GH/s  (GPU: 2.38 GH/s | CPU: 31.2 MH/s)    │
  │  Total Hashes:    1.45 TH    (Uptime: 00:10:02)                   │
  │  Pool Diff:       10,000     Network Diff: 112.4 T                │
  │  Shares:          12 Accepted / 0 Rejected (100.0%)               │
  │  Best Diff Hit:   148,920    (Session Record)                     │
  └───────────────────────────────────────────────────────────────────┘
```

---

## 7. Recommended Build Order for Next Session

1. **Step 1 — Core Math & Genesis Test Vector (`block_builder.py`):** Implement Bitcoin header serialization, midstate calculation, compact `nBits` → 256-bit target conversion, and difficulty calculation. Verify against **Bitcoin Block #0 (Genesis)** and a recent mainnet block header.
2. **Step 2 — OpenCL Mining Kernel & `ctypes` Driver (`sha256_miner.cl`, `gpu_opencl.py`):** Implement midstate + partial-round + early-exit double-SHA256 kernel. Verify it recovers the exact Genesis Block nonce (`2083236893`) on GPU!
3. **Step 3 — Benchmark & Tune (`--benchmark`):** Tune `(num_threads, nonces_per_thread, uint4 vectorization)` on Apple M4 Max and `mk-orin` (NVIDIA Jetson AGX Orin) to maximize GH/s.
4. **Step 4 — Stratum v1 Client (`stratum.py`):** Add full Stratum v1 networking with auto-reconnect, `clean_jobs` instant preemption, `extraNonce2` rolling, and share submission.
5. **Step 5 — Live TUI & Hybrid Runner (`mine.py`):** Integrate the sticky ANSI dashboard, best-difficulty tracker, CPU fallback/hybrid mode, and graceful `q` / `Ctrl+C` shutdown.
6. **Step 6 — Cross-Machine Test:** Deploy & benchmark on **Apple M4 Max**, **NVIDIA Jetson Orin (`mk-orin`)**, and **Raspberry Pi (`mk-rpi-1`)**!
