# SoloBitcoinMiner

A portable, zero-compile-dependency **OpenCL GPU + Hybrid CPU Bitcoin Solo Miner** written in Python and OpenCL 1.2.

---

## Key Features

- **Zero Compile Friction:** Drives OpenCL 1.2 directly via Python's built-in `ctypes` (`OpenCL.framework` on macOS, `libOpenCL.so.1` on Linux, `OpenCL.dll` on Windows) — no `pyopencl` C++ toolchain required.
- **High-Throughput Double-SHA256 OpenCL Kernel (`sha256_miner.cl`):**
  - CPU-computed Chunk 1 midstate + precomputed Chunk 2 rounds `0..2`, Pass 2 Round 0 constants, and specialized zero-word schedule expansion.
  - 16 explicit scalar/vector registers (`w0..w15`), zero `bswap32` in the hot nonce loop, and hardware `rotate()` / `bitselect()`.
  - 2nd SHA-256 early exit after round 60 (`H2[7] = IV7 + e_60`) skipping rounds 61–63 on misses.
  - **2-slot double-buffered async pipelining** and **multi-GPU** support (`--gpu-devices all` or `0,1`).
- **Accelerated Multi-Process CPU & Hybrid Mode (`cpu_miner.py` + `cpu_sha256.c`):**
  - Automatically compiles and loads the optional `cpu_sha256.c` native accelerator when `cc`/`clang`/`gcc` is present (**ARMv8 hardware SHA-256 NEON intrinsics** on Apple Silicon / Raspberry Pi 5 / Jetson Orin, or `-O3` C99 fallback on x86/ARMv7), transparently falling back to zero-dependency Python `hashlib` midstate cloning when no compiler is available.
  - Runs CPU-only via `--cpu`, GPU-only via `--gpu`, or simultaneously via `--hybrid` with disjoint work slices.
- **Three Mining Modes:**
  1. **Stratum v1 Solo Pools (`stratum.py`):** Supports `solo.ckpool.org:3333`, Public Pool, Umbrel/Start9 pools, **BIP320/BIP310 `mining.configure` version rolling**, `mining.suggest_difficulty`, instant `clean_jobs` preemption, stale-job watchdog, and auto-reconnect.
  2. **Direct Bitcoin Core Node (`rpc_client.py`):** True 100% solo mining via `getblocktemplate` (SegWit + BIP34 coinbase) and `submitblock`, with `O(log N)` precomputed coinbase Merkle branch rolling.
  3. **Offline Genesis Verification & Benchmark (`--benchmark`):** Zero-network mode that verifies Satoshi's exact Genesis Block `#0` nonce (`2083236893` / `0x7c2bac1d`) and benchmarks sustained hashrate.
- **Sticky ANSI TUI Dashboard (`mine.py`):** Live hashrate, hardware utilization (optional `psutil`), block height, pool & network difficulty, estimated share ETA, share stats, per-block/session/all-time **Best Difficulty Hit**, optional `--log-file`, and clean `q` / `Ctrl+C` exit.

---

## Quick Start

### 1. Optional Dependency (for CPU/RAM meters in TUI)

```bash
pip install -r requirements.txt
```

Everything works with **zero** third-party packages; `psutil` only enables the CPU/RAM bars and per-core sparkline.

### 2. List Detected Hardware & Run Offline Benchmark

No configuration file is needed for `--benchmark`:

```bash
# Detect OpenCL GPUs and CPU cores
python3 mine.py --list-devices

# Verify Bitcoin Genesis Block #0 recovery and benchmark your GPU
python3 mine.py --benchmark

# Benchmark CPU-only or Hybrid (GPU + CPU)
python3 mine.py --benchmark --cpu --duration 15
python3 mine.py --benchmark --hybrid --duration 15
```

### 3. Solo Mine on Stratum v1 (Mode A — e.g. CKPool Solo / Public Pool)

Copy `.env.example` to `.env` and set your payout Bitcoin address:

```bash
cp .env.example .env
```

Or pass flags directly on the CLI (CLI flags override `.env` and OS environment variables):

```bash
python3 mine.py \
  --mode stratum \
  --pool solo.ckpool.org:3333 \
  --user <YOUR_BTC_ADDRESS>.rig1 \
  --gpu
```

### 4. Direct Solo Mine Against Local Bitcoin Core (Mode B — `getblocktemplate`)

Ensure your `bitcoin.conf` enables RPC (`server=1`, `rpcuser=...`, `rpcpassword=...`), then run:

```bash
python3 mine.py \
  --mode rpc \
  --rpc-url http://127.0.0.1:8332 \
  --rpc-user bitcoinrpc \
  --rpc-pass changeme \
  --address <YOUR_BTC_ADDRESS> \
  --hybrid
```

Supported payout address formats: Bech32 (`bc1q...`, `tb1q...`, `bcrt1q...`), Bech32m Taproot (`bc1p...`), legacy P2PKH (`1...`), and P2SH (`3...`).

---

## Common CLI Flags

| Flag | Description |
| :--- | :--- |
| `--benchmark` | Offline Genesis Block `#0` verification + hashrate benchmark |
| `--mode stratum\|rpc\|benchmark` | Select mining mode (default from `.env` or `stratum`) |
| `--gpu` / `--cpu` / `--hybrid` | Compute engine selection (default: auto GPU if available, else CPU) |
| `--gpu-devices SPEC` | OpenCL GPU selection: `all`, `0`, or `0,1` (default `0`) |
| `--cpu-threads N` | Number of CPU worker processes (`0` = auto) |
| `--vec-width 1\|2\|4` | OpenCL SIMD width (`1` is fastest on Apple Silicon / NVIDIA; try `2` or `4` on older VLIW/AMD GPUs) |
| `--nonces-per-thread N` | Nonces swept per GPU work-item (default `128`) |
| `--batch-ms MS` | Target GPU kernel batch duration in ms (default `180`) |
| `--pool HOST:PORT` | Stratum v1 pool endpoint |
| `--user ADDR.WORKER` | Stratum username (payout BTC address + optional worker name) |
| `--no-version-rolling` | Disable BIP320 `mining.configure` version-rolling negotiation |
| `--suggest-diff D` | Suggest starting pool difficulty via `mining.suggest_difficulty` |
| `--stale-timeout SEC` | Reconnect if no `mining.notify` arrives for `SEC` seconds (default `300`) |
| `--rpc-url URL` | Bitcoin Core JSON-RPC URL (`getblocktemplate` / `submitblock`) |
| `--address ADDR` | Payout Bitcoin address (for RPC mode or default Stratum user) |
| `--no-tui` | Emit plain timestamped logs (for SSH pipes, systemd, Docker) |
| `--log-file PATH` | Append timestamped events and per-block best difficulty to a log file |
| `--duration SEC` | Auto-stop after `SEC` seconds (`0` = run until `q` or `Ctrl+C`) |
| `--env-file PATH` | Path to `.env` configuration file (default `./.env`) |

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

This verifies:
- Bitcoin Block `#0` (Genesis) & Block `#840,000` header serialization, midstates, targets, and difficulties
- Address `scriptPubKey` decoding (P2PKH, P2WPKH, P2TR) and SegWit coinbase construction
- CPU and OpenCL GPU (`VEC_WIDTH` 1, 2, and 4) exact recovery of Genesis nonce `2083236893`
- End-to-end mock Stratum v1 (with BIP320 `version-rolling`, `clean_jobs` preemption, and share submission)
- End-to-end mock Bitcoin Core `getblocktemplate` + `O(log N)` coinbase Merkle branch + `submitblock`

---

## Project Structure

```text
SoloBitcoinMiner/
├── DESIGN.md          # Architecture & optimization design notes
├── readme.md          # Setup & usage documentation
├── pyproject.toml     # Package metadata (zero mandatory dependencies)
├── requirements.txt   # Optional psutil dependency for TUI meters
├── .env.example       # Environment configuration template
├── block_builder.py   # Header serialization, midstate, R3 precomp, targets, coinbase/Merkle
├── sha256_miner.cl    # Optimized OpenCL 1.2 double-SHA256 mining kernel
├── gpu_opencl.py      # Zero-dependency ctypes OpenCL 1.2 host driver & 2-slot pipeliner
├── cpu_miner.py       # Multi-process CPU worker pool (auto native C or Python hashlib)
├── cpu_sha256.c       # Optional native C/ARMv8-SHA2 CPU accelerator (auto-compiled if cc exists)
├── stratum.py         # Stratum v1 TCP JSON-RPC client with BIP320 version rolling
├── rpc_client.py      # Direct Bitcoin Core getblocktemplate & submitblock RPC client
├── mine.py            # CLI coordinator, .env loader, sticky ANSI TUI, graceful shutdown
└── tests/
    ├── test_genesis.py
    └── test_stratum.py
```
