#!/usr/bin/env python3
"""
Pure-stdlib Stratum v1 TCP JSON-RPC client for SoloBitcoinMiner.

Supports:
  - BIP310 / BIP320 `mining.configure` version-rolling negotiation
  - `mining.subscribe`, `mining.authorize`, `mining.set_difficulty`, `mining.notify`
  - `mining.set_version_mask`, `client.reconnect`, `mining.ping`
  - Instant `clean_jobs` preemption via atomic job generation counter
  - Correlated `mining.submit` tracking (accepted/rejected counts & reasons)
  - Exponential-backoff auto-reconnect
"""

from dataclasses import dataclass, field
import json
import socket
import struct
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import block_builder as bb

DEFAULT_VERSION_MASK = 0x1FFFE000  # BIP320 standard 16 rollable bits (bits 13..28)


@dataclass(frozen=True)
class StratumJob:
    job_id: str
    prevhash: str
    coinb1: str
    coinb2: str
    merkle_branch: Tuple[str, ...]
    version: str
    nbits: str
    ntime: str
    clean_jobs: bool
    received_at: float
    block_height: Optional[int] = None


def extract_bip34_height(coinb1_hex: str) -> Optional[int]:
    """Best-effort extraction of BIP34 block height from Stratum `coinb1` hex."""
    try:
        raw = bytes.fromhex(coinb1_hex)
        # version(4) + vin_count(1) + prev_hash(32) + prev_vout(4) = 41 bytes
        if len(raw) < 44:
            return None
        # Byte 41 is scriptSig length (single-byte varint for standard coinbase < 100B)
        sig_len = raw[41]
        if sig_len < 2:
            return None
        push_len = raw[42]
        if push_len < 1 or push_len > 4 or len(raw) < 43 + push_len:
            return None
        return int.from_bytes(raw[43 : 43 + push_len], "little", signed=False)
    except Exception:
        return None


def scatter_version_bits(counter: int, mask: int) -> int:
    """Maps sequential integer `counter` bits into the allowed bit positions of `mask`."""
    if mask == 0:
        return 0
    # Fast path for contiguous mask (e.g., 0x1fffe000)
    lsb = mask & -mask
    shift = lsb.bit_length() - 1
    shifted_mask = mask >> shift
    if (shifted_mask & (shifted_mask + 1)) == 0:
        return ((counter & shifted_mask) << shift) & mask

    # General path for arbitrary sparse masks
    out = 0
    bit_src = 0
    for bit_dst in range(32):
        if (mask >> bit_dst) & 1:
            if (counter >> bit_src) & 1:
                out |= 1 << bit_dst
            bit_src += 1
    return out


class StratumClient:
    """Thread-safe Stratum v1 client with auto-reconnect and BIP320 version rolling."""

    def __init__(
        self,
        host: str,
        port: int,
        username: str,
        password: str = "x",
        enable_version_rolling: bool = True,
        suggest_difficulty: Optional[float] = None,
        stale_job_timeout: float = 300.0,
        user_agent: str = "SoloBitcoinMiner/0.2",
        socket_timeout: float = 120.0,
        event_callback: Optional[Callable[[str], None]] = None,
    ):
        self.host = host
        self.port = int(port)
        self.username = username
        self.password = password
        self.enable_version_rolling = bool(enable_version_rolling)
        self.suggest_difficulty = float(suggest_difficulty) if suggest_difficulty and suggest_difficulty > 0 else None
        self.stale_job_timeout = max(30.0, float(stale_job_timeout))
        self.user_agent = user_agent
        self.socket_timeout = float(socket_timeout)
        self._event_cb = event_callback

        self._lock = threading.RLock()
        self._send_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._job_event = threading.Event()

        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._req_id = 0
        self._pending: Dict[int, Tuple[str, Dict[str, Any]]] = {}
        self._sync_waiters: Dict[int, Tuple[threading.Event, Dict[str, Any]]] = {}

        # Live session state
        self.connected = False
        self.authorized = False
        self.status_text = "INIT"
        self.extranonce1: str = ""
        self.extranonce2_size: int = 4
        self.difficulty: float = 1.0
        self.share_target: int = bb.difficulty_to_target(1.0)
        self.version_rolling_active: bool = False
        self.version_mask: int = 0

        self.current_job: Optional[StratumJob] = None
        self.job_gen: int = 0
        self.last_notify_at: float = 0.0
        self.accepted_shares: int = 0
        self.rejected_shares: int = 0
        self.last_error: str = ""

        # ExtraNonce2 & version-roll counters (monotonically incremented per work slice)
        self._en2_counter = 0
        self._vroll_counter = 0

    def _emit(self, msg: str) -> None:
        if self._event_cb:
            try:
                self._event_cb(msg)
            except Exception:
                pass

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="stratum-client", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._job_event.set()
        self._close_socket()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def wait_for_job(self, timeout: float = 1.0) -> Optional[StratumJob]:
        self._job_event.wait(timeout=timeout)
        with self._lock:
            return self.current_job

    def get_snapshot(self) -> Tuple[Optional[StratumJob], int, int, float, int]:
        """Returns (current_job, job_gen, share_target, difficulty, version_mask)."""
        with self._lock:
            return (
                self.current_job,
                self.job_gen,
                self.share_target,
                self.difficulty,
                self.version_mask if self.version_rolling_active else 0,
            )

    def next_work_slice(self) -> Optional[Tuple[StratumJob, int, bytes, int, str, int, Optional[str]]]:
        """
        Builds the next unique 76-byte header for the current Stratum job, rolling
        BIP320 version bits (when negotiated) and/or extraNonce2.

        Returns:
          (job, job_gen, header76, share_target, extranonce2_hex, rolled_version, version_bits_hex)
        or None if no job is available yet.
        """
        with self._lock:
            job = self.current_job
            if job is None or not self.extranonce1:
                return None
            job_gen = self.job_gen
            share_target = self.share_target
            en1 = self.extranonce1
            en2_size = self.extranonce2_size
            mask = self.version_mask if self.version_rolling_active else 0

            base_version = int(job.version, 16)
            version_bits_hex: Optional[str] = None
            if mask:
                vbits = scatter_version_bits(self._vroll_counter, mask)
                self._vroll_counter += 1
                # Roll extraNonce2 once all rollable version combinations wrap
                roll_bits = bin(mask).count("1")
                if self._vroll_counter >= (1 << min(roll_bits, 16)):
                    self._vroll_counter = 0
                    self._en2_counter += 1
                rolled_version = ((base_version & ~mask) | (vbits & mask)) & 0xFFFFFFFF
                version_bits_hex = f"{(vbits & mask):08x}"
            else:
                rolled_version = base_version & 0xFFFFFFFF
                self._en2_counter += 1

            en2_mod = 1 << (en2_size * 8)
            en2_val = self._en2_counter % en2_mod
            en2_hex = en2_val.to_bytes(en2_size, "big").hex()

        coinbase_bytes = bytes.fromhex(job.coinb1 + en1 + en2_hex + job.coinb2)
        coinbase_hash = bb.dsha256(coinbase_bytes)
        merkle_root = bb.compute_merkle_root(coinbase_hash, job.merkle_branch)
        prev_hash = bb.stratum_prevhash_to_internal(job.prevhash)
        ntime_int = int(job.ntime, 16)
        nbits_int = int(job.nbits, 16)

        header76 = bb.serialize_header(
            version=rolled_version,
            prev_block_hash_internal=prev_hash,
            merkle_root_internal=merkle_root,
            timestamp=ntime_int,
            nbits=nbits_int,
            nonce=0,
        )[:76]

        return (job, job_gen, header76, share_target, en2_hex, rolled_version, version_bits_hex)

    def submit_share(
        self,
        job_id: str,
        extranonce2_hex: str,
        ntime_hex: str,
        nonce: int,
        version_bits_hex: Optional[str] = None,
        share_diff: float = 0.0,
    ) -> bool:
        """Submits a solved share asynchronously via `mining.submit`."""
        nonce_hex = f"{(nonce & 0xFFFFFFFF):08x}"
        params: List[Any] = [self.username, job_id, extranonce2_hex, ntime_hex, nonce_hex]
        if version_bits_hex is not None:
            params.append(version_bits_hex)

        req_id = self._next_req_id()
        with self._lock:
            self._pending[req_id] = ("submit", {"job_id": job_id, "diff": share_diff})
        ok = self._send_json({"id": req_id, "method": "mining.submit", "params": params})
        if not ok:
            with self._lock:
                self._pending.pop(req_id, None)
        return ok

    # ------------------------------------------------------------------
    # Internal networking & JSON-RPC loop
    # ------------------------------------------------------------------

    def _next_req_id(self) -> int:
        with self._lock:
            self._req_id += 1
            return self._req_id

    def _close_socket(self) -> None:
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        with self._lock:
            self.connected = False
            self.authorized = False
            # Wake any pending sync calls
            for ev, box in list(self._sync_waiters.values()):
                box["error"] = "disconnected"
                ev.set()
            self._sync_waiters.clear()

    def _send_json(self, payload: Dict[str, Any]) -> bool:
        sock = self._sock
        if sock is None:
            return False
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            with self._send_lock:
                sock.sendall(raw)
            return True
        except OSError as exc:
            self.last_error = f"send failed: {exc}"
            self._close_socket()
            return False

    def _call_sync(self, method: str, params: List[Any], timeout: float = 15.0) -> Tuple[Any, Any]:
        req_id = self._next_req_id()
        ev = threading.Event()
        box: Dict[str, Any] = {}
        with self._lock:
            self._sync_waiters[req_id] = (ev, box)

        if not self._send_json({"id": req_id, "method": method, "params": params}):
            with self._lock:
                self._sync_waiters.pop(req_id, None)
            return None, "send failed"

        if not ev.wait(timeout=timeout):
            with self._lock:
                self._sync_waiters.pop(req_id, None)
            return None, f"{method} timed out"

        return box.get("result"), box.get("error")

    def _run_loop(self) -> None:
        backoff = 1.0
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    self.status_text = "CONNECTING"
                self._emit(f"Connecting to {self.host}:{self.port}...")

                sock = socket.create_connection((self.host, self.port), timeout=15.0)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                except OSError:
                    pass
                sock.settimeout(self.socket_timeout)
                self._sock = sock

                with self._lock:
                    self.connected = True
                    self.status_text = "HANDSHAKE"

                # Start reader in a helper thread while handshake runs synchronously
                reader_err: List[str] = []
                reader_thread = threading.Thread(
                    target=self._reader_loop, args=(sock, reader_err), name="stratum-reader", daemon=True
                )
                reader_thread.start()

                if not self._perform_handshake():
                    self._close_socket()
                    reader_thread.join(timeout=2.0)
                    raise RuntimeError(self.last_error or "Stratum handshake failed")

                backoff = 1.0
                with self._lock:
                    self.status_text = "MINING"
                    self.last_notify_at = time.time()
                self._emit(
                    f"Connected to {self.host}:{self.port} "
                    + (f"(BIP320 mask=0x{self.version_mask:08x})" if self.version_rolling_active else "(extranonce2)")
                )

                # Block until reader exits (disconnect, stale watchdog, or stop)
                while reader_thread.is_alive() and not self._stop_event.is_set():
                    reader_thread.join(timeout=0.5)
                    if not self._stop_event.is_set() and self.last_notify_at > 0:
                        silent_sec = time.time() - self.last_notify_at
                        if silent_sec > self.stale_job_timeout:
                            self._emit(
                                f"Stale-job watchdog: no mining.notify for {silent_sec:.0f}s; reconnecting..."
                            )
                            self._close_socket()
                            break

                if reader_err and not self._stop_event.is_set():
                    self._emit(f"Disconnected: {reader_err[0]}")

            except Exception as exc:
                self.last_error = str(exc)
                if not self._stop_event.is_set():
                    self._emit(f"Pool error: {exc} (retrying in {backoff:.0f}s)")
            finally:
                self._close_socket()

            if self._stop_event.is_set():
                break
            with self._lock:
                self.status_text = "RECONNECTING"
            self._stop_event.wait(timeout=backoff)
            backoff = min(30.0, backoff * 2.0)

        with self._lock:
            self.status_text = "STOPPED"

    def _perform_handshake(self) -> bool:
        # 1. Optional BIP310/BIP320 version-rolling negotiation
        if self.enable_version_rolling:
            res, err = self._call_sync(
                "mining.configure",
                [
                    ["version-rolling"],
                    {
                        "version-rolling.mask": f"{DEFAULT_VERSION_MASK:08x}",
                        "version-rolling.min-bit-count": 2,
                    },
                ],
                timeout=8.0,
            )
            if isinstance(res, dict) and res.get("version-rolling") is True:
                mask_hex = res.get("version-rolling.mask", f"{DEFAULT_VERSION_MASK:08x}")
                try:
                    mask_val = int(mask_hex, 16) & DEFAULT_VERSION_MASK
                except (ValueError, TypeError):
                    mask_val = 0
                with self._lock:
                    self.version_rolling_active = mask_val != 0
                    self.version_mask = mask_val
            else:
                with self._lock:
                    self.version_rolling_active = False
                    self.version_mask = 0

        # 2. mining.subscribe
        res, err = self._call_sync("mining.subscribe", [self.user_agent], timeout=15.0)
        if err or not isinstance(res, list) or len(res) < 3:
            self.last_error = f"mining.subscribe failed: {err or res}"
            return False

        en1 = str(res[1])
        en2_size = int(res[2])
        with self._lock:
            self.extranonce1 = en1
            self.extranonce2_size = max(1, en2_size)

        # 3. Optional mining.suggest_difficulty (supported by Public Pool / CKPool / etc.)
        if self.suggest_difficulty is not None:
            req_id = self._next_req_id()
            self._send_json(
                {
                    "id": req_id,
                    "method": "mining.suggest_difficulty",
                    "params": [self.suggest_difficulty],
                }
            )
            self._emit(f"Suggested starting difficulty: {bb.format_difficulty(self.suggest_difficulty)}")

        # 4. mining.authorize
        res, err = self._call_sync("mining.authorize", [self.username, self.password], timeout=15.0)
        if err or res is not True:
            self.last_error = f"mining.authorize failed: {err or res}"
            return False

        with self._lock:
            self.authorized = True
            has_job = self.current_job is not None
        if has_job:
            self._job_event.set()
        return True

    def _reader_loop(self, sock: socket.socket, err_out: List[str]) -> None:
        buf = b""
        try:
            while not self._stop_event.is_set():
                chunk = sock.recv(8192)
                if not chunk:
                    err_out.append("server closed connection")
                    return
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        continue
                    self._handle_message(msg)
        except socket.timeout:
            err_out.append("socket read timeout")
        except OSError as exc:
            if not self._stop_event.is_set():
                err_out.append(str(exc))

    def _handle_message(self, msg: Dict[str, Any]) -> None:
        method = msg.get("method")
        if method:
            params = msg.get("params") or []
            req_id = msg.get("id")
            if method == "mining.notify":
                self._on_notify(params)
            elif method == "mining.set_difficulty" and params:
                diff = max(1e-9, float(params[0]))
                with self._lock:
                    self.difficulty = diff
                    self.share_target = bb.difficulty_to_target(diff)
                self._emit(f"Pool difficulty set to {bb.format_difficulty(diff)}")
            elif method == "mining.set_version_mask" and params:
                try:
                    new_mask = int(str(params[0]), 16) & DEFAULT_VERSION_MASK
                    with self._lock:
                        self.version_mask = new_mask
                        self.version_rolling_active = new_mask != 0
                except ValueError:
                    pass
            elif method == "mining.ping":
                if req_id is not None:
                    self._send_json({"id": req_id, "result": "pong", "error": None})
            elif method == "client.reconnect":
                new_host = params[0] if len(params) > 0 and params[0] else self.host
                new_port = int(params[1]) if len(params) > 1 and params[1] else self.port
                self.host = new_host
                self.port = new_port
                self._emit(f"Pool requested reconnect to {self.host}:{self.port}")
                self._close_socket()
            return

        # Response to a client-initiated JSON-RPC request
        req_id = msg.get("id")
        if req_id is None:
            return

        with self._lock:
            waiter = self._sync_waiters.pop(req_id, None)
        if waiter is not None:
            ev, box = waiter
            box["result"] = msg.get("result")
            box["error"] = msg.get("error")
            ev.set()
            return

        with self._lock:
            pending = self._pending.pop(req_id, None)
        if pending is not None:
            kind, meta = pending
            if kind == "submit":
                ok = msg.get("result") is True and not msg.get("error")
                with self._lock:
                    if ok:
                        self.accepted_shares += 1
                    else:
                        self.rejected_shares += 1
                if ok:
                    self._emit(
                        f"Share ACCEPTED (job={meta['job_id']}, diff={bb.format_difficulty(meta['diff'])})"
                    )
                else:
                    self._emit(
                        f"Share REJECTED (job={meta['job_id']}, reason={msg.get('error')})"
                    )

    def _on_notify(self, params: List[Any]) -> None:
        if len(params) < 9:
            return
        job_id = str(params[0])
        prevhash = str(params[1])
        coinb1 = str(params[2])
        coinb2 = str(params[3])
        merkle_branch = tuple(str(x) for x in params[4])
        version = str(params[5])
        nbits = str(params[6])
        ntime = str(params[7])
        clean_jobs = bool(params[8])

        height = extract_bip34_height(coinb1)
        job = StratumJob(
            job_id=job_id,
            prevhash=prevhash,
            coinb1=coinb1,
            coinb2=coinb2,
            merkle_branch=merkle_branch,
            version=version,
            nbits=nbits,
            ntime=ntime,
            clean_jobs=clean_jobs,
            received_at=time.time(),
            block_height=height,
        )

        with self._lock:
            is_first = self.current_job is None
            self.current_job = job
            self.last_notify_at = time.time()
            if clean_jobs or is_first:
                self.job_gen += 1
                self._vroll_counter = 0
                self._en2_counter = 0
            ready = self.authorized
        if ready:
            self._job_event.set()
        if clean_jobs:
            h_str = f" #{height:,}" if height is not None else ""
            self._emit(f"New block job{h_str} (id={job_id}, clean=true)")
