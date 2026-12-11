#!/usr/bin/env python3
"""
Pure-stdlib Bitcoin Core HTTP JSON-RPC solo mining client (`getblocktemplate` + `submitblock`).

Builds BIP34 + SegWit coinbase transactions paying directly to the user's
Bitcoin address and precomputes the coinbase Merkle branch so extraNonce
rolling takes O(log N) hashes per refresh.
"""

import base64
from dataclasses import dataclass
import json
import struct
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

import block_builder as bb


@dataclass(frozen=True)
class GBTWorkTemplate:
    job_id: str
    height: int
    version: int
    prev_block_hash_internal: bytes
    nbits: int
    curtime: int
    target: int
    coinbase_value: int
    witness_commitment_hex: Optional[str]
    coinbase_merkle_branch: Tuple[bytes, ...]
    tx_raw_list: Tuple[bytes, ...]
    received_at: float


def compute_coinbase_merkle_branch(other_txids_internal: List[bytes]) -> Tuple[bytes, ...]:
    """
    Precomputes the Merkle sibling hashes along the path from index 0 (coinbase)
    to the root so changing only the coinbase txid costs O(log N) double-SHA256 ops.
    """
    if not other_txids_internal:
        return ()

    branch: List[bytes] = []
    # Level 0 has [coinbase_placeholder, tx1, tx2, ...]
    # Sibling of index 0 is index 1 (other_txids_internal[0])
    siblings = list(other_txids_internal)
    while siblings:
        branch.append(siblings[0])
        if len(siblings) == 1:
            break
        # Pair remaining elements starting at index 1: (siblings[1], siblings[2]), ...
        rest = siblings[1:]
        if len(rest) & 1:
            rest.append(rest[-1])
        next_siblings: List[bytes] = []
        for i in range(0, len(rest), 2):
            next_siblings.append(bb.dsha256(rest[i] + rest[i + 1]))
        siblings = next_siblings
    return tuple(branch)


def merkle_root_from_coinbase_branch(coinbase_txid_internal: bytes, branch: Tuple[bytes, ...]) -> bytes:
    cur = coinbase_txid_internal
    for sibling in branch:
        cur = bb.dsha256(cur + sibling)
    return cur


class BitcoinCoreRPCClient:
    """Direct solo mining client against a local/remote `bitcoind` JSON-RPC endpoint."""

    def __init__(
        self,
        rpc_url: str,
        rpc_user: str,
        rpc_password: str,
        payout_address: str,
        coinbase_tag: str = "/SoloBitcoinMiner/",
        poll_interval: float = 1.0,
        template_refresh_sec: float = 25.0,
        timeout: float = 15.0,
        event_callback: Optional[Callable[[str], None]] = None,
    ):
        self.rpc_url = rpc_url
        self.payout_address = payout_address
        self.payout_script_pubkey = bb.address_to_script_pubkey(payout_address)
        self.coinbase_tag = coinbase_tag.encode("utf-8", errors="ignore")[:40]
        self.poll_interval = max(0.25, float(poll_interval))
        self.template_refresh_sec = max(5.0, float(template_refresh_sec))
        self.timeout = float(timeout)
        self._event_cb = event_callback

        creds = f"{rpc_user}:{rpc_password}".encode("utf-8")
        self._auth_header = "Basic " + base64.b64encode(creds).decode("ascii")

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._job_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._req_id = 0

        self.connected = False
        self.status_text = "INIT"
        self.current_template: Optional[GBTWorkTemplate] = None
        self.job_gen = 0
        self.accepted_blocks = 0
        self.rejected_blocks = 0
        self.last_error = ""
        self._extranonce_counter = 0
        self._last_tip_hash: Optional[str] = None
        self._last_template_ts: float = 0.0

    def _emit(self, msg: str) -> None:
        if self._event_cb:
            try:
                self._event_cb(msg)
            except Exception:
                pass

    def rpc_call(self, method: str, params: Optional[List[Any]] = None) -> Any:
        self._req_id += 1
        payload = json.dumps(
            {"jsonrpc": "1.0", "id": self._req_id, "method": method, "params": params or []}
        ).encode("utf-8")
        req = urllib.request.Request(
            self.rpc_url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": self._auth_header,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"RPC HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"RPC connection error: {exc.reason}") from exc

        if body.get("error"):
            raise RuntimeError(f"RPC {method} error: {body['error']}")
        return body.get("result")

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, name="bitcoind-rpc", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._job_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def wait_for_template(self, timeout: float = 1.0) -> Optional[GBTWorkTemplate]:
        self._job_event.wait(timeout=timeout)
        with self._lock:
            return self.current_template

    def get_snapshot(self) -> Tuple[Optional[GBTWorkTemplate], int]:
        with self._lock:
            return self.current_template, self.job_gen

    def next_work_slice(self) -> Optional[Tuple[GBTWorkTemplate, int, bytes, bytes, int]]:
        """
        Builds the next unique 76-byte block header + coinbase tx for the current template.
        Returns (template, job_gen, header76, coinbase_full_tx, extranonce_int).
        """
        with self._lock:
            tpl = self.current_template
            if tpl is None:
                return None
            job_gen = self.job_gen
            self._extranonce_counter += 1
            en_int = self._extranonce_counter

        en_bytes = struct.pack("<Q", en_int)
        coinbase_full_tx, coinbase_txid = bb.build_gbt_coinbase_tx(
            height=tpl.height,
            coinbase_value=tpl.coinbase_value,
            payout_script_pubkey=self.payout_script_pubkey,
            extra_nonce_bytes=en_bytes,
            coinbase_tag=self.coinbase_tag,
            witness_commitment_hex=tpl.witness_commitment_hex,
        )
        merkle_root = merkle_root_from_coinbase_branch(coinbase_txid, tpl.coinbase_merkle_branch)
        now_time = max(tpl.curtime, int(time.time()))
        header76 = bb.serialize_header(
            version=tpl.version,
            prev_block_hash_internal=tpl.prev_block_hash_internal,
            merkle_root_internal=merkle_root,
            timestamp=now_time,
            nbits=tpl.nbits,
            nonce=0,
        )[:76]
        return tpl, job_gen, header76, coinbase_full_tx, en_int

    def submit_block(
        self,
        template: GBTWorkTemplate,
        header80: bytes,
        coinbase_full_tx: bytes,
    ) -> Tuple[bool, str]:
        """Serializes the complete solved Bitcoin block and submits it via `submitblock`."""
        tx_count = 1 + len(template.tx_raw_list)
        raw_block = (
            header80
            + bb.encode_varint(tx_count)
            + coinbase_full_tx
            + b"".join(template.tx_raw_list)
        )
        try:
            res = self.rpc_call("submitblock", [raw_block.hex()])
            if res is None:
                with self._lock:
                    self.accepted_blocks += 1
                self._emit(f"BLOCK ACCEPTED BY BITCOIN CORE at height #{template.height:,}!")
                return True, "accepted"
            with self._lock:
                self.rejected_blocks += 1
            self._emit(f"Block rejected by bitcoind: {res}")
            return False, str(res)
        except Exception as exc:
            with self._lock:
                self.rejected_blocks += 1
            self._emit(f"submitblock RPC error: {exc}")
            return False, str(exc)

    def _fetch_template(self) -> GBTWorkTemplate:
        gbt = self.rpc_call("getblocktemplate", [{"rules": ["segwit"]}])
        height = int(gbt["height"])
        version = int(gbt["version"])
        prev_hash = bb.display_hex_to_internal(gbt["previousblockhash"])
        nbits = int(gbt["bits"], 16)
        curtime = int(gbt["curtime"])
        target = int(gbt["target"], 16) if "target" in gbt else bb.nbits_to_target(nbits)
        coinbase_value = int(gbt["coinbasevalue"])
        witness_commitment = gbt.get("default_witness_commitment")

        txs = gbt.get("transactions", [])
        tx_raw_list: List[bytes] = []
        txids_internal: List[bytes] = []
        for tx in txs:
            tx_raw_list.append(bytes.fromhex(tx["data"]))
            txid_hex = tx.get("txid") or tx.get("hash")
            txids_internal.append(bb.display_hex_to_internal(txid_hex))

        branch = compute_coinbase_merkle_branch(txids_internal)
        job_id = f"gbt-{height}-{int(time.time())}"

        return GBTWorkTemplate(
            job_id=job_id,
            height=height,
            version=version,
            prev_block_hash_internal=prev_hash,
            nbits=nbits,
            curtime=curtime,
            target=target,
            coinbase_value=coinbase_value,
            witness_commitment_hex=witness_commitment,
            coinbase_merkle_branch=branch,
            tx_raw_list=tuple(tx_raw_list),
            received_at=time.time(),
        )

    def _poll_loop(self) -> None:
        backoff = 1.0
        while not self._stop_event.is_set():
            try:
                tip = self.rpc_call("getbestblockhash")
                now = time.time()
                need_refresh = (
                    self.current_template is None
                    or tip != self._last_tip_hash
                    or (now - self._last_template_ts) >= self.template_refresh_sec
                )
                if need_refresh:
                    tpl = self._fetch_template()
                    is_new_tip = tip != self._last_tip_hash
                    with self._lock:
                        self.current_template = tpl
                        self.connected = True
                        self.status_text = "MINING"
                        if is_new_tip or self.job_gen == 0:
                            self.job_gen += 1
                            self._extranonce_counter = 0
                    self._last_tip_hash = tip
                    self._last_template_ts = now
                    self._job_event.set()
                    if is_new_tip:
                        self._emit(
                            f"New GBT template #{tpl.height:,} ({len(tpl.tx_raw_list)} txs, "
                            f"reward={tpl.coinbase_value / 1e8:.4f} BTC)"
                        )
                backoff = 1.0
                self._stop_event.wait(timeout=self.poll_interval)
            except Exception as exc:
                self.last_error = str(exc)
                with self._lock:
                    self.connected = False
                    self.status_text = "RECONNECTING"
                self._emit(f"Bitcoin Core RPC error: {exc} (retrying in {backoff:.0f}s)")
                self._stop_event.wait(timeout=backoff)
                backoff = min(30.0, backoff * 2.0)

        with self._lock:
            self.status_text = "STOPPED"
