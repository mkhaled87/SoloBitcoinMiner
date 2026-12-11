#!/usr/bin/env python3
"""
Integration tests for Stratum v1 (with BIP320 version rolling),
Bitcoin Core GBT RPC client, Merkle branch precomputation, and .env loading.
"""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import block_builder as bb
import cpu_miner
import mine
import rpc_client
import stratum


class MockStratumServer:
    """Minimal loopback TCP Stratum v1 server supporting BIP320 mining.configure."""

    def __init__(self, version_mask_hex: str = "1fffe000"):
        self.version_mask_hex = version_mask_hex
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.sock.listen(2)

        self.received_methods = []
        self.submitted_shares = []
        self._stop = threading.Event()
        self._conn = None
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._conn:
            try:
                self._conn.close()
            except OSError:
                pass
        try:
            self.sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)

    def _send(self, conn, obj):
        conn.sendall((json.dumps(obj) + "\n").encode("utf-8"))

    def send_notify(self, job_id: str, clean_jobs: bool):
        if self._conn is None:
            return
        # Valid coinb1 carrying BIP34 height = 900000 (0x0dbba0 -> push 3 bytes a0 bb 0d)
        coinb1 = (
            "01000000"
            "01"
            + ("00" * 32)
            + "ffffffff"
            + "0a"          # scriptSig len
            + "03a0bb0d"    # BIP34 height 900,000
            + "0000"
        )
        coinb2 = "ffffffff0100f2052a01000000160014" + ("11" * 20) + "00000000"
        self._send(
            self._conn,
            {
                "id": None,
                "method": "mining.notify",
                "params": [
                    job_id,
                    "00" * 32,
                    coinb1,
                    coinb2,
                    [],
                    "20000000",
                    "1d00ffff",
                    "67000000",
                    clean_jobs,
                ],
            },
        )

    def _serve(self):
        self.sock.settimeout(2.0)
        try:
            conn, _ = self.sock.accept()
        except OSError:
            return
        self._conn = conn
        conn.settimeout(2.0)
        buf = b""
        while not self._stop.is_set():
            try:
                data = conn.recv(4096)
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    msg = json.loads(line.decode("utf-8"))
                    method = msg.get("method")
                    req_id = msg.get("id")
                    self.received_methods.append(method)
                    if method == "mining.configure":
                        self._send(
                            conn,
                            {
                                "id": req_id,
                                "result": {
                                    "version-rolling": True,
                                    "version-rolling.mask": self.version_mask_hex,
                                },
                                "error": None,
                            },
                        )
                    elif method == "mining.subscribe":
                        self._send(
                            conn,
                            {
                                "id": req_id,
                                "result": [[["mining.notify", "sub1"]], "deadbeef", 4],
                                "error": None,
                            },
                        )
                    elif method == "mining.authorize":
                        self._send(conn, {"id": req_id, "result": True, "error": None})
                        # Push very low difficulty so test finds a real share in milliseconds
                        self._send(conn, {"id": None, "method": "mining.set_difficulty", "params": [1.0 / 65536.0]})
                        self.send_notify("job-1", True)
                    elif method == "mining.submit":
                        self.submitted_shares.append(msg["params"])
                        self._send(conn, {"id": req_id, "result": True, "error": None})
            except socket.timeout:
                continue
            except OSError:
                break


class TestStratumAndRPC(unittest.TestCase):
    def test_stratum_bip320_flow_and_clean_jobs(self):
        server = MockStratumServer("1fffe000")
        server.start()
        client = stratum.StratumClient(
            host="127.0.0.1",
            port=server.port,
            username="bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4.rig1",
            password="x",
            enable_version_rolling=True,
            suggest_difficulty=1024.0,
        )
        try:
            client.start()
            job = client.wait_for_job(timeout=5.0)
            self.assertIsNotNone(job)
            self.assertTrue(client.authorized)
            self.assertTrue(client.version_rolling_active)
            self.assertEqual(client.version_mask, 0x1FFFE000)
            self.assertIn("mining.suggest_difficulty", server.received_methods)
            self.assertEqual(job.block_height, 900000)

            # Build two consecutive work slices and confirm version bits roll within mask
            slice1 = client.next_work_slice()
            slice2 = client.next_work_slice()
            self.assertIsNotNone(slice1)
            self.assertIsNotNone(slice2)
            j1, gen1, hdr1, target1, en2_1, ver1, vbits1 = slice1
            _, _, _, _, _, ver2, vbits2 = slice2
            self.assertIsNotNone(vbits1)
            self.assertNotEqual(ver1, ver2)
            # BIP310 constraint: version_bits & ~mask == 0
            self.assertEqual(int(vbits2, 16) & ~client.version_mask, 0)

            # Mine a real share on CPU against the easy pool difficulty and submit it
            hits, _, _ = cpu_miner.mine_cpu_range(hdr1, target1, start_nonce=0, count=200_000)
            self.assertTrue(hits, "Expected at least one low-difficulty share in 200K nonces")
            nonce, _, diff = hits[0]
            client.submit_share(j1.job_id, en2_1, j1.ntime, nonce, version_bits_hex=vbits1, share_diff=diff)

            deadline = time.time() + 3.0
            while client.accepted_shares < 1 and time.time() < deadline:
                time.sleep(0.05)
            self.assertEqual(client.accepted_shares, 1)
            self.assertEqual(len(server.submitted_shares), 1)
            # Verify 6th BIP320 parameter was sent
            self.assertEqual(len(server.submitted_shares[0]), 6)
            self.assertEqual(server.submitted_shares[0][5], vbits1)

            # Trigger clean_jobs preemption and confirm job_gen increments
            server.send_notify("job-2", True)
            deadline = time.time() + 3.0
            while client.job_gen == gen1 and time.time() < deadline:
                time.sleep(0.05)
            self.assertGreater(client.job_gen, gen1)
            self.assertEqual(client.current_job.job_id, "job-2")
        finally:
            client.stop()
            server.stop()

    def test_coinbase_merkle_branch_matches_full_tree(self):
        coinbase_txid = bb.dsha256(b"coinbase-tx")
        for n_other in range(0, 33):
            others = [bb.dsha256(f"tx-{i}".encode()) for i in range(n_other)]
            expected_root = bb.compute_merkle_root_from_txids([coinbase_txid] + others)
            branch = rpc_client.compute_coinbase_merkle_branch(others)
            fast_root = rpc_client.merkle_root_from_coinbase_branch(coinbase_txid, branch)
            self.assertEqual(fast_root, expected_root, f"Mismatch for {n_other + 1} total txs")

    def test_rpc_client_gbt_and_submitblock(self):
        submitted_blocks = []
        tx1_raw = b"\x02\x00\x00\x00\x00\x01\x00\x00\x00\x00"
        tx1_id_display = bb.internal_to_display_hex(bb.dsha256(tx1_raw))

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                method = req["method"]
                if method == "getbestblockhash":
                    res = "00" * 32
                elif method == "getblocktemplate":
                    res = {
                        "height": 900001,
                        "version": 0x20000000,
                        "previousblockhash": "00" * 32,
                        "bits": "207fffff",
                        "curtime": 1700000000,
                        "target": "7fffff" + ("00" * 29),
                        "coinbasevalue": 312500000,
                        "default_witness_commitment": "6a24aa21a9ed" + ("22" * 32),
                        "transactions": [{"data": tx1_raw.hex(), "txid": tx1_id_display}],
                    }
                elif method == "submitblock":
                    submitted_blocks.append(req["params"][0])
                    res = None
                else:
                    res = None
                body = json.dumps({"result": res, "error": None, "id": req["id"]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = HTTPServer(("127.0.0.1", 0), Handler)
        srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        srv_thread.start()
        client = rpc_client.BitcoinCoreRPCClient(
            rpc_url=f"http://127.0.0.1:{httpd.server_port}",
            rpc_user="u",
            rpc_password="p",
            payout_address="bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4",
            poll_interval=0.25,
        )
        try:
            client.start()
            tpl = client.wait_for_template(timeout=5.0)
            self.assertIsNotNone(tpl)
            self.assertEqual(tpl.height, 900001)

            tpl_out, _, header76, coinbase_tx, _ = client.next_work_slice()
            # Regtest-easy target finds a valid block within a few dozen nonces
            hits, _, _ = cpu_miner.mine_cpu_range(header76, tpl_out.target, start_nonce=0, count=2000)
            self.assertTrue(hits)
            nonce = hits[0][0]
            ok, msg = client.submit_block(tpl_out, header76 + nonce.to_bytes(4, "little"), coinbase_tx)
            self.assertTrue(ok, msg)
            self.assertEqual(client.accepted_blocks, 1)
            self.assertEqual(len(submitted_blocks), 1)
            raw_blk = bytes.fromhex(submitted_blocks[0])
            self.assertEqual(raw_blk[:80], header76 + nonce.to_bytes(4, "little"))
            self.assertEqual(raw_blk[80], 2)  # 2 txs: coinbase + tx1
        finally:
            client.stop()
            httpd.shutdown()
            httpd.server_close()

    def test_dotenv_loader(self):
        with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False) as tf:
            tf.write(
                '# comment\n'
                'STRATUM_HOST=solo.ckpool.org\n'
                'STRATUM_PORT="3333"\n'
                "BTC_ADDRESS='bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4' # inline comment\n"
            )
            env_path = tf.name
        try:
            parsed = mine.load_dotenv(env_path)
            self.assertEqual(parsed["STRATUM_HOST"], "solo.ckpool.org")
            self.assertEqual(parsed["STRATUM_PORT"], "3333")
            self.assertEqual(parsed["BTC_ADDRESS"], "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4")
        finally:
            os.unlink(env_path)

    def test_gpu_device_index_parser(self):
        self.assertEqual(mine.parse_gpu_device_indices("all", 3), [0, 1, 2])
        self.assertEqual(mine.parse_gpu_device_indices("0", 2), [0])
        self.assertEqual(mine.parse_gpu_device_indices("1, 0, 1", 3), [1, 0])


if __name__ == "__main__":
    unittest.main()
