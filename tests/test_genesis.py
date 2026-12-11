#!/usr/bin/env python3
"""
Unit & hardware verification tests for SoloBitcoinMiner:
  - Core Bitcoin block-header math, midstate, R3 precomputation, and target/diff math
  - Address scriptPubKey decoding (P2PKH, P2WPKH, P2TR) and GBT coinbase building
  - CPU miner Genesis Block #0 nonce recovery (2083236893 / 0x7c2bac1d)
  - OpenCL GPU miner Genesis Block #0 nonce recovery across VEC_WIDTH 1, 2, 4
"""

import hashlib
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import block_builder as bb
import cpu_miner
import gpu_opencl


class TestBlockBuilder(unittest.TestCase):
    def test_genesis_and_mainnet_840000(self):
        for blk in (bb.GENESIS_BLOCK, bb.BLOCK_840000):
            hdr = bb.serialize_header(
                version=blk["version"],
                prev_block_hash_internal=bb.display_hex_to_internal(blk["prev_block_hash"]),
                merkle_root_internal=bb.display_hex_to_internal(blk["merkle_root"]),
                timestamp=blk["timestamp"],
                nbits=blk["nbits"],
                nonce=blk["nonce"],
            )
            self.assertEqual(len(hdr), 80)
            digest = bb.dsha256(hdr)
            self.assertEqual(bb.internal_to_display_hex(digest), blk["expected_hash"])
            self.assertLessEqual(bb.hash_bytes_to_int(digest), bb.nbits_to_target(blk["nbits"]))

            # Verify midstate matches hashlib.sha256
            pw = bb.prepare_header_work(hdr[:76])
            chunk2_padded = hdr[64:80] + b"\x80" + (b"\x00" * 39) + struct.pack(">Q", 640)
            h1_words = bb.sha256_compress(pw.midstate, chunk2_padded)
            self.assertEqual(struct.pack(">8I", *h1_words), hashlib.sha256(hdr).digest())

    def test_stratum_prevhash_swap(self):
        display_hash = bb.BLOCK_840000["prev_block_hash"]
        internal = bb.display_hex_to_internal(display_hash)
        # Stratum encodes prevhash as eight 4-byte chunks, each byte-reversed vs internal order
        stratum_hex = b"".join(internal[i : i + 4][::-1] for i in range(0, 32, 4)).hex()
        self.assertEqual(bb.stratum_prevhash_to_internal(stratum_hex), internal)

    def test_address_script_pubkeys(self):
        # Mainnet P2PKH (Satoshi's Genesis address)
        p2pkh = bb.address_to_script_pubkey("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa")
        self.assertEqual(len(p2pkh), 25)
        self.assertTrue(p2pkh.startswith(b"\x76\xa9\x14") and p2pkh.endswith(b"\x88\xac"))

        # Mainnet P2WPKH (Bech32 v0)
        p2wpkh = bb.address_to_script_pubkey("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4")
        self.assertEqual(len(p2wpkh), 22)
        self.assertTrue(p2wpkh.startswith(b"\x00\x14"))

        # Mainnet P2TR (Bech32m v1)
        p2tr = bb.address_to_script_pubkey("bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqzk5jj0")
        self.assertEqual(len(p2tr), 34)
        self.assertTrue(p2tr.startswith(b"\x51\x20"))

        with self.assertRaises(ValueError):
            bb.address_to_script_pubkey("bc1qinvalidchecksum0000000")

    def test_gbt_coinbase_builder(self):
        spk = bb.address_to_script_pubkey("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4")
        wc = "6a24aa21a9ed" + ("11" * 32)
        full_tx, txid = bb.build_gbt_coinbase_tx(
            height=840000,
            coinbase_value=312500000,
            payout_script_pubkey=spk,
            extra_nonce_bytes=b"\x01\x02\x03\x04\x05\x06\x07\x08",
            witness_commitment_hex=wc,
        )
        self.assertEqual(len(txid), 32)
        # SegWit marker/flag 0x00 0x01 immediately follows 4-byte tx version
        self.assertEqual(full_tx[4:6], b"\x00\x01")
        self.assertIn(bytes.fromhex(wc), full_tx)


class TestCPUGenesisRecovery(unittest.TestCase):
    def test_cpu_finds_genesis_nonce_native_and_python(self):
        genesis_h76 = bb.build_genesis_header76()
        target = bb.nbits_to_target(bb.GENESIS_BLOCK["nbits"])
        expected_nonce = bb.GENESIS_BLOCK["nonce"]

        for force_py in (False, True):
            with self.subTest(force_python=force_py):
                hits, best_diff, best_nonce = cpu_miner.mine_cpu_range(
                    genesis_h76, target, start_nonce=expected_nonce - 20_000, count=40_000, force_python=force_py
                )
                hit_nonces = [h[0] for h in hits]
                self.assertIn(expected_nonce, hit_nonces)
                self.assertGreater(best_diff, 2000.0)
                self.assertEqual(best_nonce, expected_nonce)

    def test_cpu_native_matches_python_low_diff(self):
        genesis_h76 = bb.build_genesis_header76()
        easy_target = bb.difficulty_to_target(1.0 / 65536.0)
        c_hits, _, _ = cpu_miner.mine_cpu_range(genesis_h76, easy_target, 50_000, 200_003, force_python=False)
        p_hits, _, _ = cpu_miner.mine_cpu_range(genesis_h76, easy_target, 50_000, 200_003, force_python=True)
        self.assertEqual([h[0] for h in c_hits], [h[0] for h in p_hits])
        self.assertGreater(len(c_hits), 0)

    def test_cpu_recovers_block_840000_and_exact_256bit_boundary(self):
        blk = bb.BLOCK_840000
        hdr76 = bb.serialize_header(
            blk["version"],
            bb.display_hex_to_internal(blk["prev_block_hash"]),
            bb.display_hex_to_internal(blk["merkle_root"]),
            blk["timestamp"],
            blk["nbits"],
            0,
        )[:76]
        expected_nonce = blk["nonce"]
        exact_hash = bb.dsha256(hdr76 + struct.pack("<I", expected_nonce))
        exact_int = bb.hash_bytes_to_int(exact_hash)

        # Verify odd/even offsets and exact 256-bit <= boundary (hash == target hits; hash - 1 misses!)
        for offset, count in ((0, 1), (1, 2), (1, 3), (3, 7)):
            start = (expected_nonce - offset) & 0xFFFFFFFF
            hits_eq, _, _ = cpu_miner.mine_cpu_range(hdr76, exact_int, start, count, force_python=False)
            self.assertEqual([h[0] for h in hits_eq], [expected_nonce])
            self.assertEqual(bb.internal_to_display_hex(hits_eq[0][1]), blk["expected_hash"])

            hits_lt, _, _ = cpu_miner.mine_cpu_range(hdr76, exact_int - 1, start, count, force_python=False)
            self.assertEqual(hits_lt, [])


class TestGPUGenesisRecovery(unittest.TestCase):
    def test_gpu_finds_genesis_nonce_all_vector_widths(self):
        devices = gpu_opencl.detect_gpu_devices()
        if not devices:
            self.skipTest("No OpenCL GPU detected on this machine")

        genesis_h76 = bb.build_genesis_header76()
        work = bb.prepare_header_work(genesis_h76)
        target = bb.nbits_to_target(bb.GENESIS_BLOCK["nbits"])
        expected_nonce = bb.GENESIS_BLOCK["nonce"]
        expected_w3 = bb.bswap32(expected_nonce)

        for vw in (1, 2, 4):
            with self.subTest(vec_width=vw):
                with gpu_opencl.OpenCLMiner(device_index=0, nonces_per_thread=64, vec_width=vw) as miner:
                    start_w3 = (expected_w3 - 987_654) & 0xFFFFFFFF
                    res = miner.mine_batch(work, target, start_nonce=start_w3, num_threads=32768, best_hi_threshold=0)
                    found = [h.nonce for h in res.hits]
                    self.assertIn(expected_nonce, found)
                    self.assertGreater(res.best_difficulty, 2000.0)
                    match = [h for h in res.hits if h.nonce == expected_nonce][0]
                    self.assertEqual(
                        bb.internal_to_display_hex(match.hash_internal),
                        bb.GENESIS_BLOCK["expected_hash"],
                    )

    def test_gpu_pipelined_double_buffer_recovers_genesis(self):
        devices = gpu_opencl.detect_gpu_devices()
        if not devices:
            self.skipTest("No OpenCL GPU detected on this machine")

        genesis_h76 = bb.build_genesis_header76()
        work = bb.prepare_header_work(genesis_h76)
        target = bb.nbits_to_target(bb.GENESIS_BLOCK["nbits"])
        expected_nonce = bb.GENESIS_BLOCK["nonce"]
        expected_w3 = bb.bswap32(expected_nonce)

        with gpu_opencl.OpenCLMiner(device_index=0, nonces_per_thread=64, vec_width=1) as miner:
            # Put Genesis in slot 1 while slot 0 sweeps an adjacent range simultaneously
            b0 = miner.submit_batch(work, target, start_w3=(expected_w3 - 3_000_000) & 0xFFFFFFFF, slot=0, num_threads=16384)
            b1 = miner.submit_batch(work, target, start_w3=(expected_w3 - 500_000) & 0xFFFFFFFF, slot=1, num_threads=16384)
            r0 = miner.collect_batch(b0)
            r1 = miner.collect_batch(b1)
            self.assertEqual(r0.hits, [])
            self.assertIn(expected_nonce, [h.nonce for h in r1.hits])

    def test_gpu_low_difficulty_target_no_early_exit_miss(self):
        devices = gpu_opencl.detect_gpu_devices()
        if not devices:
            self.skipTest("No OpenCL GPU detected on this machine")

        genesis_h76 = bb.build_genesis_header76()
        work = bb.prepare_header_work(genesis_h76)
        easy_target = bb.difficulty_to_target(1.0 / 65536.0)

        with gpu_opencl.OpenCLMiner(device_index=0, nonces_per_thread=64, vec_width=1) as miner:
            start_w3 = 100_000
            res = miner.mine_batch(work, easy_target, start_nonce=start_w3, num_threads=1024, best_hi_threshold=0)
            # Cross-check exact matching set against CPU over the exact same w3 range
            expected_hits = []
            for offset in range(res.hashes_checked):
                nonce = bb.bswap32((start_w3 + offset) & 0xFFFFFFFF)
                digest = bb.dsha256(work.header_with_nonce(nonce))
                if bb.hash_bytes_to_int(digest) <= easy_target:
                    expected_hits.append(nonce)
            self.assertEqual(sorted(h.nonce for h in res.hits), sorted(expected_hits))

    def test_gpu_recovers_block_840000_and_exact_256bit_boundary(self):
        devices = gpu_opencl.detect_gpu_devices()
        if not devices:
            self.skipTest("No OpenCL GPU detected on this machine")

        blk = bb.BLOCK_840000
        hdr76 = bb.serialize_header(
            blk["version"],
            bb.display_hex_to_internal(blk["prev_block_hash"]),
            bb.display_hex_to_internal(blk["merkle_root"]),
            blk["timestamp"],
            blk["nbits"],
            0,
        )[:76]
        work = bb.prepare_header_work(hdr76)
        expected_nonce = blk["nonce"]
        expected_w3 = bb.bswap32(expected_nonce)
        exact_hash = bb.dsha256(work.header_with_nonce(expected_nonce))
        exact_int = bb.hash_bytes_to_int(exact_hash)

        # Verify all 256 bits of our T2-skip reconstructed hash & comparator on GPU!
        with gpu_opencl.OpenCLMiner(device_index=0, nonces_per_thread=64, vec_width=1) as miner:
            start_w3 = (expected_w3 - 54_321) & 0xFFFFFFFF
            # Exact equality target == hash MUST find Block #840,000 nonce
            res_eq = miner.mine_batch(work, exact_int, start_nonce=start_w3, num_threads=2048, best_hi_threshold=0)
            self.assertEqual([h.nonce for h in res_eq.hits], [expected_nonce])
            self.assertEqual(bb.internal_to_display_hex(res_eq.hits[0].hash_internal), blk["expected_hash"])

            # Target == hash - 1 (differs ONLY in bit 0 of H0!) MUST reject it!
            res_lt = miner.mine_batch(work, exact_int - 1, start_nonce=start_w3, num_threads=2048, best_hi_threshold=0)
            self.assertEqual(res_lt.hits, [])


if __name__ == "__main__":
    unittest.main()
