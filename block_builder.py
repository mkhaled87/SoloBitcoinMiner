#!/usr/bin/env python3
"""
Core Bitcoin block-header math, SHA-256 midstate precomputation,
target/difficulty conversions, and coinbase/Merkle construction.

Pure Python standard library (zero external dependencies).
"""

from dataclasses import dataclass
import hashlib
import struct
from typing import List, Optional, Sequence, Tuple

MASK32 = 0xFFFFFFFF
DIFF1_TARGET = 0x00000000FFFF << 208  # Standard Bitcoin difficulty-1 target


def _first_n_primes(count: int) -> List[int]:
    primes: List[int] = []
    candidate = 2
    while len(primes) < count:
        is_prime = True
        limit = int(candidate ** 0.5)
        for p in primes:
            if p > limit:
                break
            if candidate % p == 0:
                is_prime = False
                break
        if is_prime:
            primes.append(candidate)
        candidate += 1
    return primes


def _frac_word(val: float) -> int:
    frac = val - int(val)
    return int(frac * (1 << 32)) & MASK32


_PRIMES_64 = _first_n_primes(64)
SHA256_IV: Tuple[int, ...] = tuple(_frac_word(p ** 0.5) for p in _PRIMES_64[:8])
SHA256_K: Tuple[int, ...] = tuple(_frac_word(p ** (1.0 / 3.0)) for p in _PRIMES_64)


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & MASK32)) & MASK32


def _sigma0(x: int) -> int:
    return _rotr32(x, 7) ^ _rotr32(x, 18) ^ (x >> 3)


def _sigma1(x: int) -> int:
    return _rotr32(x, 17) ^ _rotr32(x, 19) ^ (x >> 10)


def _big_sigma0(x: int) -> int:
    return _rotr32(x, 2) ^ _rotr32(x, 13) ^ _rotr32(x, 22)


def _big_sigma1(x: int) -> int:
    return _rotr32(x, 6) ^ _rotr32(x, 11) ^ _rotr32(x, 25)


def _ch(e: int, f: int, g: int) -> int:
    return (e & f) ^ ((~e & MASK32) & g)


def _maj(a: int, b: int, c: int) -> int:
    return (a & b) ^ (a & c) ^ (b & c)


def bswap32(x: int) -> int:
    return (
        ((x & 0x000000FF) << 24)
        | ((x & 0x0000FF00) << 8)
        | ((x & 0x00FF0000) >> 8)
        | ((x >> 24) & 0x000000FF)
    )


def dsha256(data: bytes) -> bytes:
    """Double SHA-256 (returns raw 32-byte internal byte order digest)."""
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def sha256_compress(state: Sequence[int], block64: bytes) -> Tuple[int, ...]:
    """Single 64-byte SHA-256 compression step returning 8 big-endian uint32 words."""
    if len(block64) != 64:
        raise ValueError(f"Expected 64-byte block, got {len(block64)}")

    w = list(struct.unpack(">16I", block64))
    for i in range(16, 64):
        w.append((_sigma1(w[i - 2]) + w[i - 7] + _sigma0(w[i - 15]) + w[i - 16]) & MASK32)

    a, b, c, d, e, f, g, h = state
    for i in range(64):
        t1 = (h + _big_sigma1(e) + _ch(e, f, g) + SHA256_K[i] + w[i]) & MASK32
        t2 = (_big_sigma0(a) + _maj(a, b, c)) & MASK32
        h = g
        g = f
        f = e
        e = (d + t1) & MASK32
        d = c
        c = b
        b = a
        a = (t1 + t2) & MASK32

    return (
        (state[0] + a) & MASK32,
        (state[1] + b) & MASK32,
        (state[2] + c) & MASK32,
        (state[3] + d) & MASK32,
        (state[4] + e) & MASK32,
        (state[5] + f) & MASK32,
        (state[6] + g) & MASK32,
        (state[7] + h) & MASK32,
    )


@dataclass(frozen=True)
class PreparedHeaderWork:
    """Precomputed SHA-256 state for an 80-byte Bitcoin block header (varying only nonce)."""

    header76: bytes                 # Bytes 0..75 of the 80-byte block header
    midstate: Tuple[int, ...]       # 8 uint32 words after compressing bytes 0..63
    w0: int                         # header[64:68] as big-endian uint32
    w1: int                         # header[68:72] as big-endian uint32 (ntime)
    w2: int                         # header[72:76] as big-endian uint32 (nbits)
    state_r3: Tuple[int, ...]       # (a3..h3) entering round 3 of Chunk 2
    r3_t1_base: int                 # h3 + S1(e3) + Ch(e3,f3,g3) + K[3]
    r3_t2: int                      # S0(a3) + Maj(a3,b3,c3)
    w16: int                        # s0(w1) + w0
    w17: int                        # s1(640) + s0(w2) + w1
    w18_base: int                   # s1(w16) + w2
    w19_base: int                   # s1(w17) + s0(0x80000000)

    def header_with_nonce(self, nonce: int) -> bytes:
        return self.header76 + struct.pack("<I", nonce & MASK32)


def prepare_header_work(header76: bytes) -> PreparedHeaderWork:
    """
    Precomputes the SHA-256 midstate for bytes 0..63 and executes rounds 0..2
    of Chunk 2 (bytes 64..75), plus nonce-independent schedule terms.
    """
    if len(header76) < 76:
        raise ValueError(f"Expected at least 76 header bytes, got {len(header76)}")
    h76 = header76[:76]

    midstate = sha256_compress(SHA256_IV, h76[:64])
    w0, w1, w2 = struct.unpack(">3I", h76[64:76])

    a, b, c, d, e, f, g, h = midstate
    for i, wi in enumerate((w0, w1, w2)):
        t1 = (h + _big_sigma1(e) + _ch(e, f, g) + SHA256_K[i] + wi) & MASK32
        t2 = (_big_sigma0(a) + _maj(a, b, c)) & MASK32
        h, g, f, e, d, c, b, a = g, f, e, (d + t1) & MASK32, c, b, a, (t1 + t2) & MASK32

    r3_t1_base = (h + _big_sigma1(e) + _ch(e, f, g) + SHA256_K[3]) & MASK32
    r3_t2 = (_big_sigma0(a) + _maj(a, b, c)) & MASK32

    w16 = (_sigma0(w1) + w0) & MASK32
    w17 = (_sigma1(0x00000280) + _sigma0(w2) + w1) & MASK32
    w18_base = (_sigma1(w16) + w2) & MASK32
    w19_base = (_sigma1(w17) + _sigma0(0x80000000)) & MASK32

    return PreparedHeaderWork(
        header76=h76,
        midstate=midstate,
        w0=w0,
        w1=w1,
        w2=w2,
        state_r3=(a, b, c, d, e, f, g, h),
        r3_t1_base=r3_t1_base,
        r3_t2=r3_t2,
        w16=w16,
        w17=w17,
        w18_base=w18_base,
        w19_base=w19_base,
    )


def serialize_header(
    version: int,
    prev_block_hash_internal: bytes,
    merkle_root_internal: bytes,
    timestamp: int,
    nbits: int,
    nonce: int = 0,
) -> bytes:
    """Packs an 80-byte Bitcoin block header."""
    if len(prev_block_hash_internal) != 32:
        raise ValueError("prev_block_hash_internal must be 32 bytes")
    if len(merkle_root_internal) != 32:
        raise ValueError("merkle_root_internal must be 32 bytes")
    return (
        struct.pack("<I", version & MASK32)
        + prev_block_hash_internal
        + merkle_root_internal
        + struct.pack("<III", timestamp & MASK32, nbits & MASK32, nonce & MASK32)
    )


def display_hex_to_internal(hex_str: str) -> bytes:
    """Converts a display-order (big-endian) Bitcoin hash hex string to internal 32-byte LE order."""
    raw = bytes.fromhex(hex_str)
    if len(raw) != 32:
        raise ValueError(f"Expected 32-byte hash hex, got {len(raw)} bytes")
    return raw[::-1]


def internal_to_display_hex(raw: bytes) -> str:
    """Converts internal 32-byte hash bytes to standard Bitcoin display hex."""
    return raw[::-1].hex()


def stratum_prevhash_to_internal(prevhash_hex: str) -> bytes:
    """
    Converts Stratum v1 `prevhash` hex string to Bitcoin header internal byte order.
    Stratum encodes prevhash as eight 4-byte words whose individual bytes are reversed
    relative to internal byte order.
    """
    raw = bytes.fromhex(prevhash_hex)
    if len(raw) != 32:
        raise ValueError(f"Expected 32-byte Stratum prevhash, got {len(raw)} bytes")
    return b"".join(raw[i : i + 4][::-1] for i in range(0, 32, 4))


def compute_merkle_root(coinbase_hash_internal: bytes, branch_hex_list: Sequence[str]) -> bytes:
    """Computes the 32-byte internal-order Merkle root from Stratum coinbase hash + branch."""
    cur = coinbase_hash_internal
    for branch_hex in branch_hex_list:
        cur = dsha256(cur + bytes.fromhex(branch_hex))
    return cur


def compute_merkle_root_from_txids(txids_internal: Sequence[bytes]) -> bytes:
    """Computes the 32-byte internal-order Merkle root for an ordered list of txids."""
    if not txids_internal:
        return b"\x00" * 32
    level = list(txids_internal)
    while len(level) > 1:
        if len(level) & 1:
            level.append(level[-1])
        next_level: List[bytes] = []
        for i in range(0, len(level), 2):
            next_level.append(dsha256(level[i] + level[i + 1]))
        level = next_level
    return level[0]


# ---------------------------------------------------------------------------
# Target & Difficulty Math
# ---------------------------------------------------------------------------

def nbits_to_target(nbits: int) -> int:
    """Decodes Bitcoin compact `nBits` into a 256-bit integer target."""
    exponent = (nbits >> 24) & 0xFF
    mantissa = nbits & 0x007FFFFF
    if nbits & 0x00800000:
        return 0
    if exponent <= 3:
        return mantissa >> (8 * (3 - exponent))
    return mantissa << (8 * (exponent - 3))


def nbits_to_difficulty(nbits: int) -> float:
    target = nbits_to_target(nbits)
    if target <= 0:
        return 0.0
    return DIFF1_TARGET / target


def difficulty_to_target(difficulty: float) -> int:
    """Converts Stratum pool difficulty (`pdiff`) into a 256-bit integer target."""
    if difficulty <= 0:
        return (1 << 256) - 1
    target = int(DIFF1_TARGET / difficulty)
    return min((1 << 256) - 1, max(1, target))


def hash_bytes_to_int(hash_internal: bytes) -> int:
    """Interprets a 32-byte internal double-SHA256 digest as a 256-bit little-endian integer."""
    return int.from_bytes(hash_internal, "little")


def hash_to_difficulty(hash_internal: bytes) -> float:
    h_int = hash_bytes_to_int(hash_internal)
    if h_int <= 0:
        return float("inf")
    return DIFF1_TARGET / h_int


def target_to_words_le(target: int) -> Tuple[int, ...]:
    """Splits a 256-bit integer target into eight uint32 words, LSB word first (`words[7]` = MSB)."""
    t = max(0, min((1 << 256) - 1, target))
    return tuple((t >> (32 * i)) & MASK32 for i in range(8))


def format_difficulty(diff: float) -> str:
    if diff <= 0:
        return "0"
    if diff < 1.0:
        return f"{diff:.4f}"
    if diff < 1_000:
        return f"{diff:.2f}"
    for suffix, scale in (("P", 1e15), ("T", 1e12), ("G", 1e9), ("M", 1e6), ("K", 1e3)):
        if diff >= scale:
            return f"{diff / scale:.2f} {suffix}"
    return f"{diff:,.0f}"


def format_hashrate(hps: float) -> str:
    if hps < 0:
        hps = 0.0
    for suffix, scale in (("PH/s", 1e15), ("TH/s", 1e12), ("GH/s", 1e9), ("MH/s", 1e6), ("KH/s", 1e3)):
        if hps >= scale:
            return f"{hps / scale:.2f} {suffix}"
    return f"{hps:.1f} H/s"


def format_hashes(count: int) -> str:
    for suffix, scale in (("PH", 1e15), ("TH", 1e12), ("GH", 1e9), ("MH", 1e6), ("KH", 1e3)):
        if count >= scale:
            return f"{count / scale:.2f} {suffix}"
    return f"{count:,}"


# ---------------------------------------------------------------------------
# Bitcoin Transaction & Address Script Helpers (for GBT RPC Solo Mode)
# ---------------------------------------------------------------------------

_BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_BECH32_GEN = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)


def encode_varint(n: int) -> bytes:
    if n < 0:
        raise ValueError("varint must be non-negative")
    if n < 0xFD:
        return struct.pack("<B", n)
    if n <= 0xFFFF:
        return b"\xfd" + struct.pack("<H", n)
    if n <= 0xFFFFFFFF:
        return b"\xfe" + struct.pack("<I", n)
    return b"\xff" + struct.pack("<Q", n)


def encode_bip34_height(height: int) -> bytes:
    """Encodes block height as minimal CScript push for BIP34 coinbase scriptSig."""
    if height == 0:
        return b"\x01\x00"
    raw = bytearray()
    v = height
    while v > 0:
        raw.append(v & 0xFF)
        v >>= 8
    if raw[-1] & 0x80:
        raw.append(0x00)
    return bytes([len(raw)]) + bytes(raw)


def _decode_base58check(addr: str) -> Tuple[int, bytes]:
    num = 0
    for ch in addr:
        idx = _BASE58_ALPHABET.find(ch)
        if idx < 0:
            raise ValueError(f"Invalid Base58 character in address: {ch!r}")
        num = num * 58 + idx

    leading_zeros = 0
    for ch in addr:
        if ch == "1":
            leading_zeros += 1
        else:
            break

    raw = num.to_bytes((num.bit_length() + 7) // 8, "big") if num else b""
    decoded = (b"\x00" * leading_zeros) + raw
    if len(decoded) < 5:
        raise ValueError("Base58Check payload too short")
    payload, checksum = decoded[:-4], decoded[-4:]
    if dsha256(payload)[:4] != checksum:
        raise ValueError("Invalid Base58Check checksum")
    return payload[0], payload[1:]


def _segwit_polymod(values: Sequence[int]) -> int:
    chk = 1
    for v in values:
        top = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ v
        for bit in range(5):
            if (top >> bit) & 1:
                chk ^= _BECH32_GEN[bit]
    return chk


def _decode_segwit_address(addr: str) -> Tuple[int, bytes]:
    lower = addr.lower()
    if addr != lower and addr != addr.upper():
        raise ValueError("Mixed-case Bech32 address")
    sep = lower.rfind("1")
    if sep < 1 or sep + 7 > len(lower):
        raise ValueError("Invalid Bech32 separator position")
    hrp = lower[:sep]
    if hrp not in ("bc", "tb", "bcrt"):
        raise ValueError(f"Unsupported Bech32 HRP: {hrp!r}")

    data: List[int] = []
    for ch in lower[sep + 1 :]:
        idx = _BECH32_CHARSET.find(ch)
        if idx < 0:
            raise ValueError(f"Invalid Bech32 character: {ch!r}")
        data.append(idx)

    hrp_expanded = [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp]
    residue = _segwit_polymod(hrp_expanded + data)
    witver = data[0]
    if witver == 0 and residue != 1:
        raise ValueError("Invalid Bech32 checksum for witness v0")
    if witver > 0 and residue != 0x2BC830A3:
        raise ValueError("Invalid Bech32m checksum for witness v1+")

    # Convert 5-bit groups (excluding version and 6-char checksum) into 8-bit bytes
    acc = 0
    bits = 0
    prog = bytearray()
    for val in data[1:-6]:
        acc = (acc << 5) | val
        bits += 5
        while bits >= 8:
            bits -= 8
            prog.append((acc >> bits) & 0xFF)
    if bits >= 5 or ((acc << (8 - bits)) & 0xFF) != 0:
        raise ValueError("Invalid Bech32 padding bits")
    if len(prog) < 2 or len(prog) > 40:
        raise ValueError("Invalid witness program length")
    if witver == 0 and len(prog) not in (20, 32):
        raise ValueError("Witness v0 program must be 20 or 32 bytes")
    return witver, bytes(prog)


def address_to_script_pubkey(address: str) -> bytes:
    """Converts a Bitcoin mainnet/testnet/regtest address into its scriptPubKey bytes."""
    addr = address.strip()
    if addr.lower().startswith(("bc1", "tb1", "bcrt1")):
        witver, prog = _decode_segwit_address(addr)
        op_ver = 0x00 if witver == 0 else (0x50 + witver)
        return bytes([op_ver, len(prog)]) + prog

    version, h160 = _decode_base58check(addr)
    if len(h160) != 20:
        raise ValueError("Expected 20-byte hash160 payload for Base58 address")
    if version in (0x00, 0x6F):  # Mainnet / Testnet P2PKH
        return b"\x76\xa9\x14" + h160 + b"\x88\xac"
    if version in (0x05, 0xC4):  # Mainnet / Testnet P2SH
        return b"\xa9\x14" + h160 + b"\x87"
    raise ValueError(f"Unsupported Base58 address version byte: 0x{version:02x}")


def build_gbt_coinbase_tx(
    height: int,
    coinbase_value: int,
    payout_script_pubkey: bytes,
    extra_nonce_bytes: bytes,
    coinbase_tag: bytes = b"/SoloBitcoinMiner/",
    witness_commitment_hex: Optional[str] = None,
) -> Tuple[bytes, bytes]:
    """
    Constructs a valid BIP34 (+ optional SegWit) coinbase transaction.
    Returns (full_tx_bytes_for_block, legacy_txid_internal_32B).
    """
    script_sig = encode_bip34_height(height) + coinbase_tag + extra_nonce_bytes
    if len(script_sig) < 2:
        script_sig += b"\x00"
    if len(script_sig) > 100:
        script_sig = script_sig[:100]

    outputs: List[bytes] = [
        struct.pack("<Q", coinbase_value)
        + encode_varint(len(payout_script_pubkey))
        + payout_script_pubkey
    ]
    if witness_commitment_hex:
        wc_script = bytes.fromhex(witness_commitment_hex)
        outputs.append(struct.pack("<Q", 0) + encode_varint(len(wc_script)) + wc_script)

    tx_version = struct.pack("<I", 2)
    tx_in = (
        b"\x01"
        + (b"\x00" * 32)
        + b"\xff\xff\xff\xff"
        + encode_varint(len(script_sig))
        + script_sig
        + b"\xff\xff\xff\xff"
    )
    tx_out = encode_varint(len(outputs)) + b"".join(outputs)
    tx_locktime = struct.pack("<I", 0)

    legacy_tx = tx_version + tx_in + tx_out + tx_locktime
    txid_internal = dsha256(legacy_tx)

    if witness_commitment_hex:
        # BIP141 SegWit coinbase witness: 1 stack item of 32 zero bytes
        witness = b"\x01\x20" + (b"\x00" * 32)
        full_tx = tx_version + b"\x00\x01" + tx_in + tx_out + witness + tx_locktime
    else:
        full_tx = legacy_tx

    return full_tx, txid_internal


# ---------------------------------------------------------------------------
# Built-In Verification Vectors (Genesis Block #0 & Mainnet Block #840,000)
# ---------------------------------------------------------------------------

GENESIS_BLOCK = {
    "height": 0,
    "version": 1,
    "prev_block_hash": "0" * 64,
    "merkle_root": "4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b",
    "timestamp": 1231006505,
    "nbits": 0x1D00FFFF,
    "nonce": 2083236893,
    "expected_hash": "000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f",
}

BLOCK_840000 = {
    "height": 840000,
    "version": 0x2A5FE000,
    "prev_block_hash": "0000000000000000000172014ba58d66455762add0512355ad651207918494ab",
    "merkle_root": "031b417c3a1828ddf3d6527fc210daafcc9218e81f98257f88d4d43bd7a5894f",
    "timestamp": 1713571767,
    "nbits": 0x17034219,
    "nonce": 3932395645,
    "expected_hash": "0000000000000000000320283a032748cef8227873ff4872689bf23f1cda83a5",
}


def build_genesis_header76() -> bytes:
    """Returns the 76-byte pre-nonce header of Bitcoin Genesis Block #0."""
    return serialize_header(
        version=GENESIS_BLOCK["version"],
        prev_block_hash_internal=display_hex_to_internal(GENESIS_BLOCK["prev_block_hash"]),
        merkle_root_internal=display_hex_to_internal(GENESIS_BLOCK["merkle_root"]),
        timestamp=GENESIS_BLOCK["timestamp"],
        nbits=GENESIS_BLOCK["nbits"],
        nonce=0,
    )[:76]
