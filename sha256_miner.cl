/*
 * SoloBitcoinMiner — Optimized OpenCL 1.2 Double-SHA256 Mining Kernel
 *
 * Pure Algorithmic Optimizations:
 *  1. CPU-precomputed Chunk 1 midstate + Chunk 2 rounds 0..2 + partial schedule terms
 *  2. CPU-folded Round 4 (g3 + K_04 + 0x80000000) & Round 5 (f3 + K_05) constants
 *  3. Zero bswap32 in hot loop: sweeps big-endian W[3] directly, byte-swaps only on hits
 *  4. 16 explicit named registers (w0..w15) — zero local/private array indexing spills
 *  5. Specialized Pass 1 (W[20..31]) and Pass 2 (W[16..31]) schedules skipping zero words
 *  6. Precomputed Pass 2 Round 0 constants + hardware rotate()/bitselect() Ch/Maj
 *  7. Pass 2 4-round T2-skip (Rounds 57..60 skip BIG_SIGMA0 + MAJ + a-update on misses)
 *  8. Pass 2 Round-60 K_60+IV7 folding + early exit (Rounds 61..63 skipped on misses)
 */

#ifndef NONCES_PER_THREAD
#define NONCES_PER_THREAD 128U
#endif

#ifndef VEC_WIDTH
#define VEC_WIDTH 1
#endif

#ifndef MAX_HITS
#define MAX_HITS 64U
#endif

#if VEC_WIDTH == 4
typedef uint4 vuint;
#define VEC_BROADCAST(x) ((uint4)(x))
#define VEC_LANE_OFFSETS ((uint4)(0U, 1U, 2U, 3U))
#elif VEC_WIDTH == 2
typedef uint2 vuint;
#define VEC_BROADCAST(x) ((uint2)(x))
#define VEC_LANE_OFFSETS ((uint2)(0U, 1U))
#else
typedef uint vuint;
#define VEC_BROADCAST(x) (x)
#define VEC_LANE_OFFSETS (0U)
#endif

inline uint bswap32_scalar(uint x) {
    return ((x & 0x000000FFU) << 24)
         | ((x & 0x0000FF00U) << 8)
         | ((x & 0x00FF0000U) >> 8)
         | ((x & 0xFF000000U) >> 24);
}

inline vuint bswap32_vec(vuint x) {
    return ((x & (vuint)0x000000FFU) << 24)
         | ((x & (vuint)0x0000FF00U) << 8)
         | ((x & (vuint)0x00FF0000U) >> 8)
         | ((x & (vuint)0xFF000000U) >> 24);
}

#define ROTR(x, n)      rotate((x), (vuint)(32U - (n)))
#define SIGMA0(x)       (ROTR((x), 7U) ^ ROTR((x), 18U) ^ ((x) >> 3U))
#define SIGMA1(x)       (ROTR((x), 17U) ^ ROTR((x), 19U) ^ ((x) >> 10U))
#define BIG_SIGMA0(x)   (ROTR((x), 2U) ^ ROTR((x), 13U) ^ ROTR((x), 22U))
#define BIG_SIGMA1(x)   (ROTR((x), 6U) ^ ROTR((x), 11U) ^ ROTR((x), 25U))
#define CH(e, f, g)     bitselect((g), (f), (e))
#define MAJ(a, b, c)    bitselect((a), (c), (a) ^ (b))

#define ROTR_S(x, n)    rotate((x), (uint)(32U - (n)))
#define BS0_S(x)        (ROTR_S((x), 2U) ^ ROTR_S((x), 13U) ^ ROTR_S((x), 22U))
#define BS1_S(x)        (ROTR_S((x), 6U) ^ ROTR_S((x), 11U) ^ ROTR_S((x), 25U))
#define CH_S(e, f, g)   bitselect((g), (f), (e))
#define MAJ_S(a, b, c)  bitselect((a), (c), (a) ^ (b))

#define SHA_ROUND(a, b, c, d, e, f, g, h, k, w) do { \
    vuint _t1 = (h) + BIG_SIGMA1(e) + CH((e), (f), (g)) + (vuint)(k) + (w); \
    vuint _t2 = BIG_SIGMA0(a) + MAJ((a), (b), (c)); \
    (d) += _t1; \
    (h) = _t1 + _t2; \
} while (0)

#define SHA_ROUND_CONST_W(a, b, c, d, e, f, g, h, kw) do { \
    vuint _t1 = (h) + BIG_SIGMA1(e) + CH((e), (f), (g)) + (vuint)(kw); \
    vuint _t2 = BIG_SIGMA0(a) + MAJ((a), (b), (c)); \
    (d) += _t1; \
    (h) = _t1 + _t2; \
} while (0)

#define SHA_ROUND_PRE_HK(a, b, c, d, e, f, g, h_dst, hk_val) do { \
    vuint _t1 = (hk_val) + BIG_SIGMA1(e) + CH((e), (f), (g)); \
    vuint _t2 = BIG_SIGMA0(a) + MAJ((a), (b), (c)); \
    (d) += _t1; \
    (h_dst) = _t1 + _t2; \
} while (0)

#define SHA_ROUND_S(a, b, c, d, e, f, g, h, k, w) do { \
    uint _t1 = (h) + BS1_S(e) + CH_S((e), (f), (g)) + (k) + (w); \
    uint _t2 = BS0_S(a) + MAJ_S((a), (b), (c)); \
    (d) += _t1; \
    (h) = _t1 + _t2; \
} while (0)

#define EXPAND_REG(dst, wm2, wm7, wm15) \
    (dst) = SIGMA1(wm2) + (wm7) + SIGMA0(wm15) + (dst)

#define ROUND_REG(a, b, c, d, e, f, g, h, dst, wm2, wm7, wm15, k) do { \
    EXPAND_REG(dst, wm2, wm7, wm15); \
    SHA_ROUND(a, b, c, d, e, f, g, h, k, dst); \
} while (0)

/*
 * Reconstructs the 4 skipped T2 values from Rounds 57..60 and executes Rounds 61..63
 * on a rare candidate lane that passed the Round-60 H2[7] early-exit check.
 */
inline void finish_and_record_lane(
    uint w3_be,
    uint a_r60, uint b_r60, uint c_r60, uint e_r60, uint f_r60, uint g_r60, uint h57,
    uint t1_60_iv,
    uint w61, uint w62, uint w63,
    uint8 target,
    uint best_hi_threshold,
    __global uint *hits,
    __global volatile uint *hit_count,
    __global uint *best_candidates,
    __global volatile uint *best_count
) {
    uint nonce = bswap32_scalar(w3_be);
    uint t1_60 = t1_60_iv - SHA256_IV_7;

    // Exact reconstruction of Rounds 57..60 `a` registers skipped on hot path
    uint a57 = a_r60 - e_r60;
    uint b57 = b_r60 - f_r60;
    uint a58 = g_r60 + BS0_S(h57) + MAJ_S(h57, a57, b57);
    uint a59 = f_r60 + BS0_S(a58) + MAJ_S(a58, h57, a57);
    uint a60 = e_r60 + BS0_S(a59) + MAJ_S(a59, a58, h57);
    uint a61 = t1_60 + BS0_S(a60) + MAJ_S(a60, a59, a58);

    uint ra = a61;
    uint rb = a60;
    uint rc = a59;
    uint rd = a58;
    uint re = h57 + t1_60;
    uint rf = a_r60;
    uint rg = b_r60;
    uint rh = c_r60;

    SHA_ROUND_S(ra, rb, rc, rd, re, rf, rg, rh, SHA256_K_61, w61);
    SHA_ROUND_S(rh, ra, rb, rc, rd, re, rf, rg, SHA256_K_62, w62);
    SHA_ROUND_S(rg, rh, ra, rb, rc, rd, re, rf, SHA256_K_63, w63);

    uint H0 = bswap32_scalar(SHA256_IV_0 + rf);
    uint H1 = bswap32_scalar(SHA256_IV_1 + rg);
    uint H2 = bswap32_scalar(SHA256_IV_2 + rh);
    uint H3 = bswap32_scalar(SHA256_IV_3 + ra);
    uint H4 = bswap32_scalar(SHA256_IV_4 + rb);
    uint H5 = bswap32_scalar(SHA256_IV_5 + rc);
    uint H6 = bswap32_scalar(SHA256_IV_6 + rd);
    uint H7 = bswap32_scalar(SHA256_IV_7 + re);

    if (H7 <= best_hi_threshold) {
        uint bslot = atomic_inc(best_count);
        if (bslot < MAX_HITS) {
            uint base = bslot * 3U;
            best_candidates[base + 0U] = nonce;
            best_candidates[base + 1U] = H7;
            best_candidates[base + 2U] = H6;
        }
    }

    int is_hit = 0;
    if (H7 != target.s7) { is_hit = (H7 < target.s7); }
    else if (H6 != target.s6) { is_hit = (H6 < target.s6); }
    else if (H5 != target.s5) { is_hit = (H5 < target.s5); }
    else if (H4 != target.s4) { is_hit = (H4 < target.s4); }
    else if (H3 != target.s3) { is_hit = (H3 < target.s3); }
    else if (H2 != target.s2) { is_hit = (H2 < target.s2); }
    else if (H1 != target.s1) { is_hit = (H1 < target.s1); }
    else { is_hit = (H0 <= target.s0); }

    if (is_hit) {
        uint slot = atomic_inc(hit_count);
        if (slot < MAX_HITS) {
            uint base = slot * 9U;
            hits[base + 0U] = nonce;
            hits[base + 1U] = H0;
            hits[base + 2U] = H1;
            hits[base + 3U] = H2;
            hits[base + 4U] = H3;
            hits[base + 5U] = H4;
            hits[base + 6U] = H5;
            hits[base + 7U] = H6;
            hits[base + 8U] = H7;
        }
    }
}

__kernel void mine_sha256d(
    const uint8 mid,          // Chunk 1 midstate[0..7]
    const uint8 r3,           // s0..s5: a3..f3, s6: g3+K04+0x80000000, s7: f3+K05
    const uint8 pre,          // s0:r3_t1_base, s1:r3_t2, s2:w16, s3:w17, s4:w18_base, s5:w19_base, s6:start_w3_be, s7:best_hi_threshold
    const uint8 target,       // 256-bit target in 8 LE uint32 words (s7 = MSB)
    __global uint *hits,
    __global volatile uint *hit_count,
    __global uint *best_candidates,
    __global volatile uint *best_count
) {
    const uint gid = (uint)get_global_id(0);
    const uint base_w3 = pre.s6 + gid * (NONCES_PER_THREAD * (uint)VEC_WIDTH);
    const uint best_hi_threshold = pre.s7;
    const uint effective_hi = (target.s7 > best_hi_threshold) ? target.s7 : best_hi_threshold;

    for (uint iter = 0U; iter < NONCES_PER_THREAD; ++iter) {
        vuint w3_be = VEC_BROADCAST(base_w3 + iter * (uint)VEC_WIDTH) + VEC_LANE_OFFSETS;

        // -------------------------------------------------------------------
        // Pass 1: Chunk 2 SHA-256 (starting at Round 3)
        // -------------------------------------------------------------------
        vuint a = VEC_BROADCAST(r3.s0);
        vuint b = VEC_BROADCAST(r3.s1);
        vuint c = VEC_BROADCAST(r3.s2);
        vuint d = VEC_BROADCAST(r3.s3);
        vuint e = VEC_BROADCAST(r3.s4);
        vuint f = VEC_BROADCAST(r3.s5);
        vuint g;
        vuint h;

        // Round 3
        {
            vuint t1 = VEC_BROADCAST(pre.s0) + w3_be;
            d += t1;
            h = t1 + VEC_BROADCAST(pre.s1);
        }

        // Rounds 4 & 5 use CPU-folded h_reg + K + W constants (r3.s6, r3.s7)
        SHA_ROUND_PRE_HK(h, a, b, c, d, e, f, g, VEC_BROADCAST(r3.s6));
        SHA_ROUND_PRE_HK(g, h, a, b, c, d, e, f, VEC_BROADCAST(r3.s7));

        // Rounds 6..15 (constant padding words)
        SHA_ROUND_CONST_W(f, g, h, a, b, c, d, e, SHA256_K_06);
        SHA_ROUND_CONST_W(e, f, g, h, a, b, c, d, SHA256_K_07);

        SHA_ROUND_CONST_W(d, e, f, g, h, a, b, c, SHA256_K_08);
        SHA_ROUND_CONST_W(c, d, e, f, g, h, a, b, SHA256_K_09);
        SHA_ROUND_CONST_W(b, c, d, e, f, g, h, a, SHA256_K_10);
        SHA_ROUND_CONST_W(a, b, c, d, e, f, g, h, SHA256_K_11);

        SHA_ROUND_CONST_W(h, a, b, c, d, e, f, g, SHA256_K_12);
        SHA_ROUND_CONST_W(g, h, a, b, c, d, e, f, SHA256_K_13);
        SHA_ROUND_CONST_W(f, g, h, a, b, c, d, e, SHA256_K_14);
        SHA_ROUND_CONST_W(e, f, g, h, a, b, c, d, SHA256_K_15 + 0x00000280U);

        // Explicit 16-register message schedule (zero array indexing!)
        vuint w0  = VEC_BROADCAST(pre.s2);                       // W[16]
        vuint w1  = VEC_BROADCAST(pre.s3);                       // W[17]
        vuint w2  = VEC_BROADCAST(pre.s4) + SIGMA0(w3_be);       // W[18]
        vuint w3  = VEC_BROADCAST(pre.s5) + w3_be;               // W[19]

        SHA_ROUND(d, e, f, g, h, a, b, c, SHA256_K_16, w0);
        SHA_ROUND(c, d, e, f, g, h, a, b, SHA256_K_17, w1);
        SHA_ROUND(b, c, d, e, f, g, h, a, SHA256_K_18, w2);
        SHA_ROUND(a, b, c, d, e, f, g, h, SHA256_K_19, w3);

        // Specialized Rounds 20..31 skipping zero W[5..14] terms
        vuint w4  = SIGMA1(w2) + (vuint)0x80000000U;             // W[20]
        SHA_ROUND(h, a, b, c, d, e, f, g, SHA256_K_20, w4);
        vuint w5  = SIGMA1(w3);                                  // W[21]
        SHA_ROUND(g, h, a, b, c, d, e, f, SHA256_K_21, w5);
        vuint w6  = SIGMA1(w4) + (vuint)0x00000280U;             // W[22]
        SHA_ROUND(f, g, h, a, b, c, d, e, SHA256_K_22, w6);
        vuint w7  = SIGMA1(w5) + w0;                             // W[23]
        SHA_ROUND(e, f, g, h, a, b, c, d, SHA256_K_23, w7);

        vuint w8  = SIGMA1(w6) + w1;                             // W[24]
        SHA_ROUND(d, e, f, g, h, a, b, c, SHA256_K_24, w8);
        vuint w9  = SIGMA1(w7) + w2;                             // W[25]
        SHA_ROUND(c, d, e, f, g, h, a, b, SHA256_K_25, w9);
        vuint w10 = SIGMA1(w8) + w3;                             // W[26]
        SHA_ROUND(b, c, d, e, f, g, h, a, SHA256_K_26, w10);
        vuint w11 = SIGMA1(w9) + w4;                             // W[27]
        SHA_ROUND(a, b, c, d, e, f, g, h, SHA256_K_27, w11);

        vuint w12 = SIGMA1(w10) + w5;                            // W[28]
        SHA_ROUND(h, a, b, c, d, e, f, g, SHA256_K_28, w12);
        vuint w13 = SIGMA1(w11) + w6;                            // W[29]
        SHA_ROUND(g, h, a, b, c, d, e, f, SHA256_K_29, w13);
        vuint w14 = SIGMA1(w12) + w7 + (vuint)SHA256_S0_640;     // W[30]
        SHA_ROUND(f, g, h, a, b, c, d, e, SHA256_K_30, w14);
        vuint w15 = SIGMA1(w13) + w8 + SIGMA0(w0) + (vuint)0x00000280U; // W[31]
        SHA_ROUND(e, f, g, h, a, b, c, d, SHA256_K_31, w15);

        // Full Rounds 32..63
        ROUND_REG(d, e, f, g, h, a, b, c, w0,  w14, w9,  w1,  SHA256_K_32);
        ROUND_REG(c, d, e, f, g, h, a, b, w1,  w15, w10, w2,  SHA256_K_33);
        ROUND_REG(b, c, d, e, f, g, h, a, w2,  w0,  w11, w3,  SHA256_K_34);
        ROUND_REG(a, b, c, d, e, f, g, h, w3,  w1,  w12, w4,  SHA256_K_35);
        ROUND_REG(h, a, b, c, d, e, f, g, w4,  w2,  w13, w5,  SHA256_K_36);
        ROUND_REG(g, h, a, b, c, d, e, f, w5,  w3,  w14, w6,  SHA256_K_37);
        ROUND_REG(f, g, h, a, b, c, d, e, w6,  w4,  w15, w7,  SHA256_K_38);
        ROUND_REG(e, f, g, h, a, b, c, d, w7,  w5,  w0,  w8,  SHA256_K_39);

        ROUND_REG(d, e, f, g, h, a, b, c, w8,  w6,  w1,  w9,  SHA256_K_40);
        ROUND_REG(c, d, e, f, g, h, a, b, w9,  w7,  w2,  w10, SHA256_K_41);
        ROUND_REG(b, c, d, e, f, g, h, a, w10, w8,  w3,  w11, SHA256_K_42);
        ROUND_REG(a, b, c, d, e, f, g, h, w11, w9,  w4,  w12, SHA256_K_43);
        ROUND_REG(h, a, b, c, d, e, f, g, w12, w10, w5,  w13, SHA256_K_44);
        ROUND_REG(g, h, a, b, c, d, e, f, w13, w11, w6,  w14, SHA256_K_45);
        ROUND_REG(f, g, h, a, b, c, d, e, w14, w12, w7,  w15, SHA256_K_46);
        ROUND_REG(e, f, g, h, a, b, c, d, w15, w13, w8,  w0,  SHA256_K_47);

        ROUND_REG(d, e, f, g, h, a, b, c, w0,  w14, w9,  w1,  SHA256_K_48);
        ROUND_REG(c, d, e, f, g, h, a, b, w1,  w15, w10, w2,  SHA256_K_49);
        ROUND_REG(b, c, d, e, f, g, h, a, w2,  w0,  w11, w3,  SHA256_K_50);
        ROUND_REG(a, b, c, d, e, f, g, h, w3,  w1,  w12, w4,  SHA256_K_51);
        ROUND_REG(h, a, b, c, d, e, f, g, w4,  w2,  w13, w5,  SHA256_K_52);
        ROUND_REG(g, h, a, b, c, d, e, f, w5,  w3,  w14, w6,  SHA256_K_53);
        ROUND_REG(f, g, h, a, b, c, d, e, w6,  w4,  w15, w7,  SHA256_K_54);
        ROUND_REG(e, f, g, h, a, b, c, d, w7,  w5,  w0,  w8,  SHA256_K_55);

        ROUND_REG(d, e, f, g, h, a, b, c, w8,  w6,  w1,  w9,  SHA256_K_56);
        ROUND_REG(c, d, e, f, g, h, a, b, w9,  w7,  w2,  w10, SHA256_K_57);
        ROUND_REG(b, c, d, e, f, g, h, a, w10, w8,  w3,  w11, SHA256_K_58);
        ROUND_REG(a, b, c, d, e, f, g, h, w11, w9,  w4,  w12, SHA256_K_59);
        ROUND_REG(h, a, b, c, d, e, f, g, w12, w10, w5,  w13, SHA256_K_60);
        ROUND_REG(g, h, a, b, c, d, e, f, w13, w11, w6,  w14, SHA256_K_61);
        ROUND_REG(f, g, h, a, b, c, d, e, w14, w12, w7,  w15, SHA256_K_62);
        ROUND_REG(e, f, g, h, a, b, c, d, w15, w13, w8,  w0,  SHA256_K_63);

        // Pass 1 output -> Pass 2 W[0..7]
        w0 = VEC_BROADCAST(mid.s0) + d;
        w1 = VEC_BROADCAST(mid.s1) + e;
        w2 = VEC_BROADCAST(mid.s2) + f;
        w3 = VEC_BROADCAST(mid.s3) + g;
        w4 = VEC_BROADCAST(mid.s4) + h;
        w5 = VEC_BROADCAST(mid.s5) + a;
        w6 = VEC_BROADCAST(mid.s6) + b;
        w7 = VEC_BROADCAST(mid.s7) + c;

        // -------------------------------------------------------------------
        // Pass 2: SHA-256 of 32-byte Pass 1 digest
        // -------------------------------------------------------------------
        a = (vuint)SHA256_IV_0;
        b = (vuint)SHA256_IV_1;
        c = (vuint)SHA256_IV_2;
        e = (vuint)SHA256_IV_4;
        f = (vuint)SHA256_IV_5;
        g = (vuint)SHA256_IV_6;
        {
            vuint t1 = (vuint)SHA256_P2_R0_T1 + w0;
            d = (vuint)SHA256_IV_3 + t1;
            h = t1 + (vuint)SHA256_P2_R0_T2;
        }

        // Rounds 1..7
        SHA_ROUND(h, a, b, c, d, e, f, g, SHA256_K_01, w1);
        SHA_ROUND(g, h, a, b, c, d, e, f, SHA256_K_02, w2);
        SHA_ROUND(f, g, h, a, b, c, d, e, SHA256_K_03, w3);
        SHA_ROUND(e, f, g, h, a, b, c, d, SHA256_K_04, w4);
        SHA_ROUND(d, e, f, g, h, a, b, c, SHA256_K_05, w5);
        SHA_ROUND(c, d, e, f, g, h, a, b, SHA256_K_06, w6);
        SHA_ROUND(b, c, d, e, f, g, h, a, SHA256_K_07, w7);

        // Rounds 8..15 (constant padding)
        SHA_ROUND_CONST_W(a, b, c, d, e, f, g, h, SHA256_K_08 + 0x80000000U);
        SHA_ROUND_CONST_W(h, a, b, c, d, e, f, g, SHA256_K_09);
        SHA_ROUND_CONST_W(g, h, a, b, c, d, e, f, SHA256_K_10);
        SHA_ROUND_CONST_W(f, g, h, a, b, c, d, e, SHA256_K_11);
        SHA_ROUND_CONST_W(e, f, g, h, a, b, c, d, SHA256_K_12);
        SHA_ROUND_CONST_W(d, e, f, g, h, a, b, c, SHA256_K_13);
        SHA_ROUND_CONST_W(c, d, e, f, g, h, a, b, SHA256_K_14);
        SHA_ROUND_CONST_W(b, c, d, e, f, g, h, a, SHA256_K_15 + 0x00000100U);

        // Specialized Rounds 16..31 skipping zero W[9..14] terms
        w0 = SIGMA0(w1) + w0;
        SHA_ROUND(a, b, c, d, e, f, g, h, SHA256_K_16, w0);
        w1 = (vuint)SHA256_S1_256 + SIGMA0(w2) + w1;
        SHA_ROUND(h, a, b, c, d, e, f, g, SHA256_K_17, w1);
        w2 = SIGMA1(w0) + SIGMA0(w3) + w2;
        SHA_ROUND(g, h, a, b, c, d, e, f, SHA256_K_18, w2);
        w3 = SIGMA1(w1) + SIGMA0(w4) + w3;
        SHA_ROUND(f, g, h, a, b, c, d, e, SHA256_K_19, w3);
        w4 = SIGMA1(w2) + SIGMA0(w5) + w4;
        SHA_ROUND(e, f, g, h, a, b, c, d, SHA256_K_20, w4);
        w5 = SIGMA1(w3) + SIGMA0(w6) + w5;
        SHA_ROUND(d, e, f, g, h, a, b, c, SHA256_K_21, w5);
        w6 = SIGMA1(w4) + (vuint)0x00000100U + SIGMA0(w7) + w6;
        SHA_ROUND(c, d, e, f, g, h, a, b, SHA256_K_22, w6);
        w7 = SIGMA1(w5) + w0 + (vuint)SHA256_S0_80000000 + w7;
        SHA_ROUND(b, c, d, e, f, g, h, a, SHA256_K_23, w7);

        w8  = SIGMA1(w6) + w1 + (vuint)0x80000000U;
        SHA_ROUND(a, b, c, d, e, f, g, h, SHA256_K_24, w8);
        w9  = SIGMA1(w7) + w2;
        SHA_ROUND(h, a, b, c, d, e, f, g, SHA256_K_25, w9);
        w10 = SIGMA1(w8) + w3;
        SHA_ROUND(g, h, a, b, c, d, e, f, SHA256_K_26, w10);
        w11 = SIGMA1(w9) + w4;
        SHA_ROUND(f, g, h, a, b, c, d, e, SHA256_K_27, w11);
        w12 = SIGMA1(w10) + w5;
        SHA_ROUND(e, f, g, h, a, b, c, d, SHA256_K_28, w12);
        w13 = SIGMA1(w11) + w6;
        SHA_ROUND(d, e, f, g, h, a, b, c, SHA256_K_29, w13);
        w14 = SIGMA1(w12) + w7 + (vuint)SHA256_S0_256;
        SHA_ROUND(c, d, e, f, g, h, a, b, SHA256_K_30, w14);
        w15 = SIGMA1(w13) + w8 + SIGMA0(w0) + (vuint)0x00000100U;
        SHA_ROUND(b, c, d, e, f, g, h, a, SHA256_K_31, w15);

        // Full Rounds 32..56
        ROUND_REG(a, b, c, d, e, f, g, h, w0,  w14, w9,  w1,  SHA256_K_32);
        ROUND_REG(h, a, b, c, d, e, f, g, w1,  w15, w10, w2,  SHA256_K_33);
        ROUND_REG(g, h, a, b, c, d, e, f, w2,  w0,  w11, w3,  SHA256_K_34);
        ROUND_REG(f, g, h, a, b, c, d, e, w3,  w1,  w12, w4,  SHA256_K_35);
        ROUND_REG(e, f, g, h, a, b, c, d, w4,  w2,  w13, w5,  SHA256_K_36);
        ROUND_REG(d, e, f, g, h, a, b, c, w5,  w3,  w14, w6,  SHA256_K_37);
        ROUND_REG(c, d, e, f, g, h, a, b, w6,  w4,  w15, w7,  SHA256_K_38);
        ROUND_REG(b, c, d, e, f, g, h, a, w7,  w5,  w0,  w8,  SHA256_K_39);

        ROUND_REG(a, b, c, d, e, f, g, h, w8,  w6,  w1,  w9,  SHA256_K_40);
        ROUND_REG(h, a, b, c, d, e, f, g, w9,  w7,  w2,  w10, SHA256_K_41);
        ROUND_REG(g, h, a, b, c, d, e, f, w10, w8,  w3,  w11, SHA256_K_42);
        ROUND_REG(f, g, h, a, b, c, d, e, w11, w9,  w4,  w12, SHA256_K_43);
        ROUND_REG(e, f, g, h, a, b, c, d, w12, w10, w5,  w13, SHA256_K_44);
        ROUND_REG(d, e, f, g, h, a, b, c, w13, w11, w6,  w14, SHA256_K_45);
        ROUND_REG(c, d, e, f, g, h, a, b, w14, w12, w7,  w15, SHA256_K_46);
        ROUND_REG(b, c, d, e, f, g, h, a, w15, w13, w8,  w0,  SHA256_K_47);

        ROUND_REG(a, b, c, d, e, f, g, h, w0,  w14, w9,  w1,  SHA256_K_48);
        ROUND_REG(h, a, b, c, d, e, f, g, w1,  w15, w10, w2,  SHA256_K_49);
        ROUND_REG(g, h, a, b, c, d, e, f, w2,  w0,  w11, w3,  SHA256_K_50);
        ROUND_REG(f, g, h, a, b, c, d, e, w3,  w1,  w12, w4,  SHA256_K_51);
        ROUND_REG(e, f, g, h, a, b, c, d, w4,  w2,  w13, w5,  SHA256_K_52);
        ROUND_REG(d, e, f, g, h, a, b, c, w5,  w3,  w14, w6,  SHA256_K_53);
        ROUND_REG(c, d, e, f, g, h, a, b, w6,  w4,  w15, w7,  SHA256_K_54);
        ROUND_REG(b, c, d, e, f, g, h, a, w7,  w5,  w0,  w8,  SHA256_K_55);

        ROUND_REG(a, b, c, d, e, f, g, h, w8,  w6,  w1,  w9,  SHA256_K_56);

        // Rounds 57..60: Skip T2 (BIG_SIGMA0 + MAJ) completely on hot path!
        // Only T1 is needed to compute exact H2[7] = h57 + t1_60 + IV7.
        EXPAND_REG(w9, w7, w2, w10);
        {
            vuint t1 = g + BIG_SIGMA1(d) + CH(d, e, f) + (vuint)SHA256_K_57 + w9;
            c += t1;
            g = t1;
        }
        EXPAND_REG(w10, w8, w3, w11);
        {
            vuint t1 = f + BIG_SIGMA1(c) + CH(c, d, e) + (vuint)SHA256_K_58 + w10;
            b += t1;
            f = t1;
        }
        EXPAND_REG(w11, w9, w4, w12);
        {
            vuint t1 = e + BIG_SIGMA1(b) + CH(b, c, d) + (vuint)SHA256_K_59 + w11;
            a += t1;
            e = t1;
        }
        EXPAND_REG(w12, w10, w5, w13);
        vuint t1_60_iv = d + BIG_SIGMA1(a) + CH(a, b, c) + (vuint)(SHA256_K_60 + SHA256_IV_7) + w12;
        vuint h7_be = h + t1_60_iv;

        int any_candidate = 0;
        if (effective_hi == 0U) {
#if VEC_WIDTH == 4
            any_candidate = (h7_be.s0 == 0U) | (h7_be.s1 == 0U) | (h7_be.s2 == 0U) | (h7_be.s3 == 0U);
#elif VEC_WIDTH == 2
            any_candidate = (h7_be.s0 == 0U) | (h7_be.s1 == 0U);
#else
            any_candidate = (h7_be == 0U);
#endif
        } else {
            vuint h7_le = bswap32_vec(h7_be);
#if VEC_WIDTH == 4
            any_candidate = (h7_le.s0 <= effective_hi) | (h7_le.s1 <= effective_hi)
                          | (h7_le.s2 <= effective_hi) | (h7_le.s3 <= effective_hi);
#elif VEC_WIDTH == 2
            any_candidate = (h7_le.s0 <= effective_hi) | (h7_le.s1 <= effective_hi);
#else
            any_candidate = (h7_le <= effective_hi);
#endif
        }

        if (!any_candidate) {
            continue;
        }

        // Expand final 3 schedule words only on rare candidate hits
        EXPAND_REG(w13, w11, w6, w14);
        EXPAND_REG(w14, w12, w7, w15);
        EXPAND_REG(w15, w13, w8, w0);

#if VEC_WIDTH == 4
        if (bswap32_scalar(h7_be.s0) <= effective_hi) {
            finish_and_record_lane(w3_be.s0, a.s0, b.s0, c.s0, e.s0, f.s0, g.s0, h.s0, t1_60_iv.s0,
                                   w13.s0, w14.s0, w15.s0, target, best_hi_threshold,
                                   hits, hit_count, best_candidates, best_count);
        }
        if (bswap32_scalar(h7_be.s1) <= effective_hi) {
            finish_and_record_lane(w3_be.s1, a.s1, b.s1, c.s1, e.s1, f.s1, g.s1, h.s1, t1_60_iv.s1,
                                   w13.s1, w14.s1, w15.s1, target, best_hi_threshold,
                                   hits, hit_count, best_candidates, best_count);
        }
        if (bswap32_scalar(h7_be.s2) <= effective_hi) {
            finish_and_record_lane(w3_be.s2, a.s2, b.s2, c.s2, e.s2, f.s2, g.s2, h.s2, t1_60_iv.s2,
                                   w13.s2, w14.s2, w15.s2, target, best_hi_threshold,
                                   hits, hit_count, best_candidates, best_count);
        }
        if (bswap32_scalar(h7_be.s3) <= effective_hi) {
            finish_and_record_lane(w3_be.s3, a.s3, b.s3, c.s3, e.s3, f.s3, g.s3, h.s3, t1_60_iv.s3,
                                   w13.s3, w14.s3, w15.s3, target, best_hi_threshold,
                                   hits, hit_count, best_candidates, best_count);
        }
#elif VEC_WIDTH == 2
        if (bswap32_scalar(h7_be.s0) <= effective_hi) {
            finish_and_record_lane(w3_be.s0, a.s0, b.s0, c.s0, e.s0, f.s0, g.s0, h.s0, t1_60_iv.s0,
                                   w13.s0, w14.s0, w15.s0, target, best_hi_threshold,
                                   hits, hit_count, best_candidates, best_count);
        }
        if (bswap32_scalar(h7_be.s1) <= effective_hi) {
            finish_and_record_lane(w3_be.s1, a.s1, b.s1, c.s1, e.s1, f.s1, g.s1, h.s1, t1_60_iv.s1,
                                   w13.s1, w14.s1, w15.s1, target, best_hi_threshold,
                                   hits, hit_count, best_candidates, best_count);
        }
#else
        finish_and_record_lane(w3_be, a, b, c, e, f, g, h, t1_60_iv,
                               w13, w14, w15, target, best_hi_threshold,
                               hits, hit_count, best_candidates, best_count);
#endif
    }
}
