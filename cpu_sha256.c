/*
 * SoloBitcoinMiner — Optional Native C Double-SHA256 CPU Accelerator
 *
 * Automatically compiled into a local shared library by cpu_miner.py when a C
 * compiler (cc/clang/gcc) is available; transparently falls back to pure-Python
 * hashlib otherwise.
 *
 * Backends:
 *  - ARMv8 Cryptography Extensions (Apple Silicon, Raspberry Pi 5, Jetson Orin, ARM64):
 *    Zero-spill 2-way interleaved hardware SHA-256 NEON loop loading K from L1 cache,
 *    plus Pass-2 final-quad vsha256hq_u32 skip on misses.
 *  - Portable C99 fallback (x86_64, Raspberry Pi 4, etc.):
 *    Midstate + Chunk 2 R3 precomputation + Pass-2 4-round T2-skip & Round-60 early exit.
 */

#include <stdint.h>
#include <stddef.h>

#if defined(__ARM_FEATURE_SHA2) && !defined(CPU_FORCE_SCALAR)
#include <arm_neon.h>
#define USE_ARMV8_SHA2 1
#endif

static inline uint32_t bswap32_u(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(x);
#else
    return ((x & 0x000000FFU) << 24)
         | ((x & 0x0000FF00U) << 8)
         | ((x & 0x00FF0000U) >> 8)
         | ((x & 0xFF000000U) >> 24);
#endif
}

static inline uint32_t rotr32_u(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32U - n));
}

static inline int hash_le_lte_target(const uint32_t h_le[8], const uint32_t target_le[8]) {
    for (int i = 7; i >= 0; --i) {
        if (h_le[i] != target_le[i]) {
            return h_le[i] < target_le[i];
        }
    }
    return 1;
}

#if defined(USE_ARMV8_SHA2)

#define ARM_SHA_QUAD(abcd, efgh, msg, kptr) do { \
    uint32x4_t _t = vaddq_u32((msg), vld1q_u32((kptr))); \
    uint32x4_t _old = (abcd); \
    (abcd) = vsha256hq_u32((abcd), (efgh), _t); \
    (efgh) = vsha256h2q_u32((efgh), _old, _t); \
} while (0)

#define ARM_SHA_QUAD2(aA, eA, mA, aB, eB, mB, kptr) do { \
    uint32x4_t _kv = vld1q_u32((kptr)); \
    uint32x4_t _tA = vaddq_u32((mA), _kv); \
    uint32x4_t _tB = vaddq_u32((mB), _kv); \
    uint32x4_t _oA = (aA); \
    uint32x4_t _oB = (aB); \
    (aA) = vsha256hq_u32((aA), (eA), _tA); \
    (aB) = vsha256hq_u32((aB), (eB), _tB); \
    (eA) = vsha256h2q_u32((eA), _oA, _tA); \
    (eB) = vsha256h2q_u32((eB), _oB, _tB); \
} while (0)

#define ARM_SHA_SU(m0, m1, m2, m3) \
    (m0) = vsha256su1q_u32(vsha256su0q_u32((m0), (m1)), (m2), (m3))

#define ARM_SHA_SU2(m0A, m1A, m2A, m3A, m0B, m1B, m2B, m3B) do { \
    (m0A) = vsha256su1q_u32(vsha256su0q_u32((m0A), (m1A)), (m2A), (m3A)); \
    (m0B) = vsha256su1q_u32(vsha256su0q_u32((m0B), (m1B)), (m2B), (m3B)); \
} while (0)

static inline void finish_arm_lane(
    uint32_t nonce,
    uint32x4_t abcd_60,
    uint32x4_t efgh_60,
    uint32x4_t t_15,
    uint32x4_t iv0,
    uint32x4_t iv1,
    const uint32_t *target_le,
    uint32_t target_hi,
    uint32_t *out_hit_nonces,
    int max_hits,
    int *hit_count,
    uint32_t *best_nonce,
    uint32_t *best_h7,
    uint32_t *best_h6
) {
    /* Only compute efgh_64 (skipping vsha256hq_u32 on misses) */
    uint32x4_t efgh_out = vaddq_u32(vsha256h2q_u32(efgh_60, abcd_60, t_15), iv1);
    uint32_t h7_le = bswap32_u(vgetq_lane_u32(efgh_out, 3));

    if (__builtin_expect(h7_le <= target_hi || h7_le <= *best_h7, 0)) {
        uint32_t h6_le = bswap32_u(vgetq_lane_u32(efgh_out, 2));
        if (h7_le < *best_h7 || (h7_le == *best_h7 && h6_le < *best_h6)) {
            *best_h7 = h7_le;
            *best_h6 = h6_le;
            *best_nonce = nonce;
        }
        if (h7_le <= target_hi) {
            uint32x4_t abcd_out = vaddq_u32(vsha256hq_u32(abcd_60, efgh_60, t_15), iv0);
            uint32_t h_le[8];
            h_le[0] = bswap32_u(vgetq_lane_u32(abcd_out, 0));
            h_le[1] = bswap32_u(vgetq_lane_u32(abcd_out, 1));
            h_le[2] = bswap32_u(vgetq_lane_u32(abcd_out, 2));
            h_le[3] = bswap32_u(vgetq_lane_u32(abcd_out, 3));
            h_le[4] = bswap32_u(vgetq_lane_u32(efgh_out, 0));
            h_le[5] = bswap32_u(vgetq_lane_u32(efgh_out, 1));
            h_le[6] = h6_le;
            h_le[7] = h7_le;
            if (hash_le_lte_target(h_le, target_le) && *hit_count < max_hits) {
                out_hit_nonces[(*hit_count)++] = nonce;
            }
        }
    }
}

int mine_sha256d_cpu_batch(
    const uint32_t *iv,
    const uint32_t *k_tab,
    const uint32_t *midstate,
    const uint32_t *tail3,          /* w0, w1, w2 */
    const uint32_t *state_r3,       /* unused in ARMv8 quad path */
    const uint32_t *pre6,           /* unused in ARMv8 quad path */
    const uint32_t *target_le,
    uint32_t start_nonce,
    uint32_t count,
    uint32_t *out_hit_nonces,
    int max_hits,
    uint32_t *out_best_nonce,
    uint32_t *out_best_h7_le,
    uint32_t *out_best_h6_le
) {
    (void)state_r3;
    (void)pre6;

    const uint32x4_t iv0 = vld1q_u32(&iv[0]);
    const uint32x4_t iv1 = vld1q_u32(&iv[4]);
    const uint32x4_t mid0 = vld1q_u32(&midstate[0]);
    const uint32x4_t mid1 = vld1q_u32(&midstate[4]);

    const uint32_t pad80_arr[4] = { 0x80000000U, 0U, 0U, 0U };
    const uint32_t zero_arr[4]  = { 0U, 0U, 0U, 0U };
    const uint32_t p1_len_arr[4] = { 0U, 0U, 0U, 0x00000280U };
    const uint32_t p2_len_arr[4] = { 0U, 0U, 0U, 0x00000100U };
    const uint32x4_t pad80_vec = vld1q_u32(pad80_arr);
    const uint32x4_t zero_vec  = vld1q_u32(zero_arr);
    const uint32x4_t p1_len_vec = vld1q_u32(p1_len_arr);
    const uint32x4_t p2_len_vec = vld1q_u32(p2_len_arr);

    const uint32_t base_m0_arr[4] = { tail3[0], tail3[1], tail3[2], 0U };
    const uint32x4_t base_m0 = vld1q_u32(base_m0_arr);

    const uint32_t target_hi = target_le[7];
    uint32_t best_h7 = 0xFFFFFFFFU;
    uint32_t best_h6 = 0xFFFFFFFFU;
    uint32_t best_nonce = start_nonce;
    int hit_count = 0;

    /* Zero-spill 2-way interleaved loop (26/32 NEON registers live; K loaded from L1) */
    uint32_t i = 0;
    for (; i + 1 < count; i += 2) {
        uint32_t nA = start_nonce + i;
        uint32_t nB = nA + 1U;

        uint32x4_t m0A = vsetq_lane_u32(bswap32_u(nA), base_m0, 3);
        uint32x4_t m0B = vsetq_lane_u32(bswap32_u(nB), base_m0, 3);
        uint32x4_t m1A = pad80_vec,  m1B = pad80_vec;
        uint32x4_t m2A = zero_vec,   m2B = zero_vec;
        uint32x4_t m3A = p1_len_vec, m3B = p1_len_vec;

        uint32x4_t aA = mid0, eA = mid1;
        uint32x4_t aB = mid0, eB = mid1;

        ARM_SHA_QUAD2(aA, eA, m0A, aB, eB, m0B, &k_tab[ 0]); ARM_SHA_SU2(m0A, m1A, m2A, m3A, m0B, m1B, m2B, m3B);
        ARM_SHA_QUAD2(aA, eA, m1A, aB, eB, m1B, &k_tab[ 4]); ARM_SHA_SU2(m1A, m2A, m3A, m0A, m1B, m2B, m3B, m0B);
        ARM_SHA_QUAD2(aA, eA, m2A, aB, eB, m2B, &k_tab[ 8]); ARM_SHA_SU2(m2A, m3A, m0A, m1A, m2B, m3B, m0B, m1B);
        ARM_SHA_QUAD2(aA, eA, m3A, aB, eB, m3B, &k_tab[12]); ARM_SHA_SU2(m3A, m0A, m1A, m2A, m3B, m0B, m1B, m2B);

        ARM_SHA_QUAD2(aA, eA, m0A, aB, eB, m0B, &k_tab[16]); ARM_SHA_SU2(m0A, m1A, m2A, m3A, m0B, m1B, m2B, m3B);
        ARM_SHA_QUAD2(aA, eA, m1A, aB, eB, m1B, &k_tab[20]); ARM_SHA_SU2(m1A, m2A, m3A, m0A, m1B, m2B, m3B, m0B);
        ARM_SHA_QUAD2(aA, eA, m2A, aB, eB, m2B, &k_tab[24]); ARM_SHA_SU2(m2A, m3A, m0A, m1A, m2B, m3B, m0B, m1B);
        ARM_SHA_QUAD2(aA, eA, m3A, aB, eB, m3B, &k_tab[28]); ARM_SHA_SU2(m3A, m0A, m1A, m2A, m3B, m0B, m1B, m2B);

        ARM_SHA_QUAD2(aA, eA, m0A, aB, eB, m0B, &k_tab[32]); ARM_SHA_SU2(m0A, m1A, m2A, m3A, m0B, m1B, m2B, m3B);
        ARM_SHA_QUAD2(aA, eA, m1A, aB, eB, m1B, &k_tab[36]); ARM_SHA_SU2(m1A, m2A, m3A, m0A, m1B, m2B, m3B, m0B);
        ARM_SHA_QUAD2(aA, eA, m2A, aB, eB, m2B, &k_tab[40]); ARM_SHA_SU2(m2A, m3A, m0A, m1A, m2B, m3B, m0B, m1B);
        ARM_SHA_QUAD2(aA, eA, m3A, aB, eB, m3B, &k_tab[44]); ARM_SHA_SU2(m3A, m0A, m1A, m2A, m3B, m0B, m1B, m2B);

        ARM_SHA_QUAD2(aA, eA, m0A, aB, eB, m0B, &k_tab[48]);
        ARM_SHA_QUAD2(aA, eA, m1A, aB, eB, m1B, &k_tab[52]);
        ARM_SHA_QUAD2(aA, eA, m2A, aB, eB, m2B, &k_tab[56]);
        ARM_SHA_QUAD2(aA, eA, m3A, aB, eB, m3B, &k_tab[60]);

        /* Pass 2 */
        m0A = vaddq_u32(aA, mid0); m0B = vaddq_u32(aB, mid0);
        m1A = vaddq_u32(eA, mid1); m1B = vaddq_u32(eB, mid1);
        m2A = pad80_vec;           m2B = pad80_vec;
        m3A = p2_len_vec;          m3B = p2_len_vec;

        aA = iv0; eA = iv1;
        aB = iv0; eB = iv1;

        ARM_SHA_QUAD2(aA, eA, m0A, aB, eB, m0B, &k_tab[ 0]); ARM_SHA_SU2(m0A, m1A, m2A, m3A, m0B, m1B, m2B, m3B);
        ARM_SHA_QUAD2(aA, eA, m1A, aB, eB, m1B, &k_tab[ 4]); ARM_SHA_SU2(m1A, m2A, m3A, m0A, m1B, m2B, m3B, m0B);
        ARM_SHA_QUAD2(aA, eA, m2A, aB, eB, m2B, &k_tab[ 8]); ARM_SHA_SU2(m2A, m3A, m0A, m1A, m2B, m3B, m0B, m1B);
        ARM_SHA_QUAD2(aA, eA, m3A, aB, eB, m3B, &k_tab[12]); ARM_SHA_SU2(m3A, m0A, m1A, m2A, m3B, m0B, m1B, m2B);

        ARM_SHA_QUAD2(aA, eA, m0A, aB, eB, m0B, &k_tab[16]); ARM_SHA_SU2(m0A, m1A, m2A, m3A, m0B, m1B, m2B, m3B);
        ARM_SHA_QUAD2(aA, eA, m1A, aB, eB, m1B, &k_tab[20]); ARM_SHA_SU2(m1A, m2A, m3A, m0A, m1B, m2B, m3B, m0B);
        ARM_SHA_QUAD2(aA, eA, m2A, aB, eB, m2B, &k_tab[24]); ARM_SHA_SU2(m2A, m3A, m0A, m1A, m2B, m3B, m0B, m1B);
        ARM_SHA_QUAD2(aA, eA, m3A, aB, eB, m3B, &k_tab[28]); ARM_SHA_SU2(m3A, m0A, m1A, m2A, m3B, m0B, m1B, m2B);

        ARM_SHA_QUAD2(aA, eA, m0A, aB, eB, m0B, &k_tab[32]); ARM_SHA_SU2(m0A, m1A, m2A, m3A, m0B, m1B, m2B, m3B);
        ARM_SHA_QUAD2(aA, eA, m1A, aB, eB, m1B, &k_tab[36]); ARM_SHA_SU2(m1A, m2A, m3A, m0A, m1B, m2B, m3B, m0B);
        ARM_SHA_QUAD2(aA, eA, m2A, aB, eB, m2B, &k_tab[40]); ARM_SHA_SU2(m2A, m3A, m0A, m1A, m2B, m3B, m0B, m1B);
        ARM_SHA_QUAD2(aA, eA, m3A, aB, eB, m3B, &k_tab[44]); ARM_SHA_SU2(m3A, m0A, m1A, m2A, m3B, m0B, m1B, m2B);

        ARM_SHA_QUAD2(aA, eA, m0A, aB, eB, m0B, &k_tab[48]);
        ARM_SHA_QUAD2(aA, eA, m1A, aB, eB, m1B, &k_tab[52]);
        ARM_SHA_QUAD2(aA, eA, m2A, aB, eB, m2B, &k_tab[56]);

        /* Final quad (rounds 60..63): defer vsha256hq_u32 inside finish_arm_lane */
        uint32x4_t kv15 = vld1q_u32(&k_tab[60]);
        uint32x4_t t15A = vaddq_u32(m3A, kv15);
        uint32x4_t t15B = vaddq_u32(m3B, kv15);

        finish_arm_lane(nA, aA, eA, t15A, iv0, iv1, target_le, target_hi, out_hit_nonces, max_hits, &hit_count, &best_nonce, &best_h7, &best_h6);
        finish_arm_lane(nB, aB, eB, t15B, iv0, iv1, target_le, target_hi, out_hit_nonces, max_hits, &hit_count, &best_nonce, &best_h7, &best_h6);
    }

    /* Odd tail nonce */
    if (i < count) {
        uint32_t nonce = start_nonce + i;
        uint32x4_t m0 = vsetq_lane_u32(bswap32_u(nonce), base_m0, 3);
        uint32x4_t m1 = pad80_vec, m2 = zero_vec, m3 = p1_len_vec;
        uint32x4_t abcd = mid0, efgh = mid1;

        ARM_SHA_QUAD(abcd, efgh, m0, &k_tab[ 0]); ARM_SHA_SU(m0, m1, m2, m3);
        ARM_SHA_QUAD(abcd, efgh, m1, &k_tab[ 4]); ARM_SHA_SU(m1, m2, m3, m0);
        ARM_SHA_QUAD(abcd, efgh, m2, &k_tab[ 8]); ARM_SHA_SU(m2, m3, m0, m1);
        ARM_SHA_QUAD(abcd, efgh, m3, &k_tab[12]); ARM_SHA_SU(m3, m0, m1, m2);
        ARM_SHA_QUAD(abcd, efgh, m0, &k_tab[16]); ARM_SHA_SU(m0, m1, m2, m3);
        ARM_SHA_QUAD(abcd, efgh, m1, &k_tab[20]); ARM_SHA_SU(m1, m2, m3, m0);
        ARM_SHA_QUAD(abcd, efgh, m2, &k_tab[24]); ARM_SHA_SU(m2, m3, m0, m1);
        ARM_SHA_QUAD(abcd, efgh, m3, &k_tab[28]); ARM_SHA_SU(m3, m0, m1, m2);
        ARM_SHA_QUAD(abcd, efgh, m0, &k_tab[32]); ARM_SHA_SU(m0, m1, m2, m3);
        ARM_SHA_QUAD(abcd, efgh, m1, &k_tab[36]); ARM_SHA_SU(m1, m2, m3, m0);
        ARM_SHA_QUAD(abcd, efgh, m2, &k_tab[40]); ARM_SHA_SU(m2, m3, m0, m1);
        ARM_SHA_QUAD(abcd, efgh, m3, &k_tab[44]); ARM_SHA_SU(m3, m0, m1, m2);
        ARM_SHA_QUAD(abcd, efgh, m0, &k_tab[48]);
        ARM_SHA_QUAD(abcd, efgh, m1, &k_tab[52]);
        ARM_SHA_QUAD(abcd, efgh, m2, &k_tab[56]);
        ARM_SHA_QUAD(abcd, efgh, m3, &k_tab[60]);

        m0 = vaddq_u32(abcd, mid0);
        m1 = vaddq_u32(efgh, mid1);
        m2 = pad80_vec;
        m3 = p2_len_vec;
        abcd = iv0; efgh = iv1;

        ARM_SHA_QUAD(abcd, efgh, m0, &k_tab[ 0]); ARM_SHA_SU(m0, m1, m2, m3);
        ARM_SHA_QUAD(abcd, efgh, m1, &k_tab[ 4]); ARM_SHA_SU(m1, m2, m3, m0);
        ARM_SHA_QUAD(abcd, efgh, m2, &k_tab[ 8]); ARM_SHA_SU(m2, m3, m0, m1);
        ARM_SHA_QUAD(abcd, efgh, m3, &k_tab[12]); ARM_SHA_SU(m3, m0, m1, m2);
        ARM_SHA_QUAD(abcd, efgh, m0, &k_tab[16]); ARM_SHA_SU(m0, m1, m2, m3);
        ARM_SHA_QUAD(abcd, efgh, m1, &k_tab[20]); ARM_SHA_SU(m1, m2, m3, m0);
        ARM_SHA_QUAD(abcd, efgh, m2, &k_tab[24]); ARM_SHA_SU(m2, m3, m0, m1);
        ARM_SHA_QUAD(abcd, efgh, m3, &k_tab[28]); ARM_SHA_SU(m3, m0, m1, m2);
        ARM_SHA_QUAD(abcd, efgh, m0, &k_tab[32]); ARM_SHA_SU(m0, m1, m2, m3);
        ARM_SHA_QUAD(abcd, efgh, m1, &k_tab[36]); ARM_SHA_SU(m1, m2, m3, m0);
        ARM_SHA_QUAD(abcd, efgh, m2, &k_tab[40]); ARM_SHA_SU(m2, m3, m0, m1);
        ARM_SHA_QUAD(abcd, efgh, m3, &k_tab[44]); ARM_SHA_SU(m3, m0, m1, m2);
        ARM_SHA_QUAD(abcd, efgh, m0, &k_tab[48]);
        ARM_SHA_QUAD(abcd, efgh, m1, &k_tab[52]);
        ARM_SHA_QUAD(abcd, efgh, m2, &k_tab[56]);

        uint32x4_t t15 = vaddq_u32(m3, vld1q_u32(&k_tab[60]));
        finish_arm_lane(nonce, abcd, efgh, t15, iv0, iv1, target_le, target_hi, out_hit_nonces, max_hits, &hit_count, &best_nonce, &best_h7, &best_h6);
    }

    *out_best_nonce = best_nonce;
    *out_best_h7_le = best_h7;
    *out_best_h6_le = best_h6;
    return hit_count;
}

#else

/* Portable C99 fallback: Midstate + R3 precomp + Pass-2 4-round T2-skip & Round-60 early exit */
#define S0(x)  (rotr32_u((x), 7U)  ^ rotr32_u((x), 18U) ^ ((x) >> 3U))
#define S1(x)  (rotr32_u((x), 17U) ^ rotr32_u((x), 19U) ^ ((x) >> 10U))
#define BS0(x) (rotr32_u((x), 2U)  ^ rotr32_u((x), 13U) ^ rotr32_u((x), 22U))
#define BS1(x) (rotr32_u((x), 6U)  ^ rotr32_u((x), 11U) ^ rotr32_u((x), 25U))
#define CH(e,f,g)  (((e) & (f)) ^ (~(e) & (g)))
#define MAJ(a,b,c) (((a) & (b)) ^ ((a) & (c)) ^ ((b) & (c)))

int mine_sha256d_cpu_batch(
    const uint32_t *iv,
    const uint32_t *k_tab,
    const uint32_t *midstate,
    const uint32_t *tail3,
    const uint32_t *state_r3,
    const uint32_t *pre6,
    const uint32_t *target_le,
    uint32_t start_nonce,
    uint32_t count,
    uint32_t *out_hit_nonces,
    int max_hits,
    uint32_t *out_best_nonce,
    uint32_t *out_best_h7_le,
    uint32_t *out_best_h6_le
) {
    (void)tail3;
    const uint32_t target_hi = target_le[7];
    uint32_t best_h7 = 0xFFFFFFFFU;
    uint32_t best_h6 = 0xFFFFFFFFU;
    uint32_t best_nonce = start_nonce;
    int hit_count = 0;

    for (uint32_t iter = 0; iter < count; ++iter) {
        uint32_t nonce = start_nonce + iter;
        uint32_t w3 = bswap32_u(nonce);

        uint32_t W[64];
        W[0] = 0; W[1] = 0; W[2] = 0; W[3] = w3;
        W[4] = 0x80000000U;
        for (int i = 5; i < 15; ++i) W[i] = 0U;
        W[15] = 0x00000280U;
        W[16] = pre6[2];
        W[17] = pre6[3];
        W[18] = pre6[4] + S0(w3);
        W[19] = pre6[5] + w3;
        for (int i = 20; i < 64; ++i) {
            W[i] = S1(W[i - 2]) + W[i - 7] + S0(W[i - 15]) + W[i - 16];
        }

        uint32_t a = state_r3[0], b = state_r3[1], c = state_r3[2], d = state_r3[3];
        uint32_t e = state_r3[4], f = state_r3[5], g = state_r3[6], h = state_r3[7];
        {
            uint32_t t1 = pre6[0] + w3;
            d += t1;
            h = t1 + pre6[1];
            uint32_t tmp = h; h = g; g = f; f = e; e = d; d = c; c = b; b = a; a = tmp;
        }
        for (int i = 4; i < 64; ++i) {
            uint32_t t1 = h + BS1(e) + CH(e, f, g) + k_tab[i] + W[i];
            uint32_t t2 = BS0(a) + MAJ(a, b, c);
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }

        uint32_t W2[64];
        W2[0] = midstate[0] + a;
        W2[1] = midstate[1] + b;
        W2[2] = midstate[2] + c;
        W2[3] = midstate[3] + d;
        W2[4] = midstate[4] + e;
        W2[5] = midstate[5] + f;
        W2[6] = midstate[6] + g;
        W2[7] = midstate[7] + h;
        W2[8] = 0x80000000U;
        for (int i = 9; i < 15; ++i) W2[i] = 0U;
        W2[15] = 0x00000100U;
        for (int i = 16; i < 61; ++i) {
            W2[i] = S1(W2[i - 2]) + W2[i - 7] + S0(W2[i - 15]) + W2[i - 16];
        }

        a = iv[0]; b = iv[1]; c = iv[2]; d = iv[3];
        e = iv[4]; f = iv[5]; g = iv[6]; h = iv[7];
        for (int i = 0; i < 57; ++i) {
            uint32_t t1 = h + BS1(e) + CH(e, f, g) + k_tab[i] + W2[i];
            uint32_t t2 = BS0(a) + MAJ(a, b, c);
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }

        /* Rounds 57..60: Skip T2 (BS0 + MAJ) on hot path */
        uint32_t a57 = a, b57 = b, c57 = c;
        uint32_t t1_57 = h + BS1(e) + CH(e, f, g) + k_tab[57] + W2[57];
        uint32_t e58 = d + t1_57;
        uint32_t t1_58 = g + BS1(e58) + CH(e58, e, f) + k_tab[58] + W2[58];
        uint32_t e59 = c57 + t1_58;
        uint32_t t1_59 = f + BS1(e59) + CH(e59, e58, e) + k_tab[59] + W2[59];
        uint32_t e60 = b57 + t1_59;
        uint32_t t1_60 = e + BS1(e60) + CH(e60, e59, e58) + k_tab[60] + W2[60];
        uint32_t e61 = a57 + t1_60;

        uint32_t h7_le = bswap32_u(iv[7] + e61);
        if (h7_le <= target_hi || h7_le <= best_h7) {
            uint32_t a58 = t1_57 + BS0(a57) + MAJ(a57, b57, c57);
            uint32_t a59 = t1_58 + BS0(a58) + MAJ(a58, a57, b57);
            uint32_t a60 = t1_59 + BS0(a59) + MAJ(a59, a58, a57);
            uint32_t a61 = t1_60 + BS0(a60) + MAJ(a60, a59, a58);

            a = a61; b = a60; c = a59; d = a58;
            e = e61; f = e60; g = e59; h = e58;
            for (int i = 61; i < 64; ++i) {
                W2[i] = S1(W2[i - 2]) + W2[i - 7] + S0(W2[i - 15]) + W2[i - 16];
                uint32_t t1 = h + BS1(e) + CH(e, f, g) + k_tab[i] + W2[i];
                uint32_t t2 = BS0(a) + MAJ(a, b, c);
                h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
            }
            uint32_t h6_le = bswap32_u(iv[6] + g);
            if (h7_le < best_h7 || (h7_le == best_h7 && h6_le < best_h6)) {
                best_h7 = h7_le;
                best_h6 = h6_le;
                best_nonce = nonce;
            }
            if (h7_le <= target_hi) {
                uint32_t h_le[8];
                h_le[0] = bswap32_u(iv[0] + a);
                h_le[1] = bswap32_u(iv[1] + b);
                h_le[2] = bswap32_u(iv[2] + c);
                h_le[3] = bswap32_u(iv[3] + d);
                h_le[4] = bswap32_u(iv[4] + e);
                h_le[5] = bswap32_u(iv[5] + f);
                h_le[6] = h6_le;
                h_le[7] = h7_le;
                if (hash_le_lte_target(h_le, target_le) && hit_count < max_hits) {
                    out_hit_nonces[hit_count++] = nonce;
                }
            }
        }
    }

    *out_best_nonce = best_nonce;
    *out_best_h7_le = best_h7;
    *out_best_h6_le = best_h6;
    return hit_count;
}

#endif

const char *cpu_miner_backend_name(void) {
#if defined(USE_ARMV8_SHA2)
    return "C/ARMv8-SHA2";
#else
    return "C/Scalar-O3";
#endif
}
