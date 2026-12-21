// QSA: the attention layers' block selection (included by kernels.cu), as llama.cpp's qwen4exp graph builds it.
// Blocks of QSA_POOL positions in order; a block's key is the mean of its members' raw indexer keys, RMS-normed and
// rotated to its first member's position, kept in f16 (the cache type). A row at position p sees the complete
// blocks [0, (p + 1) / 4) and always attends its tail, the last (p + 1) % 4 positions; it scores the visible blocks
// with its indexer query (4 heads, each RMS-normed and rotated to p): sum over heads of relu(q_h . k) / sqrt(128),
// and keeps the QSA_TOP highest (the lower block on a tie; llama.cpp's CUDA top-k takes tied blocks in atomic order,
// so any choice among exact ties is one it can make). With QSA_TOP or fewer visible blocks every block is kept: the
// attention is dense. Every card computes the same selection from the same inputs.
namespace {

constexpr int QSA_POOL = 4, QSA_TOP = QSA_TOP_K / QSA_POOL, QSA_DIM = QSA_KEY, QSA_ROT = NROT;
static_assert(QSA_DIM % 16 == 0 && QSA_ROT <= QSA_DIM && QSA_TOP_K % QSA_POOL == 0,
              "the score tiles take QSA_DIM in sixteens, the rotary must fit a key, and top_k must divide into whole pools");
constexpr int QSA_ROWS = QSA_HEADS * QSA_DIM + QSA_DIM;   // the projection's rows: q (QSA_HEADS heads), then k

constexpr int QSA_MAXSEL = QSA_TOP * QSA_POOL + QSA_POOL - 1;

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((unsigned) h << 16); }

// y[t][r] = W_r . x[t] for the QSA_ROWS rows (r < QSA_HEADS * QSA_DIM: wq row r, else wk row r - that many), bf16 weights,
// f32 activations; a warp per row
template <int T>
__global__ void __launch_bounds__(256) k_idx_proj(const uint16_t* __restrict__ wq, const uint16_t* __restrict__ wk,
                                                 const float* __restrict__ x, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    if (r >= QSA_ROWS) return;
    const uint16_t* w = r < QSA_HEADS * QSA_DIM ? wq + (size_t) r * N : wk + (size_t) (r - QSA_HEADS * QSA_DIM) * N;
    float acc[T] = {};
#pragma unroll 4
    for (int c = lane * 2; c < N; c += 64) {
        const unsigned wv = *reinterpret_cast<const unsigned*>(w + c);
        const float w0 = bf16f((uint16_t) (wv & 0xffffu)), w1 = bf16f((uint16_t) (wv >> 16));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float2 xv = *reinterpret_cast<const float2*>(x + (size_t) t * N + c);
            acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, acc[t]));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = wsum(acc[t]);
        if (lane == 0) y[(size_t) t * QSA_ROWS + r] = v;
    }
}

// x (QSA_DIM values, one per thread): RMS norm with w, then NEOX rotary on the first QSA_ROT dims at pos
__device__ __forceinline__ float idx_norm_rope(float v, const float* w, int pos, float eps, const Rope& base, float* sh, float* buf) {
    const int i = threadIdx.x;
    const float ms = block_sum(v * v, sh) / (float) QSA_DIM;
    const float y = v * rsqrtf(ms + eps) * w[i];
    buf[i] = y;
    __syncthreads();
    float out = y;
    if (i < QSA_ROT) {
        const int k = i % (QSA_ROT / 2);
        const float theta = (float) rope_pos(base, pos, k) * rope_unit_freq(base, k, QSA_ROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        sn *= base.mscale; cs *= base.mscale;
        const float x0 = buf[k], x1 = buf[k + QSA_ROT / 2];
        out = i < QSA_ROT / 2 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    __syncthreads();
    return out;
}

// block (row t, part): part < 4: indexer query head `part` normed and rotated into q; part 4: the raw key into the ring
__global__ void __launch_bounds__(QSA_DIM) k_idx_prep(const float* __restrict__ y, const float* __restrict__ qn, __half* ring, int ring_rows,
                                                      float* __restrict__ q, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x, p = *pos0p + t;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    const float* yt = y + (size_t) t * QSA_ROWS;
    if (part < QSA_HEADS) {
        q[(size_t) t * QSA_HEADS * QSA_DIM + part * QSA_DIM + i] =
            idx_norm_rope(yt[part * QSA_DIM + i], qn, p, eps, base, sh, buf);
    } else {
        ring[(size_t) (p % ring_rows) * QSA_DIM + i] = __float2half_rn(yt[QSA_HEADS * QSA_DIM + i]);
    }
}

// a row whose position completes a block pools it: the mean of the members' raw keys (f16), normed, rotated to the
// first member, stored f16
__global__ void __launch_bounds__(QSA_DIM) k_idx_pool(const __half* ring, int ring_rows, const float* __restrict__ kn, __half* pooled, KvPages g,
                                                      const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, i = threadIdx.x, p = *pos0p + t;
    if ((p + 1) % QSA_POOL != 0) return;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    float v = 0.f;
#pragma unroll
    for (int m = 0; m < QSA_POOL; ++m) v += __half2float(ring[(size_t) ((p - (QSA_POOL - 1) + m) % ring_rows) * QSA_DIM + i]);
    v *= 1.0f / (float) QSA_POOL;
    const int j = (p + 1) / QSA_POOL - 1;
    pooled[kvp_block(g, j) + i] = __float2half_rn(idx_norm_rope(v, kn, p - (QSA_POOL - 1), eps, base, sh, buf));
}

// k_idx_prep and k_idx_pool in one launch: parts 0 .. QSA_HEADS as k_idx_prep's, part QSA_HEADS + 1 k_idx_pool's, which
// takes the window's own raw keys from y (rounded to f16 as the ring holds them) and the earlier ones from the ring
__global__ void __launch_bounds__(QSA_DIM) k_idx_prep_pool(const float* __restrict__ y, const float* __restrict__ qn,
                                                           const float* __restrict__ kn, __half* ring, int ring_rows, float* __restrict__ q,
                                                           __half* pooled, KvPages g, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x, pos0 = *pos0p, p = pos0 + t;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    const float* yt = y + (size_t) t * QSA_ROWS;
    if (part < QSA_HEADS) {
        q[(size_t) t * QSA_HEADS * QSA_DIM + part * QSA_DIM + i] = idx_norm_rope(yt[part * QSA_DIM + i], qn, p, eps, base, sh, buf);
    } else if (part == QSA_HEADS) {
        ring[(size_t) (p % ring_rows) * QSA_DIM + i] = __float2half_rn(yt[QSA_HEADS * QSA_DIM + i]);
    } else {
        if ((p + 1) % QSA_POOL != 0) return;
        float v = 0.f;
#pragma unroll
        for (int m = 0; m < QSA_POOL; ++m) {
            const int pm = p - (QSA_POOL - 1) + m;
            v += __half2float(pm >= pos0 ? __float2half_rn(y[(size_t) (pm - pos0) * QSA_ROWS + QSA_HEADS * QSA_DIM + i])
                                         : ring[(size_t) (pm % ring_rows) * QSA_DIM + i]);
        }
        v *= 1.0f / (float) QSA_POOL;
        const int j = (p + 1) / QSA_POOL - 1;
        pooled[kvp_block(g, j) + i] = __float2half_rn(idx_norm_rope(v, kn, p - (QSA_POOL - 1), eps, base, sh, buf));
    }
}

// scores[t][j] for the visible blocks j of rows with more than QSA_TOP of them: a thread per block
__global__ void __launch_bounds__(256) k_idx_score(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                   float* __restrict__ scores, int max_pools, const int* pos0p, LaneRows lr) {
    const int t = blockIdx.y, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL;
    if (nv <= QSA_TOP) return;
    g = row_pages(g, lr, t);
    __shared__ float qs[QSA_HEADS * QSA_DIM];
    for (int k = threadIdx.x; k < QSA_HEADS * QSA_DIM; k += blockDim.x) qs[k] = q[(size_t) t * QSA_HEADS * QSA_DIM + k];
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nv) return;
    const uint4* kr = reinterpret_cast<const uint4*>(pooled + kvp_block(g, j));
    float d[QSA_HEADS] = {};
#pragma unroll 4
    for (int c = 0; c < QSA_DIM / 8; ++c) {
        const uint4 u = kr[c];
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 kv = __half22float2(h2[k]);
            const int dim = c * 8 + 2 * k;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) d[h] = fmaf(qs[h * QSA_DIM + dim], kv.x, fmaf(qs[h * QSA_DIM + dim + 1], kv.y, d[h]));
        }
    }
    const float w = rsqrtf((float) QSA_DIM);
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(d[h], 0.f) * w;
    scores[(size_t) t * max_pools + j] = s;
}

// the same for a prompt's rows on the tensor cores: a block takes 16 rows (their 4 heads: 64 rows of q, in f16 high and
// low halves) against 64 blocks' keys (f16 already), f32 accumulation; each key is read once per 16 rows instead of once
// per row. Columns past a row's visible blocks get scores too (the select reads only the visible ones)
constexpr int QSC_ROWS = 16, QSC_KEYS = 64, QSC_KTILES = 4, QSC_SPAN = QSC_KEYS * QSC_KTILES;
constexpr int QSC_LD = QSA_DIM + 8, QSC_SLD = 16, QSC_KLD = 64 + 8;
__global__ void __launch_bounds__(256) k_idx_score_tc(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                      float* __restrict__ scores, int max_pools, const int* pos0p, int T) {
    using namespace nvcuda;
    const int t0 = blockIdx.y * QSC_ROWS, j_base = blockIdx.x * QSC_SPAN, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tl = min(T, t0 + QSC_ROWS) - 1;   // the block's last row sees the most blocks
    const int nv_max = (*pos0p + tl + 1) / QSA_POOL;
    if (nv_max <= QSA_TOP || j_base >= nv_max) return;
    __shared__ __align__(32) __half qh[QSC_ROWS * QSA_HEADS][QSC_LD];
    __shared__ __align__(32) __half ql[QSC_ROWS * QSA_HEADS][QSC_LD];
    __shared__ __align__(32) __half sk[32][QSC_KLD];
    __shared__ __align__(32) float st[8][16][QSC_SLD];
    for (int e = tid; e < QSC_ROWS * QSA_HEADS * QSA_DIM; e += 256) {
        const int r = e / QSA_DIM, d = e % QSA_DIM;
        const float x = t0 + r / QSA_HEADS < T ? q[(size_t) t0 * QSA_HEADS * QSA_DIM + e] : 0.f;
        const __half h = __float2half_rn(x);
        qh[r][d] = h;
        ql[r][d] = __float2half_rn(x - __half2float(h));
    }
    __syncthreads();
    const float w = rsqrtf((float) QSA_DIM);
    const int rt = warp / 2, kt_local = warp % 2;
    const int k_sub = tid >> 7, tid7 = tid & 127, kr = tid7 >> 3, kc = (tid7 & 7) * 8;
    for (int outer = 0; outer < QSC_KTILES; ++outer) {
        const int j0 = j_base + outer * QSC_KEYS;
        if (j0 >= nv_max) break;
        for (int half_k = 0; half_k < 2; ++half_k) {
            const int j32 = j0 + half_k * 32;
            if (j32 >= nv_max) break;
            const int jt = j32 + kt_local * 16;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
            wmma::fill_fragment(fs, 0.f);
#pragma unroll
            for (int d_half = 0; d_half < 2; ++d_half) {
                const int jg = j32 + k_sub * 16 + kr;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                if (jg < nv_max) kv = *reinterpret_cast<const uint4*>(pooled + kvp_block(g, jg) + d_half * 64 + kc);
                *reinterpret_cast<uint4*>(&sk[k_sub * 16 + kr][kc]) = kv;
                __syncthreads();
                if (jt < nv_max) {
#pragma unroll
                    for (int d0 = 0; d0 < 64; d0 += 16) {
                        wmma::load_matrix_sync(fb, &sk[kt_local * 16][d0], QSC_KLD);
                        wmma::load_matrix_sync(fa, &qh[rt * 16][d_half * 64 + d0], QSC_LD);
                        wmma::mma_sync(fs, fa, fb, fs);
                        wmma::load_matrix_sync(fa, &ql[rt * 16][d_half * 64 + d0], QSC_LD);
                        wmma::mma_sync(fs, fa, fb, fs);
                    }
                }
                __syncthreads();
            }
            if (jt < nv_max) {
                wmma::store_matrix_sync(&st[warp][0][0], fs, QSC_SLD, wmma::mem_row_major);
                __syncwarp();
                for (int e = lane; e < 4 * 16; e += 32) {
                    const int r = e / 16, c = e % 16, t = t0 + rt * 4 + r, j = jt + c;
                    if (t >= T || j >= max_pools) continue;
                    float s = 0.f;
#pragma unroll
                    for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(st[warp][r * QSA_HEADS + h][c], 0.f) * w;
                    scores[(size_t) t * max_pools + j] = s;
                }
                __syncwarp();
            }
        }
    }
}

// row t's attended positions on this card (block j owned by card kv_card(j)), as local indices kv_local_block(j) * 4 + p % 4, ascending,
// into cells[t] (n_cells[t] of them), or n_cells[t] = -1 when every visible block is kept (dense). A block per row: a radix select of the QSA_TOP-th highest score (scores >= 0: their bits
// order as unsigned), then the blocks above it and the first ties by index, in index order, then the tail.
constexpr int QSA_SEL_THREADS = 1024;
constexpr int QSA_PKT_INTS = QSA_TOP + 4;   // [0]: n_peer_blocks (or -1 dense), [1]: encoded tail, [2..]: peer local block cell bases

template <bool ONLY_FALLBACK = false, bool DUAL = false>
__global__ void __launch_bounds__(QSA_SEL_THREADS) k_idx_select(const float* __restrict__ scores, int* __restrict__ cells,
                                                                int* __restrict__ n_cells, int max_pools, const int* pos0p,
                                                                int card, LaneRows lr, int* __restrict__ pkt = nullptr) {
    if constexpr (ONLY_FALLBACK) {
        if (n_cells[blockIdx.x] != -2) return;
    }
    const int t = blockIdx.x, tid = threadIdx.x, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    if (nv <= QSA_TOP) {
        if (tid == 0) {
            n_cells[t] = -1;
            if constexpr (DUAL) pkt[(size_t) t * QSA_PKT_INTS] = -1;
        }
        return;
    }
    const unsigned* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    unsigned prefix = 0, mask = 0, want = QSA_TOP;   // find the want-th largest among keys matching prefix on mask
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += QSA_SEL_THREADS) hist[b] = 0;
        __syncthreads();
        // a warp's keys of one bin counted with one atomic (scores share their high bits: per key, the first pass's
        // atomics all hit two or three bins and queue)
        for (int j0 = 0; j0 < nv; j0 += QSA_SEL_THREADS) {
            const int j = j0 + tid;
            const unsigned k = j < nv ? key[j] : 0u;
            const bool in = j < nv && (k & mask) == prefix;
            const unsigned bin = in ? (k >> shift) & 255u : 256u;
#if FNX_HIP
            const unsigned peers = (unsigned) __match_any_sync(0xffffffffull, bin);   // HIP wants a 64-bit mask (wave32: the high half is empty)
#else
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
#endif
            if (in && (tid & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], (unsigned) __popc(peers));
        }
        __syncthreads();
        if (tid < 32) {   // the highest bin b > 0 where the count from 255 down reaches want, else 0; acc: the count above b
            const int lane = tid, hi = 255 - 8 * lane;   // lane l: bins hi .. hi - 7
            unsigned own = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) own += hist[hi - i];
            unsigned before = own;   // inclusive scan over the lanes (higher bins first), then exclusive
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, before, o);
                if (lane >= o) before += v;
            }
            before -= own;
            const unsigned hit = __ballot_sync(0xffffffffu, before + own >= want);
            const int first = hit ? __ffs(hit) - 1 : 31;
            if (lane == first) {
                unsigned acc = before;
                int b = hi - 7;
                for (int i = 0; i < 8; ++i) {
                    const int bb = hi - i;
                    if (bb == 0 || acc + hist[bb] >= want) {
                        b = bb;
                        break;
                    }
                    acc += hist[bb];
                }
                prefix_s = prefix | ((unsigned) b << shift);
                want_s = want - acc;
            }
        }
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    // prefix: the threshold key; `want` ties at it are kept (the first by index). Contiguous chunks per thread
    const unsigned thr = prefix;
    const int chunk = (nv + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS, j0 = min(nv, tid * chunk), j1 = min(nv, j0 + chunk);
    int n_gt = 0, n_eq = 0;
    for (int j = j0; j < j1; ++j) {
        const unsigned k = key[j];
        n_gt += k > thr;
        n_eq += k == thr;
    }
    __shared__ int s_gt[QSA_SEL_THREADS], s_eq[QSA_SEL_THREADS];
    s_gt[tid] = n_gt;
    s_eq[tid] = n_eq;
    __syncthreads();
    // exclusive scans (Hillis-Steele over the block)
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0, e = tid >= o ? s_eq[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        s_eq[tid] += e;
        __syncthreads();
    }
    // which blocks of the chunk are taken (ties: the first `want` by index), then how many of them this card owns
    const int eq_start = s_eq[tid] - n_eq;
    int own = 0;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            own += take && kv_card(j) == card;
        }
    }
    __syncthreads();
    s_gt[tid] = own;
    __syncthreads();
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        __syncthreads();
    }
    int out = s_gt[tid] - own;   // owned selected blocks before this chunk
    int* row = cells + (size_t) t * QSA_MAXSEL;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            if (take && kv_card(j) == card) {
#pragma unroll
                for (int m = 0; m < QSA_POOL; ++m) row[out * QSA_POOL + m] = kv_local_block(j) * QSA_POOL + m;
                ++out;
            }
        }
    }
    if (tid == QSA_SEL_THREADS - 1) {   // the last chunk's thread: `out` is the card's selected-block count
        int n = out * QSA_POOL;
        const int jt = p / QSA_POOL;   // the tail's block (incomplete)
        if (kv_card(jt) == card)
            for (int m = 0; m < n_tail; ++m) row[n++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = n;
    }
    if constexpr (DUAL) {
        const int peer = card ^ 1;
        int own_p = 0;
        {
            int eq_before = eq_start;
            for (int j = j0; j < j1; ++j) {
                const unsigned k = key[j];
                bool take = k > thr;
                if (k == thr) take = eq_before++ < (int) want;
                own_p += take && kv_card(j) == peer;
            }
        }
        __syncthreads();
        s_gt[tid] = own_p;
        __syncthreads();
        for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
            const int a = tid >= o ? s_gt[tid - o] : 0;
            __syncthreads();
            s_gt[tid] += a;
            __syncthreads();
        }
        int out_p = s_gt[tid] - own_p;
        int* pt = pkt + (size_t) t * QSA_PKT_INTS;
        {
            int eq_before = eq_start;
            for (int j = j0; j < j1; ++j) {
                const unsigned k = key[j];
                bool take = k > thr;
                if (k == thr) take = eq_before++ < (int) want;
                if (take && kv_card(j) == peer) pt[2 + out_p++] = kv_local_block(j) * QSA_POOL;
            }
        }
        if (tid == QSA_SEL_THREADS - 1) {
            pt[0] = out_p;
            const int jt = p / QSA_POOL;
            pt[1] = (kv_card(jt) == peer && n_tail > 0) ? ((kv_local_block(jt) * QSA_POOL) << 2) | n_tail : 0;
        }
    }
}


// Turing / single-read sampled top-k for prefill qsa_pick: samples every ts-th block to find a conservative lower bound
// lb, scans scores once (uint4 coalesced when 16B-aligned), runs exact 4-pass radix + bitonic index sort in SMEM, and
// falls back (n_cells[t] = -2) to k_idx_select<true> only on rare under/overflow. Bit-exact to k_idx_select.
constexpr int QSA_TS_STRIDE = 32, QSA_TS_STRIDE_MAX = 128, QSA_TS_CAP = 4096, QSA_TS_THREADS = 256;

__device__ __forceinline__ int qsa_ts_block_scan(int v, int* s_w) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_w[w] = x;
    __syncthreads();
    if (w == 0) {
        int y = lane < QSA_TS_THREADS / 32 ? s_w[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int z = __shfl_up_sync(0xffffffffu, y, o);
            if (lane >= o) y += z;
        }
        if (lane < QSA_TS_THREADS / 32) s_w[lane] = y;
    }
    __syncthreads();
    const int base = w > 0 ? s_w[w - 1] : 0;
    const int r = base + x - v;
    __syncthreads();
    return r;
}

template <bool DUAL = false>
__global__ void __launch_bounds__(QSA_TS_THREADS) k_idx_select_sample(const float* __restrict__ scores, int* __restrict__ cells,
                                                                        int* __restrict__ n_cells, int max_pools,
                                                                        const int* pos0p, int card, int* __restrict__ pkt = nullptr) {
    const int t = blockIdx.x, tid = threadIdx.x, p = *pos0p + t, nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    if (nv <= QSA_TOP) {
        if (tid == 0) {
            n_cells[t] = -1;
            if constexpr (DUAL) pkt[(size_t) t * QSA_PKT_INTS] = -1;
        }
        return;
    }
    const unsigned* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    __shared__ unsigned s_key[QSA_TS_CAP];
    __shared__ int s_idx[QSA_TS_CAP];
    __shared__ unsigned hist[256];
    __shared__ int s_w[QSA_TS_THREADS / 32];
    __shared__ int s_cnt, s_digit, s_above;

    int n = 0;
    bool skip_sort = false;
    unsigned prefix = 0;
    if (nv <= QSA_TS_CAP) {
        for (int i = tid; i < nv; i += QSA_TS_THREADS) {
            s_key[i] = key[i];
            s_idx[i] = i;
        }
        __syncthreads();
        n = nv;
        skip_sort = true;
    } else {
        int ts = QSA_TS_STRIDE;
        while (ts < QSA_TS_STRIDE_MAX && nv > QSA_TS_CAP * ts) ts <<= 1;
        const int ns = (nv + ts - 1) / ts;
        if (ns > QSA_TS_CAP) {
            if (tid == 0) n_cells[t] = -2;
            return;
        }
        for (int i = tid; i < ns; i += QSA_TS_THREADS) s_key[i] = key[i * ts];
        __syncthreads();

        const int ks_want = min(ns, 2 * ((QSA_TOP + ts - 1) / ts) + 16);
        int need = ks_want;
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (tid < 256) hist[tid] = 0;
            __syncthreads();
            const unsigned hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (int i = tid; i < ns; i += QSA_TS_THREADS) {
                const unsigned k = s_key[i];
                if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                unsigned cum = 0;
                int d = 255;
                for (; d > 0; --d) {
                    if (cum + hist[d] >= (unsigned) need) break;
                    cum += hist[d];
                }
                s_digit = d;
                s_above = need - (int) cum;
            }
            __syncthreads();
            prefix |= (unsigned) s_digit << shift;
            need = s_above;
            __syncthreads();
        }
        const unsigned lb = prefix;

        if (tid == 0) s_cnt = 0;
        __syncthreads();
        const int lane = tid & 31;
        if ((reinterpret_cast<uintptr_t>(key) & 15u) == 0) {
            const int nv4 = nv / 4;
            const int nv4_ceil = ((nv4 + QSA_TS_THREADS - 1) / QSA_TS_THREADS) * QSA_TS_THREADS;
            const uint4* key4 = reinterpret_cast<const uint4*>(key);
            for (int q = tid; q < nv4_ceil; q += QSA_TS_THREADS) {
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                bool b0 = false, b1 = false, b2 = false, b3 = false;
                if (q < nv4) {
                    v = key4[q];
                    b0 = v.x >= lb; b1 = v.y >= lb; b2 = v.z >= lb; b3 = v.w >= lb;
                }
                const int my_c = (int) b0 + (int) b1 + (int) b2 + (int) b3;
                int w_off = my_c;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, w_off, o);
                    if (lane >= o) w_off += y;
                }
                const int w_tot = __shfl_sync(0xffffffffu, w_off, 31);
                int w_base = 0;
                if (lane == 31 && w_tot > 0) w_base = atomicAdd(&s_cnt, w_tot);
                w_base = __shfl_sync(0xffffffffu, w_base, 31);
                int pos = w_base + w_off - my_c;
                const int j0 = q * 4;
                if (b0) { if (pos < QSA_TS_CAP) { s_key[pos] = v.x; s_idx[pos] = j0;     } ++pos; }
                if (b1) { if (pos < QSA_TS_CAP) { s_key[pos] = v.y; s_idx[pos] = j0 + 1; } ++pos; }
                if (b2) { if (pos < QSA_TS_CAP) { s_key[pos] = v.z; s_idx[pos] = j0 + 2; } ++pos; }
                if (b3) { if (pos < QSA_TS_CAP) { s_key[pos] = v.w; s_idx[pos] = j0 + 3; } ++pos; }
            }
            if (tid < nv - nv4 * 4) {
                const int j = nv4 * 4 + tid;
                const unsigned k = key[j];
                if (k >= lb) {
                    const int pos = atomicAdd(&s_cnt, 1);
                    if (pos < QSA_TS_CAP) { s_key[pos] = k; s_idx[pos] = j; }
                }
            }
        } else {
            for (int j = tid; j < nv; j += QSA_TS_THREADS) {
                const unsigned k = key[j];
                if (k >= lb) {
                    const int pos = atomicAdd(&s_cnt, 1);
                    if (pos < QSA_TS_CAP) { s_key[pos] = k; s_idx[pos] = j; }
                }
            }
        }
        __syncthreads();
        n = s_cnt;
        if (n < QSA_TOP || n > QSA_TS_CAP) {
            if (tid == 0) n_cells[t] = -2;
            return;
        }
    }

    prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const unsigned hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = tid; i < n; i += QSA_TS_THREADS) {
            const unsigned k = s_key[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + (int) hist[d] >= QSA_TOP) break;
                cum += (int) hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (unsigned) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const unsigned thr = prefix;
    const int eq_budget = QSA_TOP - above;

    if (!skip_sort) {
        int n2 = 1;
        while (n2 < n) n2 <<= 1;
        for (int i = n + tid; i < n2; i += QSA_TS_THREADS) { s_idx[i] = 0x7fffffff; s_key[i] = 0u; }
        __syncthreads();
        for (int kk = 2; kk <= n2; kk <<= 1) {
            for (int j = kk >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < n2; i += QSA_TS_THREADS) {
                    const int q = i ^ j;
                    if (q > i) {
                        const bool up = (i & kk) == 0;
                        const int a = s_idx[i], b = s_idx[q];
                        if ((a > b) == up) {
                            s_idx[i] = b; s_idx[q] = a;
                            const unsigned ka = s_key[i]; s_key[i] = s_key[q]; s_key[q] = ka;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    constexpr int PER = QSA_TS_CAP / QSA_TS_THREADS;
    int eqc[PER], gtc[PER], my_eq = 0;
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        const int i = tid * PER + r;
        const bool valid = i < n;
        const unsigned k = valid ? s_key[i] : 0u;
        gtc[r] = (valid && k > thr) ? 1 : 0;
        eqc[r] = (valid && k == thr) ? 1 : 0;
        my_eq += eqc[r];
    }
    int eq_before = qsa_ts_block_scan(my_eq, s_w);
    int sel[PER], sel_p[PER], my_sel = 0, my_peer = 0;
    const int peer = card ^ 1;
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        const int take = gtc[r] | ((eqc[r] && eq_before < eq_budget) ? 1 : 0);
        if (eqc[r]) ++eq_before;
        const int i = tid * PER + r;
        const int idx = i < n ? s_idx[i] : 0;
        const int keep = (take && kv_card(idx) == card) ? 1 : 0;
        sel[r] = keep;
        my_sel += keep;
        if constexpr (DUAL) {
            const int keep_p = (take && kv_card(idx) == peer) ? 1 : 0;
            sel_p[r] = keep_p;
            my_peer += keep_p;
        } else {
            sel_p[r] = 0;
        }
    }
    int pos = qsa_ts_block_scan(my_sel, s_w);
    int* row = cells + (size_t) t * QSA_MAXSEL;
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        if (sel[r]) {
            const int lbk = kv_local_block(s_idx[tid * PER + r]) * QSA_POOL;
#pragma unroll
            for (int m = 0; m < QSA_POOL; ++m) row[pos * QSA_POOL + m] = lbk + m;
            ++pos;
        }
    }
    if (tid == QSA_TS_THREADS - 1) {
        int nc = pos * QSA_POOL;
        const int jt = p / QSA_POOL;
        if (kv_card(jt) == card)
            for (int m = 0; m < n_tail; ++m) row[nc++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = nc;
    }
    if constexpr (DUAL) {
        int pos_p = qsa_ts_block_scan(my_peer, s_w);
        int* pt = pkt + (size_t) t * QSA_PKT_INTS;
#pragma unroll
        for (int r = 0; r < PER; ++r) {
            if (sel_p[r]) pt[2 + pos_p++] = kv_local_block(s_idx[tid * PER + r]) * QSA_POOL;
        }
        if (tid == QSA_TS_THREADS - 1) {
            pt[0] = pos_p;
            const int jt = p / QSA_POOL;
            pt[1] = (kv_card(jt) == peer && n_tail > 0) ? ((kv_local_block(jt) * QSA_POOL) << 2) | n_tail : 0;
        }
    }
}

__global__ void __launch_bounds__(128) k_qsa_unpack_pkt(const int* __restrict__ pkt, int* __restrict__ cells,
                                                      int* __restrict__ n_cells) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int* pt = pkt + (size_t) t * QSA_PKT_INTS;
    const int nb = pt[0];
    if (nb < 0) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    int* row = cells + (size_t) t * QSA_MAXSEL;
    for (int i = tid; i < nb; i += blockDim.x) {
        const int base = pt[2 + i];
        row[i * QSA_POOL + 0] = base;
        row[i * QSA_POOL + 1] = base + 1;
        row[i * QSA_POOL + 2] = base + 2;
        row[i * QSA_POOL + 3] = base + 3;
    }
    if (tid == 0) {
        int nc = nb * QSA_POOL;
        const int tail = pt[1];
        if (tail != 0) {
            const int n_tail = tail & 3, base = tail >> 2;
            for (int m = 0; m < n_tail; ++m) row[nc++] = base + m;
        }
        n_cells[t] = nc;
    }
}

}  // namespace
