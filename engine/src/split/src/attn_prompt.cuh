// Attention over a prompt chunk (included by kernels.cu after the decode attention): one block per (row, KV head)
// walks the row's attended positions on this card, APC at a time, for the KV head's ATT_QPK query heads (rows of an
// 8-row m8n32k16 tile when ATT_QPK <= 8) on tensor cores: S = q k^T and O += p v as f16 x f16 with f32 accumulation,
// q and p rounded to f16 as llama.cpp's CUDA attention takes them. Online softmax per head.
// The partial (acc, max, sum) of every head goes to part[owner card][row][head of ATT_OWN][HD + 2]; the merge across cards
// (k_pf_attn_merge, after the exchange) applies the gate.
namespace {

constexpr int APC = 32;                  // positions per tile
constexpr int AP_ROWS = 8;               // exact ATT_QPK (=8) rows via wmma m8n32k16 -> halves SMEM to <32 KiB (2 CTAs/SM)
constexpr int AP_NPT = APC / 16;         // k-steps of 16 across APC positions during P*V
constexpr int AP_THREADS = 256;
constexpr int AP_LD = HD + 8;            // halves per Q / K / V row in shared memory (a multiple of 8, for wmma)
constexpr int AP_LDF = HD + 4;           // floats per row of the f32 staging tile (max(8 * APC, HD) + 4)
constexpr int AP_PLD = APC + 8;          // halves per P row
constexpr int AP_W = HD + 2;             // floats per partial: acc, max, sum
constexpr size_t AP_SMEM = sizeof(__half) * (AP_ROWS * AP_LD + APC * AP_LD + AP_ROWS * AP_PLD) +
                           sizeof(float) * (AP_ROWS * AP_LDF + 3 * AP_ROWS);
static_assert(ATT_QPK <= AP_ROWS, "a KV head's query heads in one 8-row m8n32k16 tile");
static_assert(AP_THREADS / 32 * 32 == HD, "eight warps of one 32-column m8n32k16 O tile");
static_assert(AP_THREADS / 32 * APC <= AP_LDF && APC == 32, "the eight warps' 8x32 S partials side by side in st");

__global__ void __launch_bounds__(AP_THREADS) k_pf_attn(const float* __restrict__ qg, const __half* __restrict__ kc,
                                                        const __half* __restrict__ vc, KvPages g, const int* __restrict__ pos0p,
                                                        const int* __restrict__ cells, const int* __restrict__ n_cells, int card,
                                                        int C, int r0, float* __restrict__ part) {
    using namespace nvcuda;
    extern __shared__ __align__(16) unsigned char ap_smem[];
    __half* qh = reinterpret_cast<__half*>(ap_smem);           // [AP_ROWS][AP_LD]
    __half* kv = qh + AP_ROWS * AP_LD;                          // [APC][AP_LD]: K, then V
    __half* ph = kv + APC * AP_LD;                              // [AP_ROWS][AP_PLD]
    float* st = reinterpret_cast<float*>(ph + AP_ROWS * AP_PLD); // [AP_ROWS][AP_LDF]: S partials, then the P V tile
    float* sm = st + AP_ROWS * AP_LDF;                          // [AP_ROWS]: running max
    float* sz = sm + AP_ROWS;                                   // [AP_ROWS]: running sum
    float* ssc = sz + AP_ROWS;                                  // [AP_ROWS]: this tile's rescale
    const int t = r0 + blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int* list = cells && n_cells[t] >= 0 ? cells + (size_t) t * QSA_MAXSEL : nullptr;
    const int ctx = list ? n_cells[t] : kv_owned(*pos0p + t, card);

    // q rows (heads kvh * QPK + j) as f16
    for (int e = tid; e < AP_ROWS * HD; e += AP_THREADS) {
        const int r = e / HD, d = e % HD;
        const float x = r < ATT_QPK ? qg[((size_t) t * NQH + kvh * ATT_QPK + r) * 2 * HD + d] : 0.f;
        qh[r * AP_LD + d] = __float2half_rn(x);
    }
    // 256 threads = 8 warps -> warp `orow` owns head `orow`, lane `ocol` owns 8 O columns `ocol + 32 * j`
    const int orow = warp, ocol = lane;
    if (ocol == 0) {
        sm[orow] = -INFINITY;
        sz[orow] = 0.f;
    }
    __syncwarp();
    float o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = 0.f;
    const float scale = rsqrtf((float) HD);

    // 32 rows * 32 chunks (8 halves) / 256 threads = 4 chunks/thread; warp `warp` processes row pp = i * 8 + warp, d8 = lane
    constexpr int AP_GL = APC * HD / 8 / AP_THREADS;
    static_assert(APC * HD / 8 % AP_THREADS == 0 && HD / 8 == 32, "one warp per KV row");

    int pg_k[AP_GL], rp_k[AP_GL];
    uint4 pr[AP_GL];

    auto resolve_tile = [&](int c0, int nr) {
#pragma unroll
        for (int i = 0; i < AP_GL; ++i) {
            const int pp = i * 8 + warp;
            int pg = -1, rp = 0;
            if (lane == 0 && pp < nr) {
                const int pos = list ? __ldg(list + c0 + pp) : c0 + pp;
                pg = __ldg(g.pt + pos / g.rows);
                rp = pos % g.rows;
            }
            pg_k[i] = __shfl_sync(0xffffffffu, pg, 0);
            rp_k[i] = __shfl_sync(0xffffffffu, rp, 0);
        }
    };

    auto load_k_raw = [&](const __half* base) {
#pragma unroll
        for (int i = 0; i < AP_GL; ++i) {
            const int pg = pg_k[i], rp = rp_k[i];
            if (pg < 0) {
                pr[i] = make_uint4(0, 0, 0, 0);
            } else if (g.q8) {
                const size_t at = (size_t) pg * g.page * 2 + (size_t) rp * NKVH * HD + (size_t) kvh * HD + lane * 8;
                const size_t sc = (size_t) pg * g.page + (size_t) g.rows * NKVH * HD / 2 +
                                  (size_t) rp * NKVH * HD / KV8_GROUP + ((size_t) kvh * HD + lane * 8) / KV8_GROUP;
                const uint2 q = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(base) + at));
                const uint16_t ds = __ldg(reinterpret_cast<const uint16_t*>(base + sc));
                pr[i] = make_uint4(q.x, q.y, ds, 0);
            } else {
                const size_t at = (size_t) pg * g.page + (size_t) rp * NKVH * HD + (size_t) kvh * HD + lane * 8;
                pr[i] = __ldg(reinterpret_cast<const uint4*>(base + at));
            }
        }
    };

    auto load_v_raw = [&](const __half* base) {
#pragma unroll
        for (int i = 0; i < AP_GL; ++i) {
            const int pg = pg_k[i], rp = rp_k[i];
            if (pg < 0) {
                pr[i] = make_uint4(0, 0, 0, 0);
            } else if (g.k8v4) {
                const int b = lane >> 2, q = lane & 3;
                const size_t rbyte = (size_t) pg * g.page * 2 + (size_t) rp * NKVH * (HD / 32) * 18;
                const uint8_t* blk = reinterpret_cast<const uint8_t*>(base) + rbyte + (size_t) (kvh * (HD / 32) + b) * 18;
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(blk);
                const uint16_t* qp = bp + 1 + ((q & 1) * 4);   // 4 uint16 = 8 packed nibble bytes, 2-byte aligned
                const uint32_t w0 = __ldg(qp + 0), w1 = __ldg(qp + 1);
                const uint32_t w2 = __ldg(qp + 2), w3 = __ldg(qp + 3);
                pr[i] = make_uint4(w0 | (w1 << 16), w2 | (w3 << 16), __ldg(bp), 0);
            } else if (g.q8) {
                const size_t at = (size_t) pg * g.page * 2 + (size_t) rp * NKVH * HD + (size_t) kvh * HD + lane * 8;
                const size_t sc = (size_t) pg * g.page + (size_t) g.rows * NKVH * HD / 2 +
                                  (size_t) rp * NKVH * HD / KV8_GROUP + ((size_t) kvh * HD + lane * 8) / KV8_GROUP;
                const uint2 q = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(base) + at));
                const uint16_t ds = __ldg(reinterpret_cast<const uint16_t*>(base + sc));
                pr[i] = make_uint4(q.x, q.y, ds, 0);
            } else {
                const size_t at = (size_t) pg * g.page + (size_t) rp * NKVH * HD + (size_t) kvh * HD + lane * 8;
                pr[i] = __ldg(reinterpret_cast<const uint4*>(base + at));
            }
        }
    };

    auto deq_place = [&](bool is_v) {
#pragma unroll
        for (int i = 0; i < AP_GL; ++i) {
            const int pp = i * 8 + warp;
            uint4 out;
            if (pg_k[i] < 0) {
                out = make_uint4(0, 0, 0, 0);
            } else if (is_v && g.k8v4) {
                // q4_store stores uint16_t scale into ggml_half block_q4_0::d (I2F.F16.U16), so match __ushort_as_half(blk->d)
                const uint16_t ds = static_cast<uint16_t>(__ushort_as_half(static_cast<uint16_t>(pr[i].z)));
                const float d = __half2float(__ushort_as_half(ds));
                const bool hi = (lane & 2) != 0;
                __align__(16) __half h[8];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint8_t b0 = (uint8_t) ((pr[i].x >> (k * 8)) & 0xffu);
                    const uint8_t b1 = (uint8_t) ((pr[i].y >> (k * 8)) & 0xffu);
                    h[k]     = __float2half_rn((float) ((int) (hi ? (b0 >> 4) : (b0 & 0x0Fu)) - 8) * d);
                    h[k + 4] = __float2half_rn((float) ((int) (hi ? (b1 >> 4) : (b1 & 0x0Fu)) - 8) * d);
                }
                out = *reinterpret_cast<const uint4*>(h);
            } else if (g.q8) {
                const float d = __half2float(__ushort_as_half((uint16_t) pr[i].z));
                __align__(16) __half h[8];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int8_t v0 = (int8_t) ((pr[i].x >> (k * 8)) & 0xffu);
                    const int8_t v1 = (int8_t) ((pr[i].y >> (k * 8)) & 0xffu);
                    h[k]     = __float2half_rn((float) v0 * d);
                    h[k + 4] = __float2half_rn((float) v1 * d);
                }
                out = *reinterpret_cast<const uint4*>(h);
            } else {
                out = pr[i];
            }
            *reinterpret_cast<uint4*>(kv + pp * AP_LD + lane * 8) = out;
        }
    };

    if (ctx > 0) {
        resolve_tile(0, min(APC, ctx));
        load_k_raw(kc);
    }
    for (int c0 = 0; c0 < ctx; c0 += APC) {
        const int np = min(APC, ctx - c0);
        __syncthreads();   // last tile's P*V finished reading kv (iter 0: qh/sm/sz ready)
        deq_place(false);
        __syncthreads();   // K ready in kv (and qh ready)
        load_v_raw(vc);    // pure non-blocking __ldg loads overlapped with S WMMA
        // S partials: warp w takes dims [32 w, 32 w + 32) across all 8 rows x 32 keys in one m8n32k16 tile
        {
            wmma::fragment<wmma::matrix_a, 8, 32, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::col_major> fb;
            wmma::fragment<wmma::accumulator, 8, 32, 16, float> fs;
            wmma::fill_fragment(fs, 0.f);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                wmma::load_matrix_sync(fa[ks], qh + warp * 32 + ks * 16, AP_LD);
                wmma::load_matrix_sync(fb, kv + warp * 32 + ks * 16, AP_LD);
                wmma::mma_sync(fs, fa[ks], fb, fs);
            }
            wmma::store_matrix_sync(st + warp * APC, fs, AP_LDF, wmma::mem_row_major);
        }
        __syncthreads();   // S finished reading kv and writing st
        // Softmax (warp r = 0..7 handles row r across lanes c = 0..31) & place dequantized V into kv simultaneously
        {
            float sacc = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sacc += st[orow * AP_LDF + w * APC + ocol];
            const float sv = ocol < np ? sacc * scale : -INFINITY;
            float mx = sv;
#pragma unroll
            for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float mo = sm[orow], mn = fmaxf(mo, mx);
            const float p = sv == -INFINITY ? 0.f : __expf(sv - mn);
            ph[orow * AP_PLD + ocol] = __float2half_rn(p);
            float ps = p;
#pragma unroll
            for (int off = 16; off; off >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off);
            __syncwarp();
            if (ocol == 0) {
                const float sc = mo == -INFINITY ? 0.f : __expf(mo - mn);
                ssc[orow] = sc;
                sz[orow] = sz[orow] * sc + ps;
                sm[orow] = mn;
            }
        }
        deq_place(true);
        __syncthreads();   // ph, ssc, and V in kv ready
        if (c0 + APC < ctx) {
            resolve_tile(c0 + APC, min(APC, ctx - c0 - APC));
            load_k_raw(kc);   // non-blocking __ldg loads for next tile's K overlapped with P*V WMMA & O update
        }
        // P V: warp w computes O columns [32 w, 32 w + 32) across k-steps of 16
        {
            wmma::fragment<wmma::matrix_a, 8, 32, 16, __half, wmma::row_major> fp[AP_NPT];
            wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::row_major> fv;
            wmma::fragment<wmma::accumulator, 8, 32, 16, float> fo;
            wmma::fill_fragment(fo, 0.f);
#pragma unroll
            for (int ks = 0; ks < AP_NPT; ++ks) {
                wmma::load_matrix_sync(fp[ks], ph + ks * 16, AP_PLD);
                wmma::load_matrix_sync(fv, kv + ks * 16 * AP_LD + warp * 32, AP_LD);
                wmma::mma_sync(fo, fp[ks], fv, fo);
            }
            wmma::store_matrix_sync(st + warp * 32, fo, AP_LDF, wmma::mem_row_major);
        }
        __syncthreads();   // P V tile written to st
        const float sc = ssc[orow];
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = fmaf(o[j], sc, st[orow * AP_LDF + ocol + 32 * j]);
    }
    if (orow < ATT_QPK) {
        const int h = kvh * ATT_QPK + orow, k = h / ATT_OWN, hl = h % ATT_OWN;
        float* dst = part + (((size_t) k * C + t) * ATT_OWN + hl) * AP_W;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[ocol + 32 * j] = o[j];
        if (ocol == 0) {
            dst[HD] = sm[orow];
            dst[HD + 1] = sz[orow];
        }
    }
}

// this card's heads: its own partial and the others' (from card g + 1 in slot 0, g + 2 in slot 1, ...), merged; the gate
__global__ void __launch_bounds__(HD) k_pf_attn_merge(const float* __restrict__ own, const float* __restrict__ recv,
                                                      const float* __restrict__ qg, float* __restrict__ out, int C, int card) {
    const int t = blockIdx.x, hl = blockIdx.y, i = threadIdx.x;
    const size_t at = ((size_t) t * ATT_OWN + hl) * AP_W;
    float m = own[at + HD], z = own[at + HD + 1], a = own[at + i];
#pragma unroll
    for (int k = 0; k < NCARD - 1; ++k) {
        const float* src = recv + (size_t) k * C * ATT_OWN * AP_W + at;
        att_merge(m, z, a, src[HD], src[HD + 1], src[i]);
    }
    const int hg = card * ATT_OWN + hl;
    out[((size_t) t * ATT_OWN + hl) * HD + i] = a / z * sigm(qg[((size_t) t * NQH + hg) * 2 * HD + HD + i]);
}

}  // namespace
