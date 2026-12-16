#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <cstdint>
#include <cmath>
#include <dlfcn.h>
#include <vector>
#include <stdexcept>

static constexpr int H = 8192;
static constexpr int WORLD = 8;
static constexpr int THREADS = 512; // 8 waves of 64 (1 wave per rank!)
static constexpr int WARPS = THREADS / 64;
static constexpr int MAX_BLOCKS = 80;
static constexpr size_t MXFP8_ROW_STRIDE = 8448;  // 8192 codes + 256 scales (256B aligned)
static constexpr size_t BF16_ROW_STRIDE  = 16384; // 8192 * 2
static constexpr size_t IN_SLOT_BYTES    = 256ull * 1024ull * 1024ull; // up to M=8192 x 2 tensors
static constexpr size_t OUT_SLOT_BYTES   = 16ull * 1024ull * 1024ull;  // up to q=1024 x 16384B = 16 MiB

typedef unsigned int v4u __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 ld_remote_u4(const uint4* ptr) {
    v4u v = __builtin_nontemporal_load(reinterpret_cast<const v4u*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

template <bool NEED_FENCE>
__device__ __forceinline__ void block_sync(
    uint32_t* const* peer_flags, int me, int b, int phase, uint32_t epoch
) {
    if constexpr (NEED_FENCE) {
        __builtin_amdgcn_s_waitcnt(0);
    }
    __syncthreads();
    const int slot = (b * 2 + phase) * 32; // 128B per block/phase
    if (threadIdx.x < WORLD) {
        int peer = threadIdx.x;
        __scoped_atomic_store_n(
            peer_flags[peer] + slot + me,
            epoch,
            NEED_FENCE ? __ATOMIC_RELEASE : __ATOMIC_RELAXED,
            __MEMORY_SCOPE_SYSTEM
        );
        while (__scoped_atomic_load_n(
            peer_flags[me] + slot + peer,
            __ATOMIC_ACQUIRE,
            __MEMORY_SCOPE_DEVICE
        ) < epoch) {}
    }
    __syncthreads();
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        val += __shfl_down(val, offset, 64);
    }
    int lane = threadIdx.x & 63;
    int warp = threadIdx.x >> 6;
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float sum = (threadIdx.x < WARPS) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        #pragma unroll
        for (int offset = WARPS / 2; offset > 0; offset >>= 1) {
            sum += __shfl_down(sum, offset, 64);
        }
        if (lane == 0) smem[0] = sum;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void reduce_row_warp_per_peer(
    const uint8_t* const peer_ptr[WORLD],
    int me, int row, int warp, int lane, int tid,
    uint4 smem_u4[WORLD][128],
    float out[16]
) {
    const int src_rank = (me + warp) & 7;
    const bool is_remote = (warp != 0);
    const uint4* src_row = reinterpret_cast<const uint4*>(peer_ptr[src_rank]) + size_t(row) * 1024;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint4* p = src_row + k * 128;
        if (is_remote) {
            smem_u4[src_rank][lane]      = ld_remote_u4(&p[lane]);
            smem_u4[src_rank][lane + 64] = ld_remote_u4(&p[lane + 64]);
        } else {
            smem_u4[src_rank][lane]      = p[lane];
            smem_u4[src_rank][lane + 64] = p[lane + 64];
        }
        __syncthreads();

        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < WORLD; ++r) {
            uint32_t dw = reinterpret_cast<const uint32_t*>(smem_u4[r])[tid];
            a0 += __uint_as_float(dw << 16);
            a1 += __uint_as_float(dw & 0xFFFF0000u);
        }
        out[2 * k]     = __bfloat162float(__float2bfloat16(a0));
        out[2 * k + 1] = __bfloat162float(__float2bfloat16(a1));
        __syncthreads();
    }
}

__device__ __forceinline__ void quantize_mxfp8_pair(
    float v0, float v1, uint16_t& q2_out, uint8_t& scale_out
) {
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 64));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 64));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 64));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 64));

    uint32_t u = __float_as_uint(amax * (1.0f / 448.0f));
    uint32_t e = (u >> 23) & 255u;
    uint32_t bump = ((u & 0x7FFFFFu) != 0u) & (e < 255u);
    e = e + bump;
    e = (e < 1u) ? 1u : e;
    scale_out = static_cast<uint8_t>(e);

    float scale = __uint_as_float(e << 23);
    float inv_scale = 1.0f / scale;
    __hip_fp8_e4m3 f0(v0 * inv_scale);
    __hip_fp8_e4m3 f1(v1 * inv_scale);
    q2_out = uint16_t(f0.__x) | (uint16_t(f1.__x) << 8);
}

template <bool REGISTERED, bool HAS_SHARED, bool OUT_MXFP8, bool SHARED_IS_SHARD = false>
__global__ __launch_bounds__(THREADS, 1)
void ergo_2stage_boundary_kernel(
    int M, int me,
    uint32_t* __restrict__ dev_epoch,
    const uint64_t* __restrict__ branch_ptrs,
    const uint64_t* __restrict__ shared_ptrs,
    const __hip_bfloat16* __restrict__ branch_in,
    const __hip_bfloat16* __restrict__ shared_in,
    const float* __restrict__ shared_scale,
    const float* __restrict__ post_weight,
    const float* __restrict__ branch_coef,
    const float* __restrict__ residual_coef,
    const float* __restrict__ residual_in,
    const float* __restrict__ next_weight,
    float eps,
    float* __restrict__ residual_out,
    void* __restrict__ next_out,
    uint8_t* __restrict__ scales_out,
    __hip_bfloat16* __restrict__ owned_bf16_out,
    const uint64_t* __restrict__ stage_ptrs,
    const uint64_t* __restrict__ flag_ptrs,
    size_t in_stage_off,
    size_t out_stage_off
) {
    __shared__ uint4 smem_u4[WORLD][128];
    __shared__ float r_smem[WARPS];
    __shared__ uint32_t s_epoch;

    const int tid  = threadIdx.x;
    const int bid  = blockIdx.x;
    const int gdim = gridDim.x;
    const int warp = tid >> 6;
    const int lane = tid & 63;

    if (tid == 0) {
        uint32_t ep = dev_epoch[bid] + 1u;
        dev_epoch[bid] = ep;
        s_epoch = ep;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;

    const int q = (M + WORLD - 1) / WORLD;
    const size_t parity_in  = size_t(epoch & 1u) * IN_SLOT_BYTES;
    const size_t parity_out = size_t(epoch & 1u) * OUT_SLOT_BYTES;
    const size_t shared_stride = size_t(M) * BF16_ROW_STRIDE;

    const uint8_t* peer_b[WORLD];
    const uint8_t* peer_s[WORLD];
    uint8_t* peer_out[WORLD];
    uint32_t* peer_flags[WORLD];

    #pragma unroll
    for (int r = 0; r < WORLD; ++r) {
        uint8_t* sbase = reinterpret_cast<uint8_t*>(stage_ptrs[r]);
        peer_out[r]   = sbase + out_stage_off + parity_out;
        peer_flags[r] = reinterpret_cast<uint32_t*>(flag_ptrs[r]);
        if constexpr (REGISTERED) {
            peer_b[r] = reinterpret_cast<const uint8_t*>(branch_ptrs[r]);
            if constexpr (HAS_SHARED && !SHARED_IS_SHARD) {
                peer_s[r] = reinterpret_cast<const uint8_t*>(shared_ptrs[r]);
            }
        } else {
            peer_b[r] = sbase + in_stage_off + parity_in;
            if constexpr (HAS_SHARED && !SHARED_IS_SHARD) {
                peer_s[r] = peer_b[r] + shared_stride;
            }
        }
    }

    if constexpr (!REGISTERED) {
        uint4* my_b_stg = reinterpret_cast<uint4*>(const_cast<uint8_t*>(peer_b[me]));
        uint4* my_s_stg = (HAS_SHARED && !SHARED_IS_SHARD) ? reinterpret_cast<uint4*>(const_cast<uint8_t*>(peer_s[me])) : nullptr;
        const uint4* b_src = reinterpret_cast<const uint4*>(branch_in);
        const uint4* s_src = reinterpret_cast<const uint4*>(shared_in);
        const int owner = (me + warp) & 7;

        for (int j = bid; j < q; j += gdim) {
            int row = owner * q + j;
            if (row < M) {
                size_t row_u4 = size_t(row) * 1024;
                #pragma unroll
                for (int u = 0; u < 16; ++u) {
                    size_t idx = row_u4 + u * 64 + lane;
                    my_b_stg[idx] = b_src[idx];
                    if constexpr (HAS_SHARED && !SHARED_IS_SHARD) {
                        my_s_stg[idx] = s_src[idx];
                    }
                }
            }
        }
    }

    block_sync<!REGISTERED>(peer_flags, me, bid, 0, epoch);

    const float inv_h = 1.0f / float(H);
    const size_t out_row_bytes = OUT_MXFP8 ? MXFP8_ROW_STRIDE : BF16_ROW_STRIDE;

    for (int j = bid; j < q; j += gdim) {
        int row = me * q + j;
        if (row >= M) break;

        float b_acc[16];
        reduce_row_warp_per_peer(peer_b, me, row, warp, lane, tid, smem_u4, b_acc);

        if constexpr (HAS_SHARED) {
            float s_acc[16];
            if constexpr (SHARED_IS_SHARD) {
                // shared_in is already-reduced local shard [q, H] BF16 in local HBM!
                const uint32_t* sh_row = reinterpret_cast<const uint32_t*>(shared_in) + size_t(j) * 4096;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint32_t dw = sh_row[k * 512 + tid];
                    s_acc[2 * k]     = __uint_as_float(dw << 16);
                    s_acc[2 * k + 1] = __uint_as_float(dw & 0xFFFF0000u);
                }
            } else {
                reduce_row_warp_per_peer(peer_s, me, row, warp, lane, tid, smem_u4, s_acc);
            }
            float s_sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) s_sq += s_acc[i] * s_acc[i];
            float s_rstd = rsqrtf(block_reduce_sum(s_sq, r_smem) * inv_h + eps);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int c = k * 1024 + tid * 2;
                float2 sw = *reinterpret_cast<const float2*>(shared_scale + c);
                float sh0 = __bfloat162float(__float2bfloat16(s_acc[2*k]   * s_rstd * sw.x));
                float sh1 = __bfloat162float(__float2bfloat16(s_acc[2*k+1] * s_rstd * sw.y));
                b_acc[2*k]   = __bfloat162float(__float2bfloat16(b_acc[2*k]   + sh0));
                b_acc[2*k+1] = __bfloat162float(__float2bfloat16(b_acc[2*k+1] + sh1));
            }
        }

        float b_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) b_sq += b_acc[i] * b_acc[i];
        float b_rstd = rsqrtf(block_reduce_sum(b_sq, r_smem) * inv_h + eps);

        const float* ri_row = residual_in  + size_t(row) * H;
        float*       ro_row = residual_out + size_t(row) * H;
        float res_v[16];
        float r_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = k * 1024 + tid * 2;
            float2 pw = *reinterpret_cast<const float2*>(post_weight + c);
            float2 bc = *reinterpret_cast<const float2*>(branch_coef + c);
            float2 rc = *reinterpret_cast<const float2*>(residual_coef + c);
            float2 ri = *reinterpret_cast<const float2*>(ri_row + c);
            float r0 = bc.x * (b_acc[2*k]   * b_rstd * pw.x) + rc.x * ri.x;
            float r1 = bc.y * (b_acc[2*k+1] * b_rstd * pw.y) + rc.y * ri.y;
            res_v[2*k]   = r0;
            res_v[2*k+1] = r1;
            *reinterpret_cast<float2*>(ro_row + c) = make_float2(r0, r1);
            r_sq += r0 * r0 + r1 * r1;
        }

        float r_rstd = rsqrtf(block_reduce_sum(r_sq, r_smem) * inv_h + eps);
        uint8_t* stage_row = peer_out[me] + size_t(j) * out_row_bytes;

        if constexpr (OUT_MXFP8) {
            uint16_t* stg_q16 = reinterpret_cast<uint16_t*>(stage_row);
            uint8_t*  stg_sc  = stage_row + H;
            uint32_t* own_b32 = owned_bf16_out ? (reinterpret_cast<uint32_t*>(owned_bf16_out) + size_t(j) * 4096) : nullptr;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int c = k * 1024 + tid * 2;
                float2 nw = *reinterpret_cast<const float2*>(next_weight + c);
                __hip_bfloat16 a = __float2bfloat16(res_v[2*k]   * r_rstd * nw.x);
                __hip_bfloat16 b = __float2bfloat16(res_v[2*k+1] * r_rstd * nw.y);
                if (own_b32) {
                    uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
                    uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
                    own_b32[k * 512 + tid] = uint32_t(ua) | (uint32_t(ub) << 16);
                }
                uint16_t q2;
                uint8_t sc;
                quantize_mxfp8_pair(__bfloat162float(a), __bfloat162float(b), q2, sc);
                stg_q16[k * 512 + tid] = q2;
                if ((tid & 15) == 0) {
                    stg_sc[k * 32 + (tid >> 4)] = sc;
                }
            }
        } else {
            uint32_t* stg_b32 = reinterpret_cast<uint32_t*>(stage_row);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int c = k * 1024 + tid * 2;
                float2 nw = *reinterpret_cast<const float2*>(next_weight + c);
                __hip_bfloat16 a = __float2bfloat16(res_v[2*k]   * r_rstd * nw.x);
                __hip_bfloat16 b = __float2bfloat16(res_v[2*k+1] * r_rstd * nw.y);
                uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
                uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
                stg_b32[k * 512 + tid] = uint32_t(ua) | (uint32_t(ub) << 16);
            }
        }
    }

    block_sync<true>(peer_flags, me, bid, 1, epoch);

    const int owner = (me + warp) & 7;
    const bool is_remote_ag = (warp != 0);
    for (int j = bid; j < q; j += gdim) {
        int row = owner * q + j;
        if (row < M) {
            const uint8_t* src_row = peer_out[owner] + size_t(j) * out_row_bytes;
            if constexpr (OUT_MXFP8) {
                const uint4* src_q = reinterpret_cast<const uint4*>(src_row);
                uint4* dst_q = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(next_out) + size_t(row) * H);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    dst_q[u * 64 + lane] = is_remote_ag ? ld_remote_u4(&src_q[u * 64 + lane]) : src_q[u * 64 + lane];
                }
                if (lane < 16) {
                    const uint4* src_s = reinterpret_cast<const uint4*>(src_row + H);
                    uint4* dst_s = reinterpret_cast<uint4*>(scales_out + size_t(row) * (H / 32));
                    dst_s[lane] = is_remote_ag ? ld_remote_u4(&src_s[lane]) : src_s[lane];
                }
            } else {
                const uint4* src_b = reinterpret_cast<const uint4*>(src_row);
                uint4* dst_b = reinterpret_cast<uint4*>(next_out) + size_t(row) * 1024;
                #pragma unroll
                for (int u = 0; u < 16; ++u) {
                    dst_b[u * 64 + lane] = is_remote_ag ? ld_remote_u4(&src_b[u * 64 + lane]) : src_b[u * 64 + lane];
                }
            }
        }
    }
}

void launch_ergo_2stage(
    int mode,
    bool registered,
    int me,
    torch::Tensor dev_epoch,
    int64_t branch_ptrs_addr,
    int64_t shared_ptrs_addr,
    torch::Tensor branch_in,
    c10::optional<torch::Tensor> shared_in,
    c10::optional<torch::Tensor> shared_scale,
    torch::Tensor post_weight,
    torch::Tensor branch_coef,
    torch::Tensor residual_coef,
    torch::Tensor residual_in,
    torch::Tensor next_weight,
    double eps,
    torch::Tensor residual_out,
    torch::Tensor next_out,
    c10::optional<torch::Tensor> scales_out,
    c10::optional<torch::Tensor> owned_bf16_out,
    torch::Tensor stage_ptrs,
    torch::Tensor flag_ptrs,
    int64_t in_stage_off,
    int64_t out_stage_off
) {
    int M = branch_in.size(0);
    int q = (M + WORLD - 1) / WORLD;
    int gdim = max(1, min(MAX_BLOCKS, q));

    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    uint32_t* ep_ptr = reinterpret_cast<uint32_t*>(dev_epoch.data_ptr<int32_t>());
    const uint64_t* bp = reinterpret_cast<const uint64_t*>(branch_ptrs_addr);
    const uint64_t* sp = reinterpret_cast<const uint64_t*>(shared_ptrs_addr);
    const __hip_bfloat16* b_ptr = reinterpret_cast<const __hip_bfloat16*>(branch_in.data_ptr());
    const __hip_bfloat16* s_ptr = (shared_in.has_value() && shared_in->numel() > 0)
        ? reinterpret_cast<const __hip_bfloat16*>(shared_in->data_ptr()) : nullptr;
    const float* ss_ptr = (shared_scale.has_value() && shared_scale->numel() > 0)
        ? shared_scale->data_ptr<float>() : nullptr;
    uint8_t* sc_ptr = (scales_out.has_value() && scales_out->numel() > 0)
        ? scales_out->data_ptr<uint8_t>() : nullptr;
    __hip_bfloat16* own_ptr = (owned_bf16_out.has_value() && owned_bf16_out->numel() > 0)
        ? reinterpret_cast<__hip_bfloat16*>(owned_bf16_out->data_ptr()) : nullptr;
    const uint64_t* stp = reinterpret_cast<const uint64_t*>(stage_ptrs.data_ptr<int64_t>());
    const uint64_t* flp = reinterpret_cast<const uint64_t*>(flag_ptrs.data_ptr<int64_t>());

    #define CALL_K(REG, SH, FP8, SHSHARD) \
        ergo_2stage_boundary_kernel<REG, SH, FP8, SHSHARD><<<gdim, THREADS, 0, stream>>>( \
            M, me, ep_ptr, bp, sp, b_ptr, s_ptr, ss_ptr, \
            post_weight.data_ptr<float>(), branch_coef.data_ptr<float>(), \
            residual_coef.data_ptr<float>(), residual_in.data_ptr<float>(), \
            next_weight.data_ptr<float>(), float(eps), \
            residual_out.data_ptr<float>(), next_out.data_ptr(), sc_ptr, own_ptr, \
            stp, flp, size_t(in_stage_off), size_t(out_stage_off))

    if (registered) {
        if (mode == 0)      CALL_K(true,  false, false, false);
        else if (mode == 1) CALL_K(true,  false, true,  false);
        else if (mode == 2) CALL_K(true,  true,  false, false);
        else                CALL_K(true,  true,  false, true);
    } else {
        if (mode == 0)      CALL_K(false, false, false, false);
        else if (mode == 1) CALL_K(false, false, true,  false);
        else if (mode == 2) CALL_K(false, true,  false, false);
        else                CALL_K(false, true,  false, true);
    }
    #undef CALL_K
}

// Fast 1-barrier fused FP32->BF16 owned-residual AllGather (~20us vs ~120us RCCL!):
// Phase 1: each rank converts its q owned FP32 residual rows -> BF16 into peer_out[me][parity].
// Sync:    per-block barrier (phase=1, monotonic dev_epoch[bid]).
// Phase 2: 1 warp per rank pulls peer_out[owner][parity] -> out[owner*q + j] in 1 KB xGMI bursts!
__global__ __launch_bounds__(THREADS, 1)
void ergo_gather_owned_residual_bf16_kernel(
    int M, int me,
    uint32_t* __restrict__ dev_epoch,
    const float* __restrict__ residual_in,
    __hip_bfloat16* __restrict__ out_bf16,
    const uint64_t* __restrict__ stage_ptrs,
    const uint64_t* __restrict__ flag_ptrs,
    size_t out_stage_off
) {
    __shared__ uint32_t s_epoch;
    const int tid  = threadIdx.x;
    const int bid  = blockIdx.x;
    const int gdim = gridDim.x;
    const int warp = tid >> 6;
    const int lane = tid & 63;

    if (tid == 0) {
        uint32_t ep = dev_epoch[bid] + 1u;
        dev_epoch[bid] = ep;
        s_epoch = ep;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;

    const int q = (M + WORLD - 1) / WORLD;
    const size_t parity_out = size_t(epoch & 1u) * OUT_SLOT_BYTES;
    uint8_t* peer_out[WORLD];
    uint32_t* peer_flags[WORLD];
    #pragma unroll
    for (int r = 0; r < WORLD; ++r) {
        peer_out[r]   = reinterpret_cast<uint8_t*>(stage_ptrs[r]) + out_stage_off + parity_out;
        peer_flags[r] = reinterpret_cast<uint32_t*>(flag_ptrs[r]);
    }

    // Phase 1: convert owned FP32 rows -> BF16 into uncached peer_out[me]
    for (int j = bid; j < q; j += gdim) {
        int row = me * q + j;
        if (row >= M) break;
        const float* src = residual_in + size_t(row) * H;
        uint32_t* dst32  = reinterpret_cast<uint32_t*>(peer_out[me] + size_t(j) * BF16_ROW_STRIDE);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = k * 1024 + tid * 2;
            float2 v = *reinterpret_cast<const float2*>(src + c);
            __hip_bfloat16 a = __float2bfloat16(v.x);
            __hip_bfloat16 b = __float2bfloat16(v.y);
            uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
            uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
            dst32[k * 512 + tid] = uint32_t(ua) | (uint32_t(ub) << 16);
        }
    }

    block_sync<true>(peer_flags, me, bid, 1, epoch);

    // Phase 2: 1 warp per rank pulls BF16 rows into out_bf16
    const int owner = (me + warp) & 7;
    const bool is_remote_g = (warp != 0);
    for (int j = bid; j < q; j += gdim) {
        int row = owner * q + j;
        if (row < M) {
            const uint4* src_b = reinterpret_cast<const uint4*>(peer_out[owner] + size_t(j) * BF16_ROW_STRIDE);
            uint4* dst_b = reinterpret_cast<uint4*>(out_bf16) + size_t(row) * 1024;
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                dst_b[u * 64 + lane] = is_remote_g ? ld_remote_u4(&src_b[u * 64 + lane]) : src_b[u * 64 + lane];
            }
        }
    }
}

void launch_gather_owned_residual_bf16(
    int me,
    torch::Tensor dev_epoch,
    torch::Tensor residual_in,
    torch::Tensor out_bf16,
    torch::Tensor stage_ptrs,
    torch::Tensor flag_ptrs,
    int64_t out_stage_off
) {
    int M = residual_in.size(0);
    int q = (M + WORLD - 1) / WORLD;
    int gdim = max(1, min(MAX_BLOCKS, q));
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    ergo_gather_owned_residual_bf16_kernel<<<gdim, THREADS, 0, stream>>>(
        M, me,
        reinterpret_cast<uint32_t*>(dev_epoch.data_ptr<int32_t>()),
        residual_in.data_ptr<float>(),
        reinterpret_cast<__hip_bfloat16*>(out_bf16.data_ptr()),
        reinterpret_cast<const uint64_t*>(stage_ptrs.data_ptr<int64_t>()),
        reinterpret_cast<const uint64_t*>(flag_ptrs.data_ptr<int64_t>()),
        size_t(out_stage_off)
    );
}

// ============================================================================
// Local HBM kernels for ErgoSdmaBoundary8 (8-rank zero-CU SDMA prefill comm)
// ============================================================================

__device__ __forceinline__ uint32_t ld_nt_u32(const uint32_t* ptr) {
    return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ void st_nt_u32(uint32_t* ptr, uint32_t val) {
    __builtin_nontemporal_store(val, ptr);
}

// Local 8-rank deterministic FP32 sum of SDMA-received peer shards + local shard,
// optional Shared RMSNorm, Ergo Residual-Norm, and owned next_input BF16 output.
template <bool HAS_SHARED>
__global__ __launch_bounds__(THREADS, 2)
void ergo_sdma_reduce_norm_kernel(
    int M, int me, int q,
    const __hip_bfloat16* __restrict__ branch_recv, // [WORLD, q, H] (peer r at r*q*H; me slot unused -> read branch_local)
    const __hip_bfloat16* __restrict__ branch_local,// [M, H]
    const __hip_bfloat16* __restrict__ shared_recv, // [WORLD, q, H] (nullable)
    const __hip_bfloat16* __restrict__ shared_local,// [M, H] (nullable)
    const float* __restrict__ shared_scale,
    const float* __restrict__ post_weight,
    const float* __restrict__ branch_coef,
    const float* __restrict__ residual_coef,
    const float* __restrict__ residual_in,
    const float* __restrict__ next_weight,
    float eps,
    float* __restrict__ residual_out,
    __hip_bfloat16* __restrict__ owned_next_out     // [q, H] (rank me's owned rows)
) {
    __shared__ float r_smem[WARPS];
    const int tid = threadIdx.x;
    const float inv_h = 1.0f / float(H);
    const size_t shard_u32 = size_t(q) * 4096;
    const int my_rows = max(0, min(M - me * q, q));

    for (int j = blockIdx.x; j < my_rows; j += gridDim.x) {
        int row = me * q + j;
        float b_acc[16];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float a0 = 0.0f, a1 = 0.0f;
            int col_u32 = k * 512 + tid;
            #pragma unroll
            for (int r = 0; r < WORLD; ++r) {
                uint32_t dw;
                if (r == me) {
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(branch_local) + size_t(row) * 4096;
                    dw = p[col_u32];
                } else {
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(branch_recv) + size_t(r) * shard_u32 + size_t(j) * 4096;
                    dw = ld_nt_u32(p + col_u32);
                }
                a0 += __uint_as_float(dw << 16);
                a1 += __uint_as_float(dw & 0xFFFF0000u);
            }
            b_acc[2 * k]     = __bfloat162float(__float2bfloat16(a0));
            b_acc[2 * k + 1] = __bfloat162float(__float2bfloat16(a1));
        }

        if constexpr (HAS_SHARED) {
            float s_acc[16];
            float s_sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float a0 = 0.0f, a1 = 0.0f;
                int col_u32 = k * 512 + tid;
                #pragma unroll
                for (int r = 0; r < WORLD; ++r) {
                    uint32_t dw;
                    if (r == me) {
                        const uint32_t* p = reinterpret_cast<const uint32_t*>(shared_local) + size_t(row) * 4096;
                        dw = p[col_u32];
                    } else {
                        const uint32_t* p = reinterpret_cast<const uint32_t*>(shared_recv) + size_t(r) * shard_u32 + size_t(j) * 4096;
                        dw = ld_nt_u32(p + col_u32);
                    }
                    a0 += __uint_as_float(dw << 16);
                    a1 += __uint_as_float(dw & 0xFFFF0000u);
                }
                float f0 = __bfloat162float(__float2bfloat16(a0));
                float f1 = __bfloat162float(__float2bfloat16(a1));
                s_acc[2 * k]     = f0;
                s_acc[2 * k + 1] = f1;
                s_sq += f0 * f0 + f1 * f1;
            }
            float s_rstd = rsqrtf(block_reduce_sum(s_sq, r_smem) * inv_h + eps);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int c = k * 1024 + tid * 2;
                float2 sw = *reinterpret_cast<const float2*>(shared_scale + c);
                float sh0 = __bfloat162float(__float2bfloat16(s_acc[2 * k]     * s_rstd * sw.x));
                float sh1 = __bfloat162float(__float2bfloat16(s_acc[2 * k + 1] * s_rstd * sw.y));
                b_acc[2 * k]     = __bfloat162float(__float2bfloat16(b_acc[2 * k]     + sh0));
                b_acc[2 * k + 1] = __bfloat162float(__float2bfloat16(b_acc[2 * k + 1] + sh1));
            }
        }

        float b_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) b_sq += b_acc[i] * b_acc[i];
        float b_rstd = rsqrtf(block_reduce_sum(b_sq, r_smem) * inv_h + eps);

        const float* ri_row = residual_in  + size_t(row) * H;
        float*       ro_row = residual_out + size_t(row) * H;
        float res_v[16];
        float r_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = k * 1024 + tid * 2;
            float2 pw = *reinterpret_cast<const float2*>(post_weight + c);
            float2 bc = *reinterpret_cast<const float2*>(branch_coef + c);
            float2 rc = *reinterpret_cast<const float2*>(residual_coef + c);
            float2 ri = *reinterpret_cast<const float2*>(ri_row + c);
            float r0 = bc.x * (b_acc[2 * k]     * b_rstd * pw.x) + rc.x * ri.x;
            float r1 = bc.y * (b_acc[2 * k + 1] * b_rstd * pw.y) + rc.y * ri.y;
            res_v[2 * k]     = r0;
            res_v[2 * k + 1] = r1;
            *reinterpret_cast<float2*>(ro_row + c) = make_float2(r0, r1);
            r_sq += r0 * r0 + r1 * r1;
        }

        float r_rstd = rsqrtf(block_reduce_sum(r_sq, r_smem) * inv_h + eps);
        uint32_t* out32 = reinterpret_cast<uint32_t*>(owned_next_out) + size_t(j) * 4096;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = k * 1024 + tid * 2;
            float2 nw = *reinterpret_cast<const float2*>(next_weight + c);
            __hip_bfloat16 a = __float2bfloat16(res_v[2 * k]     * r_rstd * nw.x);
            __hip_bfloat16 b = __float2bfloat16(res_v[2 * k + 1] * r_rstd * nw.y);
            uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
            uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
            st_nt_u32(out32 + k * 512 + tid, uint32_t(ua) | (uint32_t(ub) << 16));
        }
    }
}

// Fast nontemporal unpack from SDMA coarse-grained receive buffer into output tensor
__global__ __launch_bounds__(256, 4)
void ergo_sdma_nt_copy_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_u4) {
    size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    size_t stride = size_t(gridDim.x) * 256;
    for (size_t i = idx; i < n_u4; i += stride) {
        dst[i] = ld_remote_u4(src + i);
    }
}

// Fast nontemporal FP32 -> BF16 conversion of owned residual rows into SDMA AG source
__global__ __launch_bounds__(256, 4)
void ergo_sdma_f32_to_bf16_nt_kernel(const float* __restrict__ src, uint32_t* __restrict__ dst, size_t n_pairs) {
    size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    size_t stride = size_t(gridDim.x) * 256;
    for (size_t i = idx; i < n_pairs; i += stride) {
        float2 v = *reinterpret_cast<const float2*>(src + i * 2);
        __hip_bfloat16 a = __float2bfloat16(v.x);
        __hip_bfloat16 b = __float2bfloat16(v.y);
        uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
        uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
        st_nt_u32(dst + i, uint32_t(ua) | (uint32_t(ub) << 16));
    }
}

void launch_sdma_nt_copy(torch::Tensor src, torch::Tensor dst) {
    size_t n_u4 = (size_t(src.numel()) * src.element_size()) / 16;
    int gdim = std::min<size_t>((n_u4 + 255) / 256, 2048);
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    ergo_sdma_nt_copy_kernel<<<gdim, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(src.data_ptr()),
        reinterpret_cast<uint4*>(dst.data_ptr()),
        n_u4
    );
}

void launch_sdma_f32_to_bf16_nt(torch::Tensor src, torch::Tensor dst) {
    size_t n_pairs = size_t(src.numel()) / 2;
    int gdim = std::min<size_t>((n_pairs + 255) / 256, 2048);
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    ergo_sdma_f32_to_bf16_nt_kernel<<<gdim, 256, 0, stream>>>(
        src.data_ptr<float>(),
        reinterpret_cast<uint32_t*>(dst.data_ptr()),
        n_pairs
    );
}

void launch_sdma_reduce_norm(
    int me,
    torch::Tensor branch_recv,
    torch::Tensor branch_local,
    c10::optional<torch::Tensor> shared_recv,
    c10::optional<torch::Tensor> shared_local,
    c10::optional<torch::Tensor> shared_scale,
    torch::Tensor post_weight,
    torch::Tensor branch_coef,
    torch::Tensor residual_coef,
    torch::Tensor residual_in,
    torch::Tensor next_weight,
    double eps,
    torch::Tensor residual_out,
    torch::Tensor owned_next_out
) {
    int M = branch_local.size(0);
    int q = (M + WORLD - 1) / WORLD;
    int my_rows = max(0, min(M - me * q, q));
    if (my_rows == 0) return;
    int gdim = min(my_rows, 512);
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    bool has_sh = shared_local.has_value() && shared_local->numel() > 0;
    const __hip_bfloat16* br = reinterpret_cast<const __hip_bfloat16*>(branch_recv.data_ptr());
    const __hip_bfloat16* bl = reinterpret_cast<const __hip_bfloat16*>(branch_local.data_ptr());
    const __hip_bfloat16* sr = has_sh ? reinterpret_cast<const __hip_bfloat16*>(shared_recv->data_ptr()) : nullptr;
    const __hip_bfloat16* sl = has_sh ? reinterpret_cast<const __hip_bfloat16*>(shared_local->data_ptr()) : nullptr;
    const float* ss = has_sh ? shared_scale->data_ptr<float>() : nullptr;
    __hip_bfloat16* on = reinterpret_cast<__hip_bfloat16*>(owned_next_out.data_ptr());
    if (has_sh) {
        ergo_sdma_reduce_norm_kernel<true><<<gdim, THREADS, 0, stream>>>(
            M, me, q, br, bl, sr, sl, ss,
            post_weight.data_ptr<float>(), branch_coef.data_ptr<float>(),
            residual_coef.data_ptr<float>(), residual_in.data_ptr<float>(),
            next_weight.data_ptr<float>(), float(eps),
            residual_out.data_ptr<float>(), on
        );
    } else {
        ergo_sdma_reduce_norm_kernel<false><<<gdim, THREADS, 0, stream>>>(
            M, me, q, br, bl, nullptr, nullptr, nullptr,
            post_weight.data_ptr<float>(), branch_coef.data_ptr<float>(),
            residual_coef.data_ptr<float>(), residual_in.data_ptr<float>(),
            next_weight.data_ptr<float>(), float(eps),
            residual_out.data_ptr<float>(), on
        );
    }
}

// Single 1-wave (8-thread) parallel wait for all 7 peer SDMA flags (replaces 7 sequential hipStreamWaitValue64 launches)
__global__ __launch_bounds__(64, 1)
void ergo_sdma_wait7_kernel(const uint8_t* __restrict__ flag_base, int flag_reg, int me, uint64_t seq) {
    int p = threadIdx.x;
    if (p < WORLD && p != me) {
        size_t off = size_t(flag_reg * WORLD + p) * 64;
        const uint64_t* ptr = reinterpret_cast<const uint64_t*>(flag_base + off);
        while (__hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(2);
        }
    }
}

void launch_sdma_wait7(uint64_t flag_base_addr, int flag_reg, int me, uint64_t seq) {
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    ergo_sdma_wait7_kernel<<<1, 64, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(flag_base_addr), flag_reg, me, seq
    );
}

// =========================================================================
// Fast C++ SDMA Pusher (eliminates ~265us/boundary Python ctypes overhead!)
// =========================================================================
struct HsaAgent { uint64_t handle; };
struct HsaSignal { uint64_t handle; };

using pfn_sig_store_t = void (*)(HsaSignal, int64_t);
using pfn_sig_wait_t  = int64_t (*)(HsaSignal, int, int64_t, uint64_t, int);
using pfn_async_copy_t = int (*)(
    void*, HsaAgent, const void*, HsaAgent, size_t,
    uint32_t, const HsaSignal*, HsaSignal, uint32_t, bool
);

static constexpr int SDMA_RING_SIZE = 128;
static constexpr int SDMA_TOTAL_REGS = 12;
static constexpr int SDMA_FLAG_STRIDE = 64;
static constexpr int HSA_COND_LT = 2;
static constexpr int HSA_WAIT_ACTIVE = 1;

struct SdmaCtx {
    int rank;
    uint64_t pool_ptrs[WORLD];
    uint64_t flag_ptrs[WORLD];
    HsaAgent agents[WORLD];
    uint32_t engines[WORLD];
    uint64_t offsets[SDMA_TOTAL_REGS];
    uint64_t seq_words_base;

    HsaSignal ring_trigger[SDMA_RING_SIZE];
    uint64_t  ring_trigger_ptr[SDMA_RING_SIZE];
    HsaSignal ring_done[SDMA_RING_SIZE][WORLD];
    HsaSignal ring_fdone[SDMA_RING_SIZE][WORLD];
    uint8_t   ring_used_mask[SDMA_RING_SIZE];

    uint64_t  seq[SDMA_TOTAL_REGS];
    int       parity[2];
    uint64_t  pushes;

    pfn_sig_store_t  sig_store;
    pfn_sig_wait_t   sig_wait;
    pfn_async_copy_t async_copy;
};

static inline void sdma_wait_slot(SdmaCtx* ctx, int slot_idx) {
    uint8_t mask = ctx->ring_used_mask[slot_idx];
    if (!mask) return;
    for (int p = 0; p < WORLD; ++p) {
        if (!((mask >> p) & 1)) continue;
        while (ctx->sig_wait(ctx->ring_done[slot_idx][p], HSA_COND_LT, 1, 1ull << 40, HSA_WAIT_ACTIVE) > 0) {}
        while (ctx->sig_wait(ctx->ring_fdone[slot_idx][p], HSA_COND_LT, 1, 1ull << 40, HSA_WAIT_ACTIVE) > 0) {}
    }
    ctx->ring_used_mask[slot_idx] = 0;
}

static inline uint64_t sdma_push_rs_internal(
    SdmaCtx* ctx, int reg_b, int reg_s, int m, uint64_t b_base, uint64_t s_base, hipStream_t stream
) {
    const int me = ctx->rank;
    const int q = (m + WORLD - 1) / WORLD;
    const size_t row_bytes = size_t(H) * 2;
    const size_t shard_stride = size_t(q) * row_bytes;
    const size_t dst_off = size_t(me) * shard_stride;
    const bool has_sh = (s_base != 0);

    ctx->seq[reg_b] += 1;
    uint64_t seq = ctx->seq[reg_b];
    int slot_idx = int(ctx->pushes % SDMA_RING_SIZE);
    ctx->pushes += 1;
    sdma_wait_slot(ctx, slot_idx);

    HsaSignal trig = ctx->ring_trigger[slot_idx];
    ctx->sig_store(trig, 1);
    uint64_t word = ctx->seq_words_base + size_t(slot_idx) * 8;
    uint8_t used = 0;

    for (int p = 0; p < WORLD; ++p) {
        if (p == me) continue;
        int r0 = p * q;
        int n_p = std::max(0, std::min(m - r0, q));
        if (n_p <= 0) continue;
        used |= uint8_t(1u << p);
        size_t nb = size_t(n_p) * row_bytes;
        size_t src_off = size_t(r0) * row_bytes;
        HsaSignal done = ctx->ring_done[slot_idx][p];
        HsaSignal fdone = ctx->ring_fdone[slot_idx][p];
        ctx->sig_store(done, has_sh ? 2 : 1);
        ctx->sig_store(fdone, 1);
        uint32_t eng = ctx->engines[p];
        int rc = ctx->async_copy(
            reinterpret_cast<void*>(ctx->pool_ptrs[p] + ctx->offsets[reg_b] + dst_off),
            ctx->agents[p],
            reinterpret_cast<const void*>(b_base + src_off),
            ctx->agents[me], nb, 1, &trig, done, eng, true
        );
        if (rc != 0) throw std::runtime_error("SDMA RS branch copy failed");
        if (has_sh) {
            rc = ctx->async_copy(
                reinterpret_cast<void*>(ctx->pool_ptrs[p] + ctx->offsets[reg_s] + dst_off),
                ctx->agents[p],
                reinterpret_cast<const void*>(s_base + src_off),
                ctx->agents[me], nb, 1, &trig, done, eng, true
            );
            if (rc != 0) throw std::runtime_error("SDMA RS shared copy failed");
        }
        uint64_t f_dst = ctx->flag_ptrs[p] + size_t(reg_b * WORLD + me) * SDMA_FLAG_STRIDE;
        rc = ctx->async_copy(
            reinterpret_cast<void*>(f_dst), ctx->agents[p],
            reinterpret_cast<const void*>(word), ctx->agents[me],
            8, 1, &done, fdone, eng, true
        );
        if (rc != 0) throw std::runtime_error("SDMA RS flag copy failed");
    }
    ctx->ring_used_mask[slot_idx] = used;
    (void)hipStreamWriteValue64(stream, reinterpret_cast<void*>(word), seq, 0);
    (void)hipStreamWriteValue64(stream, reinterpret_cast<void*>(ctx->ring_trigger_ptr[slot_idx]), 0, 0);
    return seq;
}

static inline uint64_t sdma_push_ag_internal(
    SdmaCtx* ctx, int reg_ag, int m, hipStream_t stream
) {
    const int me = ctx->rank;
    const int q = (m + WORLD - 1) / WORLD;
    const size_t row_bytes = size_t(H) * 2;
    const int my_r0 = me * q;
    const int my_n = std::max(0, std::min(m - my_r0, q));
    const size_t my_off = size_t(my_r0) * row_bytes;
    const size_t my_nb = size_t(my_n) * row_bytes;
    const uint64_t my_src = ctx->pool_ptrs[me] + ctx->offsets[reg_ag] + my_off;

    ctx->seq[reg_ag] += 1;
    uint64_t seq = ctx->seq[reg_ag];
    int slot_idx = int(ctx->pushes % SDMA_RING_SIZE);
    ctx->pushes += 1;
    sdma_wait_slot(ctx, slot_idx);

    HsaSignal trig = ctx->ring_trigger[slot_idx];
    ctx->sig_store(trig, 1);
    uint64_t word = ctx->seq_words_base + size_t(slot_idx) * 8;
    uint8_t used = 0;

    if (my_n > 0) {
        for (int p = 0; p < WORLD; ++p) {
            if (p == me) continue;
            used |= uint8_t(1u << p);
            HsaSignal done = ctx->ring_done[slot_idx][p];
            HsaSignal fdone = ctx->ring_fdone[slot_idx][p];
            ctx->sig_store(done, 1);
            ctx->sig_store(fdone, 1);
            uint32_t eng = ctx->engines[p];
            int rc = ctx->async_copy(
                reinterpret_cast<void*>(ctx->pool_ptrs[p] + ctx->offsets[reg_ag] + my_off),
                ctx->agents[p],
                reinterpret_cast<const void*>(my_src),
                ctx->agents[me], my_nb, 1, &trig, done, eng, true
            );
            if (rc != 0) throw std::runtime_error("SDMA AG data copy failed");
            uint64_t f_dst = ctx->flag_ptrs[p] + size_t(reg_ag * WORLD + me) * SDMA_FLAG_STRIDE;
            rc = ctx->async_copy(
                reinterpret_cast<void*>(f_dst), ctx->agents[p],
                reinterpret_cast<const void*>(word), ctx->agents[me],
                8, 1, &done, fdone, eng, true
            );
            if (rc != 0) throw std::runtime_error("SDMA AG flag copy failed");
        }
    }
    ctx->ring_used_mask[slot_idx] = used;
    (void)hipStreamWriteValue64(stream, reinterpret_cast<void*>(word), seq, 0);
    (void)hipStreamWriteValue64(stream, reinterpret_cast<void*>(ctx->ring_trigger_ptr[slot_idx]), 0, 0);
    return seq;
}

uint64_t sdma_create_ctx(
    const std::string& hsa_lib_path,
    int rank,
    const std::vector<uint64_t>& pool_ptrs,
    const std::vector<uint64_t>& flag_ptrs,
    const std::vector<uint64_t>& agents,
    const std::vector<uint32_t>& engines,
    const std::vector<uint64_t>& offsets,
    uint64_t seq_words_base,
    const std::vector<uint64_t>& ring_triggers,
    const std::vector<uint64_t>& ring_trigger_ptrs,
    const std::vector<uint64_t>& ring_done,
    const std::vector<uint64_t>& ring_fdone
) {
    void* handle = dlopen(hsa_lib_path.c_str(), RTLD_NOLOAD | RTLD_LAZY);
    if (!handle) handle = dlopen(hsa_lib_path.c_str(), RTLD_LAZY);
    if (!handle) throw std::runtime_error("dlopen libhsa failed");

    auto* ctx = new SdmaCtx();
    memset(ctx, 0, sizeof(SdmaCtx));
    ctx->rank = rank;
    ctx->seq_words_base = seq_words_base;
    for (int i = 0; i < WORLD; ++i) {
        ctx->pool_ptrs[i] = pool_ptrs[i];
        ctx->flag_ptrs[i] = flag_ptrs[i];
        ctx->agents[i].handle = agents[i];
        ctx->engines[i] = engines[i];
    }
    for (int i = 0; i < SDMA_TOTAL_REGS; ++i) ctx->offsets[i] = offsets[i];
    for (int s = 0; s < SDMA_RING_SIZE; ++s) {
        ctx->ring_trigger[s].handle = ring_triggers[s];
        ctx->ring_trigger_ptr[s] = ring_trigger_ptrs[s];
        for (int p = 0; p < WORLD; ++p) {
            ctx->ring_done[s][p].handle = ring_done[s * WORLD + p];
            ctx->ring_fdone[s][p].handle = ring_fdone[s * WORLD + p];
        }
    }
    ctx->sig_store  = reinterpret_cast<pfn_sig_store_t>(dlsym(handle, "hsa_signal_store_relaxed"));
    ctx->sig_wait   = reinterpret_cast<pfn_sig_wait_t>(dlsym(handle, "hsa_signal_wait_scacquire"));
    ctx->async_copy = reinterpret_cast<pfn_async_copy_t>(dlsym(handle, "hsa_amd_memory_async_copy_on_engine"));
    if (!ctx->sig_store || !ctx->sig_wait || !ctx->async_copy) {
        delete ctx;
        throw std::runtime_error("dlsym HSA functions failed");
    }
    return reinterpret_cast<uint64_t>(ctx);
}

void sdma_boundary_run(
    uint64_t ctx_addr,
    int ubatch_id,
    torch::Tensor branch,
    torch::Tensor residual,
    torch::Tensor post_weight,
    torch::Tensor branch_coef,
    torch::Tensor residual_coef,
    torch::Tensor next_weight,
    double eps,
    c10::optional<torch::Tensor> shared,
    c10::optional<torch::Tensor> shared_scale,
    torch::Tensor residual_out,
    torch::Tensor next_input
) {
    auto* ctx = reinterpret_cast<SdmaCtx*>(ctx_addr);
    const int u = ubatch_id & 1;
    const int par = ctx->parity[u];
    ctx->parity[u] = par ^ 1;
    const int reg_b  = (u * 2 + par) * 3 + 0;
    const int reg_s  = (u * 2 + par) * 3 + 1;
    const int reg_ag = (u * 2 + par) * 3 + 2;

    const int m = branch.size(0);
    const int q = (m + WORLD - 1) / WORLD;
    const int me = ctx->rank;
    const int my_r0 = me * q;
    const int my_rows = std::max(0, std::min(m - my_r0, q));
    const bool has_sh = shared.has_value() && shared->numel() > 0;
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    uint64_t b_base = reinterpret_cast<uint64_t>(branch.data_ptr());
    uint64_t s_base = has_sh ? reinterpret_cast<uint64_t>(shared->data_ptr()) : 0;

    // Stage 1: SDMA ReduceScatter push + 1-wave wait7
    uint64_t seq_rs = sdma_push_rs_internal(ctx, reg_b, reg_s, m, b_base, s_base, stream);
    ergo_sdma_wait7_kernel<<<1, 64, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(ctx->flag_ptrs[me]), reg_b, me, seq_rs
    );

    // Local FP32 8-rank sum + Ergo Residual-Norm -> owned slice of ag_region
    const __hip_bfloat16* br = reinterpret_cast<const __hip_bfloat16*>(ctx->pool_ptrs[me] + ctx->offsets[reg_b]);
    const __hip_bfloat16* bl = reinterpret_cast<const __hip_bfloat16*>(b_base);
    const __hip_bfloat16* sr = has_sh ? reinterpret_cast<const __hip_bfloat16*>(ctx->pool_ptrs[me] + ctx->offsets[reg_s]) : nullptr;
    const __hip_bfloat16* sl = has_sh ? reinterpret_cast<const __hip_bfloat16*>(s_base) : nullptr;
    const float* ss = has_sh ? shared_scale->data_ptr<float>() : nullptr;
    __hip_bfloat16* ag_base = reinterpret_cast<__hip_bfloat16*>(ctx->pool_ptrs[me] + ctx->offsets[reg_ag]);
    __hip_bfloat16* owned_next = ag_base + size_t(my_r0) * H;

    if (my_rows > 0) {
        int gdim = std::min(my_rows, 512);
        if (has_sh) {
            ergo_sdma_reduce_norm_kernel<true><<<gdim, THREADS, 0, stream>>>(
                m, me, q, br, bl, sr, sl, ss,
                post_weight.data_ptr<float>(), branch_coef.data_ptr<float>(),
                residual_coef.data_ptr<float>(), residual.data_ptr<float>(),
                next_weight.data_ptr<float>(), float(eps),
                residual_out.data_ptr<float>(), owned_next
            );
        } else {
            ergo_sdma_reduce_norm_kernel<false><<<gdim, THREADS, 0, stream>>>(
                m, me, q, br, bl, nullptr, nullptr, nullptr,
                post_weight.data_ptr<float>(), branch_coef.data_ptr<float>(),
                residual_coef.data_ptr<float>(), residual.data_ptr<float>(),
                next_weight.data_ptr<float>(), float(eps),
                residual_out.data_ptr<float>(), owned_next
            );
        }
    }

    // Stage 2: SDMA AllGather push + 1-wave wait7 + nontemporal unpack into next_input
    uint64_t seq_ag = sdma_push_ag_internal(ctx, reg_ag, m, stream);
    ergo_sdma_wait7_kernel<<<1, 64, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(ctx->flag_ptrs[me]), reg_ag, me, seq_ag
    );
    size_t n_u4 = (size_t(m) * H * 2) / 16;
    int cp_gdim = std::min<size_t>((n_u4 + 255) / 256, 2048);
    ergo_sdma_nt_copy_kernel<<<cp_gdim, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(ag_base),
        reinterpret_cast<uint4*>(next_input.data_ptr()),
        n_u4
    );
}

void sdma_gather_run(
    uint64_t ctx_addr,
    int ubatch_id,
    torch::Tensor residual,
    torch::Tensor out
) {
    auto* ctx = reinterpret_cast<SdmaCtx*>(ctx_addr);
    const int u = ubatch_id & 1;
    const int par = ctx->parity[u];
    ctx->parity[u] = par ^ 1;
    const int reg_ag = (u * 2 + par) * 3 + 2;

    const int m = residual.size(0);
    const int q = (m + WORLD - 1) / WORLD;
    const int me = ctx->rank;
    const int my_r0 = me * q;
    const int my_rows = std::max(0, std::min(m - my_r0, q));
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    __hip_bfloat16* ag_base = reinterpret_cast<__hip_bfloat16*>(ctx->pool_ptrs[me] + ctx->offsets[reg_ag]);
    if (my_rows > 0) {
        size_t n_pairs = (size_t(my_rows) * H) / 2;
        int cv_gdim = std::min<size_t>((n_pairs + 255) / 256, 2048);
        ergo_sdma_f32_to_bf16_nt_kernel<<<cv_gdim, 256, 0, stream>>>(
            residual.data_ptr<float>() + size_t(my_r0) * H,
            reinterpret_cast<uint32_t*>(ag_base + size_t(my_r0) * H),
            n_pairs
        );
    }
    uint64_t seq_ag = sdma_push_ag_internal(ctx, reg_ag, m, stream);
    ergo_sdma_wait7_kernel<<<1, 64, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(ctx->flag_ptrs[me]), reg_ag, me, seq_ag
    );
    size_t n_u4 = (size_t(m) * H * 2) / 16;
    int cp_gdim = std::min<size_t>((n_u4 + 255) / 256, 2048);
    ergo_sdma_nt_copy_kernel<<<cp_gdim, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(ag_base),
        reinterpret_cast<uint4*>(out.data_ptr()),
        n_u4
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch", &launch_ergo_2stage, "Launch warp-per-peer 2-stage fused Ergo boundary");
    m.def("gather_owned_residual_bf16", &launch_gather_owned_residual_bf16, "Fast fused owned FP32->BF16 residual AllGather");
    m.def("sdma_reduce_norm", &launch_sdma_reduce_norm, "Local 8-rank FP32 sum + Ergo Residual-Norm after SDMA Push");
    m.def("sdma_nt_copy", &launch_sdma_nt_copy, "Nontemporal L2-bypass copy from SDMA receive buffer");
    m.def("sdma_f32_to_bf16_nt", &launch_sdma_f32_to_bf16_nt, "Nontemporal FP32->BF16 into SDMA AG source");
    m.def("sdma_wait7", &launch_sdma_wait7, "Single-wave parallel wait for 7 peer SDMA flags");
    m.def("sdma_create_ctx", &sdma_create_ctx, "Initialize fast C++ SDMA pusher context");
    m.def("sdma_boundary_run", &sdma_boundary_run, "Full single-call C++ SDMA RS + norm + AG boundary");
    m.def("sdma_gather_run", &sdma_gather_run, "Full single-call C++ SDMA owned residual AllGather");
}
