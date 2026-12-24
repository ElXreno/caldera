use crate::ModelError;
use crate::common::check_cu;
use crate::muse_glimmer::{
    CU_FUNC_ATTR_LOCAL_BYTES, CU_FUNC_ATTR_NUM_REGS, CU_FUNC_ATTR_SHARED_BYTES, load_glimmer_fn,
};
use caldera_cuda::{
    CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_SWIZZLE_128B,
    CuDevicePtr, CuFunction, CuModule, CuStream, CuTensorMap, CudaError, CudaRuntime,
    FarKvHostSpan, HYBRID_ATTN_PASS_FINALIZE, HYBRID_ATTN_PASS_INIT, HybridKvFormat,
    PdlLaunchConfig,
};
use caldera_hal::DType;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

pub const GLIMMER_WGEMM_SMEM_BYTES: u32 = 4 * 18_432 + 1024;
pub const GLIMMER_TREE_MAX_NODES: usize = 32;
pub const GLIMMER_TREE_MAX_SPLITS: u32 = 128;

pub const GLIMMER_WGEMM_TREE_SRC: &str = r#"
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define GL_CVT_BF16X2_NARROW 1
#else
#define GL_CVT_BF16X2_NARROW 0
#endif

__device__ __forceinline__ u32 gl_smem_u32(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void gl_pdl_wait_u32(u32 en) {
    if (en) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
}

__device__ __forceinline__ void gl_pdl_launch_u32(u32 en) {
    if (en) {
        asm volatile("griddepcontrol.launch_dependents;" :::);
    }
}

__device__ __forceinline__ u32 gl_f16x2_to_bf16x2(u32 f) {
    u32 h;
    asm("{\n"
        ".reg .f16 l, u;\n"
        ".reg .f32 a, b;\n"
        "mov.b32 {l, u}, %1;\n"
        "cvt.f32.f16 a, l;\n"
        "cvt.f32.f16 b, u;\n"
        "cvt.rn.bf16x2.f32 %0, b, a;\n"
        "}\n"
        : "=r"(h)
        : "r"(f));
    return h;
}

__device__ __forceinline__ u32 gl_e4m3x2_bf16x2(u32 x) {
#if GL_CVT_BF16X2_NARROW
    u32 h;
    u16 v = (u16)x;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
    return h;
#else
    u32 f;
    u16 v = (u16)x;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f) : "h"(v));
    return gl_f16x2_to_bf16x2(f);
#endif
}

__device__ __forceinline__ void gl_e2m1x8_bf16x2_scaled(u32 w, u32 sc, u32 (&h)[4]) {
#if GL_CVT_BF16X2_NARROW
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 t3, b3;\n"
        "mul.rn.bf16x2 %0, t0, %5;\n"
        "mul.rn.bf16x2 %1, t1, %5;\n"
        "mul.rn.bf16x2 %2, t2, %5;\n"
        "mul.rn.bf16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w), "r"(sc));
#else
    u32 f[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
        : "r"(w));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u32 t = gl_f16x2_to_bf16x2(f[i]);
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(h[i]) : "r"(t), "r"(sc));
    }
#endif
}

__device__ __forceinline__ void gl_mma_bf16_16816(
    float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gl_ld_nc32(const void* p, uint4& lo, uint4& hi) {
    asm volatile(
        "ld.global.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
          "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(p));
}

__device__ __forceinline__ void gl_mbar_init(u64* b, u32 count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(gl_smem_u32(b)), "r"(count) : "memory");
}

__device__ __forceinline__ void gl_mbar_expect_tx(u64* b, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(gl_smem_u32(b)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void gl_mbar_wait(u64* b, u32 parity) {
    const u32 ticks = 0x989680u;
    asm volatile(
        "{\n"
        ".reg .pred d;\n"
        "gl_mw_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n"
        "@d bra gl_md_%=;\n"
        "bra gl_mw_%=;\n"
        "gl_md_%=:\n"
        "}\n"
        :: "r"(gl_smem_u32(b)), "r"(parity), "r"(ticks) : "memory");
}

struct __align__(64) GlTmaDesc {
    u64 w[16];
};

__device__ __forceinline__ void gl_tma_2d(
    void* dst, const GlTmaDesc* map, i32 c0, i32 c1, u64* bar
) {
    u64 policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;"
        :: "r"(gl_smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(gl_smem_u32(bar)), "l"(policy)
        : "memory");
}

__device__ __forceinline__ void gl_bulk_copy(
    void* dst, const void* src, u32 bytes, u64* bar
) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(gl_smem_u32(dst)), "l"(src), "r"(bytes), "r"(gl_smem_u32(bar))
        : "memory");
}

struct __align__(64) GlWgemmTmaArgs {
    GlTmaDesc wmap[3];
    u64 sp[3];
    u64 y[3];
    u64 residual[3];
    u64 scale_ptr[3];
    u64 act;
    u64 act_out;
    u64 partial;
    u64 tickets;
    u32 rows[3];
    u32 ld_y[3];
    u32 row_off[3];
    u32 tile0[4];
    float scale_val[3];
    u32 n_mat;
    u32 k_cols;
    u32 part_rows;
    u32 m_cols;
    u32 tiles;
    u32 ks;
    u32 cps;
    u32 nchunks;
    u32 epi_mode;
    u32 res_bf16;
    u32 out_bf16;
    u32 pdl;
    u32 _pad[4];
};

template <int NM, int ST, int NT, int MW>
__device__ __forceinline__ void gl_wgemm_nvfp4_tma_impl(const GlWgemmTmaArgs& p) {
    constexpr int RS = 128;
    constexpr int CH = 256;
    constexpr int CB = 128;
    constexpr int KB = 4;
    constexpr int MBP = RS * CB + KB * 512;
    constexpr bool kPair = (NM == 2);
    constexpr int kTiles = kPair ? (MW / 2) : MW;
    constexpr int kStages = kPair ? (2 * ST) : ST;
    constexpr int kStage = MBP;

    __shared__ u64 full[kStages];
    __shared__ u32 s_last;
    extern __shared__ __align__(16) u8 smem_wgemm_raw[];
    u8* const smem = smem_wgemm_raw + ((1024u - (gl_smem_u32(smem_wgemm_raw) & 1023u)) & 1023u);

    const i32 warp = (i32)(threadIdx.x >> 5);
    const i32 lane = (i32)(threadIdx.x & 31u);
    const i32 g = lane >> 2;
    const i32 c = lane & 3;
    const i32 ks = (i32)p.ks;
    const i32 items = (i32)(p.tiles * p.ks);
    const i32 G = (i32)gridDim.x;

    auto matrix_of = [&](i32 tile) -> i32 {
        i32 mi = 0;
        if constexpr (!kPair) {
            if (p.n_mat > 1u && (u32)tile >= p.tile0[1]) mi = 1;
            if (p.n_mat > 2u && (u32)tile >= p.tile0[2]) mi = 2;
        }
        return mi;
    };
    auto chunks_of = [&](i32 item) -> i32 {
        i32 rem = (i32)p.nchunks - (item % ks) * (i32)p.cps;
        return rem < (i32)p.cps ? rem : (i32)p.cps;
    };

    i32 s_mat = 0;
    i32 s_row = 0;
    i32 s_k0 = 0;
    auto set_slice = [&](i32 item) {
        i32 tile = item / ks;
        i32 mi = matrix_of(tile);
        s_mat = mi;
        s_row = (tile - (i32)p.tile0[mi]) * RS;
        s_k0 = (item % ks) * (i32)p.cps;
    };

    auto issue = [&](i32 i, i32 stage) {
        if (threadIdx.x == 0u) {
            u8* st = smem + stage * kStage;
            gl_mbar_expect_tx(&full[stage], (u32)kStage);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            i32 mat = kPair ? (stage & 1) : s_mat;
            i32 kc = s_k0 + i;
            if (mat == 0) {
                gl_tma_2d(st, &p.wmap[0], kc * CB, s_row, &full[stage]);
            } else if (mat == 1) {
                gl_tma_2d(st, &p.wmap[1], kc * CB, s_row, &full[stage]);
            } else {
                gl_tma_2d(st, &p.wmap[2], kc * CB, s_row, &full[stage]);
            }
            const u8* sp_ptr = (const u8*)p.sp[mat];
            u64 sp_off = (((u64)(s_row >> 7) * (u64)(p.k_cols >> 6) + (u64)(kc * KB)) << 9);
            gl_bulk_copy(st + RS * CB, sp_ptr + sp_off, (u32)(KB * 512), &full[stage]);
        }
    };

    i32 iss_item = (i32)blockIdx.x;
    i32 iss_c = 0;
    i32 iss_q = 0;
    i32 iss_n = (iss_item < items) ? chunks_of(iss_item) : 0;
    if (iss_item < items) {
        set_slice(iss_item);
    }

    auto issue_next = [&]() {
        if (iss_item < items) {
            issue(iss_c, iss_q % kStages);
            ++iss_q;
            if ((!kPair || (iss_q & 1) == 0) && ++iss_c == iss_n) {
                iss_c = 0;
                iss_item += G;
                if (iss_item < items) {
                    iss_n = chunks_of(iss_item);
                    set_slice(iss_item);
                }
            }
        }
    };

    if (threadIdx.x == 0u) {
#pragma unroll
        for (int j = 0; j < kStages; ++j) {
            gl_mbar_init(&full[j], 1u);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < kStages - 1; ++i) {
        issue_next();
    }
    gl_pdl_wait_u32(p.pdl);
    gl_pdl_launch_u32(p.pdl);

    const u16* act_base = (const u16*)p.act;
    const i32 T = (i32)p.m_cols;
    bool live[NT];
    const u16* xcol[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        i32 col = t * 8 + g;
        live[t] = (col < T);
        xcol[t] = act_base + (u64)col * (u64)p.k_cols + (u64)(16 * c);
    }

    auto tile_row = [&](int mt) -> i32 {
        return (warp * kTiles + (mt % kTiles)) * 16 + g;
    };

    i32 q = 0;
    for (i32 item = (i32)blockIdx.x; item < items; item += G) {
        const i32 tile = item / ks;
        const i32 slice = item % ks;
        const i32 mi = matrix_of(tile);
        const i32 row0 = (tile - (i32)p.tile0[mi]) * RS;
        const i32 n = chunks_of(item);
        const u64 k0 = (u64)slice * (u64)p.cps * (u64)CH;

        float acc[MW][NT][4];
#pragma unroll
        for (int mt = 0; mt < MW; ++mt) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                acc[mt][t][0] = 0.0f;
                acc[mt][t][1] = 0.0f;
                acc[mt][t][2] = 0.0f;
                acc[mt][t][3] = 0.0f;
            }
        }

        constexpr bool kAhead = (NT <= 2);
        constexpr int kHoldB = (NT <= 2) ? KB : 1;
        uint4 na[kHoldB][NT];
        uint4 nb[kHoldB][NT];

        auto load_x_ahead = [&](i32 ci) {
#pragma unroll
            for (int b = 0; b < kHoldB; ++b) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    na[b][t] = make_uint4(0u, 0u, 0u, 0u);
                    nb[b][t] = make_uint4(0u, 0u, 0u, 0u);
                    if (live[t]) {
                        gl_ld_nc32(xcol[t] + k0 + (u64)(ci * CH + b * 64), na[b][t], nb[b][t]);
                    }
                }
            }
        };

        if constexpr (kAhead) {
            load_x_ahead(0);
        }

        for (i32 i = 0; i < n; ++i, ++q) {
            issue_next();
            uint4 xa[kHoldB][NT];
            uint4 xb[kHoldB][NT];
            if constexpr (kAhead) {
#pragma unroll
                for (int b = 0; b < KB; ++b) {
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        xa[b][t] = na[b][t];
                        xb[b][t] = nb[b][t];
                    }
                }
                if (!kPair && i + 1 < n) {
                    load_x_ahead(i + 1);
                }
            }

            const i32 first = (q % ST) * (kPair ? 2 : 1);
            gl_mbar_wait(&full[first], (u32)(q / ST) & 1u);
            const u8* stage_base = smem + first * kStage;

#pragma unroll
            for (int mt = 0; mt < MW; ++mt) {
                if (kPair && mt == kTiles) {
                    __syncthreads();
                    issue_next();
                    if constexpr (kAhead) {
                        if (i + 1 < n) {
                            load_x_ahead(i + 1);
                        }
                    }
                    gl_mbar_wait(&full[first + 1], (u32)(q / ST) & 1u);
                }
                const u8* sm = stage_base + (kPair ? (mt / kTiles) : 0) * MBP;
                const i32 r0l = tile_row(mt);
                const i32 r1l = r0l + 8;
                const u8* q0 = sm + r0l * CB;
                const u8* q1 = sm + r1l * CB;

#pragma unroll
                for (int b = 0; b < KB; ++b) {
                    const i32 pc = 2 * b + (c >> 1);
                    const i32 half = (c & 1) * 8;
                    const uint2 w0 = *(const uint2*)(q0 + ((pc ^ (r0l & 7)) << 4) + half);
                    const uint2 w1 = *(const uint2*)(q1 + ((pc ^ (r1l & 7)) << 4) + half);
                    const u8* ss = sm + RS * CB + b * 512;
                    const u32 s0 = ss[(r0l & 31) * 16 + (r0l >> 5) * 4 + c];
                    const u32 s1 = ss[(r1l & 31) * 16 + (r1l >> 5) * 4 + c];
                    const u32 sc0 = gl_e4m3x2_bf16x2(s0 | (s0 << 8));
                    const u32 sc1 = gl_e4m3x2_bf16x2(s1 | (s1 << 8));
                    u32 h0a[4], h0b[4], h1a[4], h1b[4];
                    gl_e2m1x8_bf16x2_scaled(w0.x, sc0, h0a);
                    gl_e2m1x8_bf16x2_scaled(w0.y, sc0, h0b);
                    gl_e2m1x8_bf16x2_scaled(w1.x, sc1, h1a);
                    gl_e2m1x8_bf16x2_scaled(w1.y, sc1, h1b);

                    u32 a0[4] = {h0a[0], h0a[2], h0b[0], h0b[2]};
                    u32 a1[4] = {h1a[0], h1a[2], h1b[0], h1b[2]};
                    u32 a2[4] = {h0a[1], h0a[3], h0b[1], h0b[3]};
                    u32 a3[4] = {h1a[1], h1a[3], h1b[1], h1b[3]};

                    if constexpr (!kAhead) {
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            xa[0][t] = make_uint4(0u, 0u, 0u, 0u);
                            xb[0][t] = make_uint4(0u, 0u, 0u, 0u);
                            if (live[t]) {
                                gl_ld_nc32(xcol[t] + k0 + (u64)(i * CH + b * 64), xa[0][t], xb[0][t]);
                            }
                        }
                    }

                    const int bi = kAhead ? b : 0;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        u32 xw[8] = {
                            xa[bi][t].x, xa[bi][t].y, xa[bi][t].z, xa[bi][t].w,
                            xb[bi][t].x, xb[bi][t].y, xb[bi][t].z, xb[bi][t].w
                        };
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            gl_mma_bf16_16816(
                                acc[mt][t],
                                a0[s], a1[s], a2[s], a3[s],
                                xw[2 * s], xw[2 * s + 1]
                            );
                        }
                    }
                }
            }
            __syncthreads();
        }

        const u32 rows_m = p.rows[mi];
        bool final_block = true;
        if (ks > 1) {
            constexpr u64 width = (u64)(NT * 8);
            const u64 slice_stride = (u64)p.part_rows * width;
            float* const gpart = (float*)p.partial;
            u32* const gtick = (u32*)p.tickets;

            auto frag_idx = [&](int mt, int t, int j) -> u64 {
                u64 r_base = (u64)p.row_off[mi] + (u64)(row0 + tile_row(mt) - g)
                    + ((kPair && mt >= kTiles) ? (u64)rows_m : 0ull);
                return r_base * width + (u64)((t * 4 + j) * 32 + lane);
            };

            float* part_s = gpart + (u64)slice * slice_stride;
#pragma unroll
            for (int mt = 0; mt < MW; ++mt) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        part_s[frag_idx(mt, t, j)] = acc[mt][t][j];
                    }
                }
            }
            __syncthreads();
            if (threadIdx.x == 0u) {
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                u32 old;
                asm volatile(
                    "atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                    : "=r"(old) : "l"(gtick + tile) : "memory");
                s_last = (old == (u32)(ks - 1)) ? 1u : 0u;
            }
            __syncthreads();
            final_block = (s_last != 0u);
            if (final_block) {
#pragma unroll
                for (int mt = 0; mt < MW; ++mt) {
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            acc[mt][t][j] = 0.0f;
                        }
                    }
                }
                for (i32 k = 0; k < ks; ++k) {
                    const float* bk = gpart + (u64)k * slice_stride;
#pragma unroll
                    for (int mt = 0; mt < MW; ++mt) {
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                float v;
                                const float* addr = bk + frag_idx(mt, t, j);
                                asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(addr));
                                acc[mt][t][j] = __fadd_rn(acc[mt][t][j], v);
                            }
                        }
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0u) {
                    asm volatile("st.release.gpu.global.u32 [%0], 0;" :: "l"(gtick + tile) : "memory");
                }
            }
        }
        if (!final_block) continue;

        if constexpr (kPair) {
            const float* sp0 = (const float*)p.scale_ptr[0];
            const float* sp1 = (const float*)p.scale_ptr[1];
            const float sg = p.scale_val[0] * (sp0 ? *sp0 : 1.0f);
            const float su = p.scale_val[1] * (sp1 ? *sp1 : 1.0f);
            void* y_dst = (void*)p.y[0];
            u16* act_dst = (u16*)p.act_out;
            const u64 ld = (u64)p.ld_y[0];
#pragma unroll
            for (int mt = 0; mt < kTiles; ++mt) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const i32 col = t * 8 + 2 * c + (j & 1);
                        const u32 r = (u32)(row0 + tile_row(mt) + 8 * (j >> 1));
                        if (col >= T || r >= rows_m) continue;
                        const float gv = __fmul_rn(acc[mt][t][j], sg);
                        const float uv = __fmul_rn(acc[mt + kTiles][t][j], su);
                        const float hv = __fmul_rn(gv / (1.0f + expf(-gv)), uv);
                        const u64 out_idx = (u64)col * ld + (u64)r;
                        if (y_dst) {
                            if (p.out_bf16) {
                                ((u16*)y_dst)[out_idx] = f32_to_bf16(hv);
                            } else {
                                ((float*)y_dst)[out_idx] = hv;
                            }
                        }
                        if (act_dst) {
                            act_dst[(u64)col * (u64)rows_m + (u64)r] = f32_to_bf16(hv);
                        }
                    }
                }
            }
        } else {
            const float* spm = (const float*)p.scale_ptr[mi];
            const float sc = p.scale_val[mi] * (spm ? *spm : 1.0f);
            void* y_dst = (void*)p.y[mi];
            const void* res_ptr = (const void*)p.residual[mi];
            const u64 ld = (u64)p.ld_y[mi];
#pragma unroll
            for (int mt = 0; mt < MW; ++mt) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const i32 col = t * 8 + 2 * c + (j & 1);
                        const u32 r = (u32)(row0 + tile_row(mt) + 8 * (j >> 1));
                        if (col >= T || r >= rows_m) continue;
                        float v = __fmul_rn(acc[mt][t][j], sc);
                        const u64 out_idx = (u64)col * ld + (u64)r;
                        if (p.epi_mode == 1u && res_ptr) {
                            float rv = p.res_bf16
                                ? bf16_to_f32(((const u16*)res_ptr)[out_idx])
                                : ((const float*)res_ptr)[out_idx];
                            v = __fadd_rn(rv, v);
                        }
                        if (p.out_bf16) {
                            ((u16*)y_dst)[out_idx] = f32_to_bf16(v);
                        } else {
                            ((float*)y_dst)[out_idx] = v;
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 1) void gl_wgemm_nvfp4_nt1(
    const __grid_constant__ GlWgemmTmaArgs p
) {
    gl_wgemm_nvfp4_tma_impl<1, 4, 1, 2>(p);
}

extern "C" __global__ __launch_bounds__(128, 1) void gl_wgemm_nvfp4_nt2(
    const __grid_constant__ GlWgemmTmaArgs p
) {
    gl_wgemm_nvfp4_tma_impl<1, 4, 2, 2>(p);
}

extern "C" __global__ __launch_bounds__(128, 1) void gl_wgemm_nvfp4_nt3(
    const __grid_constant__ GlWgemmTmaArgs p
) {
    gl_wgemm_nvfp4_tma_impl<1, 4, 3, 2>(p);
}

extern "C" __global__ __launch_bounds__(128, 1) void gl_wgemm_nvfp4_nt4(
    const __grid_constant__ GlWgemmTmaArgs p
) {
    gl_wgemm_nvfp4_tma_impl<1, 4, 4, 2>(p);
}

extern "C" __global__ __launch_bounds__(128, 1) void gl_wgemm_nvfp4_swiglu_nt1(
    const __grid_constant__ GlWgemmTmaArgs p
) {
    gl_wgemm_nvfp4_tma_impl<2, 2, 1, 4>(p);
}

extern "C" __global__ __launch_bounds__(128, 1) void gl_wgemm_nvfp4_swiglu_nt2(
    const __grid_constant__ GlWgemmTmaArgs p
) {
    gl_wgemm_nvfp4_tma_impl<2, 2, 2, 4>(p);
}

extern "C" __global__ __launch_bounds__(256, 1) void gl_wgemm_nvfp4_swiglu_nt3(
    const __grid_constant__ GlWgemmTmaArgs p
) {
    gl_wgemm_nvfp4_tma_impl<2, 2, 3, 2>(p);
}

extern "C" __global__ __launch_bounds__(256, 1) void gl_wgemm_nvfp4_swiglu_nt4(
    const __grid_constant__ GlWgemmTmaArgs p
) {
    gl_wgemm_nvfp4_tma_impl<2, 2, 4, 2>(p);
}

extern "C" __global__ __launch_bounds__(128) void gl_wgemm_nvfp4_fallback(
    const u16* __restrict__ act_bf16,
    const u8* __restrict__ w0,
    const u8* __restrict__ w1,
    const float* __restrict__ w0_scale_ptr,
    const float* __restrict__ w1_scale_ptr,
    float w0_scale_val,
    float w1_scale_val,
    const void* __restrict__ residual,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 epi_mode,
    u32 res_bf16,
    u32 out_bf16,
    u32 pdl
) {
    gl_pdl_wait_u32(pdl);
    const u32 warp = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 g = lane >> 2;
    const u32 c = lane & 3u;
    const u32 n_base = blockIdx.x * 64u + warp * 16u;
    if (n_base >= n) {
        gl_pdl_launch_u32(pdl);
        return;
    }
    const u32 n_k64 = k >> 6;
    const u64 row_cb = (u64)(k >> 1);
    const u32 r0 = n_base + g;
    const u32 r1 = r0 + 8u;
    const u32 r0c = (r0 < n) ? r0 : (n - 1u);
    const u32 r1c = (r1 < n) ? r1 : (n - 1u);
    const u8* sc0_base = w0 + (u64)n * row_cb;
    const u8* sc1_base = w1 ? (w1 + (u64)n * row_cb) : nullptr;
    const u32 nt = (m + 7u) >> 3;

    float acc0[4][4];
    float acc1[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc0[t][j] = 0.0f;
            acc1[t][j] = 0.0f;
        }
    }

    for (u32 b = 0u; b < n_k64; ++b) {
        const u64 coff = ((u64)b << 5) + (u64)(c << 3);
        uint2 wv0 = *(const uint2*)(w0 + (u64)r0c * row_cb + coff);
        uint2 wv1 = *(const uint2*)(w0 + (u64)r1c * row_cb + coff);
        u32 sb0 = sc0_base[nvfp4_scale_off(r0c, b, n_k64) + (u64)c];
        u32 sb1 = sc0_base[nvfp4_scale_off(r1c, b, n_k64) + (u64)c];
        u32 sv0 = gl_e4m3x2_bf16x2(sb0 | (sb0 << 8));
        u32 sv1 = gl_e4m3x2_bf16x2(sb1 | (sb1 << 8));
        u32 h0a[4], h0b[4], h1a[4], h1b[4];
        gl_e2m1x8_bf16x2_scaled(wv0.x, sv0, h0a);
        gl_e2m1x8_bf16x2_scaled(wv0.y, sv0, h0b);
        gl_e2m1x8_bf16x2_scaled(wv1.x, sv1, h1a);
        gl_e2m1x8_bf16x2_scaled(wv1.y, sv1, h1b);
        u32 a0[4] = {h0a[0], h0a[2], h0b[0], h0b[2]};
        u32 a1[4] = {h1a[0], h1a[2], h1b[0], h1b[2]};
        u32 a2[4] = {h0a[1], h0a[3], h0b[1], h0b[3]};
        u32 a3[4] = {h1a[1], h1a[3], h1b[1], h1b[3]};

        u32 u_a0[4], u_a1[4], u_a2[4], u_a3[4];
        if (epi_mode == 3u && w1) {
            uint2 uv0 = *(const uint2*)(w1 + (u64)r0c * row_cb + coff);
            uint2 uv1 = *(const uint2*)(w1 + (u64)r1c * row_cb + coff);
            u32 usb0 = sc1_base[nvfp4_scale_off(r0c, b, n_k64) + (u64)c];
            u32 usb1 = sc1_base[nvfp4_scale_off(r1c, b, n_k64) + (u64)c];
            u32 usv0 = gl_e4m3x2_bf16x2(usb0 | (usb0 << 8));
            u32 usv1 = gl_e4m3x2_bf16x2(usb1 | (usb1 << 8));
            u32 u0a[4], u0b[4], u1a[4], u1b[4];
            gl_e2m1x8_bf16x2_scaled(uv0.x, usv0, u0a);
            gl_e2m1x8_bf16x2_scaled(uv0.y, usv0, u0b);
            gl_e2m1x8_bf16x2_scaled(uv1.x, usv1, u1a);
            gl_e2m1x8_bf16x2_scaled(uv1.y, usv1, u1b);
            u_a0[0] = u0a[0]; u_a0[1] = u0a[2]; u_a0[2] = u0b[0]; u_a0[3] = u0b[2];
            u_a1[0] = u1a[0]; u_a1[1] = u1a[2]; u_a1[2] = u1b[0]; u_a1[3] = u1b[2];
            u_a2[0] = u0a[1]; u_a2[1] = u0a[3]; u_a2[2] = u0b[1]; u_a2[3] = u0b[3];
            u_a3[0] = u1a[1]; u_a3[1] = u1a[3]; u_a3[2] = u1b[1]; u_a3[3] = u1b[3];
        }

#pragma unroll
        for (u32 t = 0u; t < 4u; ++t) {
            if (t >= nt) break;
            u32 col = t * 8u + g;
            uint4 xa = make_uint4(0u, 0u, 0u, 0u);
            uint4 xb = make_uint4(0u, 0u, 0u, 0u);
            if (col < m) {
                gl_ld_nc32(act_bf16 + (u64)col * (u64)k + (u64)(b * 64u + c * 16u), xa, xb);
            }
            u32 xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                gl_mma_bf16_16816(acc0[t], a0[s], a1[s], a2[s], a3[s], xw[2 * s], xw[2 * s + 1]);
                if (epi_mode == 3u && w1) {
                    gl_mma_bf16_16816(acc1[t], u_a0[s], u_a1[s], u_a2[s], u_a3[s], xw[2 * s], xw[2 * s + 1]);
                }
            }
        }
    }

    float sc0 = w0_scale_val * (w0_scale_ptr ? *w0_scale_ptr : 1.0f);
    float sc1 = w1_scale_val * (w1_scale_ptr ? *w1_scale_ptr : 1.0f);
#pragma unroll
    for (u32 t = 0u; t < 4u; ++t) {
        if (t >= nt) break;
#pragma unroll
        for (u32 j = 0u; j < 4u; ++j) {
            u32 col = t * 8u + 2u * c + (j & 1u);
            u32 r = n_base + g + 8u * (j >> 1);
            if (col >= m || r >= n) continue;
            u64 out_idx = (u64)col * (u64)n + (u64)r;
            float v;
            if (epi_mode == 3u) {
                float gv = __fmul_rn(acc0[t][j], sc0);
                float uv = __fmul_rn(acc1[t][j], sc1);
                v = __fmul_rn(gv / (1.0f + expf(-gv)), uv);
            } else {
                v = __fmul_rn(acc0[t][j], sc0);
                if (epi_mode == 1u && residual) {
                    float rv = res_bf16
                        ? bf16_to_f32(((const u16*)residual)[out_idx])
                        : ((const float*)residual)[out_idx];
                    v = __fadd_rn(rv, v);
                }
            }
            if (out_bf16) {
                ((u16*)y)[out_idx] = f32_to_bf16(v);
            } else {
                ((float*)y)[out_idx] = v;
            }
        }
    }
    gl_pdl_launch_u32(pdl);
}

extern "C" __global__ __launch_bounds__(256) void gl_abl4_proj_part(
    const float* __restrict__ proj_f32,
    const u8* __restrict__ abl_slot,
    float* __restrict__ part_dot,
    u32 layer_index,
    u32 rows,
    u32 hidden_size,
    float scale_override,
    u32 pdl
) {
    gl_pdl_wait_u32(pdl);
    __shared__ float red[8];
    const u32 cta = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 ch = cta * 256u + tid;
    const bool valid = (ch < hidden_size);

    u32 kl = 0u;
    u32 kmax = 0u;
    const float* basis = nullptr;
    if (abl_slot) {
        const GlAbl4HeaderDev* hdr = (const GlAbl4HeaderDev*)abl_slot;
        float sc = hdr->scale * scale_override;
        if (layer_index < hdr->num_layers && sc != 0.0f && hdr->hidden_size == hidden_size) {
            kmax = hdr->max_rank;
            u64 layer_stride = 4ull + (2ull * (u64)kmax * (u64)kmax + (u64)hidden_size * (u64)kmax) * 4ull;
            const u8* layer_ptr = abl_slot + 16ull + (u64)layer_index * layer_stride;
            u32 raw_kl = *(const u32*)layer_ptr;
            if (raw_kl > 0u && raw_kl <= kmax && kmax <= 64u) {
                kl = raw_kl;
                basis = (const float*)(layer_ptr + 4ull) + 2ull * (u64)kmax * (u64)kmax;
            }
        }
    }
    if (kl == 0u) {
        gl_pdl_launch_u32(pdl);
        return;
    }

    __shared__ float s_y[32][256];
    for (u32 r = 0u; r < rows; ++r) {
        s_y[r][tid] = valid ? proj_f32[(u64)r * (u64)hidden_size + (u64)ch] : 0.0f;
    }
    __syncthreads();

    for (u32 q = 0u; q < kl; ++q) {
        float bq = valid ? __ldg(basis + (u64)ch * (u64)kmax + (u64)q) : 0.0f;
        for (u32 r = 0u; r < rows; ++r) {
            float s = block_sum_256(s_y[r][tid] * bq, red);
            if (tid == 0u) {
                part_dot[((u64)cta * 32ull + (u64)r) * 64ull + (u64)q] = s;
            }
        }
    }
    gl_pdl_launch_u32(pdl);
}

extern "C" __global__ __launch_bounds__(256) void gl_abl4_apply_batched(
    const float* __restrict__ proj_f32,
    const void* __restrict__ residual,
    const u8* __restrict__ abl_slot,
    const float* __restrict__ part_dot,
    void* __restrict__ y_out,
    u32 layer_index,
    u32 site,
    u32 rows,
    u32 hidden_size,
    u32 num_ctas,
    float scale_override,
    u32 res_bf16,
    u32 out_bf16,
    u32 pdl
) {
    gl_pdl_wait_u32(pdl);
    __shared__ float s_dot[32][64];
    __shared__ float s_t[32][64];

    const u32 cta = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 ch = cta * 256u + tid;
    const bool valid = (ch < hidden_size);

    u32 kl = 0u;
    u32 kmax = 0u;
    float scale = 0.0f;
    const float* mat = nullptr;
    const float* basis = nullptr;
    if (abl_slot) {
        const GlAbl4HeaderDev* hdr = (const GlAbl4HeaderDev*)abl_slot;
        scale = hdr->scale * scale_override;
        if (layer_index < hdr->num_layers && scale != 0.0f && hdr->hidden_size == hidden_size) {
            kmax = hdr->max_rank;
            u64 layer_stride = 4ull + (2ull * (u64)kmax * (u64)kmax + (u64)hidden_size * (u64)kmax) * 4ull;
            const u8* layer_ptr = abl_slot + 16ull + (u64)layer_index * layer_stride;
            u32 raw_kl = *(const u32*)layer_ptr;
            if (raw_kl > 0u && raw_kl <= kmax && kmax <= 64u) {
                kl = raw_kl;
                const float* attn_mat = (const float*)(layer_ptr + 4ull);
                const float* mlp_mat = attn_mat + (u64)kmax * (u64)kmax;
                mat = (site == 0u) ? attn_mat : mlp_mat;
                basis = mlp_mat + (u64)kmax * (u64)kmax;
            }
        }
    }

    if (kl > 0u) {
        u32 total_rq = rows * kl;
        for (u32 idx = tid; idx < total_rq; idx += 256u) {
            u32 r = idx / kl;
            u32 q = idx - r * kl;
            float sum = 0.0f;
            for (u32 c = 0u; c < num_ctas; ++c) {
                sum += part_dot[((u64)c * 32ull + (u64)r) * 64ull + (u64)q];
            }
            s_dot[r][q] = sum;
        }
        __syncthreads();
        for (u32 idx = tid; idx < total_rq; idx += 256u) {
            u32 r = idx / kl;
            u32 p_idx = idx - r * kl;
            float t = 0.0f;
            for (u32 q = 0u; q < kl; ++q) {
                t = fmaf(mat[(u64)p_idx * (u64)kmax + (u64)q] * scale, s_dot[r][q], t);
            }
            s_t[r][p_idx] = t;
        }
        __syncthreads();
    }

    if (valid) {
        for (u32 r = 0u; r < rows; ++r) {
            u64 out_idx = (u64)r * (u64)hidden_size + (u64)ch;
            float v = proj_f32[out_idx];
            if (kl > 0u) {
                float sub = 0.0f;
                for (u32 j = 0u; j < kl; ++j) {
                    sub = fmaf(s_t[r][j], __ldg(basis + (u64)ch * (u64)kmax + (u64)j), sub);
                }
                v -= sub;
            }
            if (residual) {
                float rv = res_bf16
                    ? bf16_to_f32(((const u16*)residual)[out_idx])
                    : ((const float*)residual)[out_idx];
                v += rv;
            }
            if (out_bf16) {
                ((u16*)y_out)[out_idx] = f32_to_bf16(v);
            } else {
                ((float*)y_out)[out_idx] = v;
            }
        }
    }
    gl_pdl_launch_u32(pdl);
}

extern "C" __global__ __launch_bounds__(256) void gl_abl4_post_norm_add_next(
    float* __restrict__ x,
    const float* __restrict__ sub,
    const u8* __restrict__ abl_slot,
    const float* __restrict__ post_w,
    const float* __restrict__ next_w,
    void* __restrict__ next_out,
    u16* __restrict__ x_bf16_out,
    u32 layer_index,
    u32 site,
    u32 rows,
    u32 hidden_size,
    float post_eps,
    float next_eps,
    u32 next_bf16,
    u32 pdl
) {
    __shared__ float s_sb_sum[256];
    __shared__ float s_red[8];
    __shared__ float s_dot[64];
    __shared__ float s_t[64];
    __shared__ u8 s_col_nz[64];

    gl_pdl_wait_u32(pdl);
    asm volatile("" : "+l"(x), "+l"(sub));
    gl_pdl_launch_u32(pdl);

    const u32 r = blockIdx.x;
    if (r >= rows || hidden_size > 8192u) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 num_blk256 = (hidden_size + 255u) >> 8;

    if (tid < 64u) {
        s_dot[tid] = 0.0f;
        s_t[tid] = 0.0f;
        s_col_nz[tid] = 0u;
    }

    u32 kl = 0u;
    u32 kmax = 0u;
    float scale = 0.0f;
    const float* mat = nullptr;
    const float* basis = nullptr;
    if (abl_slot) {
        const GlAbl4HeaderDev* hdr = (const GlAbl4HeaderDev*)abl_slot;
        scale = hdr->scale;
        if (layer_index < hdr->num_layers && scale != 0.0f && hdr->hidden_size == hidden_size) {
            kmax = hdr->max_rank;
            u64 layer_stride = 4ull + (2ull * (u64)kmax * (u64)kmax + (u64)hidden_size * (u64)kmax) * 4ull;
            const u8* layer_ptr = abl_slot + 16ull + (u64)layer_index * layer_stride;
            u32 raw_kl = *(const u32*)layer_ptr;
            if (raw_kl > 0u && raw_kl <= kmax && kmax <= 64u) {
                kl = raw_kl;
                const float* attn_mat = (const float*)(layer_ptr + 4ull);
                const float* mlp_mat = attn_mat + (u64)kmax * (u64)kmax;
                mat = (site == 0u) ? attn_mat : mlp_mat;
                basis = mlp_mat + (u64)kmax * (u64)kmax;
            }
        }
    }

    i32 single_q = -1;
    u32 nz_cnt = 0u;
    if (kl > 0u) {
        for (u32 q = tid; q < kl; q += 256u) {
            u8 nz = 0u;
            for (u32 p_idx = 0u; p_idx < kl; ++p_idx) {
                if (mat[(u64)p_idx * (u64)kmax + (u64)q] != 0.0f) {
                    nz = 1u;
                    break;
                }
            }
            s_col_nz[q] = nz;
        }
        __syncthreads();
        for (u32 q = 0u; q < kl; ++q) {
            if (s_col_nz[q] != 0u) {
                single_q = (i32)q;
                nz_cnt += 1u;
            }
        }
    }

    float bv[32];
#pragma unroll
    for (u32 j = 0u; j < 32u; ++j) {
        u32 c = (j << 8) + tid;
        bv[j] = (nz_cnt == 1u && c < hidden_size)
            ? __ldg(basis + (u64)c * (u64)kmax + (u64)single_q)
            : 0.0f;
    }

    float* xr = x + (u64)r * (u64)hidden_size;
    const float* sr = sub + (u64)r * (u64)hidden_size;
    float sv[32];
#pragma unroll
    for (u32 j = 0u; j < 32u; ++j) {
        u32 c = (j << 8) + tid;
        sv[j] = (c < hidden_size) ? sr[c] : 0.0f;
    }

    if (kl > 0u && nz_cnt > 0u) {
        for (u32 q = 0u; q < kl; ++q) {
            if (s_col_nz[q] != 0u) {
#pragma unroll
                for (u32 j = 0u; j < 32u; ++j) {
                    if (j < num_blk256) {
                        u32 c = (j << 8) + tid;
                        float bq = (nz_cnt == 1u)
                            ? bv[j]
                            : ((c < hidden_size) ? __ldg(basis + (u64)c * (u64)kmax + (u64)q) : 0.0f);
                        float prod = (c < hidden_size) ? (sv[j] * bq) : 0.0f;
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            prod += __shfl_xor_sync(0xffffffffu, prod, o);
                        }
                        if (lane == 0u) {
                            s_sb_sum[(j << 3) + warp] = prod;
                        }
                    }
                }
                __syncthreads();
                if (tid == 0u) {
                    float total_dot = 0.0f;
                    for (u32 b = 0u; b < num_blk256; ++b) {
                        float b_tot = 0.0f;
#pragma unroll
                        for (u32 w = 0u; w < 8u; ++w) {
                            b_tot += s_sb_sum[(b << 3) + w];
                        }
                        total_dot += b_tot;
                    }
                    s_dot[q] = total_dot;
                }
                __syncthreads();
            }
        }
        for (u32 p_idx = tid; p_idx < kl; p_idx += 256u) {
            float t = 0.0f;
            for (u32 q = 0u; q < kl; ++q) {
                if (s_col_nz[q] != 0u) {
                    t = fmaf(mat[(u64)p_idx * (u64)kmax + (u64)q] * scale, s_dot[q], t);
                }
            }
            s_t[p_idx] = t;
        }
        __syncthreads();
        for (u32 p_idx = 0u; p_idx < kl; ++p_idx) {
            float tp = s_t[p_idx];
            if (tp != 0.0f) {
                if (nz_cnt == 1u && (i32)p_idx == single_q) {
#pragma unroll
                    for (u32 j = 0u; j < 32u; ++j) {
                        sv[j] = fmaf(-tp, bv[j], sv[j]);
                    }
                } else {
#pragma unroll
                    for (u32 j = 0u; j < 32u; ++j) {
                        u32 c = (j << 8) + tid;
                        if (c < hidden_size) {
                            sv[j] = fmaf(-tp, __ldg(basis + (u64)c * (u64)kmax + (u64)p_idx), sv[j]);
                        }
                    }
                }
            }
        }
    }

    float sq_sub = 0.0f;
#pragma unroll
    for (u32 j = 0u; j < 32u; ++j) {
        u32 c = (j << 8) + tid;
        if (c < hidden_size) {
            sq_sub = fmaf(sv[j], sv[j], sq_sub);
        }
    }
    float inv_post = rsqrtf(block_sum_256(sq_sub, s_red) / (float)hidden_size + post_eps);

    u16* x_bf16_r = x_bf16_out ? (x_bf16_out + (u64)r * (u64)hidden_size) : nullptr;
    float sq_x = 0.0f;
#pragma unroll
    for (u32 j = 0u; j < 32u; ++j) {
        u32 c = (j << 8) + tid;
        if (c < hidden_size) {
            float val = xr[c] + sv[j] * inv_post * post_w[c];
            sv[j] = val;
            xr[c] = val;
            if (x_bf16_r) {
                x_bf16_r[c] = f32_to_bf16(val);
            }
            sq_x = fmaf(val, val, sq_x);
        }
    }

    if (next_w && next_out) {
        float inv_next = rsqrtf(block_sum_256(sq_x, s_red) / (float)hidden_size + next_eps);
        if (next_bf16) {
            u16* nr = (u16*)next_out + (u64)r * (u64)hidden_size;
#pragma unroll
            for (u32 j = 0u; j < 32u; ++j) {
                u32 c = (j << 8) + tid;
                if (c < hidden_size) {
                    nr[c] = f32_to_bf16(sv[j] * inv_next * next_w[c]);
                }
            }
        } else {
            float* nr = (float*)next_out + (u64)r * (u64)hidden_size;
#pragma unroll
            for (u32 j = 0u; j < 32u; ++j) {
                u32 c = (j << 8) + tid;
                if (c < hidden_size) {
                    nr[c] = sv[j] * inv_next * next_w[c];
                }
            }
        }
    }
}

__device__ __forceinline__ u32 gl_f32x2_to_f16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ u32 gl_f32x2_to_bf16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ u32 gl_e4m3x2_to_f16x2(u8 lo, u8 hi) {
    u16 pair = (u16)lo | ((u16)hi << 8);
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    return h2;
}

__device__ __forceinline__ uint4 gl_kv4_decode8(u32 codes, u8 scale_code) {
    u32 sc2 = gl_e4m3x2_to_f16x2(scale_code, scale_code);
    uint4 out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 t3, b3;\n"
        "mul.rn.f16x2 %0, t0, %5;\n"
        "mul.rn.f16x2 %1, t1, %5;\n"
        "mul.rn.f16x2 %2, t2, %5;\n"
        "mul.rn.f16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "r"(codes), "r"(sc2));
    return out;
}

__device__ __forceinline__ void gl_ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(gl_smem_u32(p)));
}

__device__ __forceinline__ void gl_ldsm_x4_t(u32& r0, u32& r1, u32& r2, u32& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(gl_smem_u32(p)));
}

__device__ __forceinline__ void gl_mma16816_f16(float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gl_cp_async16_zfill(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(gl_smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}

__device__ __forceinline__ void gl_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void gl_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ float gl_quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

__device__ __forceinline__ float gl_quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

extern "C" __global__ __launch_bounds__(256, 2) void gl_tree_kv_append(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    u8* __restrict__ k_cache,
    u8* __restrict__ v_cache,
    const u32* __restrict__ positions,
    const u32* __restrict__ tree_w0_dev,
    u32 use_tree_phys,
    u32 num_tokens,
    u32 n_kv,
    u32 hd,
    u32 k_in_stride,
    u32 v_in_stride,
    u64 k_cell_stride,
    u64 v_cell_stride,
    u32 kv_base_pos,
    u32 ring_cells,
    u32 kv_format,
    u32 pdl
) {
    gl_pdl_wait_u32(pdl);
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 item = blockIdx.x * 8u + warp;
    u32 total_items = num_tokens * n_kv * 2u;
    if (item >= total_items) {
        gl_pdl_launch_u32(pdl);
        return;
    }

    u32 is_v = item & 1u;
    u32 th = item >> 1;
    u32 tok = th / n_kv;
    u32 head = th - tok * n_kv;
    u32 pos = (use_tree_phys && tree_w0_dev) ? (tree_w0_dev[0] + tok) : positions[tok];
    if (pos < kv_base_pos) {
        gl_pdl_launch_u32(pdl);
        return;
    }
    u64 cell = (ring_cells > 0u) ? (u64)(pos % ring_cells) : (u64)(pos - kv_base_pos);
    u64 cs = is_v ? v_cell_stride : k_cell_stride;
    u8* cell_ptr = (is_v ? v_cache : k_cache) + cell * cs;
    u32 in_stride = is_v ? v_in_stride : k_in_stride;
    const float* src_base = is_v ? v_in : k_in;
    u64 src_off = (u64)tok * (u64)in_stride + (u64)head * (u64)hd;

    u32 d0 = lane << 2;
    float4 v = *(const float4*)(src_base + src_off + d0);
    if (kv_format == 0u) {
        u16* dst16 = (u16*)cell_ptr + (u64)head * (u64)hd + d0;
        *(uint2*)dst16 = make_uint2(gl_f32x2_to_f16x2(v.x, v.y), gl_f32x2_to_f16x2(v.z, v.w));
    } else {
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = gl_quad_max(am);
        u8 sb = gl_f32_to_e4m3(fmaxf(am, 6.0f * 0.001953125f) * (1.0f / 6.0f));
        float sd = e4m3_to_f32(sb);
        float inv = (sd > 0.0f) ? (1.0f / sd) : 0.0f;
        u8 c0 = gl_f32x2_to_e2m1x2(fminf(fmaxf(v.x * inv, -6.0f), 6.0f), fminf(fmaxf(v.y * inv, -6.0f), 6.0f));
        u8 c1 = gl_f32x2_to_e2m1x2(fminf(fmaxf(v.z * inv, -6.0f), 6.0f), fminf(fmaxf(v.w * inv, -6.0f), 6.0f));
        u32 rb = hd >> 1;
        *(u16*)(cell_ptr + (u64)head * (u64)rb + (d0 >> 1)) = (u16)((u16)c0 | ((u16)c1 << 8));
        if ((lane & 3u) == 0u) {
            cell_ptr[(u64)n_kv * (u64)rb + (u64)head * (u64)(hd >> 4) + (d0 >> 4)] = sb;
        }
    }
    gl_pdl_launch_u32(pdl);
}

struct __align__(16) GlNvFp4DecodeDynSmem {
    u8 raw_half[2][2304];
    u16 kv_f16[2][16][136];
};

extern "C" __global__ __launch_bounds__(64, 4) void gl_tree_decode_nvfp4_2kv128_chunks(
    const float* __restrict__ q,
    const u8* __restrict__ k_cache,
    const u8* __restrict__ v_cache,
    const u32* __restrict__ positions,
    const u8* __restrict__ tree_anc,
    const u32* __restrict__ tree_w0_dev,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    u32 num_queries,
    u32 n_head,
    u32 q_stride,
    u64 k_cell_stride,
    u64 v_cell_stride,
    u32 kv_base_pos,
    u32 ring_cells,
    u32 window,
    u32 key_lo,
    u32 key_hi,
    float scale,
    u32 num_splits,
    u32 pdl
) {
    extern __shared__ __align__(16) u8 gl_smem_nvfp4_dec[];
    GlNvFp4DecodeDynSmem* sm = (GlNvFp4DecodeDynSmem*)gl_smem_nvfp4_dec;

    gl_pdl_wait_u32(pdl);
    gl_pdl_launch_u32(pdl);
    u32 split = blockIdx.x;
    u32 q_idx = blockIdx.y;
    if (q_idx >= num_queries || split >= num_splits) {
        return;
    }

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 G = n_head >> 1;

    u32 pos = positions[q_idx];
    u32 c_hi = pos + 1u;
    u32 s_lo = (window > 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
    u32 eff_lo = (s_lo > key_lo) ? s_lo : key_lo;
    u32 eff_hi = (c_hi < key_hi) ? c_hi : key_hi;
    u32 tree_w0 = (tree_anc && tree_w0_dev) ? tree_w0_dev[0] : 0xffffffffu;

    auto write_empty = [&]() {
        for (u32 e = 0u; e < 2u; ++e) {
            u32 rr = g + (e << 3);
            if (rr < G) {
                u32 head = warp * G + rr;
                u64 slot = ((u64)q_idx * (u64)n_head + (u64)head) * (u64)num_splits + (u64)split;
                if (t == 0u) part_ml[slot] = make_float2(NEG_INF, 0.0f);
                float* dst = part_o + slot * 128ull + (u64)(t << 1);
#pragma unroll
                for (i32 dt = 0; dt < 16; ++dt) *(float2*)(dst + dt * 8) = make_float2(0.0f, 0.0f);
            }
        }
    };

    if (eff_lo >= eff_hi) {
        write_empty();
        return;
    }

    u32 t_min = eff_lo >> 4;
    u32 t_max = (eff_hi - 1u) >> 4;
    u32 total_tiles = t_max - t_min + 1u;
    u32 tiles_per = (total_tiles + num_splits - 1u) / num_splits;
    if (tiles_per == 0u) tiles_per = 1u;
    u32 my_t0 = t_min + split * tiles_per;
    u32 my_t1_excl = my_t0 + tiles_per;
    if (my_t1_excl > t_max + 1u) my_t1_excl = t_max + 1u;

    if (my_t0 >= my_t1_excl) {
        write_empty();
        return;
    }

    u64 k_cs = k_cell_stride ? k_cell_stride : 144ull;
    u64 v_cs = v_cell_stride ? v_cell_stride : 144ull;
    bool packed_cells = (k_cs == 144ull && v_cs == 144ull);

    auto stage_half_tile = [&](bool is_v, u32 buf, u32 tile_idx) {
        u32 base_key = tile_idx << 4;
        u8* dst = sm->raw_half[buf];
        if (packed_cells && ring_cells == 0u && base_key >= eff_lo && base_key >= kv_base_pos && (base_key + 16u) <= eff_hi && (base_key + 16u) <= tree_w0) {
            u64 c0 = (u64)(base_key - kv_base_pos);
            const u8* src = (is_v ? v_cache : k_cache) + c0 * 144ull;
            u32 off0 = tid << 4;
            gl_cp_async16_zfill(dst + off0, src + off0, true);
            gl_cp_async16_zfill(dst + 1024u + off0, src + 1024u + off0, true);
            if (tid < 16u) {
                gl_cp_async16_zfill(dst + 2048u + (tid << 4), src + 2048u + (tid << 4), true);
            }
        } else {
            auto async_chunk = [&](u32 chunk_idx) {
                u32 j = chunk_idx / 9u;
                u32 c16 = chunk_idx - j * 9u;
                u32 key = base_key + j;
                bool ok = (key >= eff_lo && key < eff_hi && key >= kv_base_pos);
                u32 phys = (ok && tree_anc && key >= tree_w0)
                    ? (tree_w0 + (u32)tree_anc[q_idx * 16u + (key - tree_w0)])
                    : key;
                u64 cell = ok ? ((ring_cells > 0u) ? (u64)(phys % ring_cells) : (u64)(phys - kv_base_pos)) : 0ull;
                const u8* base = is_v ? (v_cache + cell * v_cs) : (k_cache + cell * k_cs);
                const u8* src_ptr = ok ? (base + (c16 << 4)) : (is_v ? v_cache : k_cache);
                gl_cp_async16_zfill(dst + (chunk_idx << 4), src_ptr, ok);
            };
            async_chunk(tid);
            async_chunk(64u + tid);
            if (tid < 16u) {
                async_chunk(128u + tid);
            }
        }
    };

    u32 n_my_tiles = my_t1_excl - my_t0;
    stage_half_tile(false, 0u, my_t0);
    gl_cp_commit();
    stage_half_tile(true, 1u, my_t0);
    gl_cp_commit();

    u32 qf[8][4];
    u32 ql[8][4];
    u32 q_row_stride = q_stride ? q_stride : (n_head * 128u);
#pragma unroll
    for (i32 ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (i32 r = 0; r < 4; ++r) {
            u32 e = (u32)(r & 1);
            u32 rr = g + (e << 3);
            bool ok = (rr < G);
            u32 head = warp * G + (ok ? rr : 0u);
            u32 d = (u32)(ks * 16 + (i32)(t << 1) + ((r >> 1) << 3));
            u64 q_off = (u64)q_idx * (u64)q_row_stride + (u64)head * 128ull + (u64)d;
            float vx = 0.0f, vy = 0.0f;
            if (ok) {
                float2 p2 = *(const float2*)(q + q_off);
                vx = p2.x * scale;
                vy = p2.y * scale;
            }
            u32 hi = gl_f32x2_to_f16x2(vx, vy);
            qf[ks][r] = hi;
            float hx = f16_to_f32((u16)(hi & 0xffffu));
            float hy = f16_to_f32((u16)(hi >> 16));
            ql[ks][r] = gl_f32x2_to_f16x2(vx - hx, vy - hy);
        }
    }

    float o[16][4];
#pragma unroll
    for (i32 i = 0; i < 16; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m_st[2] = {NEG_INF, NEG_INF};
    float l_st[2] = {0.0f, 0.0f};
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    u32 h_code_off = warp * 64u;
    u32 h_sc_off = 128u + warp * 8u;
    u32 k_row = (lane & 7u) + ((lane >> 4) << 3);
    u32 k_col_bit = ((lane >> 3) & 1u) << 3;
    u32 v_row = (lane & 7u) + (((lane >> 3) & 1u) << 3);
    u32 v_col_off = (lane >> 4) << 3;

    auto decode_raw_to_f16 = [&](const u8* raw_src) {
#pragma unroll
        for (u32 i = 0u; i < 4u; ++i) {
            u32 blk = lane + (i << 5);
            u32 j = blk >> 3;
            u32 g16 = blk & 7u;
            const u8* cell_p = raw_src + j * 144u;
            uint2 kc2 = *(const uint2*)(cell_p + h_code_off + (g16 << 3));
            u8 sc_b = cell_p[h_sc_off + g16];
            *(uint4*)(&sm->kv_f16[warp][j][g16 << 4]) = gl_kv4_decode8(kc2.x, sc_b);
            *(uint4*)(&sm->kv_f16[warp][j][(g16 << 4) + 8u]) = gl_kv4_decode8(kc2.y, sc_b);
        }
    };

    for (u32 idx = 0u; idx < n_my_tiles; ++idx) {
        u32 tile = my_t0 + idx;
        gl_cp_wait<1>();
        __syncthreads();

        decode_raw_to_f16(sm->raw_half[0]);
        __syncthreads();
        if (idx + 1u < n_my_tiles) {
            stage_half_tile(false, 0u, tile + 1u);
        }
        gl_cp_commit();

        float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (i32 ks = 0; ks < 8; ++ks) {
            u32 b0, b1, b2, b3;
            gl_ldsm_x4(b0, b1, b2, b3, &sm->kv_f16[warp][k_row][(u32)(ks * 16) + k_col_bit]);
            gl_mma16816_f16(s[0], qf[ks], b0, b1);
            gl_mma16816_f16(s[1], qf[ks], b2, b3);
            gl_mma16816_f16(s[0], ql[ks], b0, b1);
            gl_mma16816_f16(s[1], ql[ks], b2, b3);
        }

        float p[2][2][2];
#pragma unroll
        for (i32 e = 0; e < 2; ++e) {
            float v[2][2];
            float mx = NEG_INF;
#pragma unroll
            for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (i32 c = 0; c < 2; ++c) {
                    u32 key = (tile << 4) + (u32)(nt * 8) + (t << 1) + (u32)c;
                    bool ok = (key >= eff_lo && key < eff_hi);
                    v[nt][c] = ok ? (s[nt][2 * e + c] * kLog2e) : NEG_INF;
                    mx = fmaxf(mx, v[nt][c]);
                }
            }
            mx = gl_quad_max(mx);
            float mn = fmaxf(m_st[e], mx);
            float corr = (mn == NEG_INF) ? 1.0f : exp2f(m_st[e] - mn);
            float sum = 0.0f;
#pragma unroll
            for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (i32 c = 0; c < 2; ++c) {
                    p[e][nt][c] = (v[nt][c] == NEG_INF) ? 0.0f : exp2f(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            }
            l_st[e] = l_st[e] * corr + sum;
            m_st[e] = mn;
#pragma unroll
            for (i32 dt = 0; dt < 16; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }

        u32 pa[4] = {
            gl_f32x2_to_f16x2(p[0][0][0], p[0][0][1]),
            gl_f32x2_to_f16x2(p[1][0][0], p[1][0][1]),
            gl_f32x2_to_f16x2(p[0][1][0], p[0][1][1]),
            gl_f32x2_to_f16x2(p[1][1][0], p[1][1][1])
        };

        gl_cp_wait<1>();
        __syncthreads();
        decode_raw_to_f16(sm->raw_half[1]);
        __syncthreads();
        if (idx + 1u < n_my_tiles) {
            stage_half_tile(true, 1u, tile + 1u);
        }
        gl_cp_commit();

#pragma unroll
        for (i32 dt = 0; dt < 16; dt += 2) {
            u32 b0, b1, b2, b3;
            gl_ldsm_x4_t(b0, b1, b2, b3, &sm->kv_f16[warp][v_row][(u32)(dt * 8) + v_col_off]);
            gl_mma16816_f16(o[dt], pa, b0, b1);
            gl_mma16816_f16(o[dt + 1], pa, b2, b3);
        }
    }
    gl_cp_wait<0>();

#pragma unroll
    for (i32 e = 0; e < 2; ++e) {
        float L = gl_quad_sum(l_st[e]);
        u32 rr = g + ((u32)e << 3);
        if (rr >= G) continue;
        u32 head = warp * G + rr;
        u64 slot = ((u64)q_idx * (u64)n_head + (u64)head) * (u64)num_splits + (u64)split;
        if (t == 0u) {
            float m_ln = (m_st[e] == NEG_INF) ? NEG_INF : (m_st[e] * kLn2);
            part_ml[slot] = make_float2(m_ln, L);
        }
        float* dst = part_o + slot * 128ull + (u64)(t << 1);
#pragma unroll
        for (i32 dt = 0; dt < 16; ++dt) {
            *(float2*)(dst + dt * 8) = make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
        }
    }
}

struct __align__(16) GlFp16DecodeDynSmem {
    u16 kv_f16[2][2][16][136];
};

extern "C" __global__ __launch_bounds__(64, 4) void gl_tree_decode_fp16_2kv128_chunks(
    const float* __restrict__ q,
    const u8* __restrict__ k_cache,
    const u8* __restrict__ v_cache,
    const u32* __restrict__ positions,
    const u8* __restrict__ tree_anc,
    const u32* __restrict__ tree_w0_dev,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    u32 num_queries,
    u32 n_head,
    u32 q_stride,
    u64 k_cell_stride,
    u64 v_cell_stride,
    u32 kv_base_pos,
    u32 ring_cells,
    u32 window,
    u32 key_lo,
    u32 key_hi,
    float scale,
    u32 num_splits,
    u32 pdl
) {
    extern __shared__ __align__(16) u8 gl_smem_fp16_dec[];
    GlFp16DecodeDynSmem* sm = (GlFp16DecodeDynSmem*)gl_smem_fp16_dec;

    gl_pdl_wait_u32(pdl);
    gl_pdl_launch_u32(pdl);
    u32 split = blockIdx.x;
    u32 q_idx = blockIdx.y;
    if (q_idx >= num_queries || split >= num_splits) {
        return;
    }

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 G = n_head >> 1;

    u32 pos = positions[q_idx];
    u32 c_hi = pos + 1u;
    u32 s_lo = (window > 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
    u32 eff_lo = (s_lo > key_lo) ? s_lo : key_lo;
    u32 eff_hi = (c_hi < key_hi) ? c_hi : key_hi;
    u32 tree_w0 = (tree_anc && tree_w0_dev) ? tree_w0_dev[0] : 0xffffffffu;

    auto write_empty = [&]() {
        for (u32 e = 0u; e < 2u; ++e) {
            u32 rr = g + (e << 3);
            if (rr < G) {
                u32 head = warp * G + rr;
                u64 slot = ((u64)q_idx * (u64)n_head + (u64)head) * (u64)num_splits + (u64)split;
                if (t == 0u) part_ml[slot] = make_float2(NEG_INF, 0.0f);
                float* dst = part_o + slot * 128ull + (u64)(t << 1);
#pragma unroll
                for (i32 dt = 0; dt < 16; ++dt) *(float2*)(dst + dt * 8) = make_float2(0.0f, 0.0f);
            }
        }
    };

    if (eff_lo >= eff_hi) {
        write_empty();
        return;
    }

    u32 t_min = eff_lo >> 4;
    u32 t_max = (eff_hi - 1u) >> 4;
    u32 total_tiles = t_max - t_min + 1u;
    u32 tiles_per = (total_tiles + num_splits - 1u) / num_splits;
    if (tiles_per == 0u) tiles_per = 1u;
    u32 my_t0 = t_min + split * tiles_per;
    u32 my_t1_excl = my_t0 + tiles_per;
    if (my_t1_excl > t_max + 1u) my_t1_excl = t_max + 1u;

    if (my_t0 >= my_t1_excl) {
        write_empty();
        return;
    }

    u64 k_cs = k_cell_stride ? k_cell_stride : 512ull;
    u64 v_cs = v_cell_stride ? v_cell_stride : 512ull;
    bool aligned_ring = (ring_cells == 0u) || ((ring_cells & 15u) == 0u);
    bool packed_cells = (k_cs == 512ull && v_cs == 512ull && aligned_ring);

    auto stage_fp16_tile = [&](bool is_v, u32 buf, u32 tile_idx) {
        u32 base_key = tile_idx << 4;
        if (packed_cells && base_key >= eff_lo && base_key >= kv_base_pos && (base_key + 16u) <= eff_hi && (base_key + 16u) <= tree_w0) {
            u64 c0 = (ring_cells > 0u) ? (u64)(base_key % ring_cells) : (u64)(base_key - kv_base_pos);
            const u8* src = (is_v ? v_cache : k_cache) + c0 * 512ull;
#pragma unroll
            for (u32 p_i = 0u; p_i < 8u; ++p_i) {
                u32 chunk = tid + (p_i << 6);
                u32 j = chunk >> 5;
                u32 kvh = (chunk >> 4) & 1u;
                u32 c16 = chunk & 15u;
                gl_cp_async16_zfill(&sm->kv_f16[buf][kvh][j][c16 << 3], src + ((u64)chunk << 4), true);
            }
        } else {
            u64 cs = is_v ? v_cs : k_cs;
            const u8* cache_base = is_v ? v_cache : k_cache;
#pragma unroll
            for (u32 p_i = 0u; p_i < 8u; ++p_i) {
                u32 chunk = tid + (p_i << 6);
                u32 j = chunk >> 5;
                u32 kvh = (chunk >> 4) & 1u;
                u32 c16 = chunk & 15u;
                u32 key = base_key + j;
                bool ok = (key >= eff_lo && key < eff_hi && key >= kv_base_pos);
                u32 phys = (ok && tree_anc && key >= tree_w0)
                    ? (tree_w0 + (u32)tree_anc[q_idx * 16u + (key - tree_w0)])
                    : key;
                u64 cell = ok ? ((ring_cells > 0u) ? (u64)(phys % ring_cells) : (u64)(phys - kv_base_pos)) : 0ull;
                const u8* src_ptr = ok ? (cache_base + cell * cs + ((u64)kvh << 8) + ((u64)c16 << 4)) : cache_base;
                gl_cp_async16_zfill(&sm->kv_f16[buf][kvh][j][c16 << 3], src_ptr, ok);
            }
        }
    };

    u32 n_my_tiles = my_t1_excl - my_t0;
    stage_fp16_tile(false, 0u, my_t0);
    gl_cp_commit();
    stage_fp16_tile(true, 1u, my_t0);
    gl_cp_commit();

    u32 qf[8][4];
    u32 ql[8][4];
    u32 q_row_stride = q_stride ? q_stride : (n_head * 128u);
#pragma unroll
    for (i32 ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (i32 r = 0; r < 4; ++r) {
            u32 e = (u32)(r & 1);
            u32 rr = g + (e << 3);
            bool ok = (rr < G);
            u32 head = warp * G + (ok ? rr : 0u);
            u32 d = (u32)(ks * 16 + (i32)(t << 1) + ((r >> 1) << 3));
            u64 q_off = (u64)q_idx * (u64)q_row_stride + (u64)head * 128ull + (u64)d;
            float vx = 0.0f, vy = 0.0f;
            if (ok) {
                float2 p2 = *(const float2*)(q + q_off);
                vx = p2.x * scale;
                vy = p2.y * scale;
            }
            u32 hi = gl_f32x2_to_f16x2(vx, vy);
            qf[ks][r] = hi;
            float hx = f16_to_f32((u16)(hi & 0xffffu));
            float hy = f16_to_f32((u16)(hi >> 16));
            ql[ks][r] = gl_f32x2_to_f16x2(vx - hx, vy - hy);
        }
    }

    float o[16][4];
#pragma unroll
    for (i32 i = 0; i < 16; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m_st[2] = {NEG_INF, NEG_INF};
    float l_st[2] = {0.0f, 0.0f};
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    u32 k_row = (lane & 7u) + ((lane >> 4) << 3);
    u32 k_col_bit = ((lane >> 3) & 1u) << 3;
    u32 v_row = (lane & 7u) + (((lane >> 3) & 1u) << 3);
    u32 v_col_off = (lane >> 4) << 3;

    for (u32 idx = 0u; idx < n_my_tiles; ++idx) {
        u32 tile = my_t0 + idx;
        gl_cp_wait<1>();
        __syncthreads();

        float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (i32 ks = 0; ks < 8; ++ks) {
            u32 b0, b1, b2, b3;
            gl_ldsm_x4(b0, b1, b2, b3, &sm->kv_f16[0][warp][k_row][(u32)(ks * 16) + k_col_bit]);
            gl_mma16816_f16(s[0], qf[ks], b0, b1);
            gl_mma16816_f16(s[1], qf[ks], b2, b3);
            gl_mma16816_f16(s[0], ql[ks], b0, b1);
            gl_mma16816_f16(s[1], ql[ks], b2, b3);
        }
        __syncthreads();
        if (idx + 1u < n_my_tiles) {
            stage_fp16_tile(false, 0u, tile + 1u);
        }
        gl_cp_commit();

        float p[2][2][2];
#pragma unroll
        for (i32 e = 0; e < 2; ++e) {
            float v[2][2];
            float mx = NEG_INF;
#pragma unroll
            for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (i32 c = 0; c < 2; ++c) {
                    u32 key = (tile << 4) + (u32)(nt * 8) + (t << 1) + (u32)c;
                    bool ok = (key >= eff_lo && key < eff_hi);
                    v[nt][c] = ok ? (s[nt][2 * e + c] * kLog2e) : NEG_INF;
                    mx = fmaxf(mx, v[nt][c]);
                }
            }
            mx = gl_quad_max(mx);
            float mn = fmaxf(m_st[e], mx);
            float corr = (mn == NEG_INF) ? 1.0f : exp2f(m_st[e] - mn);
            float sum = 0.0f;
#pragma unroll
            for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (i32 c = 0; c < 2; ++c) {
                    p[e][nt][c] = (v[nt][c] == NEG_INF) ? 0.0f : exp2f(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            }
            l_st[e] = l_st[e] * corr + sum;
            m_st[e] = mn;
#pragma unroll
            for (i32 dt = 0; dt < 16; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }

        u32 pa[4] = {
            gl_f32x2_to_f16x2(p[0][0][0], p[0][0][1]),
            gl_f32x2_to_f16x2(p[1][0][0], p[1][0][1]),
            gl_f32x2_to_f16x2(p[0][1][0], p[0][1][1]),
            gl_f32x2_to_f16x2(p[1][1][0], p[1][1][1])
        };

        gl_cp_wait<1>();
        __syncthreads();
#pragma unroll
        for (i32 dt = 0; dt < 16; dt += 2) {
            u32 b0, b1, b2, b3;
            gl_ldsm_x4_t(b0, b1, b2, b3, &sm->kv_f16[1][warp][v_row][(u32)(dt * 8) + v_col_off]);
            gl_mma16816_f16(o[dt], pa, b0, b1);
            gl_mma16816_f16(o[dt + 1], pa, b2, b3);
        }
        __syncthreads();
        if (idx + 1u < n_my_tiles) {
            stage_fp16_tile(true, 1u, tile + 1u);
        }
        gl_cp_commit();
    }
    gl_cp_wait<0>();

#pragma unroll
    for (i32 e = 0; e < 2; ++e) {
        float L = gl_quad_sum(l_st[e]);
        u32 rr = g + ((u32)e << 3);
        if (rr >= G) continue;
        u32 head = warp * G + rr;
        u64 slot = ((u64)q_idx * (u64)n_head + (u64)head) * (u64)num_splits + (u64)split;
        if (t == 0u) {
            float m_ln = (m_st[e] == NEG_INF) ? NEG_INF : (m_st[e] * kLn2);
            part_ml[slot] = make_float2(m_ln, L);
        }
        float* dst = part_o + slot * 128ull + (u64)(t << 1);
#pragma unroll
        for (i32 dt = 0; dt < 16; ++dt) {
            *(float2*)(dst + dt * 8) = make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 6) void gl_tree_decode_general_chunks_128(
    const float* __restrict__ q,
    const u8* __restrict__ k_cache,
    const u8* __restrict__ v_cache,
    const u32* __restrict__ positions,
    const u8* __restrict__ tree_anc,
    const u32* __restrict__ tree_w0_dev,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    u32 num_queries,
    u32 n_head,
    u32 n_kv,
    u32 q_stride,
    u64 k_cell_stride,
    u64 v_cell_stride,
    u32 kv_base_pos,
    u32 ring_cells,
    u32 window,
    u32 key_lo,
    u32 key_hi,
    float scale,
    u32 num_splits,
    u32 kv_format,
    u32 pdl
) {
    __shared__ __align__(16) u16 k_f16[16][136];
    __shared__ __align__(16) u16 v_f16[16][136];

    gl_pdl_wait_u32(pdl);
    u32 split = blockIdx.x;
    u32 qk = blockIdx.y;
    u32 q_idx = qk / n_kv;
    u32 kvh = qk - q_idx * n_kv;
    if (q_idx >= num_queries || split >= num_splits) {
        gl_pdl_launch_u32(pdl);
        return;
    }

    u32 lane = threadIdx.x & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 G = n_head / n_kv;

    u32 pos = positions[q_idx];
    u32 c_hi = pos + 1u;
    u32 s_lo = (window > 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
    u32 eff_lo = (s_lo > key_lo) ? s_lo : key_lo;
    u32 eff_hi = (c_hi < key_hi) ? c_hi : key_hi;
    u32 tree_w0 = (tree_anc && tree_w0_dev) ? tree_w0_dev[0] : 0xffffffffu;

    auto write_empty = [&]() {
        for (u32 e = 0u; e < 2u; ++e) {
            u32 rr = g + (e << 3);
            if (rr < G) {
                u32 head = kvh * G + rr;
                u64 slot = ((u64)q_idx * (u64)n_head + (u64)head) * (u64)num_splits + (u64)split;
                if (t == 0u) part_ml[slot] = make_float2(NEG_INF, 0.0f);
                float* dst = part_o + slot * 128ull + (u64)(t << 1);
#pragma unroll
                for (i32 dt = 0; dt < 16; ++dt) {
                    *(float2*)(dst + (u64)dt * 8ull) = make_float2(0.0f, 0.0f);
                }
            }
        }
    };

    if (eff_lo >= eff_hi) {
        write_empty();
        gl_pdl_launch_u32(pdl);
        return;
    }

    u32 t_min = eff_lo >> 4;
    u32 t_max = (eff_hi - 1u) >> 4;
    u32 total_tiles = t_max - t_min + 1u;
    u32 tiles_per = (total_tiles + num_splits - 1u) / num_splits;
    if (tiles_per == 0u) tiles_per = 1u;
    u32 my_t0 = t_min + split * tiles_per;
    u32 my_t1_excl = my_t0 + tiles_per;
    if (my_t1_excl > t_max + 1u) my_t1_excl = t_max + 1u;
    if (my_t0 >= my_t1_excl) {
        write_empty();
        gl_pdl_launch_u32(pdl);
        return;
    }

    u32 q_row_stride = q_stride ? q_stride : (n_head * 128u);
    u32 qf[8][4];
    u32 ql[8][4];
#pragma unroll
    for (i32 ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (i32 r = 0; r < 4; ++r) {
            u32 e = (u32)(r & 1);
            u32 rr = g + (e << 3);
            bool ok = (rr < G);
            u32 head = kvh * G + (ok ? rr : 0u);
            u32 d = (u32)(ks * 16) + (t << 1) + ((u32)(r >> 1) << 3);
            u64 q_off = (u64)q_idx * (u64)q_row_stride + (u64)head * 128ull + (u64)d;
            float vx = 0.0f, vy = 0.0f;
            if (ok) {
                float2 p2 = *(const float2*)(q + q_off);
                vx = p2.x * scale;
                vy = p2.y * scale;
            }
            u32 hi = gl_f32x2_to_f16x2(vx, vy);
            qf[ks][r] = hi;
            float hx = f16_to_f32((u16)(hi & 0xffffu));
            float hy = f16_to_f32((u16)(hi >> 16));
            ql[ks][r] = gl_f32x2_to_f16x2(vx - hx, vy - hy);
        }
    }

    float o[16][4];
#pragma unroll
    for (i32 i = 0; i < 16; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m_st[2] = {NEG_INF, NEG_INF};
    float l_st[2] = {0.0f, 0.0f};
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    for (u32 tile = my_t0; tile < my_t1_excl; ++tile) {
        for (u32 idx = lane; idx < 256u; idx += 32u) {
            u32 j = idx >> 4;
            u32 c8 = idx & 15u;
            u32 key = (tile << 4) + j;
            bool ok = (key >= eff_lo && key < eff_hi && key >= kv_base_pos);
            uint4 kw = make_uint4(0u, 0u, 0u, 0u);
            uint4 vw = make_uint4(0u, 0u, 0u, 0u);
            if (ok) {
                u32 phys = (tree_anc && key >= tree_w0)
                    ? (tree_w0 + (u32)tree_anc[q_idx * 16u + (key - tree_w0)])
                    : key;
                u64 cell = (ring_cells > 0u) ? (u64)(phys % ring_cells) : (u64)(phys - kv_base_pos);
                const u8* kp = k_cache + cell * k_cell_stride;
                const u8* vp = v_cache + cell * v_cell_stride;
                if (kv_format == 0u) {
                    kw = *(const uint4*)((const u16*)kp + (u64)kvh * 128ull + (c8 << 3));
                    vw = *(const uint4*)((const u16*)vp + (u64)kvh * 128ull + (c8 << 3));
                } else {
                    u32 kc = *(const u32*)(kp + (u64)kvh * 64ull + (c8 << 2));
                    u32 vc = *(const u32*)(vp + (u64)kvh * 64ull + (c8 << 2));
                    u8 ks_b = kp[(u64)n_kv * 64ull + (u64)kvh * 8ull + (c8 >> 1)];
                    u8 vs_b = vp[(u64)n_kv * 64ull + (u64)kvh * 8ull + (c8 >> 1)];
                    kw = gl_kv4_decode8(kc, ks_b);
                    vw = gl_kv4_decode8(vc, vs_b);
                }
            }
            *(uint4*)(&k_f16[j][c8 << 3]) = kw;
            *(uint4*)(&v_f16[j][c8 << 3]) = vw;
        }
        __syncwarp();

        float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (i32 ks = 0; ks < 8; ++ks) {
            u32 b0, b1, b2, b3;
            u32 k_row = (lane & 7u) + ((lane >> 4) << 3);
            u32 k_col = (u32)(ks * 16) + (((lane >> 3) & 1u) << 3);
            gl_ldsm_x4(b0, b1, b2, b3, &k_f16[k_row][k_col]);
            gl_mma16816_f16(s[0], qf[ks], b0, b1);
            gl_mma16816_f16(s[1], qf[ks], b2, b3);
            gl_mma16816_f16(s[0], ql[ks], b0, b1);
            gl_mma16816_f16(s[1], ql[ks], b2, b3);
        }

        float p[2][2][2];
#pragma unroll
        for (i32 e = 0; e < 2; ++e) {
            float v[2][2];
            float mx = NEG_INF;
#pragma unroll
            for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (i32 c = 0; c < 2; ++c) {
                    u32 key = (tile << 4) + (u32)(nt * 8) + (t << 1) + (u32)c;
                    bool ok = (key >= eff_lo && key < eff_hi);
                    v[nt][c] = ok ? (s[nt][2 * e + c] * kLog2e) : NEG_INF;
                    mx = fmaxf(mx, v[nt][c]);
                }
            }
            mx = gl_quad_max(mx);
            float mn = fmaxf(m_st[e], mx);
            float corr = (mn == NEG_INF) ? 1.0f : exp2f(m_st[e] - mn);
            float sum = 0.0f;
#pragma unroll
            for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (i32 c = 0; c < 2; ++c) {
                    p[e][nt][c] = (v[nt][c] == NEG_INF) ? 0.0f : exp2f(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            }
            l_st[e] = l_st[e] * corr + sum;
            m_st[e] = mn;
#pragma unroll
            for (i32 dt = 0; dt < 16; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }

        u32 pa[4] = {
            gl_f32x2_to_f16x2(p[0][0][0], p[0][0][1]),
            gl_f32x2_to_f16x2(p[1][0][0], p[1][0][1]),
            gl_f32x2_to_f16x2(p[0][1][0], p[0][1][1]),
            gl_f32x2_to_f16x2(p[1][1][0], p[1][1][1])
        };
        u32 v_row = (lane & 7u) + (((lane >> 3) & 1u) << 3);
        u32 v_col_off = (lane >> 4) << 3;
#pragma unroll
        for (i32 dt = 0; dt < 16; dt += 2) {
            u32 b0, b1, b2, b3;
            gl_ldsm_x4_t(b0, b1, b2, b3, &v_f16[v_row][(u32)(dt * 8) + v_col_off]);
            gl_mma16816_f16(o[dt], pa, b0, b1);
            gl_mma16816_f16(o[dt + 1], pa, b2, b3);
        }
        __syncwarp();
    }

#pragma unroll
    for (i32 e = 0; e < 2; ++e) {
        float L = gl_quad_sum(l_st[e]);
        u32 rr = g + ((u32)e << 3);
        if (rr >= G) continue;
        u32 head = kvh * G + rr;
        u64 slot = ((u64)q_idx * (u64)n_head + (u64)head) * (u64)num_splits + (u64)split;
        if (t == 0u) {
            float m_ln = (m_st[e] == NEG_INF) ? NEG_INF : (m_st[e] * kLn2);
            part_ml[slot] = make_float2(m_ln, L);
        }
        float* dst = part_o + slot * 128ull + (u64)(t << 1);
#pragma unroll
        for (i32 dt = 0; dt < 16; ++dt) {
            *(float2*)(dst + (u64)dt * 8ull) = make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
        }
    }
    gl_pdl_launch_u32(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void gl_tree_decode_attn_merge(
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    float* __restrict__ acc_o,
    float2* __restrict__ acc_ml,
    const float* __restrict__ gate,
    void* __restrict__ out,
    u32 num_queries,
    u32 n_head,
    u32 hd,
    u32 gate_stride,
    u32 num_splits,
    u32 pass_flags,
    u32 out_bf16,
    u32 pdl
) {
    gl_pdl_wait_u32(pdl);
    gl_pdl_launch_u32(pdl);
    __shared__ float wt[512];
    __shared__ float wmax[8];
    __shared__ float4 grp_acc[32][9];
    __shared__ float g_max;
    __shared__ float g_sum;

    u32 qh = blockIdx.x;
    if (qh >= num_queries * n_head) {
        return;
    }
    u32 q_idx = qh / n_head;
    u32 head = qh - q_idx * n_head;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;

    bool do_init = (pass_flags & 1u) != 0u;
    bool do_final = (pass_flags & 2u) != 0u;

    float m_prev = NEG_INF;
    float l_prev = 0.0f;
    if (!do_init && acc_ml) {
        float2 pml = acc_ml[qh];
        m_prev = pml.x;
        l_prev = pml.y;
    }

    float my_m0 = NEG_INF;
    float my_l0 = 0.0f;
    float my_m1 = NEG_INF;
    float my_l1 = 0.0f;
    if (tid < num_splits) {
        float2 ml = part_ml[(u64)qh * (u64)num_splits + (u64)tid];
        my_m0 = ml.x;
        my_l0 = ml.y;
    }
    if (tid + 256u < num_splits) {
        float2 ml = part_ml[(u64)qh * (u64)num_splits + (u64)(tid + 256u)];
        my_m1 = ml.x;
        my_l1 = ml.y;
    }

    float wm = fmaxf(my_m0, my_m1);
    if (tid == 0u) wm = fmaxf(wm, m_prev);
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, o));
    }
    if (lane == 0u) wmax[warp] = wm;
    __syncthreads();

    if (tid == 0u) {
        float M = wmax[0];
#pragma unroll
        for (u32 w = 1u; w < 8u; ++w) M = fmaxf(M, wmax[w]);
        g_max = M;
    }
    __syncthreads();

    float M = g_max;
    float my_w0 = (tid < num_splits && my_m0 > NEG_INF && M > NEG_INF) ? expf(my_m0 - M) : 0.0f;
    float my_w1 = (tid + 256u < num_splits && my_m1 > NEG_INF && M > NEG_INF) ? expf(my_m1 - M) : 0.0f;
    wt[tid] = my_w0;
    wt[tid + 256u] = my_w1;
    float wl = my_l0 * my_w0 + my_l1 * my_w1;
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        wl += __shfl_xor_sync(0xffffffffu, wl, o);
    }
    if (lane == 0u) wmax[warp] = wl;
    __syncthreads();

    if (tid == 0u) {
        float alpha_p = (!do_init && m_prev > NEG_INF && M > NEG_INF) ? expf(m_prev - M) : 0.0f;
        float L = l_prev * alpha_p;
#pragma unroll
        for (u32 w = 0u; w < 8u; ++w) L += wmax[w];
        g_sum = L;
        if (blockIdx.y == 0u && acc_ml) {
            acc_ml[qh] = make_float2(M, L);
        }
    }
    __syncthreads();

    u32 slices32 = hd >> 5;
    u32 d_grp = tid & 7u;
    u32 s_grp = tid >> 3;
    const float* qh_part = part_o + (u64)qh * (u64)num_splits * (u64)hd;
    float alpha_p = (!do_init && m_prev > NEG_INF && M > NEG_INF) ? expf(m_prev - M) : 0.0f;
    float L = g_sum;
    float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;
    u32 gs = gate_stride ? gate_stride : (n_head * hd);

#pragma unroll 1
    for (u32 sl = blockIdx.y; sl < slices32; sl += gridDim.y) {
        u32 d0 = (sl << 5) + (d_grp << 2);
        float4 psum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (u32 s = s_grp; s < num_splits; s += 32u) {
            float w = wt[s];
            if (w > 0.0f) {
                float4 pv = *(const float4*)(qh_part + (u64)s * (u64)hd + (u64)d0);
                psum.x = fmaf(pv.x, w, psum.x);
                psum.y = fmaf(pv.y, w, psum.y);
                psum.z = fmaf(pv.z, w, psum.z);
                psum.w = fmaf(pv.w, w, psum.w);
            }
        }
        grp_acc[s_grp][d_grp] = psum;
        __syncthreads();

        if (s_grp < 8u) {
            float4 a0 = grp_acc[s_grp][d_grp];
            float4 a1 = grp_acc[s_grp + 8u][d_grp];
            float4 a2 = grp_acc[s_grp + 16u][d_grp];
            float4 a3 = grp_acc[s_grp + 24u][d_grp];
            grp_acc[s_grp][d_grp] = make_float4(
                a0.x + a1.x + a2.x + a3.x,
                a0.y + a1.y + a2.y + a3.y,
                a0.z + a1.z + a2.z + a3.z,
                a0.w + a1.w + a2.w + a3.w
            );
        }
        __syncthreads();

        if (s_grp == 0u) {
            float4 acc = (!do_init && acc_o)
                ? *(const float4*)(acc_o + (u64)qh * (u64)hd + (u64)d0)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            acc.x *= alpha_p;
            acc.y *= alpha_p;
            acc.z *= alpha_p;
            acc.w *= alpha_p;
#pragma unroll
            for (u32 w = 0u; w < 8u; ++w) {
                float4 wp = grp_acc[w][d_grp];
                acc.x += wp.x;
                acc.y += wp.y;
                acc.z += wp.z;
                acc.w += wp.w;
            }
            if (acc_o) {
                *(float4*)(acc_o + (u64)qh * (u64)hd + (u64)d0) = acc;
            }
            if (do_final && out) {
                float v[4] = {acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l};
                if (gate) {
                    u64 goff = (u64)q_idx * (u64)gs + (u64)head * (u64)hd + (u64)d0;
                    float4 gp = *(const float4*)(gate + goff);
                    v[0] *= (1.0f / (1.0f + expf(-gp.x)));
                    v[1] *= (1.0f / (1.0f + expf(-gp.y)));
                    v[2] *= (1.0f / (1.0f + expf(-gp.z)));
                    v[3] *= (1.0f / (1.0f + expf(-gp.w)));
                }
                u64 ooff = (u64)qh * (u64)hd + (u64)d0;
                if (out_bf16) {
                    *(uint2*)((u16*)out + ooff) = make_uint2(
                        gl_f32x2_to_bf16x2(v[0], v[1]),
                        gl_f32x2_to_bf16x2(v[2], v[3])
                    );
                } else {
                    *(float4*)((float*)out + ooff) = make_float4(v[0], v[1], v[2], v[3]);
                }
            }
        }
        if (sl + gridDim.y < slices32) {
            __syncthreads();
        }
    }
}

__device__ __forceinline__ float gl_tree_edge(u32 p, float us, float lp, float cs, float v) {
    return (p == 0u) ? __fmaf_rn(cs, v, __fmul_rn(us, lp)) : __fmaf_rn(lp, us, __fmul_rn(cs, v));
}

extern "C" __global__ __launch_bounds__(512) void gl_dflash_candidate_pairs_tree(
    const u32* __restrict__ top_ids,
    const float* __restrict__ top_lps,
    const float* __restrict__ sel_h,
    const u16* __restrict__ pred,
    const u16* __restrict__ succ,
    const u32* __restrict__ anchor_tokens,
    float* __restrict__ pairs,
    u32 top_k,
    u32 rank,
    u32 vocab_size,
    float u_scale,
    float c_scale
) {
    gl_pdl_wait_u32(1u);
    gl_pdl_launch_u32(1u);
    const u32 kp = blockIdx.x;
    const u32 p = blockIdx.y;
    const u32 lane = threadIdx.x & 31u;
    const u32 warp = threadIdx.x >> 5;
    const u32 warps = blockDim.x >> 5;
    const u32 eff_k = (top_k > 16u) ? 16u : top_k;
    if (kp >= eff_k || (p == 0u && kp > 0u)) return;

    const u32 prev = (p == 0u) ? anchor_tokens[0] : top_ids[(u64)(p - 1u) * 16ull + (u64)kp];
    if (prev >= vocab_size && p != 0u) return;

    __shared__ float dots[16];
    float* out = pairs + ((u64)p * 16ull + (u64)kp) * 16ull;

    for (u32 k = warp; k < eff_k; k += warps) {
        u32 cand = top_ids[(u64)p * 16ull + (u64)k];
        float v = 0.0f;
        if (cand < vocab_size && prev < vocab_size) {
            const u16* pr = pred + (u64)prev * (u64)rank;
            const u16* sr = succ + (u64)cand * (u64)rank;
            const float* hr = sel_h + (u64)p * (u64)rank;
            for (u32 i = lane; i < rank; i += 32u) {
                float ph = __fmul_rn(bf16_to_f32(pr[i]), hr[i]);
                v = __fmaf_rn(ph, bf16_to_f32(sr[i]), v);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, o);
            }
        }
        if (lane == 0u) {
            dots[k] = v;
        }
    }
    __syncthreads();

    if (warp != 0u) return;
    float e = NEG_INF;
    if (lane < eff_k) {
        u32 cand = top_ids[(u64)p * 16ull + (u64)lane];
        if (cand < vocab_size) {
            float v = (prev < vocab_size) ? dots[lane] : 0.0f;
            e = gl_tree_edge(p, u_scale, top_lps[(u64)p * 16ull + (u64)lane], c_scale, v);
        }
    }
    float m = (e == e) ? e : NEG_INF;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    }
    float t_val = (m > NEG_INF && e > NEG_INF) ? expf(e - m) : 0.0f;
    float z = 0.0f;
    for (u32 k = 0u; k < eff_k; ++k) {
        z += __shfl_sync(0xffffffffu, t_val, k);
    }
    float lse = (m > NEG_INF && z > 0.0f) ? (m + logf(z)) : 0.0f;
    if (lane < 16u) {
        out[lane] = (lane < eff_k && e > NEG_INF) ? (e - lse) : NEG_INF;
    }
}

struct GlDraftTreeOut {
    u32 n_nodes;
    u32 tokens[32];
    i32 parent[32];
    u32 depth[32];
    float score[32];
    float edge_p[32];
};

extern "C" __global__ __launch_bounds__(32) void gl_dflash_candidate_tree_32(
    const u32* __restrict__ top_ids,
    const u32* __restrict__ anchor_tokens,
    const float* __restrict__ pairs,
    GlDraftTreeOut* __restrict__ out,
    u32 max_depth,
    u32 n_nodes,
    u32 top_k
) {
    gl_pdl_wait_u32(1u);
    gl_pdl_launch_u32(1u);
    __shared__ float pool[32 * 16];
    __shared__ float rb_score[32];
    __shared__ i32 rb_k[32];
    __shared__ float node_score[32];
    __shared__ float node_edge_p[32];
    __shared__ u32 node_tok[32];
    __shared__ i32 node_par[32];
    __shared__ u32 node_dep[32];
    __shared__ u32 node_k[32];

    const u32 lane = threadIdx.x;
    const u32 eff_k = (top_k > 16u) ? 16u : top_k;
    const u32 eff_nodes = (n_nodes > 32u) ? 32u : n_nodes;

    auto warp_best = [](float& sc, i32& idx) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float osc = __shfl_xor_sync(0xffffffffu, sc, o);
            i32 oidx = __shfl_xor_sync(0xffffffffu, idx, o);
            if (oidx >= 0 && (osc > sc || (osc == sc && (idx < 0 || oidx < idx)))) {
                sc = osc;
                idx = oidx;
            }
        }
    };

    auto row_best = [&](u32 n) {
        float b = (lane < eff_k) ? pool[n * 16u + lane] : NEG_INF;
        i32 bk = (lane < eff_k && b > NEG_INF) ? (i32)lane : -1;
        warp_best(b, bk);
        if (lane == 0u) {
            rb_score[n] = b;
            rb_k[n] = bk;
        }
        __syncwarp();
    };

    auto expand = [&](u32 n) {
        u32 p = node_dep[n];
        const float* nr = pairs + ((u64)p * 16ull + (u64)node_k[n]) * 16ull;
        if (lane < 16u) {
            pool[n * 16u + lane] = (lane < eff_k && nr[lane] > NEG_INF)
                ? (node_score[n] + nr[lane])
                : NEG_INF;
        }
        __syncwarp();
        row_best(n);
    };

    if (lane == 0u) {
        node_tok[0] = anchor_tokens[0];
        node_par[0] = -1;
        node_dep[0] = 0u;
        node_k[0] = 0u;
        node_score[0] = 0.0f;
        node_edge_p[0] = 1.0f;
    }
    rb_k[lane] = -1;
    rb_score[lane] = NEG_INF;
    __syncwarp();

    if (max_depth > 0u && eff_nodes > 1u) {
        expand(0u);
    }

    for (u32 node = 1u; node < eff_nodes; ++node) {
        i32 br = (lane < node && rb_k[lane] >= 0) ? (i32)lane : -1;
        float b = (br >= 0) ? rb_score[lane] : NEG_INF;
        warp_best(b, br);
        if (br >= 0) {
            u32 par = (u32)br;
            u32 k = (u32)rb_k[par];
            __syncwarp();
            if (lane == 0u) {
                pool[par * 16u + k] = NEG_INF;
                node_tok[node] = top_ids[(u64)node_dep[par] * 16ull + (u64)k];
                node_par[node] = (i32)par;
                node_dep[node] = node_dep[par] + 1u;
                node_k[node] = k;
                node_score[node] = b;
                node_edge_p[node] = expf(b - node_score[par]);
            }
            __syncwarp();
            row_best(par);
            if (node + 1u < eff_nodes && node_dep[node] < max_depth) {
                expand(node);
            }
        } else {
            if (lane == 0u) {
                node_tok[node] = 0u;
                node_par[node] = 0;
                node_dep[node] = 1u;
                node_k[node] = 0u;
                node_score[node] = NEG_INF;
                node_edge_p[node] = 0.0f;
            }
            __syncwarp();
        }
    }

    if (lane < eff_nodes) {
        if (lane == 0u) {
            out->n_nodes = eff_nodes;
        }
        out->tokens[lane] = node_tok[lane];
        out->parent[lane] = node_par[lane];
        out->depth[lane] = node_dep[lane];
        out->score[lane] = node_score[lane];
        out->edge_p[lane] = node_edge_p[lane];
    }
}

extern "C" __global__ __launch_bounds__(256) void gl_tree_compact_all(
    const u64* __restrict__ kv_ptrs,
    const u8* __restrict__ layer_is_swa,
    float* __restrict__ dacc,
    u32 slot,
    u32 block_count,
    u32 hidden_size,
    u32 w0,
    u32 near_base,
    u32 swa_ring_cells,
    u64 swa_cell_bytes,
    u64 global_cell_bytes,
    u32 dacc_row_offset,
    u32 path_len,
    u64 path_pack0,
    u64 path_pack1
) {
    const u32 bx = blockIdx.x;
    const u32 by = blockIdx.y;
    const u32 tid = threadIdx.x;

    auto get_path_node = [&](u32 k) -> u32 {
        if (k < 8u) {
            return (u32)((path_pack0 >> (k * 8u)) & 0xffull);
        } else {
            return (u32)((path_pack1 >> ((k - 8u) * 8u)) & 0xffull);
        }
    };

    if (bx < block_count) {
        u8* base = (u8*)kv_ptrs[((u64)slot * (u64)block_count + (u64)bx) * 2ull + (u64)by];
        if (!base) return;
        bool is_swa = (layer_is_swa[bx] != 0u);
        u32 cs = is_swa ? (u32)swa_cell_bytes : (u32)global_cell_bytes;
        u32 cs16 = cs >> 4;
        for (u32 k = 1u; k < path_len; ++k) {
            u32 src_node = get_path_node(k);
            if (src_node != k) {
                u32 src_pos = w0 + src_node;
                u32 dst_pos = w0 + k;
                u32 src_cell = is_swa ? (src_pos % swa_ring_cells) : (src_pos - near_base);
                u32 dst_cell = is_swa ? (dst_pos % swa_ring_cells) : (dst_pos - near_base);
                const uint4* sp = (const uint4*)(base + (u64)src_cell * (u64)cs);
                uint4* dp = (uint4*)(base + (u64)dst_cell * (u64)cs);
                for (u32 i = tid; i < cs16; i += 256u) {
                    dp[i] = sp[i];
                }
            }
            __syncthreads();
        }
    } else if (bx == block_count && by == 0u && dacc) {
        float* dbase = dacc + (u64)dacc_row_offset * (u64)hidden_size;
        u32 h4 = hidden_size >> 2;
        for (u32 k = 1u; k < path_len; ++k) {
            u32 src_node = get_path_node(k);
            if (src_node != k) {
                const float4* sp = (const float4*)(dbase + (u64)src_node * (u64)hidden_size);
                float4* dp = (float4*)(dbase + (u64)k * (u64)hidden_size);
                for (u32 i = tid; i < h4; i += 256u) {
                    dp[i] = sp[i];
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void gl_bf16_small_nt(
    const u16* __restrict__ act_bf16,
    const u16* __restrict__ weight_bf16,
    float* __restrict__ out,
    u32 m,
    u32 n,
    u32 k,
    u32 pdl
) {
    __shared__ float s_part[4][16][9];
    gl_pdl_wait_u32(pdl);
    gl_pdl_launch_u32(pdl);
    const u32 n_base = blockIdx.x * 8u;
    if (n_base >= n || m == 0u) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2;
    const u32 c = lane & 3u;
    const u32 r0 = n_base + g;
    const bool r0_ok = (r0 < n);
    const u32 nt = (m + 7u) >> 3;
    const u32 n_k64 = k >> 6;

    float acc[2][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
    };

    for (u32 b_idx = warp; b_idx < n_k64; b_idx += 4u) {
        const u64 k_off = (u64)(b_idx * 64u + c * 16u);
        uint4 wa0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wb0 = make_uint4(0u, 0u, 0u, 0u);
        if (r0_ok) {
            gl_ld_nc32(weight_bf16 + (u64)r0 * (u64)k + k_off, wa0, wb0);
        }
        u32 a0[4] = {wa0.x, wa0.z, wb0.x, wb0.z};
        u32 a2[4] = {wa0.y, wa0.w, wb0.y, wb0.w};

#pragma unroll
        for (u32 t = 0u; t < 2u; ++t) {
            if (t >= nt) break;
            u32 col = t * 8u + g;
            uint4 xa = make_uint4(0u, 0u, 0u, 0u);
            uint4 xb = make_uint4(0u, 0u, 0u, 0u);
            if (col < m) {
                gl_ld_nc32(act_bf16 + (u64)col * (u64)k + k_off, xa, xb);
            }
            u32 xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                gl_mma_bf16_16816(acc[t], a0[s], 0u, a2[s], 0u, xw[2 * s], xw[2 * s + 1]);
            }
        }
    }

#pragma unroll
    for (u32 t = 0u; t < 2u; ++t) {
        u32 col0 = t * 8u + 2u * c;
        s_part[warp][col0][g] = acc[t][0];
        s_part[warp][col0 + 1u][g] = acc[t][1];
    }
    __syncthreads();

    u32 col = tid >> 3;
    u32 rl = tid & 7u;
    if (col < m && (n_base + rl) < n) {
        float sum = ((s_part[0][col][rl] + s_part[1][col][rl]) + s_part[2][col][rl])
            + s_part[3][col][rl];
        out[(u64)col * (u64)n + (u64)(n_base + rl)] = sum;
    }
}
"#;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct GlWgemmTmaArgsHost {
    pub wmap: [CuTensorMap; 3],
    pub sp: [u64; 3],
    pub y: [u64; 3],
    pub residual: [u64; 3],
    pub scale_ptr: [u64; 3],
    pub act: u64,
    pub act_out: u64,
    pub partial: u64,
    pub tickets: u64,
    pub rows: [u32; 3],
    pub ld_y: [u32; 3],
    pub row_off: [u32; 3],
    pub tile0: [u32; 4],
    pub scale_val: [f32; 3],
    pub n_mat: u32,
    pub k_cols: u32,
    pub part_rows: u32,
    pub m_cols: u32,
    pub tiles: u32,
    pub ks: u32,
    pub cps: u32,
    pub nchunks: u32,
    pub epi_mode: u32,
    pub res_bf16: u32,
    pub out_bf16: u32,
    pub pdl: u32,
    pub _pad: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct GlDraftTreeOutHost {
    pub n_nodes: u32,
    pub tokens: [u32; 32],
    pub parent: [i32; 32],
    pub depth: [u32; 32],
    pub score: [f32; 32],
    pub edge_p: [f32; 32],
}

#[derive(Clone, Copy)]
pub(crate) struct WgemmMatrixSpec {
    pub w_ptr: CuDevicePtr,
    pub scale_ptr: CuDevicePtr,
    pub scale_val: f32,
    pub rows: u32,
    pub y_ptr: CuDevicePtr,
    pub ld_y: u32,
    pub residual_ptr: CuDevicePtr,
}

#[derive(Clone, Copy)]
pub(crate) struct GlimmerTreeAttnParams {
    pub q: CuDevicePtr,
    pub k_cache: CuDevicePtr,
    pub v_cache: CuDevicePtr,
    pub positions: CuDevicePtr,
    pub tree_anc: CuDevicePtr,
    pub tree_w0_dev: CuDevicePtr,
    pub acc_o: CuDevicePtr,
    pub acc_ml: CuDevicePtr,
    pub gate: CuDevicePtr,
    pub out: CuDevicePtr,
    pub out_dtype: DType,
    pub scratch: CuDevicePtr,
    pub scratch_bytes: usize,
    pub num_queries: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub q_stride: u32,
    pub gate_stride: u32,
    pub k_cell_stride: u64,
    pub v_cell_stride: u64,
    pub kv_base_pos: u32,
    pub ring_cells: u32,
    pub window: u32,
    pub key_lo: u32,
    pub key_hi: u32,
    pub scale: f32,
    pub kv_format: HybridKvFormat,
    pub pass_flags: u32,
    pub enable_pdl: bool,
}

pub(crate) struct GlimmerTreeFuncs {
    pub wgemm_nt1: CuFunction,
    pub wgemm_nt2: CuFunction,
    pub wgemm_nt3: CuFunction,
    pub wgemm_nt4: CuFunction,
    pub wgemm_swiglu_nt1: CuFunction,
    pub wgemm_swiglu_nt2: CuFunction,
    pub wgemm_swiglu_nt3: CuFunction,
    pub wgemm_swiglu_nt4: CuFunction,
    pub wgemm_fallback: CuFunction,
    pub abl4_proj_part: CuFunction,
    pub abl4_apply_batched: CuFunction,
    pub abl4_post_norm_add_next: CuFunction,
    pub tree_kv_append: CuFunction,
    pub tree_decode_nvfp4: CuFunction,
    pub tree_decode_fp16: CuFunction,
    pub tree_decode_general: CuFunction,
    pub tree_decode_merge: CuFunction,
    pub dflash_pairs_tree: CuFunction,
    pub dflash_tree_32: CuFunction,
    pub tree_compact_all: CuFunction,
    pub bf16_small_nt: CuFunction,
    pub tma_cache: Mutex<HashMap<(u64, u32, u32), CuTensorMap>>,
}

impl GlimmerTreeFuncs {
    pub fn load(rt: &CudaRuntime, module: CuModule) -> Result<Self, ModelError> {
        let load_wgemm = |name: &'static str| -> Result<CuFunction, ModelError> {
            let f = load_glimmer_fn(rt, module, name)?;
            rt.set_func_max_dynamic_smem(f, GLIMMER_WGEMM_SMEM_BYTES as usize)?;
            Ok(f)
        };
        let tree_decode_nvfp4 = load_glimmer_fn(rt, module, "gl_tree_decode_nvfp4_2kv128_chunks")?;
        rt.set_func_max_dynamic_smem(tree_decode_nvfp4, 16_384)?;
        let tree_decode_fp16 = load_glimmer_fn(rt, module, "gl_tree_decode_fp16_2kv128_chunks")?;
        rt.set_func_max_dynamic_smem(tree_decode_fp16, 18_432)?;
        Ok(Self {
            wgemm_nt1: load_wgemm("gl_wgemm_nvfp4_nt1")?,
            wgemm_nt2: load_wgemm("gl_wgemm_nvfp4_nt2")?,
            wgemm_nt3: load_wgemm("gl_wgemm_nvfp4_nt3")?,
            wgemm_nt4: load_wgemm("gl_wgemm_nvfp4_nt4")?,
            wgemm_swiglu_nt1: load_wgemm("gl_wgemm_nvfp4_swiglu_nt1")?,
            wgemm_swiglu_nt2: load_wgemm("gl_wgemm_nvfp4_swiglu_nt2")?,
            wgemm_swiglu_nt3: load_wgemm("gl_wgemm_nvfp4_swiglu_nt3")?,
            wgemm_swiglu_nt4: load_wgemm("gl_wgemm_nvfp4_swiglu_nt4")?,
            wgemm_fallback: load_glimmer_fn(rt, module, "gl_wgemm_nvfp4_fallback")?,
            abl4_proj_part: load_glimmer_fn(rt, module, "gl_abl4_proj_part")?,
            abl4_apply_batched: load_glimmer_fn(rt, module, "gl_abl4_apply_batched")?,
            abl4_post_norm_add_next: load_glimmer_fn(rt, module, "gl_abl4_post_norm_add_next")?,
            tree_kv_append: load_glimmer_fn(rt, module, "gl_tree_kv_append")?,
            tree_decode_nvfp4,
            tree_decode_fp16,
            tree_decode_general: load_glimmer_fn(rt, module, "gl_tree_decode_general_chunks_128")?,
            tree_decode_merge: load_glimmer_fn(rt, module, "gl_tree_decode_attn_merge")?,
            dflash_pairs_tree: load_glimmer_fn(rt, module, "gl_dflash_candidate_pairs_tree")?,
            dflash_tree_32: load_glimmer_fn(rt, module, "gl_dflash_candidate_tree_32")?,
            tree_compact_all: load_glimmer_fn(rt, module, "gl_tree_compact_all")?,
            bf16_small_nt: load_glimmer_fn(rt, module, "gl_bf16_small_nt")?,
            tma_cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn push_resource_usage(
        &self,
        rt: &CudaRuntime,
        out: &mut Vec<(&'static str, i32, i32, i32)>,
    ) {
        let funcs: &[(&'static str, CuFunction)] = &[
            ("gl_wgemm_nvfp4_nt1", self.wgemm_nt1),
            ("gl_wgemm_nvfp4_nt2", self.wgemm_nt2),
            ("gl_wgemm_nvfp4_nt3", self.wgemm_nt3),
            ("gl_wgemm_nvfp4_nt4", self.wgemm_nt4),
            ("gl_wgemm_nvfp4_swiglu_nt1", self.wgemm_swiglu_nt1),
            ("gl_wgemm_nvfp4_swiglu_nt2", self.wgemm_swiglu_nt2),
            ("gl_wgemm_nvfp4_swiglu_nt3", self.wgemm_swiglu_nt3),
            ("gl_wgemm_nvfp4_swiglu_nt4", self.wgemm_swiglu_nt4),
            ("gl_wgemm_nvfp4_fallback", self.wgemm_fallback),
            ("gl_abl4_proj_part", self.abl4_proj_part),
            ("gl_abl4_apply_batched", self.abl4_apply_batched),
            ("gl_abl4_post_norm_add_next", self.abl4_post_norm_add_next),
            ("gl_tree_kv_append", self.tree_kv_append),
            ("gl_tree_decode_nvfp4_2kv128_chunks", self.tree_decode_nvfp4),
            ("gl_tree_decode_fp16_2kv128_chunks", self.tree_decode_fp16),
            (
                "gl_tree_decode_general_chunks_128",
                self.tree_decode_general,
            ),
            ("gl_tree_decode_attn_merge", self.tree_decode_merge),
            ("gl_dflash_candidate_pairs_tree", self.dflash_pairs_tree),
            ("gl_dflash_candidate_tree_32", self.dflash_tree_32),
            ("gl_tree_compact_all", self.tree_compact_all),
            ("gl_bf16_small_nt", self.bf16_small_nt),
        ];
        for &(name, f) in funcs {
            let mut regs = 0i32;
            let mut local = 0i32;
            let mut smem = 0i32;
            unsafe {
                let _ = (rt.api.cu_func_get_attribute)(&mut regs, CU_FUNC_ATTR_NUM_REGS, f);
                let _ = (rt.api.cu_func_get_attribute)(&mut local, CU_FUNC_ATTR_LOCAL_BYTES, f);
                let _ = (rt.api.cu_func_get_attribute)(&mut smem, CU_FUNC_ATTR_SHARED_BYTES, f);
            }
            out.push((name, regs, local, smem));
        }
    }

    pub fn get_or_encode_wmap(
        &self,
        rt: &CudaRuntime,
        w_ptr: CuDevicePtr,
        rows: u32,
        k_cols: u32,
    ) -> Result<CuTensorMap, CudaError> {
        let key = (w_ptr, rows, k_cols);
        {
            let guard = self.tma_cache.lock().unwrap();
            if let Some(&m) = guard.get(&key) {
                return Ok(m);
            }
        }
        let enc = rt.api.cu_tensor_map_encode_tiled.ok_or_else(|| {
            CudaError::Unsupported("cuTensorMapEncodeTiled unavailable".to_string())
        })?;
        let mut tmap = CuTensorMap::default();
        let dim: [u64; 2] = [(k_cols / 2) as u64, rows as u64];
        let stride: [u64; 1] = [(k_cols / 2) as u64];
        let box_dim: [u32; 2] = [128, 128];
        let elem_stride: [u32; 2] = [1, 1];
        let rc = unsafe {
            enc(
                &mut tmap,
                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                2,
                w_ptr as usize as *mut c_void,
                dim.as_ptr(),
                stride.as_ptr(),
                box_dim.as_ptr(),
                elem_stride.as_ptr(),
                CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            )
        };
        if rc != caldera_cuda::CUDA_SUCCESS {
            return Err(CudaError::Driver(rc));
        }
        let mut guard = self.tma_cache.lock().unwrap();
        guard.insert(key, tmap);
        Ok(tmap)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn plan_wgemm(
        sm_count: u32,
        tiles: u32,
        k_cols: u32,
        part_rows: u32,
        max_partial_bytes: usize,
    ) -> (u32, u32, u32) {
        let nchunks = k_cols / 256;
        let plan_tiles = part_rows.div_ceil(64).max(tiles).max(1);
        let r = (2 * sm_count.max(1)) as i64;
        let sums = 1.5f64;
        let max_ks_mem = if part_rows > 0 {
            (max_partial_bytes / ((part_rows as usize) * 32 * 4)).max(1) as u32
        } else {
            1
        };
        let ks_max = nchunks.min(64).min(max_ks_mem).max(1);
        let mut best_cost = 1e30f64;
        let mut best_ks = 1u32;
        let mut best_cps = nchunks.max(1);
        for ks in 1..=ks_max {
            let cps = nchunks.div_ceil(ks);
            let kse = nchunks.div_ceil(cps);
            if kse != ks {
                continue;
            }
            let items = (plan_tiles as i64) * (kse as i64);
            let waves = (items + r - 1) / r;
            let tail = if kse > 1 { 0.25 * (kse as f64) } else { 0.0 };
            let cost = (waves as f64) * ((cps as f64) + if kse > 1 { sums } else { 0.0 }) + tail;
            if cost < best_cost - 1e-9 {
                best_cost = cost;
                best_ks = kse;
                best_cps = cps;
            }
        }
        let grid = (tiles * best_ks).min(sm_count.max(1));
        (best_ks, best_cps, grid.max(1))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_wgemm_tma(
        &self,
        rt: &CudaRuntime,
        stream: CuStream,
        act_bf16: CuDevicePtr,
        mats: &[WgemmMatrixSpec],
        is_swiglu: bool,
        act_out_bf16: CuDevicePtr,
        m_cols: u32,
        k_cols: u32,
        epi_mode: u32,
        res_bf16: u32,
        out_bf16: u32,
        partial_ptr: CuDevicePtr,
        partial_bytes: usize,
        tickets_ptr: CuDevicePtr,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if m_cols == 0 || mats.is_empty() || k_cols == 0 {
            return Ok(());
        }
        let mut args = GlWgemmTmaArgsHost {
            wmap: [CuTensorMap::default(); 3],
            sp: [0; 3],
            y: [0; 3],
            residual: [0; 3],
            scale_ptr: [0; 3],
            act: act_bf16,
            act_out: act_out_bf16,
            partial: partial_ptr,
            tickets: tickets_ptr,
            rows: [0; 3],
            ld_y: [0; 3],
            row_off: [0; 3],
            tile0: [0; 4],
            scale_val: [1.0; 3],
            n_mat: if is_swiglu { 1 } else { mats.len() as u32 },
            k_cols,
            part_rows: 0,
            m_cols,
            tiles: 0,
            ks: 1,
            cps: k_cols / 256,
            nchunks: k_cols / 256,
            epi_mode,
            res_bf16,
            out_bf16,
            pdl: u32::from(enable_pdl),
            _pad: [0; 4],
        };

        let mut t0 = 0u32;
        let mut r_off = 0u32;
        for (i, ms) in mats.iter().enumerate() {
            args.wmap[i] = self.get_or_encode_wmap(rt, ms.w_ptr, ms.rows, k_cols)?;
            args.sp[i] = ms.w_ptr + (ms.rows as u64) * ((k_cols / 2) as u64);
            args.y[i] = ms.y_ptr;
            args.residual[i] = ms.residual_ptr;
            args.scale_ptr[i] = ms.scale_ptr;
            args.scale_val[i] = ms.scale_val;
            args.rows[i] = ms.rows;
            args.ld_y[i] = ms.ld_y;
            args.row_off[i] = r_off;
            args.tile0[i] = t0;
            r_off += ms.rows;
            if !is_swiglu {
                t0 += ms.rows / 128;
            }
        }
        let tiles = if is_swiglu { mats[0].rows / 128 } else { t0 };
        let part_rows = if is_swiglu { 2 * mats[0].rows } else { r_off };
        args.tile0[mats.len()] = tiles;
        args.tiles = tiles;
        args.part_rows = part_rows;

        let sm_count = (rt.info.sm_count.max(1) as u32).min(256);
        let (ks, cps, grid) = Self::plan_wgemm(sm_count, tiles, k_cols, part_rows, partial_bytes);
        args.ks = ks;
        args.cps = cps;

        let (func, threads) = if is_swiglu {
            if m_cols > 24 {
                (self.wgemm_swiglu_nt4, 256u32)
            } else if m_cols > 16 {
                (self.wgemm_swiglu_nt3, 256u32)
            } else if m_cols > 8 {
                (self.wgemm_swiglu_nt2, 128u32)
            } else {
                (self.wgemm_swiglu_nt1, 128u32)
            }
        } else if m_cols > 24 {
            (self.wgemm_nt4, 128u32)
        } else if m_cols > 16 {
            (self.wgemm_nt3, 128u32)
        } else if m_cols > 8 {
            (self.wgemm_nt2, 128u32)
        } else {
            (self.wgemm_nt1, 128u32)
        };

        let mut raw_args: [*mut c_void; 1] = [&mut args as *mut GlWgemmTmaArgsHost as *mut c_void];
        let cfg = PdlLaunchConfig::new(
            [grid, 1, 1],
            [threads, 1, 1],
            GLIMMER_WGEMM_SMEM_BYTES,
            enable_pdl,
        );
        unsafe { cfg.launch(rt, func, stream, &mut raw_args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_bf16_small_nt(
        &self,
        rt: &CudaRuntime,
        stream: CuStream,
        mut act_bf16: CuDevicePtr,
        mut weight_bf16: CuDevicePtr,
        mut out_f32: CuDevicePtr,
        mut m: u32,
        mut n: u32,
        mut k: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 7] = [
            &mut act_bf16 as *mut CuDevicePtr as *mut c_void,
            &mut weight_bf16 as *mut CuDevicePtr as *mut c_void,
            &mut out_f32 as *mut CuDevicePtr as *mut c_void,
            &mut m as *mut u32 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
            &mut k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([n.div_ceil(8), 1, 1], [128, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(rt, self.bf16_small_nt, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_batched_abl4(
        &self,
        rt: &CudaRuntime,
        stream: CuStream,
        mut proj_f32: CuDevicePtr,
        mut residual: CuDevicePtr,
        mut abl_slot: CuDevicePtr,
        mut part_dot: CuDevicePtr,
        mut y_out: CuDevicePtr,
        mut layer_index: u32,
        mut site: u32,
        mut rows: u32,
        mut hidden_size: u32,
        mut scale_override: f32,
        mut res_bf16: u32,
        mut out_bf16: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if rows == 0 || hidden_size == 0 {
            return Ok(());
        }
        let mut num_ctas = hidden_size.div_ceil(256);
        let mut pdl = u32::from(enable_pdl);
        let mut p_args: [*mut c_void; 8] = [
            &mut proj_f32 as *mut CuDevicePtr as *mut c_void,
            &mut abl_slot as *mut CuDevicePtr as *mut c_void,
            &mut part_dot as *mut CuDevicePtr as *mut c_void,
            &mut layer_index as *mut u32 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut hidden_size as *mut u32 as *mut c_void,
            &mut scale_override as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let p_cfg = PdlLaunchConfig::new([num_ctas, 1, 1], [256, 1, 1], 0, enable_pdl);
        unsafe {
            p_cfg.launch(rt, self.abl4_proj_part, stream, &mut p_args)?;
        }

        let mut a_args: [*mut c_void; 14] = [
            &mut proj_f32 as *mut CuDevicePtr as *mut c_void,
            &mut residual as *mut CuDevicePtr as *mut c_void,
            &mut abl_slot as *mut CuDevicePtr as *mut c_void,
            &mut part_dot as *mut CuDevicePtr as *mut c_void,
            &mut y_out as *mut CuDevicePtr as *mut c_void,
            &mut layer_index as *mut u32 as *mut c_void,
            &mut site as *mut u32 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut hidden_size as *mut u32 as *mut c_void,
            &mut num_ctas as *mut u32 as *mut c_void,
            &mut scale_override as *mut f32 as *mut c_void,
            &mut res_bf16 as *mut u32 as *mut c_void,
            &mut out_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let a_cfg = PdlLaunchConfig::new([num_ctas, 1, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { a_cfg.launch(rt, self.abl4_apply_batched, stream, &mut a_args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_abl4_post_norm_add_next(
        &self,
        rt: &CudaRuntime,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut sub: CuDevicePtr,
        mut abl_slot: CuDevicePtr,
        mut post_w: CuDevicePtr,
        mut next_w: CuDevicePtr,
        mut next_out: CuDevicePtr,
        mut x_bf16_out: CuDevicePtr,
        mut layer_index: u32,
        mut site: u32,
        mut rows: u32,
        mut hidden_size: u32,
        mut post_eps: f32,
        mut next_eps: f32,
        next_bf16: bool,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if rows == 0 || hidden_size == 0 {
            return Ok(());
        }
        let mut nb = u32::from(next_bf16);
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 15] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut sub as *mut CuDevicePtr as *mut c_void,
            &mut abl_slot as *mut CuDevicePtr as *mut c_void,
            &mut post_w as *mut CuDevicePtr as *mut c_void,
            &mut next_w as *mut CuDevicePtr as *mut c_void,
            &mut next_out as *mut CuDevicePtr as *mut c_void,
            &mut x_bf16_out as *mut CuDevicePtr as *mut c_void,
            &mut layer_index as *mut u32 as *mut c_void,
            &mut site as *mut u32 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut hidden_size as *mut u32 as *mut c_void,
            &mut post_eps as *mut f32 as *mut c_void,
            &mut next_eps as *mut f32 as *mut c_void,
            &mut nb as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([rows, 1, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(rt, self.abl4_post_norm_add_next, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_tree_kv_append(
        &self,
        rt: &CudaRuntime,
        stream: CuStream,
        mut k_in: CuDevicePtr,
        mut v_in: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        mut positions: CuDevicePtr,
        mut tree_w0_dev: CuDevicePtr,
        use_tree_phys: bool,
        mut num_tokens: u32,
        mut n_kv: u32,
        mut hd: u32,
        mut k_in_stride: u32,
        mut v_in_stride: u32,
        mut k_cell_stride: u64,
        mut v_cell_stride: u64,
        mut kv_base_pos: u32,
        mut ring_cells: u32,
        kv_format: HybridKvFormat,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if num_tokens == 0 {
            return Ok(());
        }
        let mut utp = u32::from(use_tree_phys);
        let mut kvf = match kv_format {
            HybridKvFormat::Fp16 => 0u32,
            HybridKvFormat::NvFp4 => 1u32,
            HybridKvFormat::Int8 => 2u32,
        };
        let mut pdl = u32::from(enable_pdl);
        let total_items = num_tokens * n_kv * 2;
        let grid_x = total_items.div_ceil(8);
        let mut args: [*mut c_void; 18] = [
            &mut k_in as *mut CuDevicePtr as *mut c_void,
            &mut v_in as *mut CuDevicePtr as *mut c_void,
            &mut k_cache as *mut CuDevicePtr as *mut c_void,
            &mut v_cache as *mut CuDevicePtr as *mut c_void,
            &mut positions as *mut CuDevicePtr as *mut c_void,
            &mut tree_w0_dev as *mut CuDevicePtr as *mut c_void,
            &mut utp as *mut u32 as *mut c_void,
            &mut num_tokens as *mut u32 as *mut c_void,
            &mut n_kv as *mut u32 as *mut c_void,
            &mut hd as *mut u32 as *mut c_void,
            &mut k_in_stride as *mut u32 as *mut c_void,
            &mut v_in_stride as *mut u32 as *mut c_void,
            &mut k_cell_stride as *mut u64 as *mut c_void,
            &mut v_cell_stride as *mut u64 as *mut c_void,
            &mut kv_base_pos as *mut u32 as *mut c_void,
            &mut ring_cells as *mut u32 as *mut c_void,
            &mut kvf as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(rt, self.tree_kv_append, stream, &mut args) }
    }

    pub fn launch_tree_decode_attn(
        &self,
        rt: &CudaRuntime,
        stream: CuStream,
        mut p: GlimmerTreeAttnParams,
    ) -> Result<(), CudaError> {
        if p.num_queries == 0 {
            return Ok(());
        }
        let eff_span = if p.window > 0 {
            p.key_hi.saturating_sub(p.key_lo).min(p.window + 32)
        } else {
            p.key_hi.saturating_sub(p.key_lo)
        };
        let keys_per_split = if p.num_queries <= 1 {
            16
        } else if eff_span >= 4096 {
            128
        } else if eff_span >= 512 && p.num_queries >= 8 {
            64
        } else {
            32
        };
        let mut num_splits = eff_span
            .div_ceil(keys_per_split)
            .clamp(1, GLIMMER_TREE_MAX_SPLITS);
        let part_o_floats = (p.num_queries as usize)
            * (p.num_q_heads as usize)
            * (num_splits as usize)
            * (p.head_dim as usize);
        let part_o_bytes = (part_o_floats * 4 + 255) & !255;
        let part_ml_bytes =
            (p.num_queries as usize) * (p.num_q_heads as usize) * (num_splits as usize) * 8;
        if p.scratch == 0 || p.scratch_bytes < part_o_bytes + part_ml_bytes {
            return Err(CudaError::InvalidArg(format!(
                "glimmer tree decode attn scratch {} < {}",
                p.scratch_bytes,
                part_o_bytes + part_ml_bytes
            )));
        }
        let mut part_o = p.scratch;
        let mut part_ml = p.scratch + part_o_bytes as u64;
        let mut pdl = u32::from(p.enable_pdl);

        if p.kv_format == HybridKvFormat::NvFp4 && p.num_kv_heads == 2 && p.head_dim == 128 {
            let smem =
                std::mem::size_of::<[u8; 4608]>() + std::mem::size_of::<[u16; 2 * 16 * 136]>();
            let mut c_args: [*mut c_void; 21] = [
                &mut p.q as *mut CuDevicePtr as *mut c_void,
                &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
                &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
                &mut p.positions as *mut CuDevicePtr as *mut c_void,
                &mut p.tree_anc as *mut CuDevicePtr as *mut c_void,
                &mut p.tree_w0_dev as *mut CuDevicePtr as *mut c_void,
                &mut part_o as *mut CuDevicePtr as *mut c_void,
                &mut part_ml as *mut CuDevicePtr as *mut c_void,
                &mut p.num_queries as *mut u32 as *mut c_void,
                &mut p.num_q_heads as *mut u32 as *mut c_void,
                &mut p.q_stride as *mut u32 as *mut c_void,
                &mut p.k_cell_stride as *mut u64 as *mut c_void,
                &mut p.v_cell_stride as *mut u64 as *mut c_void,
                &mut p.kv_base_pos as *mut u32 as *mut c_void,
                &mut p.ring_cells as *mut u32 as *mut c_void,
                &mut p.window as *mut u32 as *mut c_void,
                &mut p.key_lo as *mut u32 as *mut c_void,
                &mut p.key_hi as *mut u32 as *mut c_void,
                &mut p.scale as *mut f32 as *mut c_void,
                &mut num_splits as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new(
                [num_splits, p.num_queries, 1],
                [64, 1, 1],
                smem as u32,
                p.enable_pdl,
            );
            unsafe {
                cfg.launch(rt, self.tree_decode_nvfp4, stream, &mut c_args)?;
            }
        } else if p.kv_format == HybridKvFormat::Fp16 && p.num_kv_heads == 2 && p.head_dim == 128 {
            let smem = std::mem::size_of::<[u16; 2 * 2 * 16 * 136]>();
            let mut c_args: [*mut c_void; 21] = [
                &mut p.q as *mut CuDevicePtr as *mut c_void,
                &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
                &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
                &mut p.positions as *mut CuDevicePtr as *mut c_void,
                &mut p.tree_anc as *mut CuDevicePtr as *mut c_void,
                &mut p.tree_w0_dev as *mut CuDevicePtr as *mut c_void,
                &mut part_o as *mut CuDevicePtr as *mut c_void,
                &mut part_ml as *mut CuDevicePtr as *mut c_void,
                &mut p.num_queries as *mut u32 as *mut c_void,
                &mut p.num_q_heads as *mut u32 as *mut c_void,
                &mut p.q_stride as *mut u32 as *mut c_void,
                &mut p.k_cell_stride as *mut u64 as *mut c_void,
                &mut p.v_cell_stride as *mut u64 as *mut c_void,
                &mut p.kv_base_pos as *mut u32 as *mut c_void,
                &mut p.ring_cells as *mut u32 as *mut c_void,
                &mut p.window as *mut u32 as *mut c_void,
                &mut p.key_lo as *mut u32 as *mut c_void,
                &mut p.key_hi as *mut u32 as *mut c_void,
                &mut p.scale as *mut f32 as *mut c_void,
                &mut num_splits as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new(
                [num_splits, p.num_queries, 1],
                [64, 1, 1],
                smem as u32,
                p.enable_pdl,
            );
            unsafe {
                cfg.launch(rt, self.tree_decode_fp16, stream, &mut c_args)?;
            }
        } else {
            let mut kvf = match p.kv_format {
                HybridKvFormat::Fp16 => 0u32,
                HybridKvFormat::NvFp4 => 1u32,
                HybridKvFormat::Int8 => 2u32,
            };
            let mut c_args: [*mut c_void; 23] = [
                &mut p.q as *mut CuDevicePtr as *mut c_void,
                &mut p.k_cache as *mut CuDevicePtr as *mut c_void,
                &mut p.v_cache as *mut CuDevicePtr as *mut c_void,
                &mut p.positions as *mut CuDevicePtr as *mut c_void,
                &mut p.tree_anc as *mut CuDevicePtr as *mut c_void,
                &mut p.tree_w0_dev as *mut CuDevicePtr as *mut c_void,
                &mut part_o as *mut CuDevicePtr as *mut c_void,
                &mut part_ml as *mut CuDevicePtr as *mut c_void,
                &mut p.num_queries as *mut u32 as *mut c_void,
                &mut p.num_q_heads as *mut u32 as *mut c_void,
                &mut p.num_kv_heads as *mut u32 as *mut c_void,
                &mut p.q_stride as *mut u32 as *mut c_void,
                &mut p.k_cell_stride as *mut u64 as *mut c_void,
                &mut p.v_cell_stride as *mut u64 as *mut c_void,
                &mut p.kv_base_pos as *mut u32 as *mut c_void,
                &mut p.ring_cells as *mut u32 as *mut c_void,
                &mut p.window as *mut u32 as *mut c_void,
                &mut p.key_lo as *mut u32 as *mut c_void,
                &mut p.key_hi as *mut u32 as *mut c_void,
                &mut p.scale as *mut f32 as *mut c_void,
                &mut num_splits as *mut u32 as *mut c_void,
                &mut kvf as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new(
                [num_splits, p.num_queries * p.num_kv_heads, 1],
                [32, 1, 1],
                0,
                p.enable_pdl,
            );
            unsafe {
                cfg.launch(rt, self.tree_decode_general, stream, &mut c_args)?;
            }
        }

        let mut out_bf16 = match p.out_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "glimmer tree decode attn unsupported out_dtype {other:?}"
                )));
            }
        };
        let mut m_args: [*mut c_void; 14] = [
            &mut part_o as *mut CuDevicePtr as *mut c_void,
            &mut part_ml as *mut CuDevicePtr as *mut c_void,
            &mut p.acc_o as *mut CuDevicePtr as *mut c_void,
            &mut p.acc_ml as *mut CuDevicePtr as *mut c_void,
            &mut p.gate as *mut CuDevicePtr as *mut c_void,
            &mut p.out as *mut CuDevicePtr as *mut c_void,
            &mut p.num_queries as *mut u32 as *mut c_void,
            &mut p.num_q_heads as *mut u32 as *mut c_void,
            &mut p.head_dim as *mut u32 as *mut c_void,
            &mut p.gate_stride as *mut u32 as *mut c_void,
            &mut num_splits as *mut u32 as *mut c_void,
            &mut p.pass_flags as *mut u32 as *mut c_void,
            &mut out_bf16 as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let m_cfg = PdlLaunchConfig::new(
            [p.num_queries * p.num_q_heads, 1, 1],
            [256, 1, 1],
            0,
            p.enable_pdl,
        );
        unsafe { m_cfg.launch(rt, self.tree_decode_merge, stream, &mut m_args) }
    }

    pub fn launch_farkv_staged_tree_decode_attn(
        &self,
        rt: &CudaRuntime,
        base: GlimmerTreeAttnParams,
        stage_k: [CuDevicePtr; 2],
        stage_v: [CuDevicePtr; 2],
        stage_cap_bytes: usize,
        far_chunks: &[FarKvHostSpan],
    ) -> Result<(), CudaError> {
        let has_resident = base.key_hi > base.key_lo;
        let total_passes = far_chunks.len() + usize::from(has_resident);
        if total_passes == 0 {
            return Ok(());
        }
        let copy_done = [rt.create_blocking_event()?, rt.create_blocking_event()?];
        let stage_free = [rt.create_blocking_event()?, rt.create_blocking_event()?];

        let run_res = (|| -> Result<(), CudaError> {
            let compute = rt.compute_stream;
            let copy = rt.copy_stream;
            for &ev in &stage_free {
                rt.record_event(ev, compute)?;
            }
            if !far_chunks.is_empty() {
                let c0 = &far_chunks[0];
                let bytes0 = (c0.num_cells as usize) * c0.cell_bytes;
                if bytes0 > stage_cap_bytes {
                    return Err(CudaError::InvalidArg(format!(
                        "FarKv chunk bytes {} > stage_cap_bytes {}",
                        bytes0, stage_cap_bytes
                    )));
                }
                rt.stream_wait_event(copy, stage_free[0])?;
                rt.copy_htod_async_raw(stage_k[0], c0.k_host as *const c_void, bytes0, copy)?;
                rt.copy_htod_async_raw(stage_v[0], c0.v_host as *const c_void, bytes0, copy)?;
                rt.record_event(copy_done[0], copy)?;
            }

            for (idx, chunk) in far_chunks.iter().enumerate() {
                let buf = idx & 1;
                if idx + 1 < far_chunks.len() {
                    let nxt = &far_chunks[idx + 1];
                    let nxt_buf = buf ^ 1;
                    let nbytes = (nxt.num_cells as usize) * nxt.cell_bytes;
                    if nbytes > stage_cap_bytes {
                        return Err(CudaError::InvalidArg(format!(
                            "FarKv chunk bytes {} > stage_cap_bytes {}",
                            nbytes, stage_cap_bytes
                        )));
                    }
                    rt.stream_wait_event(copy, stage_free[nxt_buf])?;
                    rt.copy_htod_async_raw(
                        stage_k[nxt_buf],
                        nxt.k_host as *const c_void,
                        nbytes,
                        copy,
                    )?;
                    rt.copy_htod_async_raw(
                        stage_v[nxt_buf],
                        nxt.v_host as *const c_void,
                        nbytes,
                        copy,
                    )?;
                    rt.record_event(copy_done[nxt_buf], copy)?;
                }

                rt.stream_wait_event(compute, copy_done[buf])?;
                let mut flags = 0u32;
                if idx == 0 {
                    flags |= HYBRID_ATTN_PASS_INIT;
                }
                if idx + 1 == total_passes {
                    flags |= HYBRID_ATTN_PASS_FINALIZE;
                }
                let mut sub = base;
                sub.k_cache = stage_k[buf];
                sub.v_cache = stage_v[buf];
                sub.k_cell_stride = chunk.cell_bytes as u64;
                sub.v_cell_stride = chunk.cell_bytes as u64;
                sub.kv_base_pos = chunk.kv_base_pos;
                sub.ring_cells = 0;
                sub.key_lo = chunk.kv_base_pos;
                sub.key_hi = chunk.kv_base_pos + chunk.num_cells;
                sub.tree_anc = 0;
                sub.tree_w0_dev = 0;
                sub.pass_flags = flags;
                sub.enable_pdl = false;
                self.launch_tree_decode_attn(rt, compute, sub)?;
                rt.record_event(stage_free[buf], compute)?;
            }

            if has_resident {
                let mut flags = HYBRID_ATTN_PASS_FINALIZE;
                if far_chunks.is_empty() {
                    flags |= HYBRID_ATTN_PASS_INIT;
                }
                let mut sub = base;
                sub.pass_flags = flags;
                sub.enable_pdl = false;
                self.launch_tree_decode_attn(rt, compute, sub)?;
            }
            Ok(())
        })();

        for b in 0..2 {
            let _ = rt.destroy_event(copy_done[b]);
            let _ = rt.destroy_event(stage_free[b]);
        }
        run_res
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash_candidate_tree(
        &self,
        rt: &CudaRuntime,
        stream: CuStream,
        mut top_ids: CuDevicePtr,
        mut top_lps: CuDevicePtr,
        mut sel_h: CuDevicePtr,
        mut pred: CuDevicePtr,
        mut succ: CuDevicePtr,
        mut anchor_tokens: CuDevicePtr,
        mut pairs_buf: CuDevicePtr,
        mut tree_out: CuDevicePtr,
        mut max_depth: u32,
        mut n_nodes: u32,
        mut top_k: u32,
        mut rank: u32,
        mut vocab_size: u32,
        mut u_scale: f32,
        mut c_scale: f32,
    ) -> Result<(), CudaError> {
        if max_depth == 0 || n_nodes == 0 {
            return Ok(());
        }
        let eff_k = top_k.min(16);
        let mut p_args: [*mut c_void; 12] = [
            &mut top_ids as *mut CuDevicePtr as *mut c_void,
            &mut top_lps as *mut CuDevicePtr as *mut c_void,
            &mut sel_h as *mut CuDevicePtr as *mut c_void,
            &mut pred as *mut CuDevicePtr as *mut c_void,
            &mut succ as *mut CuDevicePtr as *mut c_void,
            &mut anchor_tokens as *mut CuDevicePtr as *mut c_void,
            &mut pairs_buf as *mut CuDevicePtr as *mut c_void,
            &mut top_k as *mut u32 as *mut c_void,
            &mut rank as *mut u32 as *mut c_void,
            &mut vocab_size as *mut u32 as *mut c_void,
            &mut u_scale as *mut f32 as *mut c_void,
            &mut c_scale as *mut f32 as *mut c_void,
        ];
        let p_cfg = PdlLaunchConfig::new([eff_k, max_depth, 1], [eff_k * 32, 1, 1], 0, true);
        unsafe {
            p_cfg.launch(rt, self.dflash_pairs_tree, stream, &mut p_args)?;
        }

        let mut t_args: [*mut c_void; 7] = [
            &mut top_ids as *mut CuDevicePtr as *mut c_void,
            &mut anchor_tokens as *mut CuDevicePtr as *mut c_void,
            &mut pairs_buf as *mut CuDevicePtr as *mut c_void,
            &mut tree_out as *mut CuDevicePtr as *mut c_void,
            &mut max_depth as *mut u32 as *mut c_void,
            &mut n_nodes as *mut u32 as *mut c_void,
            &mut top_k as *mut u32 as *mut c_void,
        ];
        let t_cfg = PdlLaunchConfig::new([1, 1, 1], [32, 1, 1], 0, true);
        unsafe { t_cfg.launch(rt, self.dflash_tree_32, stream, &mut t_args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_tree_compact_all(
        &self,
        rt: &CudaRuntime,
        stream: CuStream,
        mut kv_ptrs: CuDevicePtr,
        mut layer_is_swa: CuDevicePtr,
        mut dacc: CuDevicePtr,
        mut slot: u32,
        mut block_count: u32,
        mut hidden_size: u32,
        mut w0: u32,
        mut near_base: u32,
        mut swa_ring_cells: u32,
        mut swa_cell_bytes: u64,
        mut global_cell_bytes: u64,
        mut dacc_row_offset: u32,
        path: &[u8],
    ) -> Result<(), CudaError> {
        if path.len() <= 1 {
            return Ok(());
        }
        let any_move = path
            .iter()
            .enumerate()
            .skip(1)
            .any(|(k, &n)| (n as usize) != k);
        if !any_move {
            return Ok(());
        }
        let mut path_len = path.len().min(16) as u32;
        let mut pack0 = 0u64;
        let mut pack1 = 0u64;
        for (k, &node) in path.iter().take(16).enumerate() {
            if k < 8 {
                pack0 |= (node as u64) << (k * 8);
            } else {
                pack1 |= (node as u64) << ((k - 8) * 8);
            }
        }
        let mut args: [*mut c_void; 15] = [
            &mut kv_ptrs as *mut CuDevicePtr as *mut c_void,
            &mut layer_is_swa as *mut CuDevicePtr as *mut c_void,
            &mut dacc as *mut CuDevicePtr as *mut c_void,
            &mut slot as *mut u32 as *mut c_void,
            &mut block_count as *mut u32 as *mut c_void,
            &mut hidden_size as *mut u32 as *mut c_void,
            &mut w0 as *mut u32 as *mut c_void,
            &mut near_base as *mut u32 as *mut c_void,
            &mut swa_ring_cells as *mut u32 as *mut c_void,
            &mut swa_cell_bytes as *mut u64 as *mut c_void,
            &mut global_cell_bytes as *mut u64 as *mut c_void,
            &mut dacc_row_offset as *mut u32 as *mut c_void,
            &mut path_len as *mut u32 as *mut c_void,
            &mut pack0 as *mut u64 as *mut c_void,
            &mut pack1 as *mut u64 as *mut c_void,
        ];
        unsafe {
            check_cu((rt.api.cu_launch_kernel)(
                self.tree_compact_all,
                block_count + 1,
                2,
                1,
                256,
                1,
                1,
                0,
                stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            ))
        }
    }
}
