use caldera_cuda::{
    CuDevicePtr, CudaRuntime, GdpConvPrepParams, GdpGramParams, GdpScanParams, GdpScanPromptParams,
    GemmExOp, KernelLibrary, MXFP4_QUANT3_BLOCK_BYTES, MXFP8_QUANT2_BLOCK_BYTES,
    MxFp4MoeGroupedGemvParams, MxFp4MoeGroupedGemvPrequantParams, MxFp4MoePrefillGroupedGemmParams,
    MxFp4MoePrefillGroupedGemmPrequantParams, MxFp4MoeW4A8Params, MxFp4QuantizeXParams,
    MxFp4W4A8PlanBlocksParams, MxFp8DecodeGemvParams, MxFp8DecodeGemvPrequantParams,
    MxFp8DensePlanesParams, MxFp8DenseRelu2Params, MxFp8PrefillGemmParams,
    MxFp8PrefillGemmPrequantParams, MxFp8QuantizeXParams, MxFp8SubsetLmHeadArgmaxParams,
    MxHeadProxyPackParams, MxScreenTop1Params, MxVheadParams, NvrtcGemmBackend, SdsaAttendParams,
    SdsaIdxScoresParams, SdsaIdxTopkParams, WideResidualStepParams, mx_head_proxy_bytes,
    mxfp4_w4a8_block_tokens, mxfp8_planes_bytes, mxfp8_planes_scale_offset,
};
use caldera_hal::DType;

struct DevBuf<'a> {
    rt: &'a CudaRuntime,
    ptr: CuDevicePtr,
}

impl<'a> DevBuf<'a> {
    fn alloc_f32_pattern(rt: &'a CudaRuntime, elems: usize, seed: u32) -> Self {
        let len = elems.max(64);
        let mut host = vec![0.0f32; len];
        let mut s = (seed as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1);
        for v in &mut host {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            *v = (u * 2.0 - 0.8) * 0.5;
        }
        Self::from_slice(rt, &host)
    }

    fn alloc_u8_fill(rt: &'a CudaRuntime, bytes: usize, val: u8) -> Self {
        let sz = bytes.max(256);
        let ptr = rt.alloc_bytes(sz).unwrap();
        rt.memset_async(ptr, val, sz, rt.compute_stream).unwrap();
        Self { rt, ptr }
    }

    fn alloc(rt: &'a CudaRuntime, bytes: usize) -> Self {
        let ptr = rt.alloc_bytes(bytes.max(256)).unwrap();
        rt.memset_async(ptr, 0, bytes.max(256), rt.compute_stream)
            .unwrap();
        Self { rt, ptr }
    }

    fn from_slice<T>(rt: &'a CudaRuntime, data: &[T]) -> Self {
        let bytes = std::mem::size_of_val(data).max(256);
        let ptr = rt.alloc_bytes(bytes).unwrap();
        rt.copy_htod_sync(ptr, data).unwrap();
        Self { rt, ptr }
    }
}

impl Drop for DevBuf<'_> {
    fn drop(&mut self) {
        let _ = self.rt.free_bytes(self.ptr);
    }
}

fn bench_kernel<F>(rt: &CudaRuntime, warmup: usize, iters: usize, mut f: F) -> f64
where
    F: FnMut(),
{
    for _ in 0..warmup {
        f();
    }
    rt.blocking_sync_compute().unwrap();
    let ev_start = rt.create_timing_event().unwrap();
    let ev_end = rt.create_timing_event().unwrap();
    rt.record_event(ev_start, rt.compute_stream).unwrap();
    for _ in 0..iters {
        f();
    }
    rt.record_event(ev_end, rt.compute_stream).unwrap();
    rt.synchronize_event(ev_end).unwrap();
    let ms = rt.event_elapsed_ms(ev_start, ev_end).unwrap() as f64;
    rt.destroy_event(ev_start).unwrap();
    rt.destroy_event(ev_end).unwrap();
    (ms * 1000.0) / (iters as f64)
}

fn report(name: &str, us: f64, bytes: u64, flops: u64) {
    let gbs = if us > 0.0 {
        (bytes as f64) / (us * 1e3)
    } else {
        0.0
    };
    let tflops = if us > 0.0 && flops > 0 {
        (flops as f64) / (us * 1e6)
    } else {
        0.0
    };
    if flops > 0 {
        println!("{name:<44} {us:9.2} us | {gbs:7.1} GB/s | {tflops:6.2} TFLOPS");
    } else {
        println!("{name:<44} {us:9.2} us | {gbs:7.1} GB/s");
    }
}

#[test]
#[ignore]
fn bench_mistral5_kernels() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    assert!(rt.info.is_sm120(), "SM120 GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();

    println!(
        "Device: {} (SM {}.{}, {} SMs, L2 {} MiB)",
        rt.info.name,
        rt.info.cc_major,
        rt.info.cc_minor,
        rt.info.sm_count,
        rt.info.l2_bytes / (1024 * 1024)
    );
    println!("{}", "-".repeat(82));
    for (name, regs, local, smem) in lib.kernel_resource_stats() {
        println!("  {name:<34} regs={regs:3} local={local:5}B smem={smem:6}B");
    }
    println!("{}", "-".repeat(82));

    let mxfp8_shapes: &[(&str, usize, usize, usize)] = &[
        ("mxfp8_decode_gemv M1 4096x4096", 1, 4096, 4096),
        ("mxfp8_decode_gemv M4 4096x4096", 4, 4096, 4096),
        ("mxfp8_decode_gemv M1 gdp_in 18432x3072", 1, 18432, 3072),
        ("mxfp8_decode_gemv M1 lm_head 131072x4096", 1, 131072, 4096),
        ("mxfp8_decode_gemv M1 lm_head 262144x3072", 1, 262144, 3072),
        ("mxfp8_decode_gemv M4 lm_head 262144x3072", 4, 262144, 3072),
    ];
    for &(label, m, n, k) in mxfp8_shapes {
        let w_bytes = n * (k / 128) * 132;
        let copies = ((128usize << 20) / w_bytes.max(1)).clamp(1, 16);
        let d_x = DevBuf::alloc_f32_pattern(&rt, m * k, 11);
        let d_w = DevBuf::alloc_u8_fill(&rt, copies * w_bytes, 0x3c);
        let d_y = DevBuf::alloc(&rt, m * n * 4);
        let iters = if n >= 131072 { 20 } else { 80 };
        let mut idx = 0usize;
        let us = bench_kernel(&rt, 5, iters, || {
            let w_ptr = d_w.ptr + ((idx % copies) * w_bytes) as u64;
            idx += 1;
            lib.mxfp8_decode_gemv(
                rt.compute_stream,
                MxFp8DecodeGemvParams {
                    x: d_x.ptr,
                    w: w_ptr,
                    y: d_y.ptr,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        let bytes = (w_bytes + m * k * 4 + m * n * 4) as u64;
        let flops = 2u64 * (m as u64) * (n as u64) * (k as u64);
        report(label, us, bytes, flops);

        let d_qx = DevBuf::alloc(&rt, m * (k / 32) * MXFP8_QUANT2_BLOCK_BYTES);
        let mut idx_pq = 0usize;
        let us_pq = bench_kernel(&rt, 5, iters, || {
            let w_ptr = d_w.ptr + ((idx_pq % copies) * w_bytes) as u64;
            idx_pq += 1;
            lib.mxfp8_quantize_x_2term(
                rt.compute_stream,
                MxFp8QuantizeXParams {
                    x: d_x.ptr,
                    x_dtype: DType::F32,
                    out_q: d_qx.ptr,
                    rows: m as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
            lib.mxfp8_decode_gemv_prequant(
                rt.compute_stream,
                MxFp8DecodeGemvPrequantParams {
                    qx: d_qx.ptr,
                    w: w_ptr,
                    y: d_y.ptr,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        report(&format!("{label} [pq]"), us_pq, bytes, flops);
    }

    {
        let (n, k) = (4096usize, 4096usize);
        let w_bytes = n * (k / 128) * 132;
        let d_w = DevBuf::alloc_u8_fill(&rt, w_bytes, 0x3c);
        let d_out = DevBuf::alloc(&rt, n * k * 2);
        let us = bench_kernel(&rt, 5, 80, || {
            lib.dequant_mxfp8_tile_to_bf16(
                rt.compute_stream,
                d_w.ptr,
                d_out.ptr,
                0,
                n as u32,
                k as u32,
                false,
            )
            .unwrap();
        });
        report(
            "dequant_mxfp8_tile_to_bf16 4096x4096",
            us,
            (w_bytes + n * k * 2) as u64,
            0,
        );
    }

    let mxfp8_prefill_shapes: &[(&str, usize, usize, usize)] = &[
        ("mxfp8_prefill_gemm M16 4096x4096", 16, 4096, 4096),
        ("mxfp8_prefill_gemm M64 4096x4096", 64, 4096, 4096),
        ("mxfp8_prefill_gemm M256 4096x4096", 256, 4096, 4096),
        ("mxfp8_prefill_gemm M256 18432x3072", 256, 18432, 3072),
    ];
    let d_mxfp8_scratch = DevBuf::alloc(&rt, 64 << 20);
    for &(label, m, n, k) in mxfp8_prefill_shapes {
        let w_bytes = n * (k / 128) * 132;
        let d_x = DevBuf::alloc_f32_pattern(&rt, m * k, 22);
        let d_w = DevBuf::alloc_u8_fill(&rt, w_bytes, 0x3c);
        let d_y = DevBuf::alloc(&rt, m * n * 4);
        let us = bench_kernel(&rt, 5, 40, || {
            lib.mxfp8_prefill_gemm(
                rt.compute_stream,
                MxFp8PrefillGemmParams {
                    x: d_x.ptr,
                    x_dtype: DType::F32,
                    w: d_w.ptr,
                    y: d_y.ptr,
                    y_dtype: DType::F32,
                    scratch: d_mxfp8_scratch.ptr,
                    scratch_bytes: 64 << 20,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    tile_n: 4096,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        let bytes = (w_bytes + m * k * 4 + m * n * 4) as u64;
        let flops = 2u64 * (m as u64) * (n as u64) * (k as u64);
        report(label, us, bytes, flops);

        let d_qx = DevBuf::alloc(&rt, m * (k / 32) * MXFP8_QUANT2_BLOCK_BYTES);
        lib.mxfp8_quantize_x_2term(
            rt.compute_stream,
            MxFp8QuantizeXParams {
                x: d_x.ptr,
                x_dtype: DType::F32,
                out_q: d_qx.ptr,
                rows: m as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let us_pq = bench_kernel(&rt, 5, 40, || {
            lib.mxfp8_prefill_gemm_prequant(
                rt.compute_stream,
                MxFp8PrefillGemmPrequantParams {
                    qx: d_qx.ptr,
                    w: d_w.ptr,
                    y: d_y.ptr,
                    y_dtype: DType::F32,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        report(&format!("{label} [pq_only]"), us_pq, bytes, flops);
    }

    for &(exp_ff, tag) in &[(3072usize, "ff3072"), (4096usize, "ff4096")] {
        let exp_lat = 768usize;
        let active_experts = 10usize;
        let up_bytes = exp_ff * (exp_lat / 32) * 17;
        let down_bytes = exp_lat * (exp_ff / 32) * 17;
        let blob_bytes = up_bytes + down_bytes;
        let sets = 8usize;
        let total_exps = active_experts * sets;
        let d_experts = DevBuf::alloc_u8_fill(&rt, total_exps * blob_bytes, 0x3c);
        let mut table = vec![0u64; 512];
        for (i, slot) in table.iter_mut().enumerate().take(total_exps) {
            *slot = d_experts.ptr + (i * blob_bytes) as u64;
        }
        let d_table = DevBuf::from_slice(&rt, &table);
        let d_eids_sets: Vec<DevBuf<'_>> = (0..sets)
            .map(|s| {
                let ids: Vec<u32> = (0..active_experts as u32)
                    .map(|i| (s * active_experts) as u32 + i)
                    .collect();
                DevBuf::from_slice(&rt, &ids)
            })
            .collect();
        let task_tids = vec![0u32; active_experts];
        let task_w = vec![0.1f32; active_experts];
        let d_tids = DevBuf::from_slice(&rt, &task_tids);
        let d_tw = DevBuf::from_slice(&rt, &task_w);
        let d_x = DevBuf::alloc_f32_pattern(&rt, exp_lat, 33);
        let d_h = DevBuf::alloc_f32_pattern(&rt, active_experts * exp_ff, 34);
        let d_y = DevBuf::alloc(&rt, active_experts * exp_lat * 4);

        let mut set_idx = 0usize;
        let us_up = bench_kernel(&rt, 10, 100, || {
            let eids_ptr = d_eids_sets[set_idx % sets].ptr;
            set_idx += 1;
            lib.mxfp4_moe_grouped_gemv(
                rt.compute_stream,
                MxFp4MoeGroupedGemvParams {
                    x: d_x.ptr,
                    expert_table: d_table.ptr,
                    task_expert_ids: eids_ptr,
                    task_token_ids: d_tids.ptr,
                    task_weights: 0,
                    y: d_h.ptr,
                    blob_offset_bytes: 0,
                    num_tasks: active_experts as u32,
                    num_experts: 512,
                    n: exp_ff as u32,
                    k: exp_lat as u32,
                    relu2_clamp: 16.0,
                    zero_missing: true,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        report(
            &format!("mxfp4_moe_grouped_gemv up 10E {tag}"),
            us_up,
            (active_experts * up_bytes + exp_lat * 4 + active_experts * exp_ff * 4) as u64,
            2u64 * (active_experts as u64) * (exp_ff as u64) * (exp_lat as u64),
        );

        let mut set_idx_d = 0usize;
        let us_down = bench_kernel(&rt, 10, 100, || {
            let eids_ptr = d_eids_sets[set_idx_d % sets].ptr;
            set_idx_d += 1;
            lib.mxfp4_moe_grouped_gemv(
                rt.compute_stream,
                MxFp4MoeGroupedGemvParams {
                    x: d_h.ptr,
                    expert_table: d_table.ptr,
                    task_expert_ids: eids_ptr,
                    task_token_ids: 0,
                    task_weights: d_tw.ptr,
                    y: d_y.ptr,
                    blob_offset_bytes: up_bytes as u64,
                    num_tasks: active_experts as u32,
                    num_experts: 512,
                    n: exp_lat as u32,
                    k: exp_ff as u32,
                    relu2_clamp: 0.0,
                    zero_missing: true,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        report(
            &format!("mxfp4_moe_grouped_gemv down 10E {tag}"),
            us_down,
            (active_experts * down_bytes
                + active_experts * exp_ff * 4
                + active_experts * exp_lat * 4) as u64,
            2u64 * (active_experts as u64) * (exp_lat as u64) * (exp_ff as u64),
        );

        let d_qx = DevBuf::alloc(&rt, (exp_lat / 32) * MXFP4_QUANT3_BLOCK_BYTES);
        let d_qh = DevBuf::alloc(
            &rt,
            active_experts * (exp_ff / 32) * MXFP4_QUANT3_BLOCK_BYTES,
        );
        let mut set_idx_pq = 0usize;
        let us_up_pq = bench_kernel(&rt, 10, 100, || {
            let eids_ptr = d_eids_sets[set_idx_pq % sets].ptr;
            set_idx_pq += 1;
            lib.mxfp4_quantize_x_3term(
                rt.compute_stream,
                MxFp4QuantizeXParams {
                    x: d_x.ptr,
                    out_q: d_qx.ptr,
                    rows: 1,
                    k: exp_lat as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
            lib.mxfp4_moe_grouped_gemv_prequant(
                rt.compute_stream,
                MxFp4MoeGroupedGemvPrequantParams {
                    qx: d_qx.ptr,
                    expert_table: d_table.ptr,
                    task_expert_ids: eids_ptr,
                    task_token_ids: d_tids.ptr,
                    task_weights: 0,
                    y: d_h.ptr,
                    blob_offset_bytes: 0,
                    num_tasks: active_experts as u32,
                    num_experts: 512,
                    n: exp_ff as u32,
                    k: exp_lat as u32,
                    relu2_clamp: 16.0,
                    zero_missing: true,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        report(
            &format!("mxfp4_moe_gemv_pq up 10E {tag}"),
            us_up_pq,
            (active_experts * up_bytes + exp_lat * 4 + active_experts * exp_ff * 4) as u64,
            2u64 * (active_experts as u64) * (exp_ff as u64) * (exp_lat as u64),
        );

        let mut set_idx_dpq = 0usize;
        let us_dn_pq = bench_kernel(&rt, 10, 100, || {
            let eids_ptr = d_eids_sets[set_idx_dpq % sets].ptr;
            set_idx_dpq += 1;
            lib.mxfp4_quantize_x_3term(
                rt.compute_stream,
                MxFp4QuantizeXParams {
                    x: d_h.ptr,
                    out_q: d_qh.ptr,
                    rows: active_experts as u32,
                    k: exp_ff as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
            lib.mxfp4_moe_grouped_gemv_prequant(
                rt.compute_stream,
                MxFp4MoeGroupedGemvPrequantParams {
                    qx: d_qh.ptr,
                    expert_table: d_table.ptr,
                    task_expert_ids: eids_ptr,
                    task_token_ids: 0,
                    task_weights: d_tw.ptr,
                    y: d_y.ptr,
                    blob_offset_bytes: up_bytes as u64,
                    num_tasks: active_experts as u32,
                    num_experts: 512,
                    n: exp_lat as u32,
                    k: exp_ff as u32,
                    relu2_clamp: 0.0,
                    zero_missing: true,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        report(
            &format!("mxfp4_moe_gemv_pq dn 10E {tag}"),
            us_dn_pq,
            (active_experts * down_bytes
                + active_experts * exp_ff * 4
                + active_experts * exp_lat * 4) as u64,
            2u64 * (active_experts as u64) * (exp_lat as u64) * (exp_ff as u64),
        );

        for &tokens_per_expert in &[8usize, 32usize, 64usize] {
            let num_groups = 16usize;
            let num_tasks = num_groups * tokens_per_expert;
            let d_exps_p = DevBuf::alloc_u8_fill(&rt, num_groups * blob_bytes, 0x3c);
            let mut p_table = vec![0u64; 512];
            for (i, slot) in p_table.iter_mut().enumerate().take(num_groups) {
                *slot = d_exps_p.ptr + (i * blob_bytes) as u64;
            }
            let d_ptab = DevBuf::from_slice(&rt, &p_table);
            let g_eids: Vec<u32> = (0..num_groups as u32).collect();
            let g_offs: Vec<u32> = (0..=num_groups)
                .map(|g| (g * tokens_per_expert) as u32)
                .collect();
            let sorted_tids: Vec<u32> = (0..num_tasks as u32).collect();
            let p_tids: Vec<u32> = (0..num_tasks as u32).map(|t| t % 256).collect();
            let p_eids: Vec<u32> = (0..num_tasks)
                .map(|t| (t / tokens_per_expert) as u32)
                .collect();
            let p_w = vec![0.1f32; num_tasks];
            let d_geids = DevBuf::from_slice(&rt, &g_eids);
            let d_goffs = DevBuf::from_slice(&rt, &g_offs);
            let d_stids = DevBuf::from_slice(&rt, &sorted_tids);
            let d_ptids = DevBuf::from_slice(&rt, &p_tids);
            let d_peids = DevBuf::from_slice(&rt, &p_eids);
            let d_pw = DevBuf::from_slice(&rt, &p_w);
            let d_xp = DevBuf::alloc_f32_pattern(&rt, 256 * exp_lat, 44);
            let d_hp = DevBuf::alloc_f32_pattern(&rt, num_tasks * exp_ff, 45);
            let d_yp = DevBuf::alloc(&rt, num_tasks * exp_lat * 4);

            let us_pup = bench_kernel(&rt, 5, 40, || {
                lib.mxfp4_moe_prefill_grouped_gemm(
                    rt.compute_stream,
                    MxFp4MoePrefillGroupedGemmParams {
                        x: d_xp.ptr,
                        expert_table: d_ptab.ptr,
                        task_expert_ids: d_peids.ptr,
                        task_token_ids: d_ptids.ptr,
                        task_weights: 0,
                        group_expert_ids: d_geids.ptr,
                        group_offsets: d_goffs.ptr,
                        sorted_task_ids: d_stids.ptr,
                        y: d_hp.ptr,
                        blob_offset_bytes: 0,
                        num_groups: num_groups as u32,
                        max_group_len: tokens_per_expert as u32,
                        num_tasks: num_tasks as u32,
                        num_experts: 512,
                        n: exp_ff as u32,
                        k: exp_lat as u32,
                        relu2_clamp: 16.0,
                        zero_missing: true,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            report(
                &format!("mxfp4_prefill_gemm up 16GxM{tokens_per_expert} {tag}"),
                us_pup,
                (num_groups * up_bytes + num_tasks * (exp_lat + exp_ff) * 4) as u64,
                2u64 * (num_tasks as u64) * (exp_ff as u64) * (exp_lat as u64),
            );

            let us_pdown = bench_kernel(&rt, 5, 40, || {
                lib.mxfp4_moe_prefill_grouped_gemm(
                    rt.compute_stream,
                    MxFp4MoePrefillGroupedGemmParams {
                        x: d_hp.ptr,
                        expert_table: d_ptab.ptr,
                        task_expert_ids: d_peids.ptr,
                        task_token_ids: 0,
                        task_weights: d_pw.ptr,
                        group_expert_ids: d_geids.ptr,
                        group_offsets: d_goffs.ptr,
                        sorted_task_ids: d_stids.ptr,
                        y: d_yp.ptr,
                        blob_offset_bytes: up_bytes as u64,
                        num_groups: num_groups as u32,
                        max_group_len: tokens_per_expert as u32,
                        num_tasks: num_tasks as u32,
                        num_experts: 512,
                        n: exp_lat as u32,
                        k: exp_ff as u32,
                        relu2_clamp: 0.0,
                        zero_missing: true,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            report(
                &format!("mxfp4_prefill_gemm dn 16GxM{tokens_per_expert} {tag}"),
                us_pdown,
                (num_groups * down_bytes + num_tasks * (exp_ff + exp_lat) * 4) as u64,
                2u64 * (num_tasks as u64) * (exp_lat as u64) * (exp_ff as u64),
            );

            let d_qxp = DevBuf::alloc(&rt, 256 * (exp_lat / 32) * MXFP4_QUANT3_BLOCK_BYTES);
            let d_qhp = DevBuf::alloc(&rt, num_tasks * (exp_ff / 32) * MXFP4_QUANT3_BLOCK_BYTES);
            let us_pup_pq = bench_kernel(&rt, 5, 40, || {
                lib.mxfp4_quantize_x_3term(
                    rt.compute_stream,
                    MxFp4QuantizeXParams {
                        x: d_xp.ptr,
                        out_q: d_qxp.ptr,
                        rows: 256,
                        k: exp_lat as u32,
                        enable_pdl: false,
                    },
                )
                .unwrap();
                lib.mxfp4_moe_prefill_grouped_gemm_prequant(
                    rt.compute_stream,
                    MxFp4MoePrefillGroupedGemmPrequantParams {
                        qx: d_qxp.ptr,
                        expert_table: d_ptab.ptr,
                        task_expert_ids: d_peids.ptr,
                        task_token_ids: d_ptids.ptr,
                        task_weights: 0,
                        group_expert_ids: d_geids.ptr,
                        group_offsets: d_goffs.ptr,
                        sorted_task_ids: d_stids.ptr,
                        y: d_hp.ptr,
                        blob_offset_bytes: 0,
                        num_groups: num_groups as u32,
                        max_group_len: tokens_per_expert as u32,
                        num_tasks: num_tasks as u32,
                        num_experts: 512,
                        n: exp_ff as u32,
                        k: exp_lat as u32,
                        relu2_clamp: 16.0,
                        zero_missing: true,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            report(
                &format!("mxfp4_prefill_pq up 16GxM{tokens_per_expert} {tag}"),
                us_pup_pq,
                (num_groups * up_bytes + num_tasks * (exp_lat + exp_ff) * 4) as u64,
                2u64 * (num_tasks as u64) * (exp_ff as u64) * (exp_lat as u64),
            );

            let us_pdn_pq = bench_kernel(&rt, 5, 40, || {
                lib.mxfp4_quantize_x_3term(
                    rt.compute_stream,
                    MxFp4QuantizeXParams {
                        x: d_hp.ptr,
                        out_q: d_qhp.ptr,
                        rows: num_tasks as u32,
                        k: exp_ff as u32,
                        enable_pdl: false,
                    },
                )
                .unwrap();
                lib.mxfp4_moe_prefill_grouped_gemm_prequant(
                    rt.compute_stream,
                    MxFp4MoePrefillGroupedGemmPrequantParams {
                        qx: d_qhp.ptr,
                        expert_table: d_ptab.ptr,
                        task_expert_ids: d_peids.ptr,
                        task_token_ids: 0,
                        task_weights: d_pw.ptr,
                        group_expert_ids: d_geids.ptr,
                        group_offsets: d_goffs.ptr,
                        sorted_task_ids: d_stids.ptr,
                        y: d_yp.ptr,
                        blob_offset_bytes: up_bytes as u64,
                        num_groups: num_groups as u32,
                        max_group_len: tokens_per_expert as u32,
                        num_tasks: num_tasks as u32,
                        num_experts: 512,
                        n: exp_lat as u32,
                        k: exp_ff as u32,
                        relu2_clamp: 0.0,
                        zero_missing: true,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            report(
                &format!("mxfp4_prefill_pq dn 16GxM{tokens_per_expert} {tag}"),
                us_pdn_pq,
                (num_groups * down_bytes + num_tasks * (exp_ff + exp_lat) * 4) as u64,
                2u64 * (num_tasks as u64) * (exp_lat as u64) * (exp_ff as u64),
            );
        }
    }

    {
        let n_heads = 24usize;
        let qk_dim = 128usize;
        let v_dim = 64usize;
        let hh = 3usize;
        let conv_cols = n_heads * qk_dim + n_heads * hh * qk_dim + n_heads * hh * v_dim;
        let ab_stride = n_heads * (1 + hh);
        let d_alog = DevBuf::alloc_f32_pattern(&rt, n_heads, 60);
        let d_dt = DevBuf::alloc_f32_pattern(&rt, n_heads, 61);
        let d_s = DevBuf::alloc_f32_pattern(&rt, n_heads * v_dim * qk_dim, 62);

        for &t_len in &[1usize, 4usize] {
            let d_cy = DevBuf::alloc_f32_pattern(&rt, t_len * conv_cols, 63);
            let d_ab = DevBuf::alloc_f32_pattern(&rt, t_len * ab_stride, 64);
            let d_o = DevBuf::alloc(&rt, t_len * n_heads * v_dim * 4);
            let us = bench_kernel(&rt, 10, 200, || {
                lib.gdp_scan(
                    rt.compute_stream,
                    GdpScanParams {
                        conv_y: d_cy.ptr,
                        ab: d_ab.ptr,
                        a_log: d_alog.ptr,
                        dt_bias: d_dt.ptr,
                        s_state: d_s.ptr,
                        s_state_ptrs: 0,
                        out: d_o.ptr,
                        batch: 1,
                        tokens_per_seq: t_len as u32,
                        n_heads: n_heads as u32,
                        qk_dim: qk_dim as u32,
                        v_dim: v_dim as u32,
                        num_householder: hh as u32,
                        conv_cols: conv_cols as u32,
                        ab_stride: ab_stride as u32,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            let state_rw = 2 * n_heads * v_dim * qk_dim * 4;
            report(
                &format!("gdp_scan T={t_len} 24H 128x64"),
                us,
                (state_rw + t_len * conv_cols * 4) as u64,
                0,
            );
        }

        for &t_len in &[16usize, 256usize] {
            let n_chunks = t_len.div_ceil(16);
            let d_proj = DevBuf::alloc_f32_pattern(&rt, t_len * (conv_cols + n_heads * v_dim), 65);
            let d_cw = DevBuf::alloc_f32_pattern(&rt, conv_cols * 4, 66);
            let d_cs = DevBuf::alloc_f32_pattern(&rt, 3 * conv_cols, 67);
            let d_cy = DevBuf::alloc_f32_pattern(&rt, t_len * conv_cols, 68);
            let d_ab = DevBuf::alloc_f32_pattern(&rt, t_len * ab_stride, 69);
            let d_qn = DevBuf::alloc(&rt, n_heads * t_len * qk_dim * 4);
            let d_kn = DevBuf::alloc(&rt, n_heads * t_len * 3 * qk_dim * 4);
            let d_vn = DevBuf::alloc(&rt, n_heads * t_len * 3 * v_dim * 4);
            let d_dec = DevBuf::alloc(&rt, n_heads * t_len * 4);
            let d_beta = DevBuf::alloc(&rt, n_heads * t_len * 3 * 4);
            let d_gkk = DevBuf::alloc(&rt, n_heads * n_chunks * 48 * 48 * 4);
            let d_gkq = DevBuf::alloc(&rt, n_heads * n_chunks * 48 * 16 * 4);
            let d_o = DevBuf::alloc(&rt, t_len * n_heads * v_dim * 4);

            let us_conv = bench_kernel(&rt, 5, 100, || {
                lib.gdp_conv_prep(
                    rt.compute_stream,
                    GdpConvPrepParams {
                        proj: d_proj.ptr,
                        conv_w: d_cw.ptr,
                        conv_state: d_cs.ptr,
                        conv_state_ptrs: 0,
                        y_out: d_cy.ptr,
                        batch: 1,
                        tokens_per_seq: t_len as u32,
                        conv_cols: conv_cols as u32,
                        proj_stride: (conv_cols + n_heads * v_dim) as u32,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            report(
                &format!("gdp_conv_prep T={t_len}"),
                us_conv,
                (2 * t_len * conv_cols * 4) as u64,
                0,
            );

            let us_gram = bench_kernel(&rt, 5, 100, || {
                lib.gdp_gram(
                    rt.compute_stream,
                    GdpGramParams {
                        conv_y: d_cy.ptr,
                        ab: d_ab.ptr,
                        a_log: d_alog.ptr,
                        dt_bias: d_dt.ptr,
                        q_normed: d_qn.ptr,
                        k_normed: d_kn.ptr,
                        v_out: d_vn.ptr,
                        decay_out: d_dec.ptr,
                        beta_out: d_beta.ptr,
                        gram_kk: d_gkk.ptr,
                        gram_kq: d_gkq.ptr,
                        batch: 1,
                        tokens_per_seq: t_len as u32,
                        n_heads: n_heads as u32,
                        qk_dim: qk_dim as u32,
                        v_dim: v_dim as u32,
                        conv_cols: conv_cols as u32,
                        ab_stride: ab_stride as u32,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            report(
                &format!("gdp_gram T={t_len}"),
                us_gram,
                (t_len * conv_cols * 4 * 2) as u64,
                0,
            );

            let us_prompt = bench_kernel(&rt, 5, 60, || {
                lib.gdp_scan_prompt(
                    rt.compute_stream,
                    GdpScanPromptParams {
                        q_normed: d_qn.ptr,
                        k_normed: d_kn.ptr,
                        v_in: d_vn.ptr,
                        decay_in: d_dec.ptr,
                        beta_in: d_beta.ptr,
                        gram_kk: d_gkk.ptr,
                        gram_kq: d_gkq.ptr,
                        s_state: d_s.ptr,
                        s_state_ptrs: 0,
                        out: d_o.ptr,
                        batch: 1,
                        tokens_per_seq: t_len as u32,
                        n_heads: n_heads as u32,
                        qk_dim: qk_dim as u32,
                        v_dim: v_dim as u32,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            report(
                &format!("gdp_scan_prompt T={t_len}"),
                us_prompt,
                (2 * n_heads * v_dim * qk_dim * 4 + t_len * conv_cols * 4) as u64,
                0,
            );
        }
    }

    {
        let page_bytes = 262_144usize;
        let tokens_per_page = 384usize;
        let kv_off = 0usize;
        let idx_off = 202_752usize;
        let head_dim = 256usize;
        let num_q_heads = 16usize;
        let idx_heads = 4usize;
        let idx_dim = 128usize;
        let kv_len = 32768usize;
        let n_pages = kv_len.div_ceil(tokens_per_page);
        let bt: Vec<u32> = (0..n_pages as u32).collect();
        let d_pages = DevBuf::alloc_u8_fill(&rt, n_pages * page_bytes, 0x3c);
        let d_bt = DevBuf::from_slice(&rt, &bt);
        let d_kv_lens = DevBuf::from_slice(&rt, &[kv_len as u32]);
        let d_qpos = DevBuf::from_slice(&rt, &[(kv_len - 1) as u32]);
        let d_qf = DevBuf::alloc_f32_pattern(&rt, 16 * idx_heads * idx_dim, 55);
        let d_qw = DevBuf::alloc_f32_pattern(&rt, 16 * idx_heads, 56);
        let d_scores = DevBuf::alloc_f32_pattern(&rt, 16 * kv_len, 57);

        let us_idx_sc = bench_kernel(&rt, 5, 80, || {
            lib.sdsa_idx_scores(
                rt.compute_stream,
                SdsaIdxScoresParams {
                    qf: d_qf.ptr,
                    qw: d_qw.ptr,
                    kv_pages: d_pages.ptr,
                    block_tables: d_bt.ptr,
                    kv_lens: d_kv_lens.ptr,
                    q_positions: d_qpos.ptr,
                    seq_ids: 0,
                    scores_out: d_scores.ptr,
                    num_queries: 1,
                    max_kv_len: kv_len as u32,
                    scores_stride: kv_len as u32,
                    idx_heads: idx_heads as u32,
                    idx_dim: idx_dim as u32,
                    page_bytes: page_bytes as u32,
                    tokens_per_page: tokens_per_page as u32,
                    idx_offset_in_page: idx_off as u32,
                    block_table_stride: n_pages as u32,
                    causal: true,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        report(
            "sdsa_idx_scores Q1 KV=32768",
            us_idx_sc,
            (kv_len * (idx_dim + 4) + kv_len * 4) as u64,
            0,
        );

        let d_sel_idx = DevBuf::from_slice(&rt, &(0..2048u32).collect::<Vec<u32>>());
        let d_sel_cnt = DevBuf::from_slice(&rt, &[2048u32]);
        let topk_scratch_bytes = KernelLibrary::sdsa_idx_topk_scratch_bytes(2048);
        let d_topk_scratch = DevBuf::alloc(&rt, topk_scratch_bytes);
        let us_topk = bench_kernel(&rt, 5, 80, || {
            lib.sdsa_idx_topk(
                rt.compute_stream,
                SdsaIdxTopkParams {
                    scores: d_scores.ptr,
                    kv_lens: d_kv_lens.ptr,
                    q_positions: d_qpos.ptr,
                    seq_ids: 0,
                    out_indices: d_sel_idx.ptr,
                    out_counts: d_sel_cnt.ptr,
                    num_queries: 1,
                    scores_stride: kv_len as u32,
                    top_k: 2048,
                    causal: true,
                    enable_pdl: false,
                    scratch: d_topk_scratch.ptr,
                    scratch_bytes: topk_scratch_bytes,
                },
            )
            .unwrap();
        });
        report("sdsa_idx_topk Q1 KV=32768", us_topk, (kv_len * 4) as u64, 0);

        {
            let kv_long = 524_288usize;
            let n_pages_long = kv_long.div_ceil(tokens_per_page);
            let bt_long: Vec<u32> = (0..n_pages_long as u32).collect();
            let d_pages_long = DevBuf::alloc_u8_fill(&rt, n_pages_long * page_bytes, 0x3c);
            let d_bt_long = DevBuf::from_slice(&rt, &bt_long);
            let d_kv_long = DevBuf::from_slice(&rt, &[kv_long as u32]);
            let d_qpos4 = DevBuf::from_slice(
                &rt,
                &[
                    (kv_long - 4) as u32,
                    (kv_long - 3) as u32,
                    (kv_long - 2) as u32,
                    (kv_long - 1) as u32,
                ],
            );
            let d_scores_long = DevBuf::alloc_f32_pattern(&rt, 4 * kv_long, 71);
            let d_sel_idx4 = DevBuf::alloc(&rt, 4 * 2048 * 4);
            let d_sel_cnt4 = DevBuf::alloc(&rt, 4 * 4);
            for &nq in &[1usize, 4usize] {
                let us_sc = bench_kernel(&rt, 5, 40, || {
                    lib.sdsa_idx_scores(
                        rt.compute_stream,
                        SdsaIdxScoresParams {
                            qf: d_qf.ptr,
                            qw: d_qw.ptr,
                            kv_pages: d_pages_long.ptr,
                            block_tables: d_bt_long.ptr,
                            kv_lens: d_kv_long.ptr,
                            q_positions: d_qpos4.ptr,
                            seq_ids: 0,
                            scores_out: d_scores_long.ptr,
                            num_queries: nq as u32,
                            max_kv_len: kv_long as u32,
                            scores_stride: kv_long as u32,
                            idx_heads: idx_heads as u32,
                            idx_dim: idx_dim as u32,
                            page_bytes: page_bytes as u32,
                            tokens_per_page: tokens_per_page as u32,
                            idx_offset_in_page: idx_off as u32,
                            block_table_stride: n_pages_long as u32,
                            causal: true,
                            enable_pdl: false,
                        },
                    )
                    .unwrap();
                });
                report(
                    &format!("sdsa_idx_scores Q{nq} KV=524288"),
                    us_sc,
                    (kv_long * (idx_dim + 4) + nq * kv_long * 4) as u64,
                    0,
                );

                let us_tk_1cta = bench_kernel(&rt, 3, 20, || {
                    lib.sdsa_idx_topk(
                        rt.compute_stream,
                        SdsaIdxTopkParams {
                            scores: d_scores_long.ptr,
                            kv_lens: d_kv_long.ptr,
                            q_positions: d_qpos4.ptr,
                            seq_ids: 0,
                            out_indices: d_sel_idx4.ptr,
                            out_counts: d_sel_cnt4.ptr,
                            num_queries: nq as u32,
                            scores_stride: kv_long as u32,
                            top_k: 2048,
                            causal: true,
                            enable_pdl: false,
                            scratch: 0,
                            scratch_bytes: 0,
                        },
                    )
                    .unwrap();
                });
                report(
                    &format!("sdsa_idx_topk_1cta Q{nq} KV=524288"),
                    us_tk_1cta,
                    (nq * kv_long * 4) as u64,
                    0,
                );

                let us_tk_split = bench_kernel(&rt, 5, 40, || {
                    lib.sdsa_idx_topk(
                        rt.compute_stream,
                        SdsaIdxTopkParams {
                            scores: d_scores_long.ptr,
                            kv_lens: d_kv_long.ptr,
                            q_positions: d_qpos4.ptr,
                            seq_ids: 0,
                            out_indices: d_sel_idx4.ptr,
                            out_counts: d_sel_cnt4.ptr,
                            num_queries: nq as u32,
                            scores_stride: kv_long as u32,
                            top_k: 2048,
                            causal: true,
                            enable_pdl: false,
                            scratch: d_topk_scratch.ptr,
                            scratch_bytes: topk_scratch_bytes,
                        },
                    )
                    .unwrap();
                });
                report(
                    &format!("sdsa_idx_topk_split Q{nq} KV=524288"),
                    us_tk_split,
                    (nq * kv_long * 4) as u64,
                    0,
                );
            }
        }

        let d_q = DevBuf::alloc_f32_pattern(&rt, 16 * num_q_heads * head_dim, 58);
        let d_ao = DevBuf::alloc(&rt, 16 * num_q_heads * head_dim * 4);
        for &nq in &[1usize, 16usize] {
            let sel_n: Vec<u32> = (0..(nq * 2048)).map(|i| (i % 2048) as u32).collect();
            let cnt_n = vec![2048u32; nq];
            let d_seln = DevBuf::from_slice(&rt, &sel_n);
            let d_cntn = DevBuf::from_slice(&rt, &cnt_n);
            let us_att = bench_kernel(&rt, 5, 100, || {
                lib.sdsa_attend(
                    rt.compute_stream,
                    SdsaAttendParams {
                        q: d_q.ptr,
                        kv_pages: d_pages.ptr,
                        block_tables: d_bt.ptr,
                        sel_indices: d_seln.ptr,
                        sel_counts: d_cntn.ptr,
                        seq_ids: 0,
                        out: d_ao.ptr,
                        num_queries: nq as u32,
                        q_stride: (num_q_heads * head_dim) as u32,
                        top_k_stride: 2048,
                        num_q_heads: num_q_heads as u32,
                        head_dim: head_dim as u32,
                        page_bytes: page_bytes as u32,
                        tokens_per_page: tokens_per_page as u32,
                        kv_offset_in_page: kv_off as u32,
                        block_table_stride: n_pages as u32,
                        scale: 1.0 / 16.0,
                        is_bf16_kv: false,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            let kv_bytes_per_tok = head_dim * 2 + 16;
            report(
                &format!("sdsa_attend FP8 Q{nq} top_k=2048 16H"),
                us_att,
                (nq * 2048 * kv_bytes_per_tok + nq * num_q_heads * head_dim * 8) as u64,
                0,
            );
        }
    }

    for &(rows, hidden) in &[
        (1usize, 4096usize),
        (16usize, 4096usize),
        (1usize, 3072usize),
    ] {
        let d_st = DevBuf::alloc_f32_pattern(&rt, rows * 3 * hidden, 70);
        let d_u1 = DevBuf::alloc_f32_pattern(&rt, rows * hidden, 71);
        let d_u2 = DevBuf::alloc_f32_pattern(&rt, rows * hidden, 72);
        let d_l = DevBuf::alloc_f32_pattern(&rt, 4, 73);
        let d_n1 = DevBuf::alloc_f32_pattern(&rt, hidden, 74);
        let d_o1 = DevBuf::alloc(&rt, rows * hidden * 4);
        let d_n2 = DevBuf::alloc_f32_pattern(&rt, hidden, 75);
        let d_o2 = DevBuf::alloc(&rt, rows * hidden * 4);
        let us = bench_kernel(&rt, 10, 200, || {
            lib.wide_residual_step(
                rt.compute_stream,
                WideResidualStepParams {
                    streams: d_st.ptr,
                    update: d_u1.ptr,
                    update2: d_u2.ptr,
                    write_logits: d_l.ptr,
                    retain_logits: d_l.ptr,
                    read1_logits: d_l.ptr,
                    norm1: d_n1.ptr,
                    out1: d_o1.ptr,
                    read2_logits: d_l.ptr,
                    norm2: d_n2.ptr,
                    out2: d_o2.ptr,
                    rows: rows as u32,
                    hidden_size: hidden as u32,
                    max_forget: 0.1,
                    eps: 1e-5,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        let bytes = (rows * (3 * 2 + 2 + 2) * hidden * 4 + 2 * hidden * 4) as u64;
        report(
            &format!("wide_residual_step R={rows} H={hidden}"),
            us,
            bytes,
            0,
        );
    }
}

#[test]
#[ignore]
fn bench_prefill_8k_shapes() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    assert!(rt.info.is_sm120(), "SM120 GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();

    println!(
        "8K Prefill Shapes on {} (SM {}.{}, {} SMs)",
        rt.info.name, rt.info.cc_major, rt.info.cc_minor, rt.info.sm_count
    );
    for (name, regs, local, smem) in lib.kernel_resource_stats() {
        println!("  {name:<38} regs={regs:3} local={local:5}B smem={smem:6}B");
    }
    println!("{}", "-".repeat(82));

    let d_scratch = DevBuf::alloc(&rt, 96 << 20);
    let mxfp8_cases: &[(&str, usize, usize, usize)] = &[
        ("mxfp8 M256 4096x4096", 256, 4096, 4096),
        ("mxfp8 M256 18432x3072", 256, 18432, 3072),
        ("mxfp8 M1024 4096x4096", 1024, 4096, 4096),
        ("mxfp8 M2048 4096x4096", 2048, 4096, 4096),
        ("mxfp8 M2048 18432x3072", 2048, 18432, 3072),
        ("mxfp8 M2048 3072x4096", 2048, 3072, 4096),
        ("mxfp8 M2048 4608x3072", 2048, 4608, 3072),
    ];
    for &(label, m, n, k) in mxfp8_cases {
        let w_bytes = n * (k / 128) * 132;
        let d_x = DevBuf::alloc_f32_pattern(&rt, m * k, 101);
        let d_w = DevBuf::alloc_u8_fill(&rt, w_bytes, 0x3c);
        let d_y = DevBuf::alloc(&rt, m * n * 4);
        let iters = if m >= 1024 { 20 } else { 40 };
        let us = bench_kernel(&rt, 3, iters, || {
            lib.mxfp8_prefill_gemm(
                rt.compute_stream,
                MxFp8PrefillGemmParams {
                    x: d_x.ptr,
                    x_dtype: DType::F32,
                    w: d_w.ptr,
                    y: d_y.ptr,
                    y_dtype: DType::F32,
                    scratch: d_scratch.ptr,
                    scratch_bytes: 96 << 20,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    tile_n: 4096,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        let bytes = (w_bytes + m * k * 4 + m * n * 4) as u64;
        let flops = 2u64 * (m as u64) * (n as u64) * (k as u64);
        report(label, us, bytes, flops);

        let d_qx = DevBuf::alloc(&rt, m * (k / 32) * MXFP8_QUANT2_BLOCK_BYTES);
        let us_q = bench_kernel(&rt, 3, iters, || {
            lib.mxfp8_quantize_x_2term(
                rt.compute_stream,
                MxFp8QuantizeXParams {
                    x: d_x.ptr,
                    x_dtype: DType::F32,
                    out_q: d_qx.ptr,
                    rows: m as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        let us_pq = bench_kernel(&rt, 3, iters, || {
            lib.mxfp8_prefill_gemm_prequant(
                rt.compute_stream,
                MxFp8PrefillGemmPrequantParams {
                    qx: d_qx.ptr,
                    w: d_w.ptr,
                    y: d_y.ptr,
                    y_dtype: DType::F32,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        report(&format!("{label} [quant_x]"), us_q, (m * k * 4) as u64, 0);
        report(&format!("{label} [pq_only]"), us_pq, bytes, flops);
    }

    println!("{}", "-".repeat(82));
    let exp_lat = 768usize;
    let exp_ff = 4096usize;
    let up_bytes = exp_ff * (exp_lat / 32) * 17;
    let down_bytes = exp_lat * (exp_ff / 32) * 17;
    let blob_bytes = up_bytes + down_bytes;
    for &(num_groups, tokens_per_expert) in &[(16usize, 32usize), (16, 64), (128, 64)] {
        let num_tasks = num_groups * tokens_per_expert;
        let m_toks = 2048usize;
        let d_exps = DevBuf::alloc_u8_fill(&rt, num_groups * blob_bytes, 0x3c);
        let mut table = vec![0u64; 512];
        for (i, slot) in table.iter_mut().enumerate().take(num_groups) {
            *slot = d_exps.ptr + (i * blob_bytes) as u64;
        }
        let d_tab = DevBuf::from_slice(&rt, &table);
        let g_eids: Vec<u32> = (0..num_groups as u32).collect();
        let g_offs: Vec<u32> = (0..=num_groups)
            .map(|g| (g * tokens_per_expert) as u32)
            .collect();
        let sorted_tids: Vec<u32> = (0..num_tasks as u32).collect();
        let p_tids: Vec<u32> = (0..num_tasks as u32).map(|t| t % (m_toks as u32)).collect();
        let p_eids: Vec<u32> = (0..num_tasks)
            .map(|t| (t / tokens_per_expert) as u32)
            .collect();
        let p_w = vec![0.1f32; num_tasks];
        let d_geids = DevBuf::from_slice(&rt, &g_eids);
        let d_goffs = DevBuf::from_slice(&rt, &g_offs);
        let d_stids = DevBuf::from_slice(&rt, &sorted_tids);
        let d_ptids = DevBuf::from_slice(&rt, &p_tids);
        let d_peids = DevBuf::from_slice(&rt, &p_eids);
        let d_pw = DevBuf::from_slice(&rt, &p_w);
        let d_x = DevBuf::alloc_f32_pattern(&rt, m_toks * exp_lat, 201);
        let d_h = DevBuf::alloc_f32_pattern(&rt, num_tasks * exp_ff, 202);
        let d_y = DevBuf::alloc(&rt, num_tasks * exp_lat * 4);
        let d_qx = DevBuf::alloc(&rt, m_toks * (exp_lat / 32) * MXFP4_QUANT3_BLOCK_BYTES);
        let d_qh = DevBuf::alloc(&rt, num_tasks * (exp_ff / 32) * MXFP4_QUANT3_BLOCK_BYTES);
        lib.mxfp4_quantize_x_3term(
            rt.compute_stream,
            MxFp4QuantizeXParams {
                x: d_x.ptr,
                out_q: d_qx.ptr,
                rows: m_toks as u32,
                k: exp_lat as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        lib.mxfp4_quantize_x_3term(
            rt.compute_stream,
            MxFp4QuantizeXParams {
                x: d_h.ptr,
                out_q: d_qh.ptr,
                rows: num_tasks as u32,
                k: exp_ff as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let iters = if num_groups >= 128 { 15 } else { 30 };
        let us_up = bench_kernel(&rt, 3, iters, || {
            lib.mxfp4_moe_prefill_grouped_gemm_prequant(
                rt.compute_stream,
                MxFp4MoePrefillGroupedGemmPrequantParams {
                    qx: d_qx.ptr,
                    expert_table: d_tab.ptr,
                    task_expert_ids: d_peids.ptr,
                    task_token_ids: d_ptids.ptr,
                    task_weights: 0,
                    group_expert_ids: d_geids.ptr,
                    group_offsets: d_goffs.ptr,
                    sorted_task_ids: d_stids.ptr,
                    y: d_h.ptr,
                    blob_offset_bytes: 0,
                    num_groups: num_groups as u32,
                    max_group_len: tokens_per_expert as u32,
                    num_tasks: num_tasks as u32,
                    num_experts: 512,
                    n: exp_ff as u32,
                    k: exp_lat as u32,
                    relu2_clamp: 16.0,
                    zero_missing: true,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        let us_dn = bench_kernel(&rt, 3, iters, || {
            lib.mxfp4_moe_prefill_grouped_gemm_prequant(
                rt.compute_stream,
                MxFp4MoePrefillGroupedGemmPrequantParams {
                    qx: d_qh.ptr,
                    expert_table: d_tab.ptr,
                    task_expert_ids: d_peids.ptr,
                    task_token_ids: 0,
                    task_weights: d_pw.ptr,
                    group_expert_ids: d_geids.ptr,
                    group_offsets: d_goffs.ptr,
                    sorted_task_ids: d_stids.ptr,
                    y: d_y.ptr,
                    blob_offset_bytes: up_bytes as u64,
                    num_groups: num_groups as u32,
                    max_group_len: tokens_per_expert as u32,
                    num_tasks: num_tasks as u32,
                    num_experts: 512,
                    n: exp_lat as u32,
                    k: exp_ff as u32,
                    relu2_clamp: 0.0,
                    zero_missing: true,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        let us_qh = bench_kernel(&rt, 3, iters, || {
            lib.mxfp4_quantize_x_3term(
                rt.compute_stream,
                MxFp4QuantizeXParams {
                    x: d_h.ptr,
                    out_q: d_qh.ptr,
                    rows: num_tasks as u32,
                    k: exp_ff as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        report(
            &format!("moe_pq_only up {num_groups}GxM{tokens_per_expert}"),
            us_up,
            (num_groups * up_bytes + num_tasks * (exp_lat + exp_ff) * 4) as u64,
            2u64 * (num_tasks as u64) * (exp_ff as u64) * (exp_lat as u64),
        );
        report(
            &format!("moe_pq_only dn {num_groups}GxM{tokens_per_expert}"),
            us_dn,
            (num_groups * down_bytes + num_tasks * (exp_ff + exp_lat) * 4) as u64,
            2u64 * (num_tasks as u64) * (exp_lat as u64) * (exp_ff as u64),
        );
        report(
            &format!("moe_quant_h {num_groups}GxM{tokens_per_expert}"),
            us_qh,
            (num_tasks * exp_ff * 4) as u64,
            0,
        );
    }

    println!("{}", "-".repeat(82));
    {
        let n_heads = 24usize;
        let qk_dim = 128usize;
        let v_dim = 64usize;
        let hh = 3usize;
        let conv_cols = n_heads * qk_dim + n_heads * hh * qk_dim + n_heads * hh * v_dim;
        let ab_stride = n_heads * (1 + hh);
        let d_alog = DevBuf::alloc_f32_pattern(&rt, n_heads, 60);
        let d_dt = DevBuf::alloc_f32_pattern(&rt, n_heads, 61);
        let d_s = DevBuf::alloc_f32_pattern(&rt, n_heads * v_dim * qk_dim, 62);
        for &t_len in &[256usize, 2048usize] {
            let n_chunks = t_len.div_ceil(16);
            let d_cy = DevBuf::alloc_f32_pattern(&rt, t_len * conv_cols, 68);
            let d_ab = DevBuf::alloc_f32_pattern(&rt, t_len * ab_stride, 69);
            let d_qn = DevBuf::alloc(&rt, n_heads * t_len * qk_dim * 4);
            let d_kn = DevBuf::alloc(&rt, n_heads * t_len * 3 * qk_dim * 4);
            let d_vn = DevBuf::alloc(&rt, n_heads * t_len * 3 * v_dim * 4);
            let d_dec = DevBuf::alloc(&rt, n_heads * t_len * 4);
            let d_beta = DevBuf::alloc(&rt, n_heads * t_len * 3 * 4);
            let d_gkk = DevBuf::alloc(&rt, n_heads * n_chunks * 48 * 48 * 4);
            let d_gkq = DevBuf::alloc(&rt, n_heads * n_chunks * 48 * 16 * 4);
            let d_o = DevBuf::alloc(&rt, t_len * n_heads * v_dim * 4);
            let iters = if t_len >= 2048 { 15 } else { 40 };
            let us_gram = bench_kernel(&rt, 3, iters, || {
                lib.gdp_gram(
                    rt.compute_stream,
                    GdpGramParams {
                        conv_y: d_cy.ptr,
                        ab: d_ab.ptr,
                        a_log: d_alog.ptr,
                        dt_bias: d_dt.ptr,
                        q_normed: d_qn.ptr,
                        k_normed: d_kn.ptr,
                        v_out: d_vn.ptr,
                        decay_out: d_dec.ptr,
                        beta_out: d_beta.ptr,
                        gram_kk: d_gkk.ptr,
                        gram_kq: d_gkq.ptr,
                        batch: 1,
                        tokens_per_seq: t_len as u32,
                        n_heads: n_heads as u32,
                        qk_dim: qk_dim as u32,
                        v_dim: v_dim as u32,
                        conv_cols: conv_cols as u32,
                        ab_stride: ab_stride as u32,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            let us_scan = bench_kernel(&rt, 3, iters, || {
                lib.gdp_scan_prompt(
                    rt.compute_stream,
                    GdpScanPromptParams {
                        q_normed: d_qn.ptr,
                        k_normed: d_kn.ptr,
                        v_in: d_vn.ptr,
                        decay_in: d_dec.ptr,
                        beta_in: d_beta.ptr,
                        gram_kk: d_gkk.ptr,
                        gram_kq: d_gkq.ptr,
                        s_state: d_s.ptr,
                        s_state_ptrs: 0,
                        out: d_o.ptr,
                        batch: 1,
                        tokens_per_seq: t_len as u32,
                        n_heads: n_heads as u32,
                        qk_dim: qk_dim as u32,
                        v_dim: v_dim as u32,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            report(
                &format!("gdp_gram T={t_len}"),
                us_gram,
                (t_len * conv_cols * 8) as u64,
                0,
            );
            report(
                &format!("gdp_scan_prompt T={t_len}"),
                us_scan,
                (2 * n_heads * v_dim * qk_dim * 4 + t_len * conv_cols * 4) as u64,
                0,
            );
        }
    }

    println!("{}", "-".repeat(82));
    {
        let page_bytes = 262_144usize;
        let tokens_per_page = 384usize;
        let kv_off = 0usize;
        let idx_off = 202_752usize;
        let head_dim = 256usize;
        let num_q_heads = 16usize;
        let idx_heads = 4usize;
        let idx_dim = 128usize;
        let kv_len = 8192usize;
        let n_pages = kv_len.div_ceil(tokens_per_page);
        let bt: Vec<u32> = (0..n_pages as u32).collect();
        let d_pages = DevBuf::alloc_u8_fill(&rt, n_pages * page_bytes, 0x3c);
        let d_bt = DevBuf::from_slice(&rt, &bt);
        let d_kv_lens = DevBuf::from_slice(&rt, &[kv_len as u32]);
        for &nq in &[256usize, 512usize] {
            let q_pos: Vec<u32> = (0..nq as u32).map(|i| (kv_len - nq) as u32 + i).collect();
            let d_qpos = DevBuf::from_slice(&rt, &q_pos);
            let d_qf = DevBuf::alloc_f32_pattern(&rt, nq * idx_heads * idx_dim, 55);
            let d_qw = DevBuf::alloc_f32_pattern(&rt, nq * idx_heads, 56);
            let d_scores = DevBuf::alloc(&rt, nq * kv_len * 4);
            let us_sc = bench_kernel(&rt, 3, 25, || {
                lib.sdsa_idx_scores(
                    rt.compute_stream,
                    SdsaIdxScoresParams {
                        qf: d_qf.ptr,
                        qw: d_qw.ptr,
                        kv_pages: d_pages.ptr,
                        block_tables: d_bt.ptr,
                        kv_lens: d_kv_lens.ptr,
                        q_positions: d_qpos.ptr,
                        seq_ids: 0,
                        scores_out: d_scores.ptr,
                        num_queries: nq as u32,
                        max_kv_len: kv_len as u32,
                        scores_stride: kv_len as u32,
                        idx_heads: idx_heads as u32,
                        idx_dim: idx_dim as u32,
                        page_bytes: page_bytes as u32,
                        tokens_per_page: tokens_per_page as u32,
                        idx_offset_in_page: idx_off as u32,
                        block_table_stride: n_pages as u32,
                        causal: true,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            let flops_sc =
                2u64 * (nq as u64) * (kv_len as u64) * (idx_heads as u64) * (idx_dim as u64);
            report(
                &format!("sdsa_idx_scores Q{nq} KV={kv_len}"),
                us_sc,
                (kv_len * (idx_dim + 4) + nq * kv_len * 4) as u64,
                flops_sc,
            );
        }

        for &nq in &[16usize, 256usize, 512usize] {
            let d_q = DevBuf::alloc_f32_pattern(&rt, nq * num_q_heads * head_dim, 58);
            let d_ao = DevBuf::alloc(&rt, nq * num_q_heads * head_dim * 4);
            let sel_n: Vec<u32> = (0..(nq * 2048))
                .map(|i| ((i * 3) % kv_len) as u32)
                .collect();
            let cnt_n = vec![2048u32; nq];
            let d_seln = DevBuf::from_slice(&rt, &sel_n);
            let d_cntn = DevBuf::from_slice(&rt, &cnt_n);
            let iters = if nq >= 256 { 20 } else { 60 };
            let us_att = bench_kernel(&rt, 3, iters, || {
                lib.sdsa_attend(
                    rt.compute_stream,
                    SdsaAttendParams {
                        q: d_q.ptr,
                        kv_pages: d_pages.ptr,
                        block_tables: d_bt.ptr,
                        sel_indices: d_seln.ptr,
                        sel_counts: d_cntn.ptr,
                        seq_ids: 0,
                        out: d_ao.ptr,
                        num_queries: nq as u32,
                        q_stride: (num_q_heads * head_dim) as u32,
                        top_k_stride: 2048,
                        num_q_heads: num_q_heads as u32,
                        head_dim: head_dim as u32,
                        page_bytes: page_bytes as u32,
                        tokens_per_page: tokens_per_page as u32,
                        kv_offset_in_page: kv_off as u32,
                        block_table_stride: n_pages as u32,
                        scale: 1.0 / 16.0,
                        is_bf16_kv: false,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            let kv_bytes_per_tok = head_dim * 2 + 16;
            let flops_att = 4u64 * (nq as u64) * (num_q_heads as u64) * 2048u64 * (head_dim as u64);
            report(
                &format!("sdsa_attend FP8 Q{nq} top_k=2048 16H"),
                us_att,
                (nq * 2048 * kv_bytes_per_tok + nq * num_q_heads * head_dim * 8) as u64,
                flops_att,
            );
        }
    }
}

#[test]
#[ignore]
fn bench_mxfp8_subset_lm_head_argmax() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    for (name, regs, local, smem) in lib.kernel_resource_stats() {
        if matches!(
            name,
            "embed_gather_dev_bf16"
                | "embed_gather_dev_bf16_to_f32"
                | "embed_gather_dev_f32"
                | "mxfp8_subset_lm_head_block_argmax"
                | "mxfp8_subset_argmax_reduce"
        ) {
            eprintln!("  {name:36} regs={regs:3} local={local:3}B smem={smem:5}B");
            assert_eq!(local, 0);
        }
    }

    let full_vocab = 262_144usize;
    let v_sub = 33_280usize;
    let mut vocab_ids = Vec::with_capacity(v_sub);
    for i in 0..v_sub {
        vocab_ids.push(((i * 7919 + 101) % full_vocab) as u32);
    }
    let d_vocab = DevBuf::from_slice(&rt, &vocab_ids);

    for &k in &[2560usize, 3072usize] {
        let row_bytes = (k / 128) * 132;
        let w_bytes = full_vocab * row_bytes;
        let d_w = DevBuf::alloc(&rt, w_bytes);
        rt.memset_async(d_w.ptr, 0x3cu8, w_bytes, rt.compute_stream)
            .unwrap();
        rt.blocking_sync_compute().unwrap();

        for &m in &[1usize, 2usize] {
            let d_x = DevBuf::alloc_f32_pattern(&rt, m * k, 77);
            let scratch_bytes =
                KernelLibrary::mxfp8_subset_lm_head_argmax_scratch_bytes(m as u32, k as u32);
            let d_scratch = DevBuf::alloc(&rt, scratch_bytes);
            let d_toks = DevBuf::alloc(&rt, m * 4);
            let d_vals = DevBuf::alloc(&rt, m * 4);

            let us_sub = bench_kernel(&rt, 10, 100, || {
                lib.mxfp8_subset_lm_head_argmax(
                    rt.compute_stream,
                    MxFp8SubsetLmHeadArgmaxParams {
                        x: d_x.ptr,
                        w: d_w.ptr,
                        vocab_ids: d_vocab.ptr,
                        out_token_ids: d_toks.ptr,
                        out_values: d_vals.ptr,
                        scratch: d_scratch.ptr,
                        scratch_bytes,
                        m: m as u32,
                        v_sub: v_sub as u32,
                        full_vocab: full_vocab as u32,
                        k: k as u32,
                        enable_pdl: true,
                    },
                )
                .unwrap();
            });
            let bytes_moved = (v_sub * row_bytes + v_sub * 4 + m * k * 4) as u64;
            let flops = 2u64 * (m as u64) * (v_sub as u64) * (k as u64);
            report(
                &format!("subset_lm_head_argmax M{m} Vsub={v_sub} K={k}"),
                us_sub,
                bytes_moved,
                flops,
            );
        }
    }
}

#[test]
#[ignore]
fn bench_m04_sm120_roofline() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let nvrtc_gemm = NvrtcGemmBackend::new(&rt, None).unwrap();

    eprintln!("=== Kernel local=0B audit ===");
    for (name, regs, local, smem) in lib.kernel_resource_stats() {
        if local != 0
            || name.starts_with("mx8_")
            || name.starts_with("mxfp4_w4a8")
            || name.starts_with("mx_screen")
            || name.starts_with("mx_vhead")
            || name.starts_with("mx_head_proxy")
        {
            eprintln!("  {name:38} regs={regs:3} local={local:3}B smem={smem:5}B");
        }
        assert_eq!(local, 0, "{name} spilled {local}B");
    }
    for (name, regs, local, smem) in nvrtc_gemm.kernel_resource_stats() {
        eprintln!("  {name:38} regs={regs:3} local={local:3}B smem={smem:5}B");
        assert_eq!(local, 0, "{name} spilled {local}B");
    }

    eprintln!("=== D1: 1-pass SM120 TMA MXFP8 Prefill GEMM ===");
    for &(m, n, k, label) in &[
        (2048usize, 4096usize, 4096usize, "4096x4096 M2048"),
        (8192usize, 4096usize, 4096usize, "4096x4096 M8192"),
        (2048usize, 18432usize, 3072usize, "18432x3072 M2048"),
        (8192usize, 18432usize, 3072usize, "18432x3072 M8192"),
        (2048usize, 4608usize, 3072usize, "4608x3072 M2048"),
        (8192usize, 4608usize, 3072usize, "4608x3072 M8192"),
    ] {
        let w_bytes = n * (k / 128) * 132;
        let d_w = DevBuf::alloc_u8_fill(&rt, w_bytes, 0x3c);
        let d_x = DevBuf::alloc_f32_pattern(&rt, m * k, 11);
        let d_y = DevBuf::alloc(&rt, m * n * 4);
        let sc_bytes = mxfp8_planes_bytes(m as u32, k as u32);
        let sc_off = mxfp8_planes_scale_offset(m as u32, k as u32);
        let d_pl = DevBuf::alloc(&rt, sc_bytes);

        let us_e2e = bench_kernel(&rt, 5, 25, || {
            lib.mxfp8_prefill_gemm_native(
                rt.compute_stream,
                MxFp8PrefillGemmParams {
                    x: d_x.ptr,
                    x_dtype: DType::F32,
                    w: d_w.ptr,
                    y: d_y.ptr,
                    y_dtype: DType::F32,
                    scratch: d_pl.ptr,
                    scratch_bytes: sc_bytes,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    tile_n: 4096,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        let flops = 2u64 * (m as u64) * (n as u64) * (k as u64);
        report(
            &format!("D1 e2e {label}"),
            us_e2e,
            (w_bytes + m * k * 4 + m * n * 4) as u64,
            flops,
        );

        let us_gemm = bench_kernel(&rt, 5, 25, || {
            lib.mxfp8_dense_planes(
                rt.compute_stream,
                MxFp8DensePlanesParams {
                    a_codes: d_pl.ptr,
                    a_scales: d_pl.ptr + sc_off as u64,
                    w: d_w.ptr,
                    y: d_y.ptr,
                    y_dtype: DType::F32,
                    ld_y: n as u64,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        report(
            &format!("D1 gemm-f32 {label}"),
            us_gemm,
            (w_bytes + sc_bytes + m * n * 4) as u64,
            flops,
        );

        let us_gemm_bf16 = bench_kernel(&rt, 5, 25, || {
            lib.mxfp8_dense_planes(
                rt.compute_stream,
                MxFp8DensePlanesParams {
                    a_codes: d_pl.ptr,
                    a_scales: d_pl.ptr + sc_off as u64,
                    w: d_w.ptr,
                    y: d_y.ptr,
                    y_dtype: DType::Bf16,
                    ld_y: n as u64,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        report(
            &format!("D1 gemm-bf16 {label}"),
            us_gemm_bf16,
            (w_bytes + sc_bytes + m * n * 2) as u64,
            flops,
        );
    }

    for &(m, n, k, label) in &[
        (8192usize, 4096usize, 3072usize, "relu2 4096x3072 M8192"),
        (8192usize, 12288usize, 3072usize, "relu2 12288x3072 M8192"),
    ] {
        let w_bytes = n * (k / 128) * 132;
        let d_w = DevBuf::alloc_u8_fill(&rt, w_bytes, 0x3c);
        let sc_in = mxfp8_planes_bytes(m as u32, k as u32);
        let sc_in_off = mxfp8_planes_scale_offset(m as u32, k as u32);
        let d_in = DevBuf::alloc_u8_fill(&rt, sc_in, 0x3c);
        let sc_out = mxfp8_planes_bytes(m as u32, n as u32);
        let sc_out_off = mxfp8_planes_scale_offset(m as u32, n as u32);
        let d_out = DevBuf::alloc(&rt, sc_out);
        let us = bench_kernel(&rt, 5, 25, || {
            lib.mxfp8_dense_planes_relu2(
                rt.compute_stream,
                MxFp8DenseRelu2Params {
                    a_codes: d_in.ptr,
                    a_scales: d_in.ptr + sc_in_off as u64,
                    w: d_w.ptr,
                    out_codes: d_out.ptr,
                    out_scales: d_out.ptr + sc_out_off as u64,
                    relu2_cap: 16.0,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        let flops = 2u64 * (m as u64) * (n as u64) * (k as u64);
        report(
            &format!("D1 {label}"),
            us,
            (w_bytes + sc_in + sc_out) as u64,
            flops,
        );
    }

    eprintln!("=== D2: SM120 W4A8 MXFP4 MoE Grouped GEMM ===");
    for &(n_groups, m_per_g, label) in &[
        (16usize, 64usize, "16GxM64"),
        (128usize, 64usize, "128GxM64"),
        (128usize, 160usize, "128GxM160"),
        (128usize, 192usize, "128GxM192"),
    ] {
        let total_tasks = n_groups * m_per_g;
        let (k_up, n_up) = (768usize, 4096usize);
        let (k_dn, n_dn) = (4096usize, 768usize);
        let up_blob_bytes = n_up * (k_up / 32) * 17;
        let dn_blob_bytes = n_dn * (k_dn / 32) * 17;
        let d_up_pool = DevBuf::alloc_u8_fill(&rt, n_groups * up_blob_bytes, 0x7c);
        let d_dn_pool = DevBuf::alloc_u8_fill(&rt, n_groups * dn_blob_bytes, 0x7c);

        let up_tbl: Vec<u64> = (0..n_groups)
            .map(|g| d_up_pool.ptr + (g * up_blob_bytes) as u64)
            .collect();
        let dn_tbl: Vec<u64> = (0..n_groups)
            .map(|g| d_dn_pool.ptr + (g * dn_blob_bytes) as u64)
            .collect();
        let d_up_tbl = DevBuf::from_slice(&rt, &up_tbl);
        let d_dn_tbl = DevBuf::from_slice(&rt, &dn_tbl);

        let geids: Vec<u32> = (0..n_groups as u32).collect();
        let goffs: Vec<u32> = (0..=n_groups).map(|g| (g * m_per_g) as u32).collect();
        let stids: Vec<u32> = (0..total_tasks as u32).collect();
        let ttids: Vec<u32> = (0..total_tasks).map(|t| (t % 8192) as u32).collect();
        let tw: Vec<f32> = vec![0.25f32; total_tasks];
        let d_geids = DevBuf::from_slice(&rt, &geids);
        let d_goffs = DevBuf::from_slice(&rt, &goffs);
        let d_stids = DevBuf::from_slice(&rt, &stids);
        let d_ttids = DevBuf::from_slice(&rt, &ttids);
        let d_tw = DevBuf::from_slice(&rt, &tw);

        let bt = mxfp4_w4a8_block_tokens(total_tasks as u32, n_groups as u32);
        let d_blk_off = DevBuf::alloc(&rt, (n_groups + 1) * 4);
        lib.mxfp4_w4a8_plan_blocks(
            rt.compute_stream,
            MxFp4W4A8PlanBlocksParams {
                group_offsets: d_goffs.ptr,
                blk_off: d_blk_off.ptr,
                num_groups: n_groups as u32,
                block_tokens: bt,
                enable_pdl: false,
            },
        )
        .unwrap();

        let x_bytes = mxfp8_planes_bytes(8192, k_up as u32);
        let x_sc_off = mxfp8_planes_scale_offset(8192, k_up as u32);
        let d_x_pl = DevBuf::alloc_u8_fill(&rt, x_bytes, 0x3c);
        let h_bytes = mxfp8_planes_bytes(total_tasks as u32, n_up as u32);
        let h_sc_off = mxfp8_planes_scale_offset(total_tasks as u32, n_up as u32);
        let d_h_pl = DevBuf::alloc(&rt, h_bytes);
        let d_y = DevBuf::alloc(&rt, total_tasks * n_dn * 4);

        let flops_up = 2u64 * (total_tasks as u64) * (n_up as u64) * (k_up as u64);
        let us_up = bench_kernel(&rt, 5, 25, || {
            lib.mxfp4_moe_w4a8_gemm(
                rt.compute_stream,
                MxFp4MoeW4A8Params {
                    a_codes: d_x_pl.ptr,
                    a_scales: d_x_pl.ptr + x_sc_off as u64,
                    expert_table: d_up_tbl.ptr,
                    blob_offset_bytes: 0,
                    group_expert_ids: d_geids.ptr,
                    group_offsets: d_goffs.ptr,
                    blk_off: d_blk_off.ptr,
                    sorted_task_ids: d_stids.ptr,
                    task_token_ids: d_ttids.ptr,
                    scatter_tok_ids: 0,
                    task_weights: 0,
                    dst: 0,
                    relu2_codes: d_h_pl.ptr,
                    relu2_scales: d_h_pl.ptr + h_sc_off as u64,
                    ld_dst: n_up as u64,
                    relu2_clamp: 16.0,
                    total_tasks: total_tasks as u32,
                    num_groups: n_groups as u32,
                    num_experts: n_groups as u32,
                    n: n_up as u32,
                    k: k_up as u32,
                    block_tokens: bt,
                    in_sorted_order: false,
                    out_in_sorted_order: true,
                    out_dtype: DType::F32,
                    colmajor_w4: false,
                    zero_missing: true,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        report(
            &format!("D2 up relu2->mx8 {label} bt={bt}"),
            us_up,
            (n_groups * up_blob_bytes + h_bytes) as u64,
            flops_up,
        );

        for &(cm, cm_tag) in &[(false, "rm"), (true, "cm")] {
            let us_dn = bench_kernel(&rt, 5, 25, || {
                lib.mxfp4_moe_w4a8_gemm(
                    rt.compute_stream,
                    MxFp4MoeW4A8Params {
                        a_codes: d_h_pl.ptr,
                        a_scales: d_h_pl.ptr + h_sc_off as u64,
                        expert_table: d_dn_tbl.ptr,
                        blob_offset_bytes: 0,
                        group_expert_ids: d_geids.ptr,
                        group_offsets: d_goffs.ptr,
                        blk_off: d_blk_off.ptr,
                        sorted_task_ids: d_stids.ptr,
                        task_token_ids: 0,
                        scatter_tok_ids: 0,
                        task_weights: d_tw.ptr,
                        dst: d_y.ptr,
                        relu2_codes: 0,
                        relu2_scales: 0,
                        ld_dst: n_dn as u64,
                        relu2_clamp: 0.0,
                        total_tasks: total_tasks as u32,
                        num_groups: n_groups as u32,
                        num_experts: n_groups as u32,
                        n: n_dn as u32,
                        k: k_dn as u32,
                        block_tokens: bt,
                        in_sorted_order: true,
                        out_in_sorted_order: false,
                        out_dtype: DType::F32,
                        colmajor_w4: cm,
                        zero_missing: true,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            report(
                &format!("D2 down {cm_tag} {label} bt={bt}"),
                us_dn,
                (n_groups * dn_blob_bytes + h_bytes + total_tasks * n_dn * 4) as u64,
                flops_up,
            );
        }
    }

    eprintln!("=== D3: 2-bit Full-Vocab mx_screen_top1 + mx_vhead (V=262144, K=3072) ===");
    {
        let vocab = 262_144usize;
        let k = 3072usize;
        let nc = k / 128;
        let w_bytes = vocab * nc * 132;
        let mut w_host = vec![0u8; w_bytes];
        let mut st = 0x1234_5678_9abc_def0u64;
        for r in 0..vocab {
            let row_off = r * nc * 132;
            for ch in 0..nc {
                let b = row_off + ch * 132;
                w_host[b] = 126;
                w_host[b + 1] = 126;
                w_host[b + 2] = 126;
                w_host[b + 3] = 126;
                for q in 0..16 {
                    st = st
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let w64 = st;
                    for j in 0..8 {
                        let byte = ((w64 >> (j * 8)) & 0xff) as u8;
                        let sign = byte & 0x80;
                        let mag = byte & 0x3f;
                        w_host[b + 4 + q * 8 + j] = sign | mag;
                    }
                }
            }
        }
        let d_w = DevBuf::from_slice(&rt, &w_host);
        let proxy_bytes = mx_head_proxy_bytes(vocab as u32, k as u32);
        let d_proxy = DevBuf::alloc(&rt, proxy_bytes);
        let us_pack = bench_kernel(&rt, 2, 10, || {
            lib.mx_head_proxy_pack(
                rt.compute_stream,
                MxHeadProxyPackParams {
                    head_mxfp8: d_w.ptr,
                    proxy_buf: d_proxy.ptr,
                    vocab: vocab as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        });
        report(
            "D3 mx_head_proxy_pack V262k K3072",
            us_pack,
            (w_bytes + proxy_bytes) as u64,
            0,
        );

        let mut x4 = vec![0.0f32; 4 * k];
        for c in 0..4 {
            let target = (c * 50_003 + 777) % vocab;
            let row_off = target * nc * 132;
            for ch in 0..nc {
                let b = row_off + ch * 132;
                for j in 0..128 {
                    let code = w_host[b + 4 + j];
                    let sign = if (code & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
                    x4[c * k + ch * 128 + j] = sign * 0.25;
                }
            }
        }
        let d_x = DevBuf::from_slice(&rt, &x4);
        let d_toks = DevBuf::alloc(&rt, 8 * 4);
        let d_vals = DevBuf::alloc(&rt, 8 * 4);
        let sc_bytes = KernelLibrary::mx_screen_top1_scratch_bytes(4, k as u32);
        let d_sc = DevBuf::alloc(&rt, sc_bytes);

        let us_screen = bench_kernel(&rt, 10, 50, || {
            lib.mx_screen_top1(
                rt.compute_stream,
                MxScreenTop1Params {
                    w_mxfp8: d_w.ptr,
                    proxy_buf: d_proxy.ptr,
                    x: d_x.ptr,
                    scratch: d_sc.ptr,
                    scratch_bytes: sc_bytes,
                    out_token_ids: d_toks.ptr,
                    out_values: d_vals.ptr,
                    out_probs: 0,
                    m: 1,
                    vocab: vocab as u32,
                    k: k as u32,
                    enable_pdl: true,
                },
            )
            .unwrap();
        });
        report(
            "D3 mx_screen_top1 M1 V262k K3072",
            us_screen,
            (vocab * nc * 18) as u64,
            2u64 * (vocab as u64) * (k as u64),
        );

        let d_y = DevBuf::alloc(&rt, 4 * vocab * 4);
        let vh_bytes = KernelLibrary::mx_vhead_scratch_bytes(4, k as u32);
        let d_vh = DevBuf::alloc(&rt, vh_bytes);
        let us_vhead = bench_kernel(&rt, 10, 50, || {
            lib.mx_vhead(
                rt.compute_stream,
                MxVheadParams {
                    w_mxfp8: d_w.ptr,
                    proxy_buf: d_proxy.ptr,
                    x: d_x.ptr,
                    y: d_y.ptr,
                    ld_y: vocab as u64,
                    scratch: d_vh.ptr,
                    scratch_bytes: vh_bytes,
                    out_token_ids: d_toks.ptr,
                    m: 4,
                    vocab: vocab as u32,
                    k: k as u32,
                    enable_pdl: true,
                },
            )
            .unwrap();
        });
        report(
            "D3 mx_vhead M4 V262k K3072",
            us_vhead,
            (proxy_bytes + 4 * vocab * 4) as u64,
            2u64 * 4u64 * (vocab as u64) * (k as u64),
        );
    }

    eprintln!("=== D4: Native SM120 NvrtcGemmBackend ===");
    {
        let (m, n, k) = (2048usize, 4096usize, 4096usize);
        let flops = 2u64 * (m as u64) * (n as u64) * (k as u64);
        let d_a = DevBuf::alloc_u8_fill(&rt, m * k * 2, 0x3c);
        let d_b = DevBuf::alloc_u8_fill(&rt, n * k * 2, 0x3c);
        let d_c = DevBuf::alloc(&rt, m * n * 2);
        let us_bf16 = bench_kernel(&rt, 5, 25, || {
            nvrtc_gemm
                .matmul_ex(
                    rt.compute_stream,
                    GemmExOp {
                        m,
                        n,
                        k,
                        a: d_a.ptr,
                        b: d_b.ptr,
                        c: d_c.ptr,
                        d: d_c.ptr,
                        a_dtype: DType::Bf16,
                        b_dtype: DType::Bf16,
                        c_dtype: DType::Bf16,
                        d_dtype: DType::Bf16,
                        trans_a: false,
                        trans_b: true,
                        alpha: 1.0,
                        beta: 0.0,
                        a_scale: None,
                        b_scale: None,
                        d_scale: None,
                    },
                )
                .unwrap();
        });
        report(
            "D4 nvrtc_gemm BF16 NT 2048x4096x4096",
            us_bf16,
            ((m * k + n * k + m * n) * 2) as u64,
            flops,
        );

        let d_a8 = DevBuf::alloc_u8_fill(&rt, m * k, 0x3c);
        let d_b8 = DevBuf::alloc_u8_fill(&rt, n * k, 0x3c);
        let us_fp8 = bench_kernel(&rt, 5, 25, || {
            nvrtc_gemm
                .matmul_ex(
                    rt.compute_stream,
                    GemmExOp {
                        m,
                        n,
                        k,
                        a: d_a8.ptr,
                        b: d_b8.ptr,
                        c: d_c.ptr,
                        d: d_c.ptr,
                        a_dtype: DType::Fp8E4m3,
                        b_dtype: DType::Fp8E4m3,
                        c_dtype: DType::Bf16,
                        d_dtype: DType::Bf16,
                        trans_a: false,
                        trans_b: true,
                        alpha: 1.0,
                        beta: 0.0,
                        a_scale: None,
                        b_scale: None,
                        d_scale: None,
                    },
                )
                .unwrap();
        });
        report(
            "D4 nvrtc_gemm FP8 NT 2048x4096x4096",
            us_fp8,
            (m * k + n * k + m * n * 2) as u64,
            flops,
        );
    }
}

#[test]
#[ignore]
fn bench_sdsa_192k_decode_splitk() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    for (name, regs, local, smem) in lib.kernel_resource_stats() {
        if name.starts_with("sdsa_") {
            eprintln!("RESOURCE {name:32} regs={regs:3} local={local}B smem={smem}B");
            assert_eq!(local, 0, "{name} spilled {local}B");
        }
    }

    let page_bytes = 262_144usize;
    let tokens_per_page = 384usize;
    let kv_len = 175_000usize;
    let bucket_kv = 196_608usize;
    let n_pages = bucket_kv.div_ceil(tokens_per_page);
    let head_dim = 256usize;
    let num_q_heads = 16usize;
    let idx_heads = 4usize;
    let idx_dim = 128usize;
    let top_k = 2048usize;

    let d_pages = DevBuf::alloc_u8_fill(&rt, n_pages * page_bytes, 0x3c);
    let bt: Vec<u32> = (0..n_pages as u32)
        .map(|i| (i * 197 + 31) % (n_pages as u32))
        .collect();
    let d_bt = DevBuf::from_slice(&rt, &bt);
    let scratch_bytes = KernelLibrary::sdsa_attend_splitk_scratch_bytes(16, num_q_heads as u32)
        .max(KernelLibrary::sdsa_idx_topk_scratch_bytes(top_k as u32));
    let d_scratch = DevBuf::alloc(&rt, scratch_bytes);
    let enable_pdl = rt.info.is_sm120();

    for &nq in &[1usize, 2, 3, 4] {
        let d_q = DevBuf::alloc_f32_pattern(&rt, nq * num_q_heads * head_dim, 58);
        let d_ao = DevBuf::alloc(&rt, nq * num_q_heads * head_dim * 4);
        let mut sel = vec![0u32; nq * top_k];
        for q in 0..nq {
            for j in 0..top_k {
                sel[q * top_k + j] = ((j * 85 + q * 13) % kv_len) as u32;
            }
        }
        let cnt = vec![top_k as u32; nq];
        let d_sel = DevBuf::from_slice(&rt, &sel);
        let d_cnt = DevBuf::from_slice(&rt, &cnt);

        let p_base = SdsaAttendParams {
            q: d_q.ptr,
            kv_pages: d_pages.ptr,
            block_tables: d_bt.ptr,
            sel_indices: d_sel.ptr,
            sel_counts: d_cnt.ptr,
            seq_ids: 0,
            out: d_ao.ptr,
            num_queries: nq as u32,
            q_stride: (num_q_heads * head_dim) as u32,
            top_k_stride: top_k as u32,
            num_q_heads: num_q_heads as u32,
            head_dim: head_dim as u32,
            page_bytes: page_bytes as u32,
            tokens_per_page: tokens_per_page as u32,
            kv_offset_in_page: 0,
            block_table_stride: n_pages as u32,
            scale: 1.0 / 16.0,
            is_bf16_kv: false,
            enable_pdl,
        };
        let us_old = bench_kernel(&rt, 10, 100, || {
            lib.sdsa_attend(rt.compute_stream, p_base).unwrap();
        });
        let us_new = bench_kernel(&rt, 10, 100, || {
            lib.sdsa_attend_with_scratch(
                rt.compute_stream,
                p_base,
                d_scratch.ptr,
                scratch_bytes,
                top_k as u32,
            )
            .unwrap();
        });
        eprintln!(
            "SDSA_ATTEND_192K M={nq}: no_scratch={us_old:.2} us  splitk_grouped4={us_new:.2} us  speedup={:.2}x",
            us_old / us_new
        );
    }

    for &nq in &[1usize, 3] {
        let d_qf = DevBuf::alloc_f32_pattern(&rt, nq * idx_heads * idx_dim, 55);
        let d_qw = DevBuf::alloc_f32_pattern(&rt, nq * idx_heads, 56);
        let d_kvl = DevBuf::from_slice(&rt, &[kv_len as u32]);
        let qpos: Vec<u32> = (0..nq).map(|i| (kv_len - nq + i) as u32).collect();
        let d_qpos = DevBuf::from_slice(&rt, &qpos);
        let d_scores = DevBuf::alloc(&rt, nq * bucket_kv * 4);
        let d_sel_idx = DevBuf::alloc(&rt, nq * top_k * 4);
        let d_sel_cnt = DevBuf::alloc(&rt, nq * 4);
        let us_pipe = bench_kernel(&rt, 10, 80, || {
            lib.sdsa_idx_scores(
                rt.compute_stream,
                SdsaIdxScoresParams {
                    qf: d_qf.ptr,
                    qw: d_qw.ptr,
                    kv_pages: d_pages.ptr,
                    block_tables: d_bt.ptr,
                    kv_lens: d_kvl.ptr,
                    q_positions: d_qpos.ptr,
                    seq_ids: 0,
                    scores_out: d_scores.ptr,
                    num_queries: nq as u32,
                    max_kv_len: bucket_kv as u32,
                    scores_stride: bucket_kv as u32,
                    idx_heads: idx_heads as u32,
                    idx_dim: idx_dim as u32,
                    page_bytes: page_bytes as u32,
                    tokens_per_page: tokens_per_page as u32,
                    idx_offset_in_page: 202_752,
                    block_table_stride: n_pages as u32,
                    causal: true,
                    enable_pdl,
                },
            )
            .unwrap();
            lib.sdsa_idx_topk(
                rt.compute_stream,
                SdsaIdxTopkParams {
                    scores: d_scores.ptr,
                    kv_lens: d_kvl.ptr,
                    q_positions: d_qpos.ptr,
                    seq_ids: 0,
                    out_indices: d_sel_idx.ptr,
                    out_counts: d_sel_cnt.ptr,
                    num_queries: nq as u32,
                    scores_stride: bucket_kv as u32,
                    top_k: top_k as u32,
                    causal: true,
                    enable_pdl,
                    scratch: d_scratch.ptr,
                    scratch_bytes,
                },
            )
            .unwrap();
        });
        eprintln!("SDSA_SCORES_TOPK_175K_BUCKET192K M={nq}: {us_pipe:.2} us");
    }
}

#[test]
#[ignore]
fn bench_mid_n_mxfp8_decode_gemv_prequant_prng() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    for (name, regs, local, smem) in lib.kernel_resource_stats() {
        if name.starts_with("mxfp8_decode_gemv_prequant") || name.starts_with("mx_") {
            eprintln!("RESOURCE {name:40} regs={regs:3} local={local}B smem={smem}B");
            assert_eq!(local, 0, "{name} spilled {local}B");
        }
    }

    let shapes: &[(&str, usize, usize)] = &[
        ("gdp_in 10240x3072", 10_240, 3_072),
        ("gdp_out 3072x1536", 3_072, 1_536),
        ("sdsa_qkv 2560x3072", 2_560, 3_072),
    ];

    let mut st = 0x9e37_79b9_7f4a_7c15u64;
    for &(label, n, k) in shapes {
        let nc = k / 128;
        let w_bytes = n * nc * 132;
        let copies = ((160usize << 20) / w_bytes.max(1)).clamp(4, 36);
        let mut w_host = vec![0u8; copies * w_bytes];
        for chunk_b in w_host.as_chunks_mut::<132>().0 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            chunk_b[0] = 123 + ((st & 7) as u8);
            chunk_b[1] = 123 + (((st >> 3) & 7) as u8);
            chunk_b[2] = 123 + (((st >> 6) & 7) as u8);
            chunk_b[3] = 123 + (((st >> 9) & 7) as u8);
            for q in 0..16 {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let mut w64 = st;
                for j in 0..8 {
                    let b = (w64 & 0xff) as u8;
                    w64 >>= 8;
                    let exp_mant = b & 0x7f;
                    let safe = if exp_mant >= 0x78 {
                        exp_mant - 0x10
                    } else {
                        exp_mant
                    };
                    chunk_b[4 + q * 8 + j] = (b & 0x80) | safe;
                }
            }
        }
        let d_w = DevBuf::from_slice(&rt, &w_host);
        let mut x_host = vec![0.0f32; 4 * k];
        for v in &mut x_host {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = (((st >> 40) as f32) / 16_777_216.0 - 0.5) * 2.4;
        }
        let d_x = DevBuf::from_slice(&rt, &x_host);
        let d_qx = DevBuf::alloc(&rt, 4 * (k / 32) * MXFP8_QUANT2_BLOCK_BYTES);
        lib.mxfp8_quantize_x_2term(
            rt.compute_stream,
            MxFp8QuantizeXParams {
                x: d_x.ptr,
                x_dtype: DType::F32,
                out_q: d_qx.ptr,
                rows: 4,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let d_y = DevBuf::alloc(&rt, 4 * n * 4);

        for &m in &[1usize, 3usize, 4usize] {
            let mut idx = 0usize;
            let us_cold = bench_kernel(&rt, 20, 200, || {
                let w_ptr = d_w.ptr + ((idx % copies) * w_bytes) as u64;
                idx += 1;
                lib.mxfp8_decode_gemv_prequant(
                    rt.compute_stream,
                    MxFp8DecodeGemvPrequantParams {
                        qx: d_qx.ptr,
                        w: w_ptr,
                        y: d_y.ptr,
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            });
            let bytes = (w_bytes + m * (k / 32) * MXFP8_QUANT2_BLOCK_BYTES + m * n * 4) as f64;
            let gbps = bytes / (us_cold * 1e3);
            eprintln!("MID_N_PRNG {label:<20} M={m}: {us_cold:6.2} us  ({gbps:6.1} GB/s)");
        }
    }
}
