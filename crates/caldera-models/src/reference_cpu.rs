use crate::{CapturedLayerOutput, ForwardOutput, ModelConfig, ModelError};
use caldera_cpu::{CpuExpertPool, bf16_dot, bf16_to_f32, f16_to_f32};
use caldera_formats::{Abl4File, Abl4Layer, Abl4Site, SafetensorsModel};
use caldera_hal::{DType, HardwareCaps};

enum CpuWeight {
    Bf16(Vec<u8>),
    F32(Vec<f32>),
}

impl CpuWeight {
    fn load(st: &SafetensorsModel, name: &str) -> Result<Self, ModelError> {
        let tref = st
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        let raw = st.read_tensor_bytes(name)?;
        match tref.desc.dtype {
            DType::Bf16 => Ok(Self::Bf16(raw)),
            DType::F32 => {
                let vals = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                Ok(Self::F32(vals))
            }
            DType::F16 => {
                let vals = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                    .collect();
                Ok(Self::F32(vals))
            }
            other => Err(ModelError::InvalidConfig(format!(
                "CPU reference unsupported dtype {other:?} for {name}"
            ))),
        }
    }

    fn load_f32(st: &SafetensorsModel, name: &str) -> Result<Vec<f32>, ModelError> {
        let tref = st
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        let raw = st.read_tensor_bytes(name)?;
        match tref.desc.dtype {
            DType::Bf16 => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                .collect()),
            DType::F32 => Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()),
            DType::F16 => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                .collect()),
            other => Err(ModelError::InvalidConfig(format!(
                "CPU reference unsupported dtype {other:?} for {name}"
            ))),
        }
    }

    fn matvec(
        &self,
        pool: Option<&CpuExpertPool>,
        x: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
    ) {
        match self {
            CpuWeight::Bf16(bytes) => {
                if let Some(p) = pool
                    && rows * cols >= 262_144
                {
                    p.matvec_bf16(bytes, x, out, rows, cols).unwrap();
                } else {
                    let row_bytes = cols * 2;
                    for (r, slot) in out.iter_mut().enumerate().take(rows) {
                        *slot = bf16_dot(&bytes[r * row_bytes..(r + 1) * row_bytes], x);
                    }
                }
            }
            CpuWeight::F32(vals) => {
                for (r, slot) in out.iter_mut().enumerate().take(rows) {
                    let row = &vals[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += row[c] * x[c];
                    }
                    *slot = acc;
                }
            }
        }
    }

    fn row_f32(&self, row: usize, cols: usize, out: &mut [f32]) {
        match self {
            CpuWeight::Bf16(bytes) => {
                let base = row * cols * 2;
                for c in 0..cols {
                    let b = u16::from_le_bytes([bytes[base + c * 2], bytes[base + c * 2 + 1]]);
                    out[c] = bf16_to_f32(b);
                }
            }
            CpuWeight::F32(vals) => {
                let base = row * cols;
                out.copy_from_slice(&vals[base..base + cols]);
            }
        }
    }
}

struct CpuLayer {
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    q_proj: CpuWeight,
    k_proj: CpuWeight,
    v_proj: CpuWeight,
    o_proj: CpuWeight,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    gate_proj: CpuWeight,
    up_proj: CpuWeight,
    down_proj: CpuWeight,
}

pub struct CpuDenseGqaRef {
    config: ModelConfig,
    loaded_layers: usize,
    embed_tokens: CpuWeight,
    final_norm: Option<Vec<f32>>,
    lm_head: Option<CpuWeight>,
    layers: Vec<CpuLayer>,
    abl4: Vec<Option<Abl4Layer>>,
    abl4_scale: f32,
    k_cache: Vec<Vec<Vec<f32>>>,
    v_cache: Vec<Vec<Vec<f32>>>,
    pool: Option<CpuExpertPool>,
}

fn rmsnorm_cpu(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut sq = 0.0f32;
    for &v in x {
        sq += v * v;
    }
    let inv = 1.0f32 / (sq / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] * inv) * w[i];
    }
}

fn rope_cpu(vec: &mut [f32], num_heads: usize, head_dim: usize, pos: usize, rope_theta: f64) {
    let half = head_dim / 2;
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = rope_theta.powf(-2.0 * (i as f64) / (head_dim as f64));
            let angle = (pos as f64) * freq;
            let c = angle.cos() as f32;
            let s = angle.sin() as f32;
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            vec[base + i] = x0 * c - x1 * s;
            vec[base + i + half] = x0 * s + x1 * c;
        }
    }
}

impl CpuDenseGqaRef {
    pub fn load(
        st: &SafetensorsModel,
        config: ModelConfig,
        max_layers: Option<usize>,
    ) -> Result<Self, ModelError> {
        let pfx = &config.tensor_prefix;
        let loaded_layers = max_layers
            .unwrap_or(config.num_layers)
            .min(config.num_layers);
        let load_full = loaded_layers == config.num_layers;
        let embed_tokens = CpuWeight::load(st, &format!("{pfx}embed_tokens.weight"))?;
        let final_norm = if load_full {
            Some(CpuWeight::load_f32(st, &format!("{pfx}norm.weight"))?)
        } else {
            None
        };
        let lm_head = if load_full && !config.tie_word_embeddings {
            let lm_name = if st.get("lm_head.weight").is_some() {
                "lm_head.weight".to_string()
            } else {
                format!("{pfx}lm_head.weight")
            };
            Some(CpuWeight::load(st, &lm_name)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(loaded_layers);
        for l in 0..loaded_layers {
            let lp = format!("{pfx}layers.{l}");
            layers.push(CpuLayer {
                input_norm: CpuWeight::load_f32(st, &format!("{lp}.input_layernorm.weight"))?,
                post_attn_norm: CpuWeight::load_f32(
                    st,
                    &format!("{lp}.post_attention_layernorm.weight"),
                )?,
                q_proj: CpuWeight::load(st, &format!("{lp}.self_attn.q_proj.weight"))?,
                k_proj: CpuWeight::load(st, &format!("{lp}.self_attn.k_proj.weight"))?,
                v_proj: CpuWeight::load(st, &format!("{lp}.self_attn.v_proj.weight"))?,
                o_proj: CpuWeight::load(st, &format!("{lp}.self_attn.o_proj.weight"))?,
                q_bias: if config.attention_bias {
                    Some(CpuWeight::load_f32(
                        st,
                        &format!("{lp}.self_attn.q_proj.bias"),
                    )?)
                } else {
                    None
                },
                k_bias: if config.attention_bias {
                    Some(CpuWeight::load_f32(
                        st,
                        &format!("{lp}.self_attn.k_proj.bias"),
                    )?)
                } else {
                    None
                },
                v_bias: if config.attention_bias {
                    Some(CpuWeight::load_f32(
                        st,
                        &format!("{lp}.self_attn.v_proj.bias"),
                    )?)
                } else {
                    None
                },
                q_norm: if config.qk_norm {
                    Some(CpuWeight::load_f32(
                        st,
                        &format!("{lp}.self_attn.q_norm.weight"),
                    )?)
                } else {
                    None
                },
                k_norm: if config.qk_norm {
                    Some(CpuWeight::load_f32(
                        st,
                        &format!("{lp}.self_attn.k_norm.weight"),
                    )?)
                } else {
                    None
                },
                gate_proj: CpuWeight::load(st, &format!("{lp}.mlp.gate_proj.weight"))?,
                up_proj: CpuWeight::load(st, &format!("{lp}.mlp.up_proj.weight"))?,
                down_proj: CpuWeight::load(st, &format!("{lp}.mlp.down_proj.weight"))?,
            });
        }

        let pool = if config.hidden_size >= 1024 {
            let caps = HardwareCaps::detect();
            Some(CpuExpertPool::from_topology(&caps.cpu))
        } else {
            None
        };

        Ok(Self {
            config,
            loaded_layers,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            abl4: vec![None; loaded_layers],
            abl4_scale: 1.0,
            k_cache: vec![Vec::new(); loaded_layers],
            v_cache: vec![Vec::new(); loaded_layers],
            pool,
        })
    }

    pub fn set_abl4(&mut self, abl: &Abl4File, scale: f32) {
        self.abl4 = vec![None; self.loaded_layers];
        self.abl4_scale = scale;
        for l in &abl.layers {
            if l.layer_index < self.loaded_layers && l.is_active() {
                self.abl4[l.layer_index] = Some(l.clone());
            }
        }
    }

    pub fn reset_cache(&mut self) {
        for l in 0..self.loaded_layers {
            self.k_cache[l].clear();
            self.v_cache[l].clear();
        }
    }

    pub fn forward_tokens(&mut self, tokens: &[u32]) -> ForwardOutput {
        let h = self.config.hidden_size;
        let qd = self.config.q_dim();
        let kvd = self.config.kv_dim();
        let inter = self.config.intermediate_size;
        let eps = self.config.rms_norm_eps as f32;
        let scale = 1.0f32 / (self.config.head_dim as f32).sqrt();
        let gqa_ratio = self.config.num_q_heads / self.config.num_kv_heads;
        let pool = self.pool.as_ref();

        let mut last_layer_hidden: Vec<Vec<f32>> = vec![Vec::new(); self.loaded_layers];
        let mut final_hidden = vec![0.0f32; h];

        for (t_idx, &tok) in tokens.iter().enumerate() {
            let mut hidden = vec![0.0f32; h];
            if (tok as usize) < self.config.vocab_size {
                self.embed_tokens.row_f32(tok as usize, h, &mut hidden);
            }
            let pos = self.k_cache[0].len();
            let mut norm_x = vec![0.0f32; h];
            let mut q = vec![0.0f32; qd];
            let mut k = vec![0.0f32; kvd];
            let mut v = vec![0.0f32; kvd];
            let mut attn_out = vec![0.0f32; qd];
            let mut attn_proj = vec![0.0f32; h];
            let mut gate = vec![0.0f32; inter];
            let mut up = vec![0.0f32; inter];
            let mut mlp_out = vec![0.0f32; h];

            for (l, layer_slot) in last_layer_hidden
                .iter_mut()
                .enumerate()
                .take(self.loaded_layers)
            {
                let layer = &self.layers[l];
                rmsnorm_cpu(&hidden, &layer.input_norm, eps, &mut norm_x);

                layer.q_proj.matvec(pool, &norm_x, &mut q, qd, h);
                layer.k_proj.matvec(pool, &norm_x, &mut k, kvd, h);
                layer.v_proj.matvec(pool, &norm_x, &mut v, kvd, h);

                if let Some(ref b) = layer.q_bias {
                    for i in 0..qd {
                        q[i] += b[i];
                    }
                }
                if let Some(ref b) = layer.k_bias {
                    for i in 0..kvd {
                        k[i] += b[i];
                    }
                }
                if let Some(ref b) = layer.v_bias {
                    for i in 0..kvd {
                        v[i] += b[i];
                    }
                }

                if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                    let hd = self.config.head_dim;
                    let mut tmp = vec![0.0f32; hd];
                    for head in 0..self.config.num_q_heads {
                        let s = head * hd;
                        rmsnorm_cpu(&q[s..s + hd], qn, eps, &mut tmp);
                        q[s..s + hd].copy_from_slice(&tmp);
                    }
                    for head in 0..self.config.num_kv_heads {
                        let s = head * hd;
                        rmsnorm_cpu(&k[s..s + hd], kn, eps, &mut tmp);
                        k[s..s + hd].copy_from_slice(&tmp);
                    }
                }

                rope_cpu(
                    &mut q,
                    self.config.num_q_heads,
                    self.config.head_dim,
                    pos,
                    self.config.rope_theta,
                );
                rope_cpu(
                    &mut k,
                    self.config.num_kv_heads,
                    self.config.head_dim,
                    pos,
                    self.config.rope_theta,
                );

                self.k_cache[l].push(k.clone());
                self.v_cache[l].push(v.clone());

                let kv_len = self.k_cache[l].len();
                let hd = self.config.head_dim;
                for qh in 0..self.config.num_q_heads {
                    let kvh = qh / gqa_ratio;
                    let q_slice = &q[qh * hd..(qh + 1) * hd];
                    let mut scores = Vec::with_capacity(kv_len);
                    let mut max_s = f32::NEG_INFINITY;
                    for k_row in self.k_cache[l].iter().take(kv_len) {
                        let k_slice = &k_row[kvh * hd..(kvh + 1) * hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q_slice[d] * k_slice[d];
                        }
                        let s = dot * scale;
                        if s > max_s {
                            max_s = s;
                        }
                        scores.push(s);
                    }
                    let mut sum_p = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_p += *s;
                    }
                    let out_slice = &mut attn_out[qh * hd..(qh + 1) * hd];
                    out_slice.fill(0.0);
                    for (t, &p) in scores.iter().enumerate() {
                        let w = p / sum_p;
                        let v_slice = &self.v_cache[l][t][kvh * hd..(kvh + 1) * hd];
                        for d in 0..hd {
                            out_slice[d] += w * v_slice[d];
                        }
                    }
                }

                layer.o_proj.matvec(pool, &attn_out, &mut attn_proj, h, qd);
                for i in 0..h {
                    hidden[i] += attn_proj[i];
                }
                if let Some(ref abl) = self.abl4[l] {
                    let _ = abl.apply_inplace(Abl4Site::Attn, &mut hidden, self.abl4_scale);
                }
                rmsnorm_cpu(&hidden, &layer.post_attn_norm, eps, &mut norm_x);

                layer.gate_proj.matvec(pool, &norm_x, &mut gate, inter, h);
                layer.up_proj.matvec(pool, &norm_x, &mut up, inter, h);
                for i in 0..inter {
                    let g = gate[i];
                    gate[i] = (g / (1.0 + (-g).exp())) * up[i];
                }
                layer.down_proj.matvec(pool, &gate, &mut mlp_out, h, inter);
                for i in 0..h {
                    hidden[i] += mlp_out[i];
                }
                if let Some(ref abl) = self.abl4[l] {
                    let _ = abl.apply_inplace(Abl4Site::Mlp, &mut hidden, self.abl4_scale);
                }

                if t_idx + 1 == tokens.len() {
                    *layer_slot = hidden.clone();
                }
            }
            if t_idx + 1 == tokens.len() {
                final_hidden = hidden;
            }
        }

        let logits = if let Some(ref fn_w) = self.final_norm {
            let mut normed = vec![0.0f32; h];
            rmsnorm_cpu(&final_hidden, fn_w, eps, &mut normed);
            let mut out = vec![0.0f32; self.config.vocab_size];
            let head = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
            head.matvec(pool, &normed, &mut out, self.config.vocab_size, h);
            out
        } else {
            Vec::new()
        };

        let layers = last_layer_hidden
            .into_iter()
            .enumerate()
            .map(|(l, hidden_state)| CapturedLayerOutput {
                layer_idx: l as u32,
                hidden_state,
                router_logits: None,
                topk_ids: None,
            })
            .collect();

        ForwardOutput { logits, layers }
    }
}

pub fn cpu_f32_reference_forward(
    st: &SafetensorsModel,
    config: ModelConfig,
    tokens: &[u32],
    max_layers: Option<usize>,
) -> Result<ForwardOutput, ModelError> {
    let mut cpu = CpuDenseGqaRef::load(st, config, max_layers)?;
    Ok(cpu.forward_tokens(tokens))
}
