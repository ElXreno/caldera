use crate::{DeepSeek41GgufMeta, FormatError, GgufFile, GgufTensorMeta, GgufValue};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const DSPARK_STAGE_COUNT: usize = 3;
pub const DSPARK_BLOCK_SIZE: usize = 5;
pub const DSPARK_EXPERT_COUNT: usize = 128;
pub const DSPARK_EXPERT_USED_COUNT: usize = 3;
pub const DSPARK_MARKOV_DIM: usize = 256;
pub const DSPARK_DEFAULT_TARGET_LAYERS: [usize; 3] = [37, 38, 39];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DSparkGgufFormat {
    DeepSeek41Sidecar,
    DFlash,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DSparkVisionConfig {
    #[serde(default)]
    pub model_type: String,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    #[serde(default = "default_vision_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_vision_downsample_ratio")]
    pub downsample_ratio: usize,
    #[serde(default = "default_vision_max_image_tokens")]
    pub max_image_tokens: usize,
    #[serde(default)]
    pub min_pixels: Option<usize>,
    #[serde(default)]
    pub max_wh_ratio: Option<f64>,
}

fn default_vision_rope_theta() -> f64 {
    10000.0
}

fn default_vision_downsample_ratio() -> usize {
    3
}

fn default_vision_max_image_tokens() -> usize {
    1024
}

impl DSparkVisionConfig {
    pub fn validate(&self) -> Result<(), FormatError> {
        if self.num_hidden_layers == 0
            || self.hidden_size == 0
            || self.num_attention_heads == 0
            || self.intermediate_size == 0
            || self.patch_size == 0
            || self.downsample_ratio == 0
            || self.max_image_tokens == 0
        {
            return Err(FormatError::Invalid(
                "DSpark vision_config contains zero geometry dimension".into(),
            ));
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(FormatError::Invalid(format!(
                "DSpark vision_config hidden_size {} not divisible by num_attention_heads {}",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(FormatError::Invalid(format!(
                "DSpark vision_config invalid rope_theta {}",
                self.rope_theta
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DSparkTensorBinding {
    pub source: String,
    pub canonical: String,
    pub force_f32: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DSparkGgufMeta {
    pub format: DSparkGgufFormat,
    pub mtp_blocks: Vec<usize>,
    pub hidden_size: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub q_lora_rank: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub moe_intermediate_size: usize,
    pub hc_count: usize,
    pub vocab_size: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub block_size: usize,
    pub target_layers: Vec<usize>,
    pub mask_token_id: Option<u32>,
    pub has_mxfp4_experts: bool,
    pub has_vision_tensors: bool,
    pub vision_config: Option<DSparkVisionConfig>,
    pub image_token_id: Option<u32>,
    pub bindings: Vec<DSparkTensorBinding>,
}

pub fn is_dspark_gguf(gguf: &GgufFile) -> bool {
    matches!(
        gguf.architecture()
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("deepseek41-sidecar") | Some("dflash")
    )
}

fn gguf_val_as_f64(v: &GgufValue) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_u64().map(|u| u as f64))
        .or_else(|| v.as_i64().map(|i| i as f64))
        .or_else(|| v.as_bool().map(|b| if b { 1.0 } else { 0.0 }))
        .filter(|x| x.is_finite())
}

fn gguf_val_as_usize(v: &GgufValue) -> Option<usize> {
    v.as_u64()
        .and_then(|u| usize::try_from(u).ok())
        .or_else(|| v.as_i64().and_then(|i| usize::try_from(i).ok()))
}

fn gguf_val_as_u32(v: &GgufValue) -> Option<u32> {
    v.as_u64()
        .and_then(|u| u32::try_from(u).ok())
        .or_else(|| v.as_i64().and_then(|i| u32::try_from(i).ok()))
}

fn check_dflash_num(
    gguf: &GgufFile,
    key: &str,
    expected: f64,
    runtime_float: bool,
) -> Result<(), FormatError> {
    let val = gguf
        .meta(key)
        .and_then(gguf_val_as_f64)
        .ok_or_else(|| FormatError::Invalid(format!("DSpark GGUF: missing {key}")))?;
    let matched = if runtime_float {
        (val as f32) == (expected as f32)
    } else {
        val == expected
    };
    if !matched {
        return Err(FormatError::Invalid(format!(
            "DSpark GGUF: incompatible {key}={val} (expected {expected})"
        )));
    }
    Ok(())
}

fn check_dflash_int_array(gguf: &GgufFile, key: &str, expected: &[i64]) -> Result<(), FormatError> {
    let arr = gguf
        .meta(key)
        .and_then(GgufValue::as_array)
        .ok_or_else(|| FormatError::Invalid(format!("DSpark GGUF: missing array {key}")))?;
    if arr.values.len() != expected.len() {
        return Err(FormatError::Invalid(format!(
            "DSpark GGUF: incompatible array length for {key}"
        )));
    }
    for (item, &exp) in arr.values.iter().zip(expected.iter()) {
        let got = gguf_val_as_f64(item).ok_or_else(|| {
            FormatError::Invalid(format!("DSpark GGUF: non-numeric entry in {key}"))
        })?;
        if got != exp as f64 {
            return Err(FormatError::Invalid(format!(
                "DSpark GGUF: incompatible {key} entry {got} != {exp}"
            )));
        }
    }
    Ok(())
}

fn is_float_ggml_type(t: u32) -> bool {
    matches!(t, 0 | 1 | 30)
}

fn is_dense_matrix_ggml_type(t: u32) -> bool {
    matches!(t, 0 | 1 | 30 | 8 | 13 | 14)
}

#[derive(Clone)]
struct ExpectedTensorSpec {
    canonical: String,
    shape: Vec<usize>,
    alt_shape: Option<Vec<usize>>,
    elementwise: bool,
    expert: bool,
    optional: bool,
    allow_q8_on_elementwise: bool,
}

fn check_tensor_against_spec(
    tm: &GgufTensorMeta,
    spec: &ExpectedTensorSpec,
) -> Result<(), FormatError> {
    let shape_ok =
        tm.shape == spec.shape || spec.alt_shape.as_ref().is_some_and(|alt| tm.shape == *alt);
    if !shape_ok {
        return Err(FormatError::Invalid(format!(
            "DSpark GGUF: incompatible shape {:?} for {} (expected {:?})",
            tm.shape, tm.name, spec.shape
        )));
    }
    let type_ok = if spec.expert {
        tm.ggml_type == 39
    } else if spec.elementwise {
        is_float_ggml_type(tm.ggml_type) || (spec.allow_q8_on_elementwise && tm.ggml_type == 8)
    } else {
        is_dense_matrix_ggml_type(tm.ggml_type)
    };
    if !type_ok {
        return Err(FormatError::Invalid(format!(
            "DSpark GGUF: unsupported ggml_type {} for {}",
            tm.ggml_type, tm.name
        )));
    }
    Ok(())
}

fn parse_sidecar_vision_meta(
    gguf: &GgufFile,
) -> Result<(Option<DSparkVisionConfig>, Option<u32>), FormatError> {
    let vision_config = match gguf.meta_str("deepseek41.sidecar.vision_config") {
        Some(raw) if !raw.trim().is_empty() => {
            let parsed: DSparkVisionConfig = serde_json::from_str(raw)?;
            parsed.validate()?;
            Some(parsed)
        }
        _ => None,
    };
    let image_token_id = gguf
        .meta("deepseek41.sidecar.image_token_id")
        .and_then(gguf_val_as_u32);
    Ok((vision_config, image_token_id))
}

fn parse_mtp_blocks_meta(gguf: &GgufFile) -> Result<Vec<usize>, FormatError> {
    if let Some(arr) = gguf
        .meta("deepseek41.sidecar.mtp_blocks")
        .and_then(GgufValue::as_array)
    {
        let mut out = Vec::with_capacity(arr.values.len());
        for item in &arr.values {
            let b = gguf_val_as_usize(item).ok_or_else(|| {
                FormatError::Invalid("invalid entry in deepseek41.sidecar.mtp_blocks".into())
            })?;
            out.push(b);
        }
        if out.is_empty() {
            return Err(FormatError::Invalid(
                "deepseek41.sidecar.mtp_blocks must not be empty".into(),
            ));
        }
        return Ok(out);
    }
    Ok(vec![0, 1, 2])
}

fn infer_hc_count(hc_fn_ne0: usize, hidden_size: usize) -> Result<usize, FormatError> {
    if hidden_size == 0 || !hc_fn_ne0.is_multiple_of(hidden_size) {
        return Err(FormatError::Invalid(format!(
            "DSpark GGUF: hc_attn_fn ne0={hc_fn_ne0} not divisible by hidden_size={hidden_size}"
        )));
    }
    let hc = hc_fn_ne0 / hidden_size;
    if hc == 0 || hc > 16 {
        return Err(FormatError::Invalid(format!(
            "DSpark GGUF: invalid inferred hc_count {hc}"
        )));
    }
    Ok(hc)
}

fn infer_o_groups(
    nh: usize,
    dh: usize,
    wo_a_shape: &[usize],
    wo_b_ne0: usize,
) -> Result<(usize, usize), FormatError> {
    if wo_a_shape.len() == 3 {
        let ogd = wo_a_shape[0];
        let ol = wo_a_shape[1];
        let og = wo_a_shape[2];
        if og == 0 || ol == 0 || ogd * og != nh * dh || og * ol != wo_b_ne0 {
            return Err(FormatError::Invalid(format!(
                "DSpark GGUF: invalid 3D wo_a shape {wo_a_shape:?}"
            )));
        }
        return Ok((og, ol));
    }
    if wo_a_shape.len() == 2 {
        let ogd = wo_a_shape[0];
        let og_ol = wo_a_shape[1];
        let total = nh * dh;
        if ogd == 0 || !total.is_multiple_of(ogd) {
            return Err(FormatError::Invalid(format!(
                "DSpark GGUF: wo_a ne0={ogd} does not divide nh*dh={total}"
            )));
        }
        let og = total / ogd;
        if og == 0 || og_ol != wo_b_ne0 || !og_ol.is_multiple_of(og) {
            return Err(FormatError::Invalid(format!(
                "DSpark GGUF: invalid 2D wo_a shape {wo_a_shape:?} with wo_b ne0={wo_b_ne0}"
            )));
        }
        return Ok((og, og_ol / og));
    }
    Err(FormatError::Invalid(format!(
        "DSpark GGUF: unexpected wo_a rank {}",
        wo_a_shape.len()
    )))
}

struct DerivedGeom {
    hidden_size: usize,
    head_dim: usize,
    num_attention_heads: usize,
    q_lora_rank: usize,
    o_groups: usize,
    o_lora_rank: usize,
    moe_intermediate_size: usize,
    hc_count: usize,
    vocab_size: usize,
    expert_count: usize,
}

impl DerivedGeom {
    fn hc_mix(&self) -> usize {
        (2 + self.hc_count) * self.hc_count
    }

    fn from_target(t: &DeepSeek41GgufMeta, expert_count: usize) -> Self {
        Self {
            hidden_size: t.hidden_size,
            head_dim: t.head_dim,
            num_attention_heads: t.num_attention_heads,
            q_lora_rank: t.q_lora_rank,
            o_groups: t.o_groups,
            o_lora_rank: t.o_lora_rank,
            moe_intermediate_size: t.moe_intermediate_size,
            hc_count: t.hc_count,
            vocab_size: t.vocab_size,
            expert_count,
        }
    }
}

fn build_dflash_expected_specs(g: &DerivedGeom) -> BTreeMap<String, ExpectedTensorSpec> {
    let mut expected = BTreeMap::new();
    let mut add = |source: String,
                   canonical: String,
                   shape: Vec<usize>,
                   alt_shape: Option<Vec<usize>>,
                   elementwise: bool,
                   expert: bool| {
        expected.insert(
            source,
            ExpectedTensorSpec {
                canonical,
                shape,
                alt_shape,
                elementwise,
                expert,
                optional: false,
                allow_q8_on_elementwise: false,
            },
        );
    };

    let d = g.hidden_size;
    let hc = g.hc_count;
    let mix = g.hc_mix();
    let dh = g.head_dim;
    let nh = g.num_attention_heads;
    let rq = g.q_lora_rank;
    let og = g.o_groups;
    let ol = g.o_lora_rank;
    let ff = g.moe_intermediate_size;
    let vocab = g.vocab_size;
    let ne = g.expert_count;

    add(
        "fc.weight".into(),
        "mtp.0.main_proj.weight".into(),
        vec![3 * d, d],
        None,
        false,
        false,
    );
    add(
        "enc.output_norm.weight".into(),
        "mtp.0.main_norm.weight".into(),
        vec![d],
        None,
        true,
        false,
    );
    add(
        "output_norm.weight".into(),
        "mtp.2.norm.weight".into(),
        vec![d],
        None,
        true,
        false,
    );
    add(
        "markov_w1.weight".into(),
        "mtp.2.markov_head.embed.weight".into(),
        vec![DSPARK_MARKOV_DIM, vocab],
        None,
        false,
        false,
    );
    add(
        "markov_w2.weight".into(),
        "mtp.2.markov_head.head.weight".into(),
        vec![DSPARK_MARKOV_DIM, vocab],
        None,
        false,
        false,
    );
    add(
        "conf_proj.weight".into(),
        "mtp.2.confidence_head.proj.weight".into(),
        vec![d + DSPARK_MARKOV_DIM, 1],
        Some(vec![d + DSPARK_MARKOV_DIM]),
        false,
        false,
    );

    for stage in 0..DSPARK_STAGE_COUNT {
        let s = format!("blk.{stage}.");
        let t = format!("mtp.{stage}.");
        add(
            format!("{s}attn_sinks.weight"),
            format!("{t}attn.attn_sink"),
            vec![nh],
            None,
            true,
            false,
        );
        add(
            format!("{s}attn_kv_a_norm.weight"),
            format!("{t}attn.kv_norm.weight"),
            vec![dh],
            None,
            true,
            false,
        );
        add(
            format!("{s}attn_q_a_norm.weight"),
            format!("{t}attn.q_norm.weight"),
            vec![rq],
            None,
            true,
            false,
        );
        add(
            format!("{s}attn_kv.weight"),
            format!("{t}attn.wkv.weight"),
            vec![d, dh],
            None,
            false,
            false,
        );
        add(
            format!("{s}attn_output_a.weight"),
            format!("{t}attn.wo_a.weight"),
            vec![nh * dh / og, og * ol],
            Some(vec![nh * dh / og, ol, og]),
            false,
            false,
        );
        add(
            format!("{s}attn_output_b.weight"),
            format!("{t}attn.wo_b.weight"),
            vec![og * ol, d],
            None,
            false,
            false,
        );
        add(
            format!("{s}attn_q_a.weight"),
            format!("{t}attn.wq_a.weight"),
            vec![d, rq],
            None,
            false,
            false,
        );
        add(
            format!("{s}attn_q_b.weight"),
            format!("{t}attn.wq_b.weight"),
            vec![rq, nh * dh],
            None,
            false,
            false,
        );
        add(
            format!("{s}attn_norm.weight"),
            format!("{t}attn_norm.weight"),
            vec![d],
            None,
            true,
            false,
        );
        add(
            format!("{s}ffn_norm.weight"),
            format!("{t}ffn_norm.weight"),
            vec![d],
            None,
            true,
            false,
        );
        add(
            format!("{s}exp_probs_b.bias"),
            format!("{t}ffn.gate.bias"),
            vec![ne],
            None,
            true,
            false,
        );
        add(
            format!("{s}ffn_gate_inp.weight"),
            format!("{t}ffn.gate.weight"),
            vec![d, ne],
            None,
            true,
            false,
        );
        add(
            format!("{s}ffn_gate_exps.weight"),
            format!("{t}ffn.experts.w1.weight"),
            vec![d, ff, ne],
            None,
            false,
            true,
        );
        add(
            format!("{s}ffn_down_exps.weight"),
            format!("{t}ffn.experts.w2.weight"),
            vec![ff, d, ne],
            None,
            false,
            true,
        );
        add(
            format!("{s}ffn_up_exps.weight"),
            format!("{t}ffn.experts.w3.weight"),
            vec![d, ff, ne],
            None,
            false,
            true,
        );
        add(
            format!("{s}ffn_gate_shexp.weight"),
            format!("{t}ffn.shared_experts.w1.weight"),
            vec![d, ff],
            None,
            false,
            false,
        );
        add(
            format!("{s}ffn_down_shexp.weight"),
            format!("{t}ffn.shared_experts.w2.weight"),
            vec![ff, d],
            None,
            false,
            false,
        );
        add(
            format!("{s}ffn_up_shexp.weight"),
            format!("{t}ffn.shared_experts.w3.weight"),
            vec![d, ff],
            None,
            false,
            false,
        );
        for site in ["attn", "ffn"] {
            let n = format!("hc_{site}");
            add(
                format!("{s}{n}_fn.weight"),
                format!("{t}{n}_fn"),
                vec![hc * d, mix],
                None,
                false,
                false,
            );
            add(
                format!("{s}{n}_base.weight"),
                format!("{t}{n}_base"),
                vec![mix],
                None,
                true,
                false,
            );
            add(
                format!("{s}{n}_scale.weight"),
                format!("{t}{n}_scale"),
                vec![3],
                None,
                true,
                false,
            );
        }
    }
    expected
}

fn build_sidecar_expected_specs(
    g: &DerivedGeom,
    blocks: &[usize],
) -> BTreeMap<String, ExpectedTensorSpec> {
    let mut expected = BTreeMap::new();
    let mut add = |name: String,
                   shape: Vec<usize>,
                   alt_shape: Option<Vec<usize>>,
                   elementwise: bool,
                   expert: bool,
                   optional: bool,
                   allow_q8: bool| {
        expected.insert(
            name.clone(),
            ExpectedTensorSpec {
                canonical: name,
                shape,
                alt_shape,
                elementwise,
                expert,
                optional,
                allow_q8_on_elementwise: allow_q8,
            },
        );
    };

    let d = g.hidden_size;
    let hc = g.hc_count;
    let mix = g.hc_mix();
    let dh = g.head_dim;
    let nh = g.num_attention_heads;
    let rq = g.q_lora_rank;
    let og = g.o_groups;
    let ol = g.o_lora_rank;
    let ff = g.moe_intermediate_size;
    let vocab = g.vocab_size;
    let ne = g.expert_count;

    let first_stage = blocks[0];
    let last_stage = *blocks.last().unwrap_or(&0);

    add(
        format!("mtp.{first_stage}.main_proj.weight"),
        vec![blocks.len() * d, d],
        None,
        false,
        false,
        false,
        false,
    );
    add(
        format!("mtp.{first_stage}.main_norm.weight"),
        vec![d],
        None,
        true,
        false,
        false,
        false,
    );
    add(
        format!("mtp.{last_stage}.norm.weight"),
        vec![d],
        None,
        true,
        false,
        false,
        false,
    );
    add(
        format!("mtp.{last_stage}.markov_head.embed.weight"),
        vec![DSPARK_MARKOV_DIM, vocab],
        None,
        false,
        false,
        false,
        false,
    );
    add(
        format!("mtp.{last_stage}.markov_head.head.weight"),
        vec![DSPARK_MARKOV_DIM, vocab],
        None,
        false,
        false,
        false,
        false,
    );
    add(
        format!("mtp.{last_stage}.confidence_head.proj.weight"),
        vec![d + DSPARK_MARKOV_DIM, 1],
        Some(vec![d + DSPARK_MARKOV_DIM]),
        true,
        false,
        false,
        false,
    );

    for &stage in blocks {
        let t = format!("mtp.{stage}.");
        add(
            format!("{t}attn.attn_sink"),
            vec![nh],
            None,
            true,
            false,
            false,
            false,
        );
        add(
            format!("{t}attn.kv_norm.weight"),
            vec![dh],
            None,
            true,
            false,
            false,
            false,
        );
        add(
            format!("{t}attn.q_norm.weight"),
            vec![rq],
            None,
            true,
            false,
            false,
            false,
        );
        add(
            format!("{t}attn.wkv.weight"),
            vec![d, dh],
            None,
            false,
            false,
            false,
            false,
        );
        add(
            format!("{t}attn.wo_a.weight"),
            vec![nh * dh / og, og * ol],
            Some(vec![nh * dh / og, ol, og]),
            false,
            false,
            false,
            false,
        );
        add(
            format!("{t}attn.wo_b.weight"),
            vec![og * ol, d],
            None,
            false,
            false,
            false,
            false,
        );
        add(
            format!("{t}attn.wq_a.weight"),
            vec![d, rq],
            None,
            false,
            false,
            false,
            false,
        );
        add(
            format!("{t}attn.wq_b.weight"),
            vec![rq, nh * dh],
            None,
            false,
            false,
            false,
            false,
        );
        add(
            format!("{t}attn_norm.weight"),
            vec![d],
            None,
            true,
            false,
            false,
            false,
        );
        add(
            format!("{t}ffn_norm.weight"),
            vec![d],
            None,
            true,
            false,
            false,
            false,
        );
        add(
            format!("{t}ffn.gate.bias"),
            vec![ne],
            None,
            true,
            false,
            false,
            false,
        );
        add(
            format!("{t}ffn.gate.bias_vl"),
            vec![ne],
            None,
            true,
            false,
            true,
            false,
        );
        add(
            format!("{t}ffn.gate.weight"),
            vec![d, ne],
            None,
            true,
            false,
            false,
            true,
        );
        add(
            format!("{t}ffn.experts.w1.weight"),
            vec![d, ff, ne],
            None,
            false,
            true,
            true,
            false,
        );
        add(
            format!("{t}ffn.experts.w2.weight"),
            vec![ff, d, ne],
            None,
            false,
            true,
            true,
            false,
        );
        add(
            format!("{t}ffn.experts.w3.weight"),
            vec![d, ff, ne],
            None,
            false,
            true,
            true,
            false,
        );
        add(
            format!("{t}ffn.shared_experts.w1.weight"),
            vec![d, ff],
            None,
            false,
            false,
            false,
            false,
        );
        add(
            format!("{t}ffn.shared_experts.w2.weight"),
            vec![ff, d],
            None,
            false,
            false,
            false,
            false,
        );
        add(
            format!("{t}ffn.shared_experts.w3.weight"),
            vec![d, ff],
            None,
            false,
            false,
            false,
            false,
        );
        for site in ["attn", "ffn"] {
            let n = format!("hc_{site}");
            add(
                format!("{t}{n}_fn"),
                vec![hc * d, mix],
                None,
                false,
                false,
                false,
                false,
            );
            add(
                format!("{t}{n}_base"),
                vec![mix],
                None,
                true,
                false,
                false,
                false,
            );
            add(
                format!("{t}{n}_scale"),
                vec![3],
                None,
                true,
                false,
                false,
                false,
            );
        }
    }
    expected
}

fn derive_dflash_geom(gguf: &GgufFile) -> Result<DerivedGeom, FormatError> {
    let req_u = |key: &str| -> Result<usize, FormatError> {
        gguf.meta(key)
            .and_then(gguf_val_as_usize)
            .filter(|&v| v > 0)
            .ok_or_else(|| FormatError::Invalid(format!("DSpark GGUF: missing or zero {key}")))
    };
    let hidden_size = req_u("dflash.embedding_length")?;
    let moe_intermediate_size = req_u("dflash.feed_forward_length")?;
    let num_attention_heads = req_u("dflash.attention.head_count")?;
    let head_dim = req_u("dflash.attention.key_length")?;
    let q_lora_rank = req_u("dflash.attention.q_lora_rank")?;
    let o_groups = req_u("dflash.attention.output_group_count")?;
    let o_lora_rank = req_u("dflash.attention.output_lora_rank")?;
    let hc_count = req_u("dflash.hyper_connection.count")?;
    let expert_count = req_u("dflash.expert_count")?;
    let m1 = gguf
        .tensor_meta("markov_w1.weight")
        .ok_or_else(|| FormatError::Invalid("DSpark GGUF: missing markov_w1.weight".into()))?;
    if m1.shape.len() != 2 || m1.shape[0] != DSPARK_MARKOV_DIM || m1.shape[1] == 0 {
        return Err(FormatError::Invalid(format!(
            "DSpark GGUF: invalid markov_w1.weight shape {:?}",
            m1.shape
        )));
    }
    let vocab_size = m1.shape[1];
    Ok(DerivedGeom {
        hidden_size,
        head_dim,
        num_attention_heads,
        q_lora_rank,
        o_groups,
        o_lora_rank,
        moe_intermediate_size,
        hc_count,
        vocab_size,
        expert_count,
    })
}

fn derive_sidecar_geom(gguf: &GgufFile, blocks: &[usize]) -> Result<DerivedGeom, FormatError> {
    let first = blocks[0];
    let last = *blocks.last().unwrap_or(&0);
    let req_t = |name: &str| -> Result<&GgufTensorMeta, FormatError> {
        gguf.tensor_meta(name)
            .ok_or_else(|| FormatError::Invalid(format!("DSpark GGUF: missing {name}")))
    };
    let main_norm = req_t(&format!("mtp.{first}.main_norm.weight"))?;
    let hidden_size = *main_norm
        .shape
        .first()
        .filter(|&&v| v > 0)
        .ok_or_else(|| FormatError::Invalid("DSpark GGUF: invalid main_norm shape".into()))?;
    let sink = req_t(&format!("mtp.{first}.attn.attn_sink"))?;
    let num_attention_heads = *sink
        .shape
        .first()
        .filter(|&&v| v > 0)
        .ok_or_else(|| FormatError::Invalid("DSpark GGUF: invalid attn_sink shape".into()))?;
    let kv_norm = req_t(&format!("mtp.{first}.attn.kv_norm.weight"))?;
    let head_dim = *kv_norm
        .shape
        .first()
        .filter(|&&v| v > 0)
        .ok_or_else(|| FormatError::Invalid("DSpark GGUF: invalid kv_norm shape".into()))?;
    let q_norm = req_t(&format!("mtp.{first}.attn.q_norm.weight"))?;
    let q_lora_rank = *q_norm
        .shape
        .first()
        .filter(|&&v| v > 0)
        .ok_or_else(|| FormatError::Invalid("DSpark GGUF: invalid q_norm shape".into()))?;
    let wo_a = req_t(&format!("mtp.{first}.attn.wo_a.weight"))?;
    let wo_b = req_t(&format!("mtp.{first}.attn.wo_b.weight"))?;
    if wo_b.shape.len() != 2 || wo_b.shape[1] != hidden_size {
        return Err(FormatError::Invalid(format!(
            "DSpark GGUF: invalid wo_b shape {:?}",
            wo_b.shape
        )));
    }
    let (o_groups, o_lora_rank) =
        infer_o_groups(num_attention_heads, head_dim, &wo_a.shape, wo_b.shape[0])?;
    let shexp_w1 = req_t(&format!("mtp.{first}.ffn.shared_experts.w1.weight"))?;
    if shexp_w1.shape.len() != 2 || shexp_w1.shape[0] != hidden_size || shexp_w1.shape[1] == 0 {
        return Err(FormatError::Invalid(format!(
            "DSpark GGUF: invalid shared_experts.w1 shape {:?}",
            shexp_w1.shape
        )));
    }
    let moe_intermediate_size = shexp_w1.shape[1];
    let gate_bias = req_t(&format!("mtp.{first}.ffn.gate.bias"))?;
    let expert_count = *gate_bias
        .shape
        .first()
        .filter(|&&v| v > 0)
        .ok_or_else(|| FormatError::Invalid("DSpark GGUF: invalid gate.bias shape".into()))?;
    let hc_fn = req_t(&format!("mtp.{first}.hc_attn_fn"))?;
    if hc_fn.shape.len() != 2 {
        return Err(FormatError::Invalid(format!(
            "DSpark GGUF: invalid hc_attn_fn shape {:?}",
            hc_fn.shape
        )));
    }
    let hc_count = infer_hc_count(hc_fn.shape[0], hidden_size)?;
    let markov = req_t(&format!("mtp.{last}.markov_head.embed.weight"))?;
    if markov.shape.len() != 2 || markov.shape[0] != DSPARK_MARKOV_DIM || markov.shape[1] == 0 {
        return Err(FormatError::Invalid(format!(
            "DSpark GGUF: invalid markov_head.embed shape {:?}",
            markov.shape
        )));
    }
    let vocab_size = markov.shape[1];
    Ok(DerivedGeom {
        hidden_size,
        head_dim,
        num_attention_heads,
        q_lora_rank,
        o_groups,
        o_lora_rank,
        moe_intermediate_size,
        hc_count,
        vocab_size,
        expert_count,
    })
}

fn validate_dflash_metadata_against_target(
    gguf: &GgufFile,
    target: &DeepSeek41GgufMeta,
    expected_noise_token: Option<u32>,
) -> Result<(), FormatError> {
    if target.num_layers != 40 || target.sliding_window != 128 {
        return Err(FormatError::Invalid(
            "DSpark GGUF: dflash graph requires 40-layer target with sliding_window=128".into(),
        ));
    }
    if target.hidden_size == 0
        || target.moe_intermediate_size == 0
        || target.num_attention_heads == 0
        || target.head_dim == 0
        || target.rope_dim == 0
        || target.q_lora_rank == 0
        || target.o_groups == 0
        || target.o_lora_rank == 0
        || target.hc_count == 0
        || target.vocab_size == 0
        || target.max_position_embeddings == 0
        || !(target.num_attention_heads * target.head_dim).is_multiple_of(target.o_groups)
    {
        return Err(FormatError::Invalid(
            "DSpark GGUF: invalid target geometry".into(),
        ));
    }
    let required: [(&str, f64, bool); 29] = [
        ("dflash.block_count", DSPARK_STAGE_COUNT as f64, false),
        (
            "dflash.context_length",
            target.max_position_embeddings as f64,
            false,
        ),
        ("dflash.embedding_length", target.hidden_size as f64, false),
        (
            "dflash.feed_forward_length",
            target.moe_intermediate_size as f64,
            false,
        ),
        (
            "dflash.attention.head_count",
            target.num_attention_heads as f64,
            false,
        ),
        ("dflash.attention.head_count_kv", 1.0, false),
        ("dflash.attention.key_length", target.head_dim as f64, false),
        (
            "dflash.attention.value_length",
            target.head_dim as f64,
            false,
        ),
        ("dflash.rope.dimension_count", target.rope_dim as f64, false),
        ("dflash.rope.freq_base", target.yarn.rope_theta, true),
        (
            "dflash.attention.layer_norm_rms_epsilon",
            target.rms_norm_eps,
            true,
        ),
        (
            "dflash.attention.q_lora_rank",
            target.q_lora_rank as f64,
            false,
        ),
        ("dflash.attention.sliding_window", 128.0, false),
        ("dflash.expert_count", DSPARK_EXPERT_COUNT as f64, false),
        (
            "dflash.expert_used_count",
            DSPARK_EXPERT_USED_COUNT as f64,
            false,
        ),
        (
            "dflash.expert_feed_forward_length",
            target.moe_intermediate_size as f64,
            false,
        ),
        ("dflash.expert_shared_count", 1.0, false),
        ("dflash.expert_weights_scale", target.weights_scale, true),
        (
            "dflash.expert_weights_norm",
            if target.norm_topk_prob { 1.0 } else { 0.0 },
            false,
        ),
        ("dflash.expert_gating_func", 4.0, false),
        (
            "dflash.attention.output_group_count",
            target.o_groups as f64,
            false,
        ),
        (
            "dflash.attention.output_lora_rank",
            target.o_lora_rank as f64,
            false,
        ),
        (
            "dflash.hyper_connection.count",
            target.hc_count as f64,
            false,
        ),
        (
            "dflash.hyper_connection.sinkhorn_iterations",
            target.hc_iters as f64,
            false,
        ),
        ("dflash.hyper_connection.epsilon", target.hc_eps, true),
        ("dflash.hyper_connection.single_pass", 1.0, false),
        ("dflash.block_size", DSPARK_BLOCK_SIZE as f64, false),
        ("dflash.sample_from_anchor", 1.0, false),
        ("dflash.has_confidence_head", 1.0, false),
    ];
    for (key, exp, is_f32) in required {
        check_dflash_num(gguf, key, exp, is_f32)?;
    }
    if let Some(noise) = expected_noise_token {
        check_dflash_num(gguf, "tokenizer.ggml.mask_token_id", noise as f64, false)?;
    }
    check_dflash_int_array(gguf, "dflash.target_layers", &[37, 38, 39])?;
    check_dflash_int_array(gguf, "dflash.attention.compress_ratios", &[0, 0, 0])?;
    for key in ["dflash.swiglu_clamp_exp", "dflash.swiglu_clamp_shexp"] {
        let arr = gguf
            .meta(key)
            .and_then(GgufValue::as_array)
            .ok_or_else(|| FormatError::Invalid(format!("DSpark GGUF: missing {key}")))?;
        if arr.values.len() != DSPARK_STAGE_COUNT {
            return Err(FormatError::Invalid(format!(
                "DSpark GGUF: {key} length {} != {DSPARK_STAGE_COUNT}",
                arr.values.len()
            )));
        }
        for item in &arr.values {
            let v = gguf_val_as_f64(item).ok_or_else(|| {
                FormatError::Invalid(format!("DSpark GGUF: non-numeric entry in {key}"))
            })?;
            if (v as f32) != (target.swiglu_limit as f32) {
                return Err(FormatError::Invalid(format!(
                    "DSpark GGUF: incompatible {key} value {v} != {}",
                    target.swiglu_limit
                )));
            }
        }
    }
    Ok(())
}

impl DSparkGgufMeta {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, FormatError> {
        Self::parse_inner(gguf, None, None)
    }

    pub fn from_gguf_for_target(
        gguf: &GgufFile,
        target: &DeepSeek41GgufMeta,
        expected_noise_token: Option<u32>,
    ) -> Result<Self, FormatError> {
        Self::parse_inner(gguf, Some(target), expected_noise_token)
    }

    fn parse_inner(
        gguf: &GgufFile,
        target: Option<&DeepSeek41GgufMeta>,
        expected_noise_token: Option<u32>,
    ) -> Result<Self, FormatError> {
        let arch = gguf.architecture().ok_or_else(|| {
            FormatError::Invalid("DSpark GGUF: missing general.architecture".into())
        })?;
        let format = if arch.eq_ignore_ascii_case("deepseek41-sidecar") {
            DSparkGgufFormat::DeepSeek41Sidecar
        } else if arch.eq_ignore_ascii_case("dflash") {
            DSparkGgufFormat::DFlash
        } else {
            return Err(FormatError::Invalid(format!(
                "DSpark GGUF: unsupported architecture '{arch}' (expected deepseek41-sidecar or dflash)"
            )));
        };

        let (vision_config, image_token_id) = parse_sidecar_vision_meta(gguf)?;
        let mask_token_id = gguf
            .meta("tokenizer.ggml.mask_token_id")
            .and_then(gguf_val_as_u32);

        match format {
            DSparkGgufFormat::DFlash => {
                if let Some(t) = target {
                    validate_dflash_metadata_against_target(gguf, t, expected_noise_token)?;
                } else {
                    check_dflash_num(gguf, "dflash.block_count", DSPARK_STAGE_COUNT as f64, false)?;
                    check_dflash_num(gguf, "dflash.attention.head_count_kv", 1.0, false)?;
                    check_dflash_num(gguf, "dflash.attention.sliding_window", 128.0, false)?;
                    check_dflash_num(
                        gguf,
                        "dflash.expert_count",
                        DSPARK_EXPERT_COUNT as f64,
                        false,
                    )?;
                    check_dflash_num(
                        gguf,
                        "dflash.expert_used_count",
                        DSPARK_EXPERT_USED_COUNT as f64,
                        false,
                    )?;
                    check_dflash_num(gguf, "dflash.expert_gating_func", 4.0, false)?;
                    check_dflash_num(gguf, "dflash.block_size", DSPARK_BLOCK_SIZE as f64, false)?;
                    check_dflash_num(gguf, "dflash.has_confidence_head", 1.0, false)?;
                    check_dflash_int_array(gguf, "dflash.target_layers", &[37, 38, 39])?;
                    check_dflash_int_array(gguf, "dflash.attention.compress_ratios", &[0, 0, 0])?;
                }
                let geom = match target {
                    Some(t) => DerivedGeom::from_target(t, DSPARK_EXPERT_COUNT),
                    None => derive_dflash_geom(gguf)?,
                };
                let expected = build_dflash_expected_specs(&geom);
                let mut seen = BTreeSet::new();
                let mut bindings = Vec::with_capacity(expected.len());
                let mut has_mxfp4_experts = false;

                for tm in gguf.tensor_meta.values() {
                    let Some(spec) = expected.get(&tm.name) else {
                        return Err(FormatError::Invalid(format!(
                            "DSpark GGUF: unexpected tensor {}",
                            tm.name
                        )));
                    };
                    if !seen.insert(tm.name.clone()) {
                        return Err(FormatError::Invalid(format!(
                            "DSpark GGUF: duplicate tensor {}",
                            tm.name
                        )));
                    }
                    check_tensor_against_spec(tm, spec)?;
                    if spec.expert {
                        has_mxfp4_experts = true;
                    }
                    bindings.push(DSparkTensorBinding {
                        source: tm.name.clone(),
                        canonical: spec.canonical.clone(),
                        force_f32: spec.elementwise,
                    });
                }
                if seen.len() != expected.len() {
                    for name in expected.keys() {
                        if !seen.contains(name) {
                            return Err(FormatError::Invalid(format!(
                                "DSpark GGUF: missing tensor {name}"
                            )));
                        }
                    }
                }
                Ok(Self {
                    format,
                    mtp_blocks: vec![0, 1, 2],
                    hidden_size: geom.hidden_size,
                    head_dim: geom.head_dim,
                    num_attention_heads: geom.num_attention_heads,
                    q_lora_rank: geom.q_lora_rank,
                    o_groups: geom.o_groups,
                    o_lora_rank: geom.o_lora_rank,
                    moe_intermediate_size: geom.moe_intermediate_size,
                    hc_count: geom.hc_count,
                    vocab_size: geom.vocab_size,
                    expert_count: geom.expert_count,
                    expert_used_count: DSPARK_EXPERT_USED_COUNT,
                    block_size: DSPARK_BLOCK_SIZE,
                    target_layers: DSPARK_DEFAULT_TARGET_LAYERS.to_vec(),
                    mask_token_id,
                    has_mxfp4_experts,
                    has_vision_tensors: false,
                    vision_config,
                    image_token_id,
                    bindings,
                })
            }
            DSparkGgufFormat::DeepSeek41Sidecar => {
                let mtp_blocks = parse_mtp_blocks_meta(gguf)?;
                if mtp_blocks != [0, 1, 2] {
                    return Err(FormatError::Invalid(format!(
                        "DSpark GGUF: unsupported mtp_blocks {mtp_blocks:?} (expected [0, 1, 2])"
                    )));
                }
                let derived = derive_sidecar_geom(gguf, &mtp_blocks)?;
                if let Some(t) = target {
                    if derived.hidden_size != t.hidden_size
                        || derived.head_dim != t.head_dim
                        || derived.num_attention_heads != t.num_attention_heads
                        || derived.q_lora_rank != t.q_lora_rank
                        || derived.o_groups != t.o_groups
                        || derived.o_lora_rank != t.o_lora_rank
                        || derived.moe_intermediate_size != t.moe_intermediate_size
                        || derived.hc_count != t.hc_count
                        || derived.vocab_size != t.vocab_size
                    {
                        return Err(FormatError::Invalid(
                            "DSpark sidecar GGUF geometry does not match target DeepSeek41GgufMeta"
                                .into(),
                        ));
                    }
                    if let (Some(img_id), Some(target_img_id)) = (image_token_id, t.image_token_id)
                        && img_id != target_img_id
                    {
                        return Err(FormatError::Invalid(format!(
                            "DSpark sidecar image_token_id {img_id} != target {target_img_id}"
                        )));
                    }
                }
                let expected = build_sidecar_expected_specs(&derived, &mtp_blocks);
                let mut seen = BTreeSet::new();
                let mut bindings = Vec::new();
                let mut has_mxfp4_experts = false;
                let mut has_vision_tensors = false;

                for tm in gguf.tensor_meta.values() {
                    if tm.name.starts_with("vision.")
                        || tm.name.starts_with("aligner.")
                        || tm.name == "image_start"
                        || tm.name == "image_newline"
                        || tm.name == "image_end"
                    {
                        has_vision_tensors = true;
                        continue;
                    }
                    let Some(spec) = expected.get(&tm.name) else {
                        return Err(FormatError::Invalid(format!(
                            "DSpark sidecar GGUF: unexpected tensor {}",
                            tm.name
                        )));
                    };
                    if !seen.insert(tm.name.clone()) {
                        return Err(FormatError::Invalid(format!(
                            "DSpark sidecar GGUF: duplicate tensor {}",
                            tm.name
                        )));
                    }
                    check_tensor_against_spec(tm, spec)?;
                    if spec.expert {
                        has_mxfp4_experts = true;
                    }
                    bindings.push(DSparkTensorBinding {
                        source: tm.name.clone(),
                        canonical: spec.canonical.clone(),
                        force_f32: spec.elementwise,
                    });
                }
                for (name, spec) in &expected {
                    if !spec.optional && !seen.contains(name) {
                        return Err(FormatError::Invalid(format!(
                            "DSpark sidecar GGUF: missing required tensor {name}"
                        )));
                    }
                }
                let target_layers = target
                    .map(|t| {
                        if t.dspark_target_layers.is_empty() {
                            DSPARK_DEFAULT_TARGET_LAYERS.to_vec()
                        } else {
                            t.dspark_target_layers.clone()
                        }
                    })
                    .unwrap_or_else(|| DSPARK_DEFAULT_TARGET_LAYERS.to_vec());

                Ok(Self {
                    format,
                    mtp_blocks,
                    hidden_size: derived.hidden_size,
                    head_dim: derived.head_dim,
                    num_attention_heads: derived.num_attention_heads,
                    q_lora_rank: derived.q_lora_rank,
                    o_groups: derived.o_groups,
                    o_lora_rank: derived.o_lora_rank,
                    moe_intermediate_size: derived.moe_intermediate_size,
                    hc_count: derived.hc_count,
                    vocab_size: derived.vocab_size,
                    expert_count: derived.expert_count,
                    expert_used_count: DSPARK_EXPERT_USED_COUNT,
                    block_size: DSPARK_BLOCK_SIZE,
                    target_layers,
                    mask_token_id,
                    has_mxfp4_experts,
                    has_vision_tensors,
                    vision_config,
                    image_token_id,
                    bindings,
                })
            }
        }
    }

    pub fn validate_against_target(&self, target: &DeepSeek41GgufMeta) -> Result<(), FormatError> {
        if self.hidden_size != target.hidden_size
            || self.head_dim != target.head_dim
            || self.num_attention_heads != target.num_attention_heads
            || self.q_lora_rank != target.q_lora_rank
            || self.o_groups != target.o_groups
            || self.o_lora_rank != target.o_lora_rank
            || self.moe_intermediate_size != target.moe_intermediate_size
            || self.hc_count != target.hc_count
            || self.vocab_size != target.vocab_size
        {
            return Err(FormatError::Invalid(
                "DSpark GGUF geometry does not match target DeepSeek41GgufMeta".into(),
            ));
        }
        if let (Some(a), Some(b)) = (self.image_token_id, target.image_token_id)
            && a != b
        {
            return Err(FormatError::Invalid(format!(
                "DSpark GGUF image_token_id {a} != target {b}"
            )));
        }
        Ok(())
    }

    pub fn binding_for_canonical(&self, canonical: &str) -> Option<&DSparkTensorBinding> {
        self.bindings.iter().find(|b| b.canonical == canonical)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeepSeek41YarnParams, GgufValueType};

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv(buf: &mut Vec<u8>, key: &str, vtype: GgufValueType, payload: &[u8]) {
        push_str(buf, key);
        buf.extend_from_slice(&(vtype as u32).to_le_bytes());
        buf.extend_from_slice(payload);
    }

    fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        let mut payload = Vec::new();
        push_str(&mut payload, val);
        push_kv(buf, key, GgufValueType::String, &payload);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        push_kv(buf, key, GgufValueType::U32, &val.to_le_bytes());
    }

    fn push_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
        push_kv(buf, key, GgufValueType::F32, &val.to_le_bytes());
    }

    fn push_kv_u32_arr(buf: &mut Vec<u8>, key: &str, vals: &[u32]) {
        let mut payload = Vec::new();
        payload.extend_from_slice(&(GgufValueType::U32 as u32).to_le_bytes());
        payload.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        push_kv(buf, key, GgufValueType::Array, &payload);
    }

    fn push_kv_f32_arr(buf: &mut Vec<u8>, key: &str, vals: &[f32]) {
        let mut payload = Vec::new();
        payload.extend_from_slice(&(GgufValueType::F32 as u32).to_le_bytes());
        payload.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        push_kv(buf, key, GgufValueType::Array, &payload);
    }

    fn push_tensor_info(buf: &mut Vec<u8>, name: &str, dims: &[u64], ggml_type: u32, off: u64) {
        push_str(buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ggml_type.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }

    fn synthetic_target_meta() -> DeepSeek41GgufMeta {
        DeepSeek41GgufMeta {
            architecture: "deepseek41".into(),
            hidden_size: 128,
            num_layers: 40,
            num_nextn_predict_layers: 3,
            num_attention_heads: 4,
            num_kv_heads: 1,
            head_dim: 64,
            rope_dim: 64,
            q_lora_rank: 64,
            o_lora_rank: 32,
            o_groups: 2,
            sliding_window: 128,
            num_experts: 16,
            num_experts_per_tok: 2,
            moe_intermediate_size: 128,
            num_shared_experts: 1,
            weights_scale: 1.5,
            norm_topk_prob: true,
            scoring_func: "sqrtsoftplus".into(),
            swiglu_limit: 10.0,
            hc_count: 4,
            hc_iters: 20,
            hc_eps: 1e-6,
            rms_norm_eps: 1e-6,
            attn_o_fp8: true,
            indexer_heads: 4,
            indexer_head_dim: 32,
            indexer_topk: 64,
            candidate_source_layer: None,
            candidate_topk_blocks: 0,
            candidate_block_size: 0,
            yarn: DeepSeek41YarnParams {
                rope_theta: 10000.0,
                compress_rope_theta: 160000.0,
                factor: 16.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                original_max_position_embeddings: 65536,
            },
            vocab_size: 512,
            max_position_embeddings: 8192,
            compress_ratios: vec![0; 40],
            kv_sources: Vec::new(),
            index_sources: Vec::new(),
            engram_layers: Vec::new(),
            engram_rows: Vec::new(),
            engram_heads: 4,
            engram_head_dim: 32,
            engram_max_ngram_size: 3,
            engram_pad_id: 0,
            engram_compressed_vocab_size: 64,
            engram_encoding: String::new(),
            engram_token_map: Vec::new(),
            engram_primes: Vec::new(),
            engram_multipliers: Vec::new(),
            dspark_target_layers: vec![37, 38, 39],
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            image_token_id: Some(500),
        }
    }

    fn write_synthetic_sidecar_gguf(
        path: &std::path::Path,
        target: &DeepSeek41GgufMeta,
        include_vision: bool,
    ) {
        let d = target.hidden_size as u64;
        let nh = target.num_attention_heads as u64;
        let dh = target.head_dim as u64;
        let rq = target.q_lora_rank as u64;
        let og = target.o_groups as u64;
        let ol = target.o_lora_rank as u64;
        let ff = target.moe_intermediate_size as u64;
        let hc = target.hc_count as u64;
        let mix = (2 + hc) * hc;
        let vocab = target.vocab_size as u64;
        let ne = DSPARK_EXPERT_COUNT as u64;

        let mut tensors: Vec<(String, Vec<u64>, u32)> = vec![
            ("mtp.0.main_proj.weight".into(), vec![3 * d, d], 0),
            ("mtp.0.main_norm.weight".into(), vec![d], 0),
            ("mtp.2.norm.weight".into(), vec![d], 0),
            (
                "mtp.2.markov_head.embed.weight".into(),
                vec![DSPARK_MARKOV_DIM as u64, vocab],
                0,
            ),
            (
                "mtp.2.markov_head.head.weight".into(),
                vec![DSPARK_MARKOV_DIM as u64, vocab],
                0,
            ),
            (
                "mtp.2.confidence_head.proj.weight".into(),
                vec![d + DSPARK_MARKOV_DIM as u64, 1],
                0,
            ),
        ];
        for s in 0..3 {
            let p = format!("mtp.{s}.");
            tensors.extend([
                (format!("{p}attn.attn_sink"), vec![nh], 0),
                (format!("{p}attn.kv_norm.weight"), vec![dh], 0),
                (format!("{p}attn.q_norm.weight"), vec![rq], 0),
                (format!("{p}attn.wkv.weight"), vec![d, dh], 0),
                (
                    format!("{p}attn.wo_a.weight"),
                    vec![nh * dh / og, og * ol],
                    0,
                ),
                (format!("{p}attn.wo_b.weight"), vec![og * ol, d], 0),
                (format!("{p}attn.wq_a.weight"), vec![d, rq], 0),
                (format!("{p}attn.wq_b.weight"), vec![rq, nh * dh], 0),
                (format!("{p}attn_norm.weight"), vec![d], 0),
                (format!("{p}ffn_norm.weight"), vec![d], 0),
                (format!("{p}ffn.gate.bias"), vec![ne], 0),
                (format!("{p}ffn.gate.bias_vl"), vec![ne], 0),
                (format!("{p}ffn.gate.weight"), vec![d, ne], 8),
                (format!("{p}ffn.shared_experts.w1.weight"), vec![d, ff], 0),
                (format!("{p}ffn.shared_experts.w2.weight"), vec![ff, d], 0),
                (format!("{p}ffn.shared_experts.w3.weight"), vec![d, ff], 0),
                (format!("{p}hc_attn_fn"), vec![hc * d, mix], 0),
                (format!("{p}hc_attn_base"), vec![mix], 0),
                (format!("{p}hc_attn_scale"), vec![3], 0),
                (format!("{p}hc_ffn_fn"), vec![hc * d, mix], 0),
                (format!("{p}hc_ffn_base"), vec![mix], 0),
                (format!("{p}hc_ffn_scale"), vec![3], 0),
            ]);
        }
        if include_vision {
            tensors.push(("image_start".into(), vec![d], 0));
            tensors.push(("image_end".into(), vec![d], 0));
            tensors.push(("image_newline".into(), vec![d], 0));
        }

        let kv_count = if include_vision { 4u64 } else { 2u64 };
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());

        push_kv_str(&mut buf, "general.architecture", "deepseek41-sidecar");
        push_kv_u32_arr(&mut buf, "deepseek41.sidecar.mtp_blocks", &[0, 1, 2]);
        if include_vision {
            push_kv_str(
                &mut buf,
                "deepseek41.sidecar.vision_config",
                r#"{"model_type":"deepseek_v41_vision","num_hidden_layers":4,"hidden_size":128,"num_attention_heads":4,"intermediate_size":256,"patch_size":14,"rope_theta":10000,"downsample_ratio":3,"max_image_tokens":1024}"#,
            );
            push_kv_u32(&mut buf, "deepseek41.sidecar.image_token_id", 500);
        }

        let mut off = 0u64;
        for (name, dims, tt) in &tensors {
            push_tensor_info(&mut buf, name, dims, *tt, off);
            let elems: u64 = dims.iter().product();
            let bytes = if *tt == 8 {
                (elems / 32) * 34
            } else {
                elems * 4
            };
            off = (off + bytes + 31) & !31;
        }
        let aligned = (buf.len() + 31) & !31;
        buf.resize(aligned + off as usize, 0);
        std::fs::write(path, buf).unwrap();
    }

    fn write_synthetic_dflash_gguf(path: &std::path::Path, target: &DeepSeek41GgufMeta) {
        let d = target.hidden_size as u64;
        let nh = target.num_attention_heads as u64;
        let dh = target.head_dim as u64;
        let rq = target.q_lora_rank as u64;
        let og = target.o_groups as u64;
        let ol = target.o_lora_rank as u64;
        let ff = target.moe_intermediate_size as u64;
        let hc = target.hc_count as u64;
        let mix = (2 + hc) * hc;
        let vocab = target.vocab_size as u64;
        let ne = DSPARK_EXPERT_COUNT as u64;

        let mut tensors: Vec<(String, Vec<u64>, u32)> = vec![
            ("fc.weight".into(), vec![3 * d, d], 0),
            ("enc.output_norm.weight".into(), vec![d], 0),
            ("output_norm.weight".into(), vec![d], 0),
            (
                "markov_w1.weight".into(),
                vec![DSPARK_MARKOV_DIM as u64, vocab],
                0,
            ),
            (
                "markov_w2.weight".into(),
                vec![DSPARK_MARKOV_DIM as u64, vocab],
                0,
            ),
            (
                "conf_proj.weight".into(),
                vec![d + DSPARK_MARKOV_DIM as u64, 1],
                0,
            ),
        ];
        for s in 0..3 {
            let p = format!("blk.{s}.");
            tensors.extend([
                (format!("{p}attn_sinks.weight"), vec![nh], 0),
                (format!("{p}attn_kv_a_norm.weight"), vec![dh], 0),
                (format!("{p}attn_q_a_norm.weight"), vec![rq], 0),
                (format!("{p}attn_kv.weight"), vec![d, dh], 0),
                (
                    format!("{p}attn_output_a.weight"),
                    vec![nh * dh / og, ol, og],
                    0,
                ),
                (format!("{p}attn_output_b.weight"), vec![og * ol, d], 0),
                (format!("{p}attn_q_a.weight"), vec![d, rq], 0),
                (format!("{p}attn_q_b.weight"), vec![rq, nh * dh], 0),
                (format!("{p}attn_norm.weight"), vec![d], 0),
                (format!("{p}ffn_norm.weight"), vec![d], 0),
                (format!("{p}exp_probs_b.bias"), vec![ne], 0),
                (format!("{p}ffn_gate_inp.weight"), vec![d, ne], 0),
                (format!("{p}ffn_gate_exps.weight"), vec![d, ff, ne], 39),
                (format!("{p}ffn_down_exps.weight"), vec![ff, d, ne], 39),
                (format!("{p}ffn_up_exps.weight"), vec![d, ff, ne], 39),
                (format!("{p}ffn_gate_shexp.weight"), vec![d, ff], 0),
                (format!("{p}ffn_down_shexp.weight"), vec![ff, d], 0),
                (format!("{p}ffn_up_shexp.weight"), vec![d, ff], 0),
                (format!("{p}hc_attn_fn.weight"), vec![hc * d, mix], 0),
                (format!("{p}hc_attn_base.weight"), vec![mix], 0),
                (format!("{p}hc_attn_scale.weight"), vec![3], 0),
                (format!("{p}hc_ffn_fn.weight"), vec![hc * d, mix], 0),
                (format!("{p}hc_ffn_base.weight"), vec![mix], 0),
                (format!("{p}hc_ffn_scale.weight"), vec![3], 0),
            ]);
        }

        let mut kv_buf = Vec::new();
        let mut kv_count = 0u64;
        push_kv_str(&mut kv_buf, "general.architecture", "dflash");
        kv_count += 1;
        for (k, v) in [
            ("dflash.block_count", 3u32),
            (
                "dflash.context_length",
                target.max_position_embeddings as u32,
            ),
            ("dflash.embedding_length", target.hidden_size as u32),
            (
                "dflash.feed_forward_length",
                target.moe_intermediate_size as u32,
            ),
            (
                "dflash.attention.head_count",
                target.num_attention_heads as u32,
            ),
            ("dflash.attention.head_count_kv", 1),
            ("dflash.attention.key_length", target.head_dim as u32),
            ("dflash.attention.value_length", target.head_dim as u32),
            ("dflash.rope.dimension_count", target.rope_dim as u32),
            ("dflash.attention.q_lora_rank", target.q_lora_rank as u32),
            ("dflash.attention.sliding_window", 128),
            ("dflash.expert_count", DSPARK_EXPERT_COUNT as u32),
            ("dflash.expert_used_count", DSPARK_EXPERT_USED_COUNT as u32),
            (
                "dflash.expert_feed_forward_length",
                target.moe_intermediate_size as u32,
            ),
            ("dflash.expert_shared_count", 1),
            ("dflash.expert_weights_norm", 1),
            ("dflash.expert_gating_func", 4),
            (
                "dflash.attention.output_group_count",
                target.o_groups as u32,
            ),
            (
                "dflash.attention.output_lora_rank",
                target.o_lora_rank as u32,
            ),
            ("dflash.hyper_connection.count", target.hc_count as u32),
            (
                "dflash.hyper_connection.sinkhorn_iterations",
                target.hc_iters as u32,
            ),
            ("dflash.hyper_connection.single_pass", 1),
            ("dflash.block_size", 5),
            ("dflash.sample_from_anchor", 1),
            ("dflash.has_confidence_head", 1),
            ("tokenizer.ggml.mask_token_id", 2),
        ] {
            push_kv_u32(&mut kv_buf, k, v);
            kv_count += 1;
        }
        for (k, v) in [
            ("dflash.rope.freq_base", target.yarn.rope_theta as f32),
            (
                "dflash.attention.layer_norm_rms_epsilon",
                target.rms_norm_eps as f32,
            ),
            ("dflash.expert_weights_scale", target.weights_scale as f32),
            ("dflash.hyper_connection.epsilon", target.hc_eps as f32),
        ] {
            push_kv_f32(&mut kv_buf, k, v);
            kv_count += 1;
        }
        push_kv_u32_arr(&mut kv_buf, "dflash.target_layers", &[37, 38, 39]);
        push_kv_u32_arr(&mut kv_buf, "dflash.attention.compress_ratios", &[0, 0, 0]);
        push_kv_f32_arr(&mut kv_buf, "dflash.swiglu_clamp_exp", &[10.0, 10.0, 10.0]);
        push_kv_f32_arr(
            &mut kv_buf,
            "dflash.swiglu_clamp_shexp",
            &[10.0, 10.0, 10.0],
        );
        kv_count += 4;

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());
        buf.extend_from_slice(&kv_buf);

        let mut off = 0u64;
        for (name, dims, tt) in &tensors {
            push_tensor_info(&mut buf, name, dims, *tt, off);
            let elems: u64 = dims.iter().product();
            let bytes = if *tt == 39 {
                (elems / 32) * 17
            } else {
                elems * 4
            };
            off = (off + bytes + 31) & !31;
        }
        let aligned = (buf.len() + 31) & !31;
        buf.resize(aligned + off as usize, 0);
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn parse_sidecar_and_dflash_dspark_ggufs() {
        let target = synthetic_target_meta();
        let dir =
            std::env::temp_dir().join(format!("caldera_dspark_gguf_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let sidecar_path = dir.join("sidecar.gguf");
        write_synthetic_sidecar_gguf(&sidecar_path, &target, true);
        let sidecar_gguf = GgufFile::open(&sidecar_path).unwrap();
        assert!(is_dspark_gguf(&sidecar_gguf));
        let sidecar_meta =
            DSparkGgufMeta::from_gguf_for_target(&sidecar_gguf, &target, None).unwrap();
        assert_eq!(sidecar_meta.format, DSparkGgufFormat::DeepSeek41Sidecar);
        assert_eq!(sidecar_meta.mtp_blocks, vec![0, 1, 2]);
        assert!(sidecar_meta.has_vision_tensors);
        assert_eq!(sidecar_meta.image_token_id, Some(500));
        let vc = sidecar_meta.vision_config.as_ref().unwrap();
        assert_eq!(vc.num_hidden_layers, 4);
        assert_eq!(vc.patch_size, 14);
        assert!(
            sidecar_meta
                .binding_for_canonical("mtp.0.main_proj.weight")
                .is_some()
        );

        let dflash_path = dir.join("dflash.gguf");
        write_synthetic_dflash_gguf(&dflash_path, &target);
        let dflash_gguf = GgufFile::open(&dflash_path).unwrap();
        assert!(is_dspark_gguf(&dflash_gguf));
        let dflash_meta =
            DSparkGgufMeta::from_gguf_for_target(&dflash_gguf, &target, Some(2)).unwrap();
        assert_eq!(dflash_meta.format, DSparkGgufFormat::DFlash);
        assert!(dflash_meta.has_mxfp4_experts);
        assert_eq!(dflash_meta.mask_token_id, Some(2));
        assert_eq!(
            dflash_meta
                .binding_for_canonical("mtp.0.main_proj.weight")
                .unwrap()
                .source,
            "fc.weight"
        );
        assert_eq!(
            dflash_meta
                .binding_for_canonical("mtp.2.confidence_head.proj.weight")
                .unwrap()
                .source,
            "conf_proj.weight"
        );
        assert!(DSparkGgufMeta::from_gguf_for_target(&dflash_gguf, &target, Some(99)).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
