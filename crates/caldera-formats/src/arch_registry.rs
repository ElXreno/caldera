use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArchFamily {
    Mistral5,
    MuseGlimmer,
    Qwen4,
    DeepSeekMla,
    Gemma4,
    DenseGqa,
    HybridRecurrent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AttentionKind {
    FullGqa,
    SlidingWindowGqa,
    SparseIndexerDsa,
    MlaLatent,
    SharedKvGqa,
    CompressedQsa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RecurrentKind {
    None,
    GatedDeltaProduct,
    GatedDeltaNet,
    KimiDeltaAttention,
    LinearAttention,
    SsmConv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PosEncodingKind {
    Rope1D,
    MRope3D,
    DecoupledRopeMla,
    SlidingLocalGlobalRope,
    PartialRope,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DefaultKvSlotHint {
    SeparateKv,
    SharedKv,
    MlaLatent,
    CompressedLatent,
    SparseIndexer,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchDescriptor {
    pub canonical_name: String,
    pub aliases: Vec<String>,
    pub family: ArchFamily,
    pub attention: AttentionKind,
    pub recurrent: RecurrentKind,
    pub pos_encoding: PosEncodingKind,
    pub default_kv_slot: DefaultKvSlotHint,
    pub default_dialect_hint: String,
    pub is_moe: bool,
}

fn normalize_arch_key(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    let stripped = trimmed
        .strip_suffix("forcausallm")
        .or_else(|| trimmed.strip_suffix("forconditionalgeneration"))
        .unwrap_or(&trimmed);
    stripped.replace(['-', '.', ' '], "_")
}

#[derive(Debug, Clone)]
pub struct BasaltArchRegistry {
    entries: Vec<ArchDescriptor>,
    index: BTreeMap<String, usize>,
}

impl Default for BasaltArchRegistry {
    fn default() -> Self {
        Self::builtin()
    }
}

impl BasaltArchRegistry {
    pub fn empty() -> Self {
        Self {
            entries: Vec::new(),
            index: BTreeMap::new(),
        }
    }

    pub fn builtin() -> Self {
        let mut reg = Self::empty();
        let table = [
            ArchDescriptor {
                canonical_name: "mistral5".to_string(),
                aliases: vec!["mistral_5".to_string(), "mistral5_nano".to_string()],
                family: ArchFamily::Mistral5,
                attention: AttentionKind::SparseIndexerDsa,
                recurrent: RecurrentKind::GatedDeltaProduct,
                pos_encoding: PosEncodingKind::Rope1D,
                default_kv_slot: DefaultKvSlotHint::SparseIndexer,
                default_dialect_hint: "mistral_tekken".to_string(),
                is_moe: true,
            },
            ArchDescriptor {
                canonical_name: "muse_glimmer".to_string(),
                aliases: vec!["museglimmer".to_string(), "glimmer".to_string()],
                family: ArchFamily::MuseGlimmer,
                attention: AttentionKind::SlidingWindowGqa,
                recurrent: RecurrentKind::None,
                pos_encoding: PosEncodingKind::Rope1D,
                default_kv_slot: DefaultKvSlotHint::SeparateKv,
                default_dialect_hint: "muse_glimmer".to_string(),
                is_moe: false,
            },
            ArchDescriptor {
                canonical_name: "qwen4".to_string(),
                aliases: vec![
                    "qwen4exp".to_string(),
                    "qwen4_moe".to_string(),
                    "qwen4moe".to_string(),
                    "qwen3_8_flash_next".to_string(),
                    "qwen3.8-flash-next".to_string(),
                ],
                family: ArchFamily::Qwen4,
                attention: AttentionKind::CompressedQsa,
                recurrent: RecurrentKind::GatedDeltaNet,
                pos_encoding: PosEncodingKind::MRope3D,
                default_kv_slot: DefaultKvSlotHint::CompressedLatent,
                default_dialect_hint: "qwen_json".to_string(),
                is_moe: true,
            },
            ArchDescriptor {
                canonical_name: "qwen3_5".to_string(),
                aliases: vec![
                    "qwen3.5".to_string(),
                    "qwen35".to_string(),
                    "qwen35moe".to_string(),
                    "qwen3_5_moe".to_string(),
                    "qwen3_next".to_string(),
                    "qwen3next".to_string(),
                ],
                family: ArchFamily::HybridRecurrent,
                attention: AttentionKind::FullGqa,
                recurrent: RecurrentKind::GatedDeltaNet,
                pos_encoding: PosEncodingKind::PartialRope,
                default_kv_slot: DefaultKvSlotHint::SeparateKv,
                default_dialect_hint: "qwen_xml".to_string(),
                is_moe: true,
            },
            ArchDescriptor {
                canonical_name: "deepseek_v4".to_string(),
                aliases: vec![
                    "deepseek_v3".to_string(),
                    "deepseek_v32".to_string(),
                    "deepseek2".to_string(),
                    "deepseek".to_string(),
                    "deepseekv3".to_string(),
                    "deepseekv4".to_string(),
                ],
                family: ArchFamily::DeepSeekMla,
                attention: AttentionKind::MlaLatent,
                recurrent: RecurrentKind::None,
                pos_encoding: PosEncodingKind::DecoupledRopeMla,
                default_kv_slot: DefaultKvSlotHint::MlaLatent,
                default_dialect_hint: "deepseek_dsml".to_string(),
                is_moe: true,
            },
            ArchDescriptor {
                canonical_name: "deepseek_v41".to_string(),
                aliases: vec![
                    "deepseek41".to_string(),
                    "deepseek_v4_1".to_string(),
                    "deepseekv41".to_string(),
                ],
                family: ArchFamily::DeepSeekMla,
                attention: AttentionKind::MlaLatent,
                recurrent: RecurrentKind::None,
                pos_encoding: PosEncodingKind::DecoupledRopeMla,
                default_kv_slot: DefaultKvSlotHint::MlaLatent,
                default_dialect_hint: "deepseek_v41_dsml".to_string(),
                is_moe: true,
            },
            ArchDescriptor {
                canonical_name: "gemma4".to_string(),
                aliases: vec![
                    "gemma_4".to_string(),
                    "gemma3".to_string(),
                    "gemma3_text".to_string(),
                    "gemma4_text".to_string(),
                ],
                family: ArchFamily::Gemma4,
                attention: AttentionKind::SharedKvGqa,
                recurrent: RecurrentKind::None,
                pos_encoding: PosEncodingKind::SlidingLocalGlobalRope,
                default_kv_slot: DefaultKvSlotHint::SharedKv,
                default_dialect_hint: "gemma4".to_string(),
                is_moe: false,
            },
            ArchDescriptor {
                canonical_name: "llama".to_string(),
                aliases: vec!["llama3".to_string(), "llama4".to_string()],
                family: ArchFamily::DenseGqa,
                attention: AttentionKind::FullGqa,
                recurrent: RecurrentKind::None,
                pos_encoding: PosEncodingKind::Rope1D,
                default_kv_slot: DefaultKvSlotHint::SeparateKv,
                default_dialect_hint: "llama_json".to_string(),
                is_moe: false,
            },
            ArchDescriptor {
                canonical_name: "qwen2".to_string(),
                aliases: vec![
                    "qwen2moe".to_string(),
                    "qwen2_moe".to_string(),
                    "qwen2_vl".to_string(),
                    "qwen2_5_vl".to_string(),
                ],
                family: ArchFamily::DenseGqa,
                attention: AttentionKind::FullGqa,
                recurrent: RecurrentKind::None,
                pos_encoding: PosEncodingKind::Rope1D,
                default_kv_slot: DefaultKvSlotHint::SeparateKv,
                default_dialect_hint: "qwen_json".to_string(),
                is_moe: false,
            },
            ArchDescriptor {
                canonical_name: "qwen3".to_string(),
                aliases: vec!["qwen3moe".to_string(), "qwen3_moe".to_string()],
                family: ArchFamily::DenseGqa,
                attention: AttentionKind::FullGqa,
                recurrent: RecurrentKind::None,
                pos_encoding: PosEncodingKind::Rope1D,
                default_kv_slot: DefaultKvSlotHint::SeparateKv,
                default_dialect_hint: "qwen_xml".to_string(),
                is_moe: false,
            },
            ArchDescriptor {
                canonical_name: "mistral".to_string(),
                aliases: vec![
                    "mistral3".to_string(),
                    "mixtral".to_string(),
                    "ministral".to_string(),
                ],
                family: ArchFamily::DenseGqa,
                attention: AttentionKind::SlidingWindowGqa,
                recurrent: RecurrentKind::None,
                pos_encoding: PosEncodingKind::Rope1D,
                default_kv_slot: DefaultKvSlotHint::SeparateKv,
                default_dialect_hint: "mistral_tekken".to_string(),
                is_moe: false,
            },
            ArchDescriptor {
                canonical_name: "inkling2".to_string(),
                aliases: vec!["inkling_2".to_string()],
                family: ArchFamily::HybridRecurrent,
                attention: AttentionKind::FullGqa,
                recurrent: RecurrentKind::SsmConv,
                pos_encoding: PosEncodingKind::Rope1D,
                default_kv_slot: DefaultKvSlotHint::SeparateKv,
                default_dialect_hint: "inkling2".to_string(),
                is_moe: true,
            },
            ArchDescriptor {
                canonical_name: "hy4".to_string(),
                aliases: vec!["hunyuan4".to_string(), "hy_4".to_string()],
                family: ArchFamily::HybridRecurrent,
                attention: AttentionKind::FullGqa,
                recurrent: RecurrentKind::LinearAttention,
                pos_encoding: PosEncodingKind::Rope1D,
                default_kv_slot: DefaultKvSlotHint::SeparateKv,
                default_dialect_hint: "hy4".to_string(),
                is_moe: true,
            },
            ArchDescriptor {
                canonical_name: "ernie55".to_string(),
                aliases: vec!["ernie_5_5".to_string(), "ernie4_5".to_string()],
                family: ArchFamily::DenseGqa,
                attention: AttentionKind::FullGqa,
                recurrent: RecurrentKind::None,
                pos_encoding: PosEncodingKind::Rope1D,
                default_kv_slot: DefaultKvSlotHint::SeparateKv,
                default_dialect_hint: "ernie55".to_string(),
                is_moe: true,
            },
            ArchDescriptor {
                canonical_name: "glm53".to_string(),
                aliases: vec![
                    "glm_5_3".to_string(),
                    "glm4".to_string(),
                    "glm4_moe".to_string(),
                ],
                family: ArchFamily::DenseGqa,
                attention: AttentionKind::FullGqa,
                recurrent: RecurrentKind::None,
                pos_encoding: PosEncodingKind::PartialRope,
                default_kv_slot: DefaultKvSlotHint::SeparateKv,
                default_dialect_hint: "glm53".to_string(),
                is_moe: true,
            },
            ArchDescriptor {
                canonical_name: "kimi_linear".to_string(),
                aliases: vec!["kda".to_string(), "kimi_kda".to_string()],
                family: ArchFamily::HybridRecurrent,
                attention: AttentionKind::FullGqa,
                recurrent: RecurrentKind::KimiDeltaAttention,
                pos_encoding: PosEncodingKind::Rope1D,
                default_kv_slot: DefaultKvSlotHint::SeparateKv,
                default_dialect_hint: "qwen_json".to_string(),
                is_moe: true,
            },
            ArchDescriptor {
                canonical_name: "minimax_m3".to_string(),
                aliases: vec![
                    "minimax_m3_1".to_string(),
                    "minimax_m2".to_string(),
                    "minimax".to_string(),
                ],
                family: ArchFamily::HybridRecurrent,
                attention: AttentionKind::FullGqa,
                recurrent: RecurrentKind::None,
                pos_encoding: PosEncodingKind::Rope1D,
                default_kv_slot: DefaultKvSlotHint::SeparateKv,
                default_dialect_hint: "qwen_json".to_string(),
                is_moe: true,
            },
            ArchDescriptor {
                canonical_name: "lfm3".to_string(),
                aliases: vec!["lfm2".to_string(), "lfm".to_string()],
                family: ArchFamily::HybridRecurrent,
                attention: AttentionKind::SlidingWindowGqa,
                recurrent: RecurrentKind::SsmConv,
                pos_encoding: PosEncodingKind::Rope1D,
                default_kv_slot: DefaultKvSlotHint::SeparateKv,
                default_dialect_hint: "qwen_json".to_string(),
                is_moe: false,
            },
        ];
        for desc in table {
            reg.register(desc);
        }
        reg
    }

    pub fn register(&mut self, desc: ArchDescriptor) {
        let idx = self.entries.len();
        self.index
            .insert(normalize_arch_key(&desc.canonical_name), idx);
        for alias in &desc.aliases {
            self.index.insert(normalize_arch_key(alias), idx);
        }
        self.entries.push(desc);
    }

    pub fn lookup(&self, arch: &str) -> Option<&ArchDescriptor> {
        let key = normalize_arch_key(arch);
        self.index.get(&key).and_then(|&idx| self.entries.get(idx))
    }

    pub fn all(&self) -> &[ArchDescriptor] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_registry_resolves_all_expected_architectures() {
        let reg = BasaltArchRegistry::builtin();
        assert!(reg.len() >= 12);

        let cases = [
            (
                "mistral5",
                ArchFamily::Mistral5,
                DefaultKvSlotHint::SparseIndexer,
                "mistral_tekken",
            ),
            (
                "Mistral-5",
                ArchFamily::Mistral5,
                DefaultKvSlotHint::SparseIndexer,
                "mistral_tekken",
            ),
            (
                "muse_glimmer",
                ArchFamily::MuseGlimmer,
                DefaultKvSlotHint::SeparateKv,
                "muse_glimmer",
            ),
            (
                "museglimmer",
                ArchFamily::MuseGlimmer,
                DefaultKvSlotHint::SeparateKv,
                "muse_glimmer",
            ),
            (
                "qwen4",
                ArchFamily::Qwen4,
                DefaultKvSlotHint::CompressedLatent,
                "qwen_json",
            ),
            (
                "qwen4exp",
                ArchFamily::Qwen4,
                DefaultKvSlotHint::CompressedLatent,
                "qwen_json",
            ),
            (
                "qwen3_8_flash_next",
                ArchFamily::Qwen4,
                DefaultKvSlotHint::CompressedLatent,
                "qwen_json",
            ),
            (
                "Qwen3.8-Flash-Next",
                ArchFamily::Qwen4,
                DefaultKvSlotHint::CompressedLatent,
                "qwen_json",
            ),
            (
                "qwen3_5",
                ArchFamily::HybridRecurrent,
                DefaultKvSlotHint::SeparateKv,
                "qwen_xml",
            ),
            (
                "qwen35moe",
                ArchFamily::HybridRecurrent,
                DefaultKvSlotHint::SeparateKv,
                "qwen_xml",
            ),
            (
                "Qwen35MoeForCausalLM",
                ArchFamily::HybridRecurrent,
                DefaultKvSlotHint::SeparateKv,
                "qwen_xml",
            ),
            (
                "qwen3next",
                ArchFamily::HybridRecurrent,
                DefaultKvSlotHint::SeparateKv,
                "qwen_xml",
            ),
            (
                "deepseek_v3",
                ArchFamily::DeepSeekMla,
                DefaultKvSlotHint::MlaLatent,
                "deepseek_dsml",
            ),
            (
                "deepseek_v4",
                ArchFamily::DeepSeekMla,
                DefaultKvSlotHint::MlaLatent,
                "deepseek_dsml",
            ),
            (
                "deepseek41",
                ArchFamily::DeepSeekMla,
                DefaultKvSlotHint::MlaLatent,
                "deepseek_v41_dsml",
            ),
            (
                "deepseek_v41",
                ArchFamily::DeepSeekMla,
                DefaultKvSlotHint::MlaLatent,
                "deepseek_v41_dsml",
            ),
            (
                "deepseek-v4.1",
                ArchFamily::DeepSeekMla,
                DefaultKvSlotHint::MlaLatent,
                "deepseek_v41_dsml",
            ),
            (
                "gemma4",
                ArchFamily::Gemma4,
                DefaultKvSlotHint::SharedKv,
                "gemma4",
            ),
            (
                "Gemma4ForCausalLM",
                ArchFamily::Gemma4,
                DefaultKvSlotHint::SharedKv,
                "gemma4",
            ),
            (
                "llama",
                ArchFamily::DenseGqa,
                DefaultKvSlotHint::SeparateKv,
                "llama_json",
            ),
            (
                "LlamaForCausalLM",
                ArchFamily::DenseGqa,
                DefaultKvSlotHint::SeparateKv,
                "llama_json",
            ),
            (
                "qwen2",
                ArchFamily::DenseGqa,
                DefaultKvSlotHint::SeparateKv,
                "qwen_json",
            ),
            (
                "qwen3",
                ArchFamily::DenseGqa,
                DefaultKvSlotHint::SeparateKv,
                "qwen_xml",
            ),
            (
                "inkling2",
                ArchFamily::HybridRecurrent,
                DefaultKvSlotHint::SeparateKv,
                "inkling2",
            ),
            (
                "hy4",
                ArchFamily::HybridRecurrent,
                DefaultKvSlotHint::SeparateKv,
                "hy4",
            ),
            (
                "ernie55",
                ArchFamily::DenseGqa,
                DefaultKvSlotHint::SeparateKv,
                "ernie55",
            ),
            (
                "glm53",
                ArchFamily::DenseGqa,
                DefaultKvSlotHint::SeparateKv,
                "glm53",
            ),
        ];
        for (name, family, kv_slot, dialect) in cases {
            let desc = reg
                .lookup(name)
                .unwrap_or_else(|| panic!("missing arch {name}"));
            assert_eq!(desc.family, family, "family mismatch for {name}");
            assert_eq!(desc.default_kv_slot, kv_slot, "kv_slot mismatch for {name}");
            assert_eq!(
                desc.default_dialect_hint, dialect,
                "dialect mismatch for {name}"
            );
        }
        assert!(reg.lookup("unknown_arch_xyz").is_none());
    }

    #[test]
    fn custom_arch_registration_works() {
        let mut reg = BasaltArchRegistry::builtin();
        let before = reg.len();
        reg.register(ArchDescriptor {
            canonical_name: "future_arch_x".to_string(),
            aliases: vec!["future-x".to_string()],
            family: ArchFamily::HybridRecurrent,
            attention: AttentionKind::MlaLatent,
            recurrent: RecurrentKind::GatedDeltaNet,
            pos_encoding: PosEncodingKind::DecoupledRopeMla,
            default_kv_slot: DefaultKvSlotHint::MlaLatent,
            default_dialect_hint: "qwen_json".to_string(),
            is_moe: true,
        });
        assert_eq!(reg.len(), before + 1);
        assert_eq!(
            reg.lookup("FUTURE-X").unwrap().canonical_name,
            "future_arch_x"
        );
    }
}
