use crate::FormatError;
use caldera_hal::DType;
use serde::{Deserialize, Serialize};

pub const BASALT_TYPE_Q4_K: u32 = 12;
pub const BASALT_TYPE_Q5_K: u32 = 13;
pub const BASALT_TYPE_Q6_K: u32 = 14;
pub const BASALT_TYPE_TQ1_0: u32 = 34;
pub const BASALT_TYPE_FP8_E4M3: u32 = 43;
pub const BASALT_TYPE_FP8_BLOCK128: u32 = 44;
pub const BASALT_TYPE_NVFP4_GGML: u32 = 40;
pub const BASALT_TYPE_NVFP4_BASALT: u32 = 45;
pub const BASALT_TYPE_NVFP4_PLANES: u32 = 47;
pub const BASALT_TYPE_EXL3: u32 = 48;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightFormat {
    Bf16,
    F16,
    F32,
    Fp8E4m3,
    Fp8Block128,
    MxFp8,
    MxFp4,
    NvFp4,
    NvFp4Planes,
    Q8_0,
    Iq4Nl,
    Q4K,
    Q5K,
    Q6K,
    StqPair1,
    Exl3,
    Ptq1_0,
}

impl WeightFormat {
    pub const ALL: [WeightFormat; 17] = [
        Self::Bf16,
        Self::F16,
        Self::F32,
        Self::Fp8E4m3,
        Self::Fp8Block128,
        Self::MxFp8,
        Self::MxFp4,
        Self::NvFp4,
        Self::NvFp4Planes,
        Self::Q8_0,
        Self::Iq4Nl,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::StqPair1,
        Self::Exl3,
        Self::Ptq1_0,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Fp8Block128 => "fp8_block128",
            Self::MxFp8 => "mxfp8",
            Self::MxFp4 => "mxfp4",
            Self::NvFp4 => "nvfp4",
            Self::NvFp4Planes => "nvfp4_planes",
            Self::Q8_0 => "q8_0",
            Self::Iq4Nl => "iq4_nl",
            Self::Q4K => "q4_k",
            Self::Q5K => "q5_k",
            Self::Q6K => "q6_k",
            Self::StqPair1 => "stq_pair1",
            Self::Exl3 => "exl3",
            Self::Ptq1_0 => "ptq1_0",
        }
    }

    pub fn from_name(raw: &str) -> Option<Self> {
        let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "bf16" | "bfloat16" => Some(Self::Bf16),
            "f16" | "fp16" | "float16" => Some(Self::F16),
            "f32" | "fp32" | "float32" => Some(Self::F32),
            "fp8" | "fp8_e4m3" | "f8_e4m3" => Some(Self::Fp8E4m3),
            "fp8_block128" | "fp8_128" | "fp8_block" => Some(Self::Fp8Block128),
            "mxfp8" => Some(Self::MxFp8),
            "mxfp4" => Some(Self::MxFp4),
            "nvfp4" | "fp4" => Some(Self::NvFp4),
            "nvfp4_planes" | "nvfp4_planar" => Some(Self::NvFp4Planes),
            "q8_0" => Some(Self::Q8_0),
            "iq4_nl" => Some(Self::Iq4Nl),
            "q4_k" | "q4k" | "q4_k_m" | "q4_k_s" => Some(Self::Q4K),
            "q5_k" | "q5k" | "q5_k_m" | "q5_k_s" => Some(Self::Q5K),
            "q6_k" | "q6k" => Some(Self::Q6K),
            "stq_pair1" | "stq_p1" | "stq" => Some(Self::StqPair1),
            "exl3" => Some(Self::Exl3),
            "ptq1_0" | "tq1_0" => Some(Self::Ptq1_0),
            _ => None,
        }
    }

    pub const fn from_dtype(dtype: DType) -> Self {
        match dtype {
            DType::F32 => Self::F32,
            DType::F16 => Self::F16,
            DType::Bf16 => Self::Bf16,
            DType::Fp8E4m3 => Self::Fp8E4m3,
            DType::MxFp8 => Self::MxFp8,
            DType::MxFp4 => Self::MxFp4,
            DType::NvFp4 => Self::NvFp4,
            DType::Q8_0 => Self::Q8_0,
        }
    }

    pub const fn to_dtype(self) -> Option<DType> {
        match self {
            Self::F32 => Some(DType::F32),
            Self::F16 => Some(DType::F16),
            Self::Bf16 => Some(DType::Bf16),
            Self::Fp8E4m3 => Some(DType::Fp8E4m3),
            Self::MxFp8 => Some(DType::MxFp8),
            Self::MxFp4 => Some(DType::MxFp4),
            Self::NvFp4 | Self::NvFp4Planes => Some(DType::NvFp4),
            Self::Q8_0 => Some(DType::Q8_0),
            Self::Fp8Block128
            | Self::Iq4Nl
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::StqPair1
            | Self::Exl3
            | Self::Ptq1_0 => None,
        }
    }

    pub fn from_ggml_type_id(raw: u32) -> Result<Self, FormatError> {
        match raw {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            8 => Ok(Self::Q8_0),
            BASALT_TYPE_Q4_K => Ok(Self::Q4K),
            BASALT_TYPE_Q5_K => Ok(Self::Q5K),
            BASALT_TYPE_Q6_K => Ok(Self::Q6K),
            crate::BASALT_TYPE_IQ4_NL => Ok(Self::Iq4Nl),
            30 => Ok(Self::Bf16),
            BASALT_TYPE_TQ1_0 => Ok(Self::Ptq1_0),
            39 => Ok(Self::MxFp4),
            BASALT_TYPE_NVFP4_GGML | BASALT_TYPE_NVFP4_BASALT => Ok(Self::NvFp4),
            BASALT_TYPE_FP8_E4M3 => Ok(Self::Fp8E4m3),
            BASALT_TYPE_FP8_BLOCK128 => Ok(Self::Fp8Block128),
            46 => Ok(Self::MxFp8),
            BASALT_TYPE_NVFP4_PLANES => Ok(Self::NvFp4Planes),
            BASALT_TYPE_EXL3 => Ok(Self::Exl3),
            t if crate::stq_pair1_n(t).is_some() => Ok(Self::StqPair1),
            other => Err(FormatError::UnsupportedDType(format!(
                "unsupported weight type_id {other}"
            ))),
        }
    }

    pub fn from_basalt_type_id(raw: u32) -> Result<Self, FormatError> {
        Self::from_ggml_type_id(raw)
    }

    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 | Self::Fp8E4m3 => 1,
            Self::NvFp4 | Self::NvFp4Planes => 16,
            Self::MxFp4 | Self::Q8_0 | Self::Iq4Nl => 32,
            Self::Fp8Block128 | Self::MxFp8 => 128,
            Self::Q4K | Self::Q5K | Self::Q6K | Self::StqPair1 | Self::Exl3 | Self::Ptq1_0 => 256,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Fp8E4m3 => 1,
            Self::Fp8Block128 => 132,
            Self::MxFp8 => 132,
            Self::MxFp4 => 17,
            Self::NvFp4 | Self::NvFp4Planes => 9,
            Self::Q8_0 => 34,
            Self::Iq4Nl => 18,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::StqPair1 => 128,
            Self::Exl3 => 128,
            Self::Ptq1_0 => 54,
        }
    }

    pub const fn element_bytes_exact(self) -> Option<usize> {
        if self.block_elements() == 1 {
            Some(self.block_bytes())
        } else {
            None
        }
    }

    pub const fn is_quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::Bf16)
    }

    pub fn bits_per_element(self) -> f64 {
        (self.block_bytes() as f64) * 8.0 / (self.block_elements() as f64)
    }

    pub fn checked_row_bytes(self, cols: usize) -> Result<usize, FormatError> {
        let be = self.block_elements();
        if !cols.is_multiple_of(be) {
            return Err(FormatError::Invalid(format!(
                "row width {cols} is not divisible by block size {be} for {self:?}"
            )));
        }
        let blocks = cols / be;
        blocks
            .checked_mul(self.block_bytes())
            .ok_or_else(|| FormatError::Invalid(format!("row byte overflow for {self:?}")))
    }

    pub fn checked_elements_bytes(self, elements: usize) -> Result<usize, FormatError> {
        let be = self.block_elements();
        let blocks = elements.div_ceil(be);
        blocks
            .checked_mul(self.block_bytes())
            .ok_or_else(|| FormatError::Invalid(format!("element byte overflow for {self:?}")))
    }

    pub fn checked_matrix_bytes(self, rows: usize, cols: usize) -> Result<usize, FormatError> {
        match self {
            Self::NvFp4Planes => {
                if !cols.is_multiple_of(64) {
                    return Err(FormatError::Invalid(format!(
                        "nvfp4_planes cols {cols} must be a multiple of 64"
                    )));
                }
                let code_row = cols / 2;
                let code_bytes = rows.checked_mul(code_row).ok_or_else(|| {
                    FormatError::Invalid("nvfp4_planes code byte overflow".into())
                })?;
                let row_tiles = rows.div_ceil(128);
                let col_tiles = cols / 64;
                let scale_bytes = row_tiles
                    .checked_mul(col_tiles)
                    .and_then(|t| t.checked_mul(512))
                    .ok_or_else(|| {
                        FormatError::Invalid("nvfp4_planes scale byte overflow".into())
                    })?;
                code_bytes
                    .checked_add(scale_bytes)
                    .ok_or_else(|| FormatError::Invalid("nvfp4_planes total byte overflow".into()))
            }
            Self::Fp8Block128 => {
                let data_bytes = rows.checked_mul(cols).ok_or_else(|| {
                    FormatError::Invalid("fp8_block128 data byte overflow".into())
                })?;
                let scale_bytes = rows
                    .div_ceil(128)
                    .checked_mul(cols.div_ceil(128))
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| {
                        FormatError::Invalid("fp8_block128 scale byte overflow".into())
                    })?;
                data_bytes
                    .checked_add(scale_bytes)
                    .ok_or_else(|| FormatError::Invalid("fp8_block128 total byte overflow".into()))
            }
            _ => {
                let row_bytes = self.checked_row_bytes(cols)?;
                rows.checked_mul(row_bytes).ok_or_else(|| {
                    FormatError::Invalid(format!("matrix byte overflow for {self:?}"))
                })
            }
        }
    }

    pub fn checked_tensor_bytes(self, shape: &[usize]) -> Result<u64, FormatError> {
        if shape.is_empty() {
            return Err(FormatError::Invalid("tensor has 0 dimensions".into()));
        }
        if shape.contains(&0) {
            return Err(FormatError::Invalid(
                "tensor has zero-sized dimension".into(),
            ));
        }
        let ne0 = shape[0];
        let mut outer = 1u64;
        for &d in &shape[1..] {
            outer = outer
                .checked_mul(d as u64)
                .ok_or_else(|| FormatError::Invalid("tensor shape overflow".into()))?;
        }
        let be = self.block_elements() as u64;
        let bb = self.block_bytes() as u64;
        let ne0_u64 = ne0 as u64;
        if !ne0_u64.is_multiple_of(be) {
            return Err(FormatError::Invalid(format!(
                "innermost dim {ne0} is not divisible by block size {be} for {self:?}"
            )));
        }
        let row_bytes = (ne0_u64 / be)
            .checked_mul(bb)
            .ok_or_else(|| FormatError::Invalid("tensor row byte overflow".into()))?;
        row_bytes
            .checked_mul(outer)
            .ok_or_else(|| FormatError::Invalid("tensor total byte overflow".into()))
    }
}

pub fn stq_pair1_tile_bytes(n: usize) -> Result<usize, FormatError> {
    if !(24..=64).contains(&n) || !n.is_multiple_of(2) {
        return Err(FormatError::Invalid(format!(
            "invalid STQ pair1 parameter n={n} (expected even value in 24..=64)"
        )));
    }
    n.checked_mul(2)
        .ok_or_else(|| FormatError::Invalid("stq_pair1 tile byte overflow".into()))
}

pub const fn exl3_tile_bytes_k2(k2: usize) -> Option<usize> {
    if k2 >= 2 && k2 <= 16 {
        k2.checked_mul(16)
    } else {
        None
    }
}

pub fn exl3_tile_bytes(bits_per_weight: usize) -> Result<usize, FormatError> {
    if !(1..=8).contains(&bits_per_weight) {
        return Err(FormatError::Invalid(format!(
            "invalid EXL3 bits_per_weight={bits_per_weight} (expected 1..=8)"
        )));
    }
    bits_per_weight
        .checked_mul(32)
        .ok_or_else(|| FormatError::Invalid("exl3 tile byte overflow".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_weight_formats_have_valid_block_and_row_math() {
        assert_eq!(WeightFormat::ALL.len(), 17);
        for fmt in WeightFormat::ALL {
            assert!(fmt.block_elements() >= 1);
            assert!(fmt.block_bytes() >= 1);
            assert_eq!(WeightFormat::from_name(fmt.as_str()), Some(fmt));
            let one_block = fmt.checked_row_bytes(fmt.block_elements()).unwrap();
            assert_eq!(one_block, fmt.block_bytes());
            let two_blocks = fmt.checked_row_bytes(fmt.block_elements() * 2).unwrap();
            assert_eq!(two_blocks, fmt.block_bytes() * 2);
            if fmt.block_elements() > 1 {
                assert!(fmt.element_bytes_exact().is_none());
                assert!(fmt.checked_row_bytes(fmt.block_elements() + 1).is_err());
            } else {
                assert_eq!(fmt.element_bytes_exact(), Some(fmt.block_bytes()));
            }
        }
    }

    #[test]
    fn exact_known_format_sizes_and_2d_layouts() {
        assert_eq!(WeightFormat::F32.checked_row_bytes(1024).unwrap(), 4096);
        assert_eq!(WeightFormat::Bf16.checked_row_bytes(1024).unwrap(), 2048);
        assert_eq!(WeightFormat::F16.checked_row_bytes(1024).unwrap(), 2048);
        assert_eq!(WeightFormat::Fp8E4m3.checked_row_bytes(1024).unwrap(), 1024);
        assert_eq!(
            WeightFormat::Fp8Block128.checked_row_bytes(256).unwrap(),
            264
        );
        assert_eq!(
            WeightFormat::Fp8Block128
                .checked_matrix_bytes(256, 256)
                .unwrap(),
            256 * 256 + 2 * 2 * 4
        );
        assert_eq!(WeightFormat::MxFp8.checked_row_bytes(256).unwrap(), 264);
        assert_eq!(WeightFormat::MxFp4.checked_row_bytes(64).unwrap(), 34);
        assert_eq!(WeightFormat::NvFp4.checked_row_bytes(32).unwrap(), 18);
        assert_eq!(
            WeightFormat::NvFp4Planes
                .checked_matrix_bytes(128, 128)
                .unwrap(),
            128 * 64 + 2 * 512
        );
        assert_eq!(
            WeightFormat::NvFp4Planes
                .checked_matrix_bytes(129, 64)
                .unwrap(),
            129 * 32 + 2 * 512
        );
        assert!(
            WeightFormat::NvFp4Planes
                .checked_matrix_bytes(128, 32)
                .is_err()
        );
        assert_eq!(WeightFormat::Q8_0.checked_row_bytes(64).unwrap(), 68);
        assert_eq!(WeightFormat::Iq4Nl.checked_row_bytes(64).unwrap(), 36);
        assert_eq!(WeightFormat::Q4K.checked_row_bytes(512).unwrap(), 288);
        assert_eq!(WeightFormat::Q5K.checked_row_bytes(512).unwrap(), 352);
        assert_eq!(WeightFormat::Q6K.checked_row_bytes(512).unwrap(), 420);
        assert_eq!(WeightFormat::StqPair1.checked_row_bytes(256).unwrap(), 128);
        assert_eq!(WeightFormat::Exl3.checked_row_bytes(256).unwrap(), 128);
        assert_eq!(WeightFormat::Ptq1_0.checked_row_bytes(256).unwrap(), 54);
        assert_eq!(stq_pair1_tile_bytes(64).unwrap(), 128);
        assert_eq!(stq_pair1_tile_bytes(24).unwrap(), 48);
        assert!(stq_pair1_tile_bytes(25).is_err());
        assert_eq!(exl3_tile_bytes(4).unwrap(), 128);
        assert_eq!(exl3_tile_bytes(2).unwrap(), 64);
        assert!(exl3_tile_bytes(9).is_err());
        assert_eq!(exl3_tile_bytes_k2(1), None);
        assert_eq!(exl3_tile_bytes_k2(2), Some(32));
        assert_eq!(exl3_tile_bytes_k2(5), Some(80));
        assert_eq!(exl3_tile_bytes_k2(8), Some(128));
        assert_eq!(exl3_tile_bytes_k2(16), Some(256));
        assert_eq!(exl3_tile_bytes_k2(17), None);
    }

    #[test]
    fn overflow_checks_reject_huge_dimensions() {
        assert!(WeightFormat::F32.checked_row_bytes(usize::MAX).is_err());
        assert!(
            WeightFormat::Q8_0
                .checked_elements_bytes(usize::MAX - 31)
                .is_err()
        );
        assert!(
            WeightFormat::MxFp8
                .checked_elements_bytes(usize::MAX - 127)
                .is_err()
        );
        assert!(
            WeightFormat::Q6K
                .checked_matrix_bytes(usize::MAX / 2, 256)
                .is_err()
        );
        assert!(
            WeightFormat::Bf16
                .checked_matrix_bytes(usize::MAX, 2)
                .is_err()
        );
        assert!(
            WeightFormat::NvFp4Planes
                .checked_matrix_bytes(usize::MAX / 2, 128)
                .is_err()
        );
        assert!(
            WeightFormat::Fp8Block128
                .checked_matrix_bytes(usize::MAX, 128)
                .is_err()
        );
        assert!(
            WeightFormat::F32
                .checked_tensor_bytes(&[1 << 30, 1 << 30, 1 << 10])
                .is_err()
        );
        assert!(WeightFormat::F32.checked_tensor_bytes(&[]).is_err());
        assert!(WeightFormat::F32.checked_tensor_bytes(&[64, 0]).is_err());
    }

    #[test]
    fn ggml_basalt_and_dtype_roundtrips() {
        for dt in [
            DType::F32,
            DType::F16,
            DType::Bf16,
            DType::Fp8E4m3,
            DType::MxFp8,
            DType::MxFp4,
            DType::NvFp4,
            DType::Q8_0,
        ] {
            let wf = WeightFormat::from_dtype(dt);
            assert_eq!(wf.to_dtype(), Some(dt));
        }
        assert_eq!(
            WeightFormat::from_ggml_type_id(12).unwrap(),
            WeightFormat::Q4K
        );
        assert_eq!(
            WeightFormat::from_ggml_type_id(13).unwrap(),
            WeightFormat::Q5K
        );
        assert_eq!(
            WeightFormat::from_ggml_type_id(14).unwrap(),
            WeightFormat::Q6K
        );
        assert_eq!(
            WeightFormat::from_ggml_type_id(20).unwrap(),
            WeightFormat::Iq4Nl
        );
        assert_eq!(
            WeightFormat::from_ggml_type_id(34).unwrap(),
            WeightFormat::Ptq1_0
        );
        assert_eq!(
            WeightFormat::from_basalt_type_id(crate::BASALT_TYPE_STQ_P1_N64).unwrap(),
            WeightFormat::StqPair1
        );
        assert!(WeightFormat::from_ggml_type_id(999).is_err());
    }
}
