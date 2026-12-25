use crate::FormatError;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

pub const ABL4_MAGIC: [u8; 4] = *b"ABL4";
pub const ABL4_MAX_RANK: usize = 64;
pub const ABL4_MAX_LAYERS: usize = 512;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Abl4Spec {
    pub path: PathBuf,
    pub rank: usize,
    pub layers: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Abl4Site {
    Attn = 0,
    Mlp = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Abl4Header {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub max_rank: usize,
}

impl Abl4Header {
    pub fn expected_file_bytes(&self) -> Option<u64> {
        let e = self.hidden_size as u64;
        let nl = self.num_layers as u64;
        let k = self.max_rank as u64;
        let mat_floats = 2u64.checked_mul(k)?.checked_mul(k)?;
        let basis_floats = e.checked_mul(k)?;
        let layer_bytes =
            4u64.checked_add(mat_floats.checked_add(basis_floats)?.checked_mul(4)?)?;
        16u64.checked_add(nl.checked_mul(layer_bytes)?)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Abl4Layer {
    pub layer_index: usize,
    pub rank: usize,
    pub hidden_size: usize,
    pub max_rank: usize,
    pub attn_matrix: Vec<f32>,
    pub mlp_matrix: Vec<f32>,
    pub basis: Vec<f32>,
}

impl Abl4Layer {
    pub fn is_active(&self) -> bool {
        self.rank > 0
    }

    pub fn matrix(&self, site: Abl4Site) -> &[f32] {
        match site {
            Abl4Site::Attn => &self.attn_matrix,
            Abl4Site::Mlp => &self.mlp_matrix,
        }
    }

    pub fn apply_inplace(
        &self,
        site: Abl4Site,
        row: &mut [f32],
        scale: f32,
    ) -> Result<(), FormatError> {
        if row.len() != self.hidden_size {
            return Err(FormatError::Invalid(format!(
                "ABL4 row length {} does not match hidden_size {}",
                row.len(),
                self.hidden_size
            )));
        }
        if self.rank == 0 || scale == 0.0 {
            return Ok(());
        }
        let kmax = self.max_rank;
        let kl = self.rank;
        let mat = self.matrix(site);

        let mut coeffs = vec![0.0f32; kl];
        for (i, &v) in row.iter().enumerate() {
            let base = i * kmax;
            for (j, c) in coeffs.iter_mut().enumerate() {
                *c += v * self.basis[base + j];
            }
        }

        let mut transformed = vec![0.0f32; kl];
        for (j, out) in transformed.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for (q, &c) in coeffs.iter().enumerate() {
                sum += (mat[j * kmax + q] * scale) * c;
            }
            *out = sum;
        }

        for (i, v) in row.iter_mut().enumerate() {
            let base = i * kmax;
            let mut delta = 0.0f32;
            for (j, &t) in transformed.iter().enumerate() {
                delta += t * self.basis[base + j];
            }
            *v -= delta;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Abl4File {
    pub path: Option<PathBuf>,
    pub header: Abl4Header,
    pub layers: Vec<Abl4Layer>,
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, FormatError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32_vec<R: Read>(r: &mut R, count: usize) -> Result<Vec<f32>, FormatError> {
    let _byte_len = count
        .checked_mul(4)
        .ok_or_else(|| FormatError::Invalid("ABL4 float buffer overflow".into()))?;
    const CHUNK_FLOATS: usize = 4096;
    let mut out = Vec::with_capacity(count.min(CHUNK_FLOATS));
    let mut buf = [0u8; CHUNK_FLOATS * 4];
    let mut rem = count;
    while rem > 0 {
        let take = rem.min(CHUNK_FLOATS);
        let slice = &mut buf[..take * 4];
        r.read_exact(slice)?;
        for &chunk in slice.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(chunk);
            if !v.is_finite() {
                return Err(FormatError::Invalid(
                    "non-finite float in ABL4 sidecar".into(),
                ));
            }
            out.push(v);
        }
        rem -= take;
    }
    Ok(out)
}

impl Abl4File {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let f = File::open(path.as_ref())?;
        let file_len = f.metadata()?.len();
        let mut r = BufReader::new(f);
        let mut parsed = Self::read_from_with_len(&mut r, Some(file_len))?;
        parsed.path = Some(path.as_ref().to_path_buf());
        Ok(parsed)
    }

    pub fn read_from<R: Read>(r: &mut R) -> Result<Self, FormatError> {
        Self::read_from_with_len(r, None)
    }

    fn read_from_with_len<R: Read>(
        r: &mut R,
        expected_len_check: Option<u64>,
    ) -> Result<Self, FormatError> {
        if let Some(flen) = expected_len_check
            && flen < 16
        {
            return Err(FormatError::Invalid("ABL4 file shorter than header".into()));
        }
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if magic != ABL4_MAGIC {
            return Err(FormatError::Invalid("missing ABL4 magic".into()));
        }
        let hidden_size = read_u32_le(r)? as usize;
        let num_layers = read_u32_le(r)? as usize;
        let max_rank = read_u32_le(r)? as usize;
        if hidden_size == 0
            || num_layers == 0
            || num_layers > ABL4_MAX_LAYERS
            || max_rank == 0
            || max_rank > ABL4_MAX_RANK
        {
            return Err(FormatError::Invalid(format!(
                "invalid ABL4 header: hidden_size={hidden_size}, num_layers={num_layers}, max_rank={max_rank}"
            )));
        }
        let header = Abl4Header {
            hidden_size,
            num_layers,
            max_rank,
        };
        let expected_bytes = header
            .expected_file_bytes()
            .ok_or_else(|| FormatError::Invalid("ABL4 expected file size overflow".into()))?;
        if let Some(file_len) = expected_len_check
            && file_len != expected_bytes
        {
            return Err(FormatError::Invalid(format!(
                "ABL4 file size {file_len} does not match expected {expected_bytes}"
            )));
        }
        let mat_elems = max_rank
            .checked_mul(max_rank)
            .ok_or_else(|| FormatError::Invalid("ABL4 matrix size overflow".into()))?;
        let basis_elems = hidden_size
            .checked_mul(max_rank)
            .ok_or_else(|| FormatError::Invalid("ABL4 basis size overflow".into()))?;

        let mut layers = Vec::with_capacity(num_layers);
        for layer_index in 0..num_layers {
            let rank = read_u32_le(r)? as usize;
            if rank > max_rank {
                return Err(FormatError::Invalid(format!(
                    "ABL4 layer {layer_index} rank {rank} exceeds max_rank {max_rank}"
                )));
            }
            let attn_matrix = read_f32_vec(r, mat_elems)?;
            let mlp_matrix = read_f32_vec(r, mat_elems)?;
            let basis = read_f32_vec(r, basis_elems)?;
            layers.push(Abl4Layer {
                layer_index,
                rank,
                hidden_size,
                max_rank,
                attn_matrix,
                mlp_matrix,
                basis,
            });
        }

        let mut trailing = [0u8; 1];
        if r.read(&mut trailing)? != 0 {
            return Err(FormatError::Invalid(
                "unexpected trailing bytes in ABL4 file".into(),
            ));
        }

        Ok(Self {
            path: None,
            header,
            layers,
        })
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> Result<(), FormatError> {
        let h = self.header;
        if h.hidden_size == 0
            || h.num_layers == 0
            || h.num_layers > ABL4_MAX_LAYERS
            || h.max_rank == 0
            || h.max_rank > ABL4_MAX_RANK
            || h.expected_file_bytes().is_none()
        {
            return Err(FormatError::Invalid(
                "invalid ABL4 header for write_to".into(),
            ));
        }
        if self.layers.len() != h.num_layers {
            return Err(FormatError::Invalid(
                "ABL4 layer count does not match header".into(),
            ));
        }
        let hidden_u32 = u32::try_from(h.hidden_size)
            .map_err(|_| FormatError::Invalid("ABL4 hidden_size overflows u32".into()))?;
        let layers_u32 = u32::try_from(h.num_layers)
            .map_err(|_| FormatError::Invalid("ABL4 num_layers overflows u32".into()))?;
        let max_rank_u32 = u32::try_from(h.max_rank)
            .map_err(|_| FormatError::Invalid("ABL4 max_rank overflows u32".into()))?;
        let mat_elems = h
            .max_rank
            .checked_mul(h.max_rank)
            .ok_or_else(|| FormatError::Invalid("ABL4 matrix size overflow".into()))?;
        let basis_elems = h
            .hidden_size
            .checked_mul(h.max_rank)
            .ok_or_else(|| FormatError::Invalid("ABL4 basis size overflow".into()))?;

        w.write_all(&ABL4_MAGIC)?;
        w.write_all(&hidden_u32.to_le_bytes())?;
        w.write_all(&layers_u32.to_le_bytes())?;
        w.write_all(&max_rank_u32.to_le_bytes())?;
        for layer in &self.layers {
            if layer.rank > h.max_rank
                || layer.attn_matrix.len() != mat_elems
                || layer.mlp_matrix.len() != mat_elems
                || layer.basis.len() != basis_elems
            {
                return Err(FormatError::Invalid(format!(
                    "ABL4 layer {} dimensions mismatch header",
                    layer.layer_index
                )));
            }
            let rank_u32 = u32::try_from(layer.rank)
                .map_err(|_| FormatError::Invalid("ABL4 layer rank overflows u32".into()))?;
            w.write_all(&rank_u32.to_le_bytes())?;
            for &v in &layer.attn_matrix {
                w.write_all(&v.to_le_bytes())?;
            }
            for &v in &layer.mlp_matrix {
                w.write_all(&v.to_le_bytes())?;
            }
            for &v in &layer.basis {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        Ok(())
    }

    pub fn layer(&self, idx: usize) -> Option<&Abl4Layer> {
        self.layers.get(idx)
    }

    pub fn covers(&self, block: usize) -> Option<&Abl4Layer> {
        self.layers.get(block).filter(|l| l.is_active())
    }

    pub fn apply_block_inplace(
        &self,
        block: usize,
        site: Abl4Site,
        row: &mut [f32],
        scale: f32,
    ) -> Result<(), FormatError> {
        if let Some(layer) = self.covers(block) {
            layer.apply_inplace(site, row, scale)?;
        }
        Ok(())
    }

    pub fn active_layers(&self) -> Vec<usize> {
        self.layers
            .iter()
            .filter(|l| l.is_active())
            .map(|l| l.layer_index)
            .collect()
    }

    pub fn to_spec(&self) -> Abl4Spec {
        Abl4Spec {
            path: self.path.clone().unwrap_or_default(),
            rank: self.header.max_rank,
            layers: self.active_layers(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn abl4_roundtrip_and_projection_math() {
        let header = Abl4Header {
            hidden_size: 4,
            num_layers: 2,
            max_rank: 2,
        };
        let layer0 = Abl4Layer {
            layer_index: 0,
            rank: 0,
            hidden_size: 4,
            max_rank: 2,
            attn_matrix: vec![0.0; 4],
            mlp_matrix: vec![0.0; 4],
            basis: vec![0.0; 8],
        };
        let layer1 = Abl4Layer {
            layer_index: 1,
            rank: 2,
            hidden_size: 4,
            max_rank: 2,
            attn_matrix: vec![1.0, 0.0, 0.0, 0.5],
            mlp_matrix: vec![0.25, 0.0, 0.0, 0.75],
            basis: vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        };
        let abl = Abl4File {
            path: None,
            header,
            layers: vec![layer0, layer1],
        };
        let mut buf = Vec::new();
        abl.write_to(&mut buf).unwrap();
        assert_eq!(buf.len() as u64, header.expected_file_bytes().unwrap());

        let parsed = Abl4File::read_from(&mut Cursor::new(&buf)).unwrap();
        assert_eq!(parsed, abl);
        assert_eq!(parsed.active_layers(), vec![1]);

        let mut row = vec![2.0f32, 4.0, 3.0, 5.0];
        parsed
            .layer(1)
            .unwrap()
            .apply_inplace(Abl4Site::Attn, &mut row, 1.0)
            .unwrap();
        assert!((row[0] - 0.0).abs() < 1e-6);
        assert!((row[1] - 2.0).abs() < 1e-6);
        assert!((row[2] - 3.0).abs() < 1e-6);
        assert!((row[3] - 5.0).abs() < 1e-6);

        let mut row2 = vec![2.0f32, 4.0, 3.0, 5.0];
        parsed
            .layer(0)
            .unwrap()
            .apply_inplace(Abl4Site::Mlp, &mut row2, 1.0)
            .unwrap();
        assert_eq!(row2, vec![2.0, 4.0, 3.0, 5.0]);
    }

    #[test]
    fn reads_real_heretic_abl4_if_present() {
        let Some(p_os) = std::env::var_os("CALDERA_TEST_MISTRAL5_ABL") else {
            return;
        };
        let p = Path::new(&p_os);
        if !p.is_file() {
            return;
        }
        let abl = Abl4File::open(p).unwrap();
        assert_eq!(abl.header.hidden_size, 3072);
        assert_eq!(abl.header.num_layers, 32);
        assert_eq!(abl.header.max_rank, 3);
        let active = abl.active_layers();
        assert!(!active.is_empty());
        assert!(active.contains(&11));
        let spec = abl.to_spec();
        assert_eq!(spec.rank, 3);
        assert_eq!(spec.layers, active);

        for b in 0..=10 {
            assert!(abl.covers(b).is_none());
        }
        for b in 11..=31 {
            assert_eq!(abl.covers(b).map(|l| l.rank), Some(3));
        }
        for b in 32..40 {
            assert!(abl.covers(b).is_none());
        }

        let mut row_attn = vec![1.0f32; 3072];
        let mut row_mlp = vec![1.0f32; 3072];
        abl.apply_block_inplace(11, Abl4Site::Attn, &mut row_attn, 1.0)
            .unwrap();
        abl.apply_block_inplace(11, Abl4Site::Mlp, &mut row_mlp, 1.0)
            .unwrap();
        abl.apply_block_inplace(35, Abl4Site::Attn, &mut row_attn, 1.0)
            .unwrap();
        assert!(row_attn.iter().all(|v| v.is_finite()));
        assert!(row_mlp.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn abl4_off_diagonal_coupling_and_corruption_checks() {
        let layer = Abl4Layer {
            layer_index: 0,
            rank: 2,
            hidden_size: 2,
            max_rank: 2,
            attn_matrix: vec![0.5, 0.25, -0.5, 1.0],
            mlp_matrix: vec![0.0; 4],
            basis: vec![1.0, 0.0, 0.0, 1.0],
        };
        let mut row = vec![4.0f32, 2.0f32];
        layer.apply_inplace(Abl4Site::Attn, &mut row, 0.5).unwrap();
        assert!((row[0] - (4.0 - 0.5 * (0.5 * 4.0 + 0.25 * 2.0))).abs() < 1e-6);
        assert!((row[1] - (2.0 - 0.5 * (-0.5 * 4.0 + 1.0 * 2.0))).abs() < 1e-6);

        let bad_magic = b"ABL9\x04\x00\x00\x00\x01\x00\x00\x00\x01\x00\x00\x00";
        assert!(Abl4File::read_from(&mut Cursor::new(bad_magic)).is_err());

        let mut bad_rank = Vec::new();
        bad_rank.extend_from_slice(&ABL4_MAGIC);
        bad_rank.extend_from_slice(&2u32.to_le_bytes());
        bad_rank.extend_from_slice(&1u32.to_le_bytes());
        bad_rank.extend_from_slice(&1u32.to_le_bytes());
        bad_rank.extend_from_slice(&2u32.to_le_bytes());
        bad_rank.resize(bad_rank.len() + 16, 0);
        assert!(Abl4File::read_from(&mut Cursor::new(&bad_rank)).is_err());

        let mut bad_nan = Vec::new();
        bad_nan.extend_from_slice(&ABL4_MAGIC);
        bad_nan.extend_from_slice(&1u32.to_le_bytes());
        bad_nan.extend_from_slice(&1u32.to_le_bytes());
        bad_nan.extend_from_slice(&1u32.to_le_bytes());
        bad_nan.extend_from_slice(&1u32.to_le_bytes());
        bad_nan.extend_from_slice(&f32::NAN.to_le_bytes());
        bad_nan.extend_from_slice(&0.0f32.to_le_bytes());
        bad_nan.extend_from_slice(&1.0f32.to_le_bytes());
        assert!(Abl4File::read_from(&mut Cursor::new(&bad_nan)).is_err());

        let mut huge_hdr = Vec::new();
        huge_hdr.extend_from_slice(&ABL4_MAGIC);
        huge_hdr.extend_from_slice(&u32::MAX.to_le_bytes());
        huge_hdr.extend_from_slice(&(ABL4_MAX_LAYERS as u32).to_le_bytes());
        huge_hdr.extend_from_slice(&(ABL4_MAX_RANK as u32).to_le_bytes());
        huge_hdr.extend_from_slice(&1u32.to_le_bytes());
        let tmp = std::env::temp_dir().join(format!(
            "caldera_abl4_malformed_{}.abl4",
            std::process::id()
        ));
        std::fs::write(&tmp, &huge_hdr).unwrap();
        assert!(Abl4File::open(&tmp).is_err());
        let _ = std::fs::remove_file(&tmp);
        assert!(Abl4File::read_from(&mut Cursor::new(&huge_hdr)).is_err());

        let overflow_abl = Abl4File {
            path: None,
            header: Abl4Header {
                hidden_size: (u32::MAX as usize) + 1,
                num_layers: 1,
                max_rank: 1,
            },
            layers: vec![],
        };
        let mut sink = Vec::new();
        assert!(overflow_abl.write_to(&mut sink).is_err());
    }
}
