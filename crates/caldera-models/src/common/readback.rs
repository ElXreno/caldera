use crate::ModelError;
use crate::backend::compute_argmax_and_pmax;
use caldera_cuda::{AsyncStagingBuf, CuDevicePtr, CuStream, CudaRuntimeRef};

pub struct PinnedReadbackBuf {
    logits: AsyncStagingBuf<f32>,
    scalars_f32: AsyncStagingBuf<f32>,
    tokens_u32: AsyncStagingBuf<u32>,
}

impl PinnedReadbackBuf {
    pub fn new(
        rt: impl CudaRuntimeRef,
        max_logit_elems: usize,
        max_token_elems: usize,
        max_scalar_elems: usize,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        let logits = AsyncStagingBuf::<f32>::new(&rt, max_logit_elems.max(1))?;
        let scalars_f32 = AsyncStagingBuf::<f32>::new(&rt, max_scalar_elems.max(1))?;
        let tokens_u32 = AsyncStagingBuf::<u32>::new(&rt, max_token_elems.max(1))?;
        Ok(Self {
            logits,
            scalars_f32,
            tokens_u32,
        })
    }

    pub fn for_vocab(
        rt: impl CudaRuntimeRef,
        max_rows: usize,
        vocab_size: usize,
    ) -> Result<Self, ModelError> {
        let rows = max_rows.max(1);
        let logit_elems = rows
            .checked_mul(vocab_size.max(1))
            .ok_or_else(|| ModelError::InvalidConfig("PinnedReadbackBuf logit overflow".into()))?;
        Self::new(rt, logit_elems, rows * 16, rows * 16)
    }

    pub fn host_bytes(&self) -> usize {
        self.logits.byte_len() + self.scalars_f32.byte_len() + self.tokens_u32.byte_len()
    }

    pub fn logits_staging_mut(&mut self) -> &mut AsyncStagingBuf<f32> {
        &mut self.logits
    }

    pub fn scalars_staging_mut(&mut self) -> &mut AsyncStagingBuf<f32> {
        &mut self.scalars_f32
    }

    pub fn tokens_staging_mut(&mut self) -> &mut AsyncStagingBuf<u32> {
        &mut self.tokens_u32
    }

    pub fn enqueue_logits_dtoh(
        &mut self,
        src_dev: CuDevicePtr,
        elem_count: usize,
        stream: CuStream,
    ) -> Result<(), ModelError> {
        self.logits.copy_dtoh_async(src_dev, elem_count, stream)?;
        Ok(())
    }

    pub fn enqueue_scalars_dtoh(
        &mut self,
        src_dev: CuDevicePtr,
        elem_count: usize,
        stream: CuStream,
    ) -> Result<(), ModelError> {
        self.scalars_f32
            .copy_dtoh_async(src_dev, elem_count, stream)?;
        Ok(())
    }

    pub fn enqueue_tokens_dtoh(
        &mut self,
        src_dev: CuDevicePtr,
        elem_count: usize,
        stream: CuStream,
    ) -> Result<(), ModelError> {
        self.tokens_u32
            .copy_dtoh_async(src_dev, elem_count, stream)?;
        Ok(())
    }

    pub fn read_logits(&mut self, elem_count: usize) -> Result<&[f32], ModelError> {
        let slice = self.logits.read_slice()?;
        slice.get(..elem_count).ok_or_else(|| {
            ModelError::InvalidConfig(format!(
                "PinnedReadbackBuf logits count {elem_count} exceeds {}",
                slice.len()
            ))
        })
    }

    pub fn read_scalars(&mut self, elem_count: usize) -> Result<&[f32], ModelError> {
        let slice = self.scalars_f32.read_slice()?;
        slice.get(..elem_count).ok_or_else(|| {
            ModelError::InvalidConfig(format!(
                "PinnedReadbackBuf scalars count {elem_count} exceeds {}",
                slice.len()
            ))
        })
    }

    pub fn read_tokens(&mut self, elem_count: usize) -> Result<&[u32], ModelError> {
        let slice = self.tokens_u32.read_slice()?;
        slice.get(..elem_count).ok_or_else(|| {
            ModelError::InvalidConfig(format!(
                "PinnedReadbackBuf tokens count {elem_count} exceeds {}",
                slice.len()
            ))
        })
    }

    pub fn read_argmax_and_pmax_from_logits(
        &mut self,
        src_dev: CuDevicePtr,
        vocab_size: usize,
        banned_tokens: &[u32],
        want_logits_vec: bool,
        stream: CuStream,
    ) -> Result<(u32, f32, Option<Vec<f32>>), ModelError> {
        self.enqueue_logits_dtoh(src_dev, vocab_size, stream)?;
        let slice = self.read_logits(vocab_size)?;
        let (argmax_token, p_max) = compute_argmax_and_pmax(slice, banned_tokens);
        let logits_vec = if want_logits_vec {
            let mut out = slice.to_vec();
            for &b in banned_tokens {
                if let Some(slot) = out.get_mut(b as usize) {
                    *slot = f32::NEG_INFINITY;
                }
            }
            Some(out)
        } else {
            None
        };
        Ok((argmax_token, p_max, logits_vec))
    }
}
