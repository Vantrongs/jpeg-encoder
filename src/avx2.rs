mod fdct;
mod ycbcr;

use crate::encoder::{AlignedBlock, Operations, QuantizedBlock};
use crate::quantization::QuantizationTable;
use crate::writer::zigzag;

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub use fdct::fdct_avx2;
pub use ycbcr::*;

pub(crate) struct AVX2Operations;

impl Operations for AVX2Operations {
    #[inline]
    fn transform(block: &mut AlignedBlock, table: &QuantizationTable) -> QuantizedBlock {
        // SAFETY: the encoder selects these operations after detecting AVX2.
        unsafe { transform(block, table) }
    }
}

#[target_feature(enable = "avx2")]
fn transform(block: &mut AlignedBlock, table: &QuantizationTable) -> QuantizedBlock {
    fdct_avx2(block);
    for i in (0..64).step_by(16) {
        // All three arrays hold 64 lanes. Each unaligned access covers 16 lanes.
        unsafe {
            let ptr = block.data.as_mut_ptr().add(i).cast();
            let values = _mm256_loadu_si256(ptr);
            let bias = _mm256_loadu_si256(table.corrections.as_ptr().add(i).cast());
            let reciprocal = _mm256_loadu_si256(table.reciprocals.as_ptr().add(i).cast());
            let magnitude = _mm256_add_epi16(_mm256_abs_epi16(values), bias);
            let quantized = _mm256_mulhi_epu16(magnitude, reciprocal);
            _mm256_storeu_si256(ptr, _mm256_sign_epi16(quantized, values));
        }
    }
    let data = zigzag(&block.data);
    QuantizedBlock::Coefficients(data)
}
