//! A linear layer whose weight is `float16`, as a GGUF file keeps the few that
//! are not in blocks (issue #613): half the bytes of the widened weight, read
//! where they lie. The product is `float32`: each weight is widened in a
//! register, exactly, and nothing else is rounded to 16 bits.

use candle_core::{Device, Result, Tensor};
use half::f16;

/// Activation rows from which the weight is widened a part at a time and given
/// to the dense product, which then uses each widened value many times.
const DENSE_ROWS: usize = 5;

/// Weight rows widened at a time there.
const PART: usize = 512;

/// `x` (contiguous, `rows` rows of `cols`) times the transposed `weight` of
/// `out` rows, as `rows` rows of `out`.
pub(crate) fn multiply(weight: &[f16], out: usize, cols: usize, x: &Tensor) -> Result<Vec<f32>> {
    let rows = x.elem_count() / cols.max(1);
    let mut product = vec![0f32; rows * out];
    if cfg!(target_arch = "aarch64") && rows < DENSE_ROWS {
        let x = x.flatten_all()?.to_vec1::<f32>()?;
        for (x, product) in x.chunks_exact(cols).zip(product.chunks_exact_mut(out)) {
            // Groups of four rows, whose part of the output is a cache line or more.
            crate::host_rows::split_out(product, 16, 256, |first, part| {
                let mut row = first * 16;
                for four in part.chunks_mut(4) {
                    dot(&weight[row * cols..(row + four.len()) * cols], x, four);
                    row += four.len();
                }
            });
        }
        return Ok(product);
    }
    let x = x.reshape((rows, cols))?;
    let mut wide = Vec::new();
    for (at, part) in weight.chunks((PART * cols).max(1)).enumerate() {
        wide.resize(part.len(), 0f32);
        crate::host_rows::split_out(&mut wide, cols, 0, |first, wide| {
            use half::slice::HalfFloatSliceExt;
            part[first * cols..first * cols + wide.len()].convert_to_f32_slice(wide);
        });
        let n = part.len() / cols;
        let w = Tensor::from_vec(std::mem::take(&mut wide), (n, cols), &Device::Cpu)?;
        let made = x.matmul(&w.t()?)?.flatten_all()?.to_vec1::<f32>()?;
        for (product, made) in product.chunks_exact_mut(out).zip(made.chunks_exact(n)) {
            product[at * PART..at * PART + n].copy_from_slice(made);
        }
    }
    Ok(product)
}

/// `x` by each of the `out.len()` rows of `weight`.
#[cfg(target_arch = "aarch64")]
fn dot(weight: &[f16], x: &[f32], out: &mut [f32]) {
    match out.len() {
        4 => out.copy_from_slice(&dot_rows::<4>(weight, x)),
        _ => {
            for (row, out) in weight.chunks_exact(x.len()).zip(out) {
                [*out] = dot_rows::<1>(row, x);
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn dot(_: &[f16], _: &[f32], _: &mut [f32]) {
    unreachable!("only aarch64 takes the rows one by one")
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_rows<const R: usize>(weight: &[f16], x: &[f32]) -> [f32; R] {
    use std::arch::aarch64::*;
    let n = x.len();
    assert_eq!(weight.len(), R * n);
    let whole = n / 8 * 8;
    let mut out = [0f32; R];
    // SAFETY: every load is of 8 values from `r * n + i` or `i`, `i + 8 <= n`.
    // `f16` is a `u16` in memory, and FCVTL is part of every aarch64.
    unsafe {
        let mut low = [vdupq_n_f32(0.0); R];
        let mut high = [vdupq_n_f32(0.0); R];
        let w = weight.as_ptr() as *const u16;
        let mut i = 0;
        while i < whole {
            let (a, b) = (vld1q_f32(x.as_ptr().add(i)), vld1q_f32(x.as_ptr().add(i + 4)));
            for r in 0..R {
                let v = vreinterpretq_f16_u16(vld1q_u16(w.add(r * n + i)));
                low[r] = vfmaq_f32(low[r], vcvt_f32_f16(vget_low_f16(v)), a);
                high[r] = vfmaq_f32(high[r], vcvt_high_f32_f16(v), b);
            }
            i += 8;
        }
        for r in 0..R {
            out[r] = vaddvq_f32(vaddq_f32(low[r], high[r]));
        }
    }
    for (r, out) in out.iter_mut().enumerate() {
        for i in whole..n {
            *out += weight[r * n + i].to_f32() * x[i];
        }
    }
    out
}
