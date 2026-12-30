//! Pengolahan bit, cabang, dan memori.
//! Setiap fungsi `#[inline(always)]` sehingga kompiler menghasilkan instruksi
//! platform (CTZ, CLZ, CNT) sebagai ganti panggilan fungsi.

use super::types::*;

#[inline(always)]
/// Petunjuk cabang: kemungkinan kondisi benar.
pub fn likely(cond: boolx) -> boolx {
    cond
}

#[inline(always)]
/// Petunjuk cabang: kemungkinan kondisi salah.
pub fn unlikely(cond: boolx) -> boolx {
    cond
}

#[inline(always)]
/// Petunjuk pengoptimal: kondisi diasumsikan benar; UB jika salah.
pub fn assume(cond: boolx) {
    if !cond {
        unsafe {
            core::hint::unreachable_unchecked();
        }
    }
}

/// Salin `count` byte dari `src` ke `dst` (tidak tumpang tindih).
///
/// # Safety
///
/// `src` and `dst` must be valid for `count` bytes and must not overlap.
pub unsafe fn copy_nonoverlapping_bytes(src: *const u8x, dst: *mut u8x, count: usizex) {
    // SAFETY: caller guarantees `src` and `dst` are valid for `count` bytes and do not overlap.
    unsafe { core::ptr::copy_nonoverlapping(src, dst, count) }
}

/// Isi `count` byte di `dst` dengan `val`.
///
/// # Safety
///
/// `dst` must be valid for `count` bytes.
pub unsafe fn write_bytes(dst: *mut u8x, val: u8x, count: usizex) {
    // SAFETY: caller guarantees `dst` is valid for `count` bytes.
    unsafe { core::ptr::write_bytes(dst, val, count) }
}

/// Indeks bit set terendah.
#[inline(always)]
pub fn ctz64(x: u64x) -> u32x {
    x.trailing_zeros()
}

/// Indeks bit set tertinggi.
#[inline(always)]
pub fn clz64(x: u64x) -> u32x {
    x.leading_zeros()
}

/// Jumlah bit yang di-set.
#[inline(always)]
pub fn popcount64(x: u64x) -> u32x {
    x.count_ones()
}

/// Masker bit set terendah (0 jika `x == 0`).
#[inline(always)]
pub fn lsb64(x: u64x) -> u64x {
    x & x.wrapping_neg()
}

/// Masker bit set tertinggi; `x` tidak boleh nol.
#[inline(always)]
pub fn msb64(x: u64x) -> u64x {
    let lz = x.leading_zeros();
    if lz == 64 { 0 } else { 1u64 << (63 - lz) }
}

/// Indeks bit set terendah, menghapusnya dari `x`.
#[inline(always)]
pub fn pop_lsb(x: &mut u64x) -> u32x {
    let r = x.trailing_zeros();
    *x &= *x - 1;
    r
}

/// Penanda tidak terjangkau untuk jalur `assume(false)`.
#[inline(always)]
pub fn unreachable() -> ! {
    panic!("tidak terjangkau");
}
