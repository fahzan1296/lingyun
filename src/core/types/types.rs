//! Alias bilangan bulat lebar tetap dan konstanta yang digunakan engine.
//! Engine tidak pernah mengalokasi dan tidak pernah mengambil pointer ke
//! blok heap, jadi seluruh engine berbicara dengan bilangan bulat ini.

pub type u8x = u8;
pub type i8x = i8;
pub type u16x = u16;
pub type i16x = i16;
pub type u32x = u32;
pub type i32x = i32;
pub type u64x = u64;
pub type i64x = i64;
pub type usizex = usize;
pub type isizex = isize;
pub type boolx = bool;

pub const TRUE: boolx = true;
pub const FALSE: boolx = false;

/// Konstanta pointer nol. `0 as *mut ()` adalah ejaan kanonis no_std;
/// `ptr::null_mut()` tidak tersedia tanpa jalur `core::`.
#[allow(clippy::zero_ptr)]
pub const NULL: *mut () = 0 as *mut ();

/// Nilai skor yang masih tidak diketahui (batas atas/bawah search, belum di-set).
pub const SCORE_NONE: i32x = 100_000;

/// Skor tak hingga untuk jendela aspirasi (masih bilangan bulat, bukan float).
pub const SCORE_INF: i32x = 30_000;

/// Skor mate yang ditemukan dalam `n` ply.
#[inline(always)]
pub fn mate_in(plies: i32x) -> i32x {
    SCORE_INF - plies
}
