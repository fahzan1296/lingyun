//! Eksekusi gerakan: pembaruan papan tanpa catatan undo.
//! Setiap bidang yang diubah gerakan ditulis di sini; `unmake` memulihkan seluruh
//! posisi dari catatan yang di- push.

pub mod apply;
pub mod check;
pub mod make;
pub mod unmake;

pub use apply::do_move;
pub use make::push_undo;
pub use unmake::undo_move;
