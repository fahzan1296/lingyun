//! Item runtime minimal untuk target engine.
//! Core tidak pernah mengalokasi dan tidak pernah mengambil pointer ke
//! blok heap; crate `alloc` tidak pernah ditautkan. Panik ditangani oleh
//! runtime standar (tidak ada `#[panic_handler]` kustom di sini karena
//! lingyun bukan crate `no_std`).
