//! Lingyun chess engine library.
//!
//! Modul inti (`core`) bebas alokasi dan tidak mengandalkan standard library
//! pada jalur catur. Modul `nn` carries arsitektur LY-Net v1, dan `search`
//! mengandalkan `nn` untuk evaluasi. Arah dependensi: core → nn → search → uci.

#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case)]

pub mod core;
pub mod nn;
pub mod search;
pub mod sprt;
