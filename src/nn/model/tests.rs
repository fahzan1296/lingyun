//! Pengujian unit untuk validasi dan roundtrip serialisasi format biner `.ly1`.

use super::encode::write_u32;
use super::*;

#[test]
fn validate_rejects_bad_buffers() {
    assert!(!validate(&[]));
    assert!(!validate(&[0u8; 64]));
    assert!(!validate(&vec![0u8; LY_FILE_LEN_HM16 - 1]));

    // Buat model HM16 valid untuk uji deteksi korupsi.
    let mut m = LyModel::empty();
    m.hm16 = Some(Hm16Weights::empty());
    m.loaded = TRUE;
    let buf = m.serialize();
    assert_eq!(buf.len(), LY_FILE_LEN_HM16);
    assert!(validate(&buf));

    // Korupsi magic.
    let mut bad = buf.clone();
    bad[0] = b'X';
    assert!(!validate(&bad));

    // Korupsi versi.
    bad[3] = 2;
    assert!(!validate(&bad));
    bad[3] = LY_VERSION;

    // Korupsi dimensi H (harus LY_HM16_H).
    write_u32(&mut bad, 16, (LY_HM16_H + 1) as u32x);
    assert!(!validate(&bad));
    write_u32(&mut bad, 16, LY_HM16_H as u32x);

    // Korupsi body.
    bad[LY_HEADER_LEN] ^= 0xFF;
    assert!(!validate(&bad));
}

#[test]
fn serialize_and_load_roundtrip() {
    let mut hm = Hm16Weights::empty();
    hm.b_out[0] = 42;
    hm.w_out[0][0][0] = 123;

    let mut src = Box::new(LyModel::empty());
    src.hm16 = Some(hm);
    src.loaded = TRUE;

    let buf = src.serialize();
    assert_eq!(buf.len(), LY_FILE_LEN_HM16);
    assert!(validate(&buf));

    let mut dst = Box::new(LyModel::empty());
    assert!(!dst.loaded);
    assert!(load_into(&buf, &mut dst));
    assert!(dst.loaded);
    assert_eq!(dst.hm16.as_deref().unwrap().b_out[0], 42);
    assert_eq!(dst.hm16.as_deref().unwrap().w_out[0][0][0], 123);
}
