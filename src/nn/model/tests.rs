//! Pengujian unit untuk validasi dan roundtrip serialisasi format biner `.ly1`.

use super::encode::write_u32;
use super::*;

#[test]
fn validate_rejects_bad_buffers() {
    assert!(!validate(&[]));
    assert!(!validate(&[0u8; 64]));
    assert!(!validate(&vec![0u8; LY_FILE_LEN - 1]));

    let model = Box::new(LyModel::empty());
    let mut buf = model.serialize();
    assert!(validate(&buf));

    buf[0] = b'X';
    assert!(!validate(&buf));
    buf[0] = b'L';

    buf[3] = 2;
    assert!(!validate(&buf));
    buf[3] = LY_VERSION;

    write_u32(&mut buf, 16, (LY_H_K + 1) as u32);
    assert!(!validate(&buf));
    write_u32(&mut buf, 16, LY_H_K as u32);

    buf[LY_HEADER_LEN] ^= 0xFF;
    assert!(!validate(&buf));
}

#[test]
fn serialize_and_load_roundtrip() {
    let mut src = Box::new(LyModel::empty());
    src.w_k[7] = 123;
    src.b_acc[1][42] = -77;
    src.w_psqt[4][27] = 900;
    src.b_s1[0][0] = 55;
    src.b_head[3][2] = 19;

    let buf = src.serialize();
    let mut dst = Box::new(LyModel::empty());
    assert!(!dst.loaded);
    assert!(load_into(&buf, &mut dst));
    assert!(dst.loaded);
    assert_eq!(dst.w_k[7], 123);
    assert_eq!(dst.b_acc[1][42], -77);
    assert_eq!(dst.w_psqt[4][27], 900);
    assert_eq!(dst.b_s1[0][0], 55);
    assert_eq!(dst.b_head[3][2], 19);
}
