pub(crate) mod demo;
pub(crate) mod verify_a;
pub(crate) mod verify_b;

pub(crate) fn run_full_v24_verification() {
    verify_a::run_verify_part_a();
    verify_b::run_verify_part_b();
}
