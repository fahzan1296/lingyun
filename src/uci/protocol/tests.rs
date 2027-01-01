//! Pengujian unit untuk parser perintah UCI dan perintah diagnostik.

use super::*;

#[test]
fn parse_multiword_setoption_and_diag_commands() {
    assert_eq!(
        parse_command("setoption name Clear Hash"),
        UciCommand::SetOption {
            name: "Clear Hash".to_string(),
            value: String::new(),
        }
    );
    assert_eq!(
        parse_command("setoption name Move Overhead value 35"),
        UciCommand::SetOption {
            name: "Move Overhead".to_string(),
            value: "35".to_string(),
        }
    );
    assert_eq!(parse_command("go perft 4"), UciCommand::Perft(4));
    assert_eq!(parse_command("perft 3"), UciCommand::Perft(3));
    assert_eq!(parse_command("bench 6"), UciCommand::Bench(Some(6)));
    assert_eq!(parse_command("eval"), UciCommand::Eval);
    assert_eq!(parse_command("d"), UciCommand::Display);
}
#[test]
fn parse_ponderhit_command() {
    assert_eq!(parse_command("ponderhit"), UciCommand::PonderHit);
}
