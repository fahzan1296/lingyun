//! Pengujian integrasi sesi UCI end-to-end terhadap binary `lingyun`.

use std::io::Write;
use std::process::{Command, Stdio};

fn run_uci_session(script: &str) -> String {
    let bin = env!("CARGO_BIN_EXE_lingyun");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("gagal menjalankan binary lingyun");

    {
        let stdin = child.stdin.as_mut().expect("stdin tersedia");
        stdin
            .write_all(script.as_bytes())
            .expect("gagal menulis perintah UCI");
    }

    let output = child.wait_with_output().expect("gagal menunggu binary");
    assert!(output.status.success(), "binary lingyun harus keluar 0");
    String::from_utf8(output.stdout).expect("stdout harus UTF-8 valid")
}

#[test]
fn uci_handshake_options_and_readyok() {
    let out = run_uci_session("uci\nisready\nquit\n");
    assert!(out.contains("id name Lingyun 1.1 (experimental, LY-Net v1)"));
    assert!(out.contains("id author Fahzan Dewantara"));
    assert!(out.contains("option name Hash type spin"));
    assert!(out.contains("option name Clear Hash type button"));
    assert!(out.contains("option name Threads type spin"));
    assert!(out.contains("option name EvalFile type string"));
    assert!(out.contains("option name Contempt type spin"));
    assert!(out.contains("uciok"));
    assert!(out.contains("readyok"));
}

#[test]
fn uci_perft_and_go_depth() {
    let out = run_uci_session(
        "uci\nsetoption name Hash value 8\nsetoption name Threads value 2\nposition startpos\nperft 2\ngo depth 3\nisready\nquit\n",
    );
    assert!(out.contains("perft 2: 400"), "perft 2 harus 400:\n{out}");
    assert!(
        out.contains("info depth "),
        "harus mencetak info depth:\n{out}"
    );
    assert!(out.contains("bestmove "), "harus mencetak bestmove:\n{out}");
}

#[test]
fn uci_eval_and_display_commands() {
    let out = run_uci_session("position startpos moves e2e4 e7e5\nd\neval\nquit\n");
    assert!(out.contains("Fen: rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq"));
    assert!(out.contains("info string eval ("));
}
