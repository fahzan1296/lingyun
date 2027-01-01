//! Pengujian integrasi sesi UCI end-to-end terhadap binary `lingyun`.

use std::io::{BufRead, BufReader, Write};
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
fn run_uci_until_bestmove(script_prefix: &str) -> String {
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
            .write_all(script_prefix.as_bytes())
            .expect("gagal menulis perintah UCI");
        stdin.flush().expect("gagal flush stdin");
    }

    let stdout = child.stdout.take().expect("stdout tersedia");
    let mut reader = BufReader::new(stdout);
    let mut out = String::new();
    let mut line = String::new();
    while reader.read_line(&mut line).expect("gagal membaca stdout") > 0 {
        out.push_str(&line);
        if line.contains("bestmove") {
            break;
        }
        line.clear();
    }

    if let Some(stdin) = child.stdin.as_mut() {
        let _ = stdin.write_all(b"quit\n");
        let _ = stdin.flush();
    }
    let _ = child.wait();
    out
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
        "uci\nsetoption name Hash value 8\nsetoption name Threads value 2\nposition startpos\nperft 2\nquit\n",
    );
    assert!(out.contains("perft 2: 400"), "perft 2 harus 400:\n{out}");

    let out = run_uci_until_bestmove("uci\nisready\nposition startpos\ngo depth 4\n");
    let info = out
        .lines()
        .rev()
        .find(|line| line.starts_with("info depth 4 "))
        .unwrap_or_else(|| panic!("tidak ada info depth 4:\n{out}"));
    assert!(
        !info.contains(" nodes 0"),
        "pencarian depth 4 harus menelusuri node > 0:\n{info}"
    );
    let nodes = info
        .split(" nodes ")
        .nth(1)
        .and_then(|rest| rest.split(' ').next())
        .and_then(|n| n.parse::<u64>().ok())
        .unwrap_or_else(|| panic!("info tidak berisi nodes valid:\n{info}"));
    assert!(nodes > 0, "nodes harus > 0:\n{info}");
    assert!(out.contains("bestmove "), "harus mencetak bestmove:\n{out}");
}

#[test]
fn uci_options_and_ponderhit() {
    let out = run_uci_session(
        "uci\nsetoption name MultiPV value 3\nsetoption name UCI_ShowWDL value true\nsetoption name BookFile value /tmp/book.bin\nsetoption name Ponder value true\nisready\nquit\n",
    );
    assert!(out.contains("uciok"), "handshake harus uciok:\n{out}");
    assert!(out.contains("readyok"), "isready harus readyok:\n{out}");
    for opt in [
        "option name MultiPV type spin",
        "option name UCI_ShowWDL type check",
        "option name BookFile type string",
        "option name Ponder type check",
    ] {
        assert!(out.contains(opt), "opsi {opt} harus diumumkan:\n{out}");
    }

    let out = run_uci_until_bestmove(
        "uci\nisready\nsetoption name MultiPV value 3\nsetoption name UCI_ShowWDL value true\nsetoption name BookFile value /tmp/book.bin\nsetoption name Ponder value true\nposition startpos\ngo movetime 200\nponderhit\n",
    );
    assert!(
        out.contains("bestmove "),
        "ponderhit tidak boleh menghentikan pencarian:\n{out}"
    );
}
#[test]
fn uci_multipv_reports_variations() {
    let out = run_uci_until_bestmove(
        "uci\nisready\nsetoption name MultiPV value 3\nposition startpos\ngo depth 4\n",
    );
    for n in 1..=3 {
        assert!(
            out.lines()
                .any(|line| line.contains(&format!("multipv {n} "))),
            "MultiPV harus melaporkan variasi {n}:\n{out}"
        );
    }
    let bestmove = out
        .lines()
        .find_map(|line| line.strip_prefix("bestmove "))
        .unwrap_or("");
    assert!(!bestmove.is_empty(), "bestmove harus ada:\n{out}");
    let first_pv = out
        .lines()
        .find(|line| line.contains("multipv 1 "))
        .and_then(|line| line.split(" pv ").nth(1))
        .and_then(|pv| pv.split_whitespace().next())
        .unwrap_or("");
    assert_eq!(
        bestmove, first_pv,
        "bestmove harus sama dengan PV pertama:\n{out}"
    );
}

#[test]
fn uci_multipv_reports_variations_with_threads() {
    let out = run_uci_until_bestmove(
        "uci\nisready\nsetoption name Threads value 2\nsetoption name MultiPV value 3\nposition startpos\ngo depth 4\n",
    );
    for n in 1..=3 {
        assert!(
            out.lines()
                .any(|line| line.contains(&format!("multipv {n} "))),
            "MultiPV dengan Threads>1 harus tetap melaporkan variasi {n}:\n{out}"
        );
    }
    let bestmove = out
        .lines()
        .find_map(|line| line.strip_prefix("bestmove "))
        .unwrap_or("");
    assert!(!bestmove.is_empty(), "bestmove harus ada:\n{out}");
}

#[test]
fn uci_eval_and_display_commands() {
    let out = run_uci_session("position startpos moves e2e4 e7e5\nd\neval\nquit\n");
    assert!(out.contains("Fen: rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq"));
    assert!(out.contains("info string eval ("));
}
#[test]
fn uci_setoption_evalfile_missing_file() {
    let out = run_uci_session(
        "uci\nsetoption name EvalFile value /tmp/lingyun_test_missing.ly1\nisready\nquit\n",
    );
    assert!(
        out.contains("EvalFile error: /tmp/lingyun_test_missing.ly1"),
        "file yang tidak ada harus melaporkan EvalFile error:\n{out}"
    );
}

#[test]
fn uci_setoption_evalfile_invalid_file() {
    std::fs::write("/tmp/lingyun_test_bad.ly1", b"not-a-ly1-model").expect("tulis berkas uji");
    let out = run_uci_session(
        "uci\nsetoption name EvalFile value /tmp/lingyun_test_bad.ly1\nisready\nquit\n",
    );
    assert!(
        out.contains("EvalFile invalid: /tmp/lingyun_test_bad.ly1"),
        "berkas tidak valid harus melaporkan EvalFile invalid:\n{out}"
    );
    let _ = std::fs::remove_file("/tmp/lingyun_test_bad.ly1");
}

#[test]
fn uci_eval_outputs_score() {
    let out = run_uci_session("position startpos\neval\nquit\n");
    assert!(
        out.contains("info string eval ("),
        "eval harus mencetak skor:\n{out}"
    );
    assert!(
        out.lines()
            .any(|line| line.starts_with("info string eval (")),
        "baris eval harus diawali info string eval :\n{out}"
    );
}

fn run_uci_session_in(script: &str, cwd: &std::path::Path) -> String {
    let bin = env!("CARGO_BIN_EXE_lingyun");
    let mut child = Command::new(bin)
        .current_dir(cwd)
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
fn uci_eval_fallback_psqt_when_no_model() {
    let tmp = std::env::temp_dir().join(format!("lingyun_test_fallback_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let out = run_uci_session_in("uci\nposition startpos\neval\nquit\n", &tmp);
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        out.contains("info string eval (PSQT fallback)"),
        "harus PSQT fallback (auto-load default model gagal):\n{out}"
    );
}

#[test]
fn uci_bookfile_returns_book_move() {
    let tmp = std::env::temp_dir().join(format!("lingyun_test_bookfile_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let book = tmp.join("book.bin");

    // Entri Polyglot 16-byte big-endian: key, raw move, weight, learn, padding.
    let key: u64 = 0x463b96181691fc9c;
    let raw: u16 = 28 | (12 << 6);
    let mut bytes = Vec::with_capacity(16);
    bytes.extend_from_slice(&key.to_be_bytes());
    bytes.extend_from_slice(&raw.to_be_bytes());
    bytes.extend_from_slice(&1u16.to_be_bytes());
    bytes.extend_from_slice(&0u16.to_be_bytes());
    bytes.extend_from_slice(&0u16.to_be_bytes());
    assert_eq!(bytes.len(), 16);
    std::fs::write(&book, &bytes).expect("gagal menulis buku");

    let out = run_uci_session_in(
        &format!(
            "uci\nisready\nsetoption name BookFile value {}\nposition startpos\ngo depth 2\n",
            book.display()
        ),
        &tmp,
    );
    let _ = std::fs::remove_dir_all(&tmp);

    assert!(
        out.contains("bestmove e2e4"),
        "harus memilih gerakan dari buku e2e4:\n{out}"
    );
}

#[test]
fn uci_bookfile_cached_after_file_removed() {
    let tmp = std::env::temp_dir().join(format!("lingyun_test_bookcache_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let book = tmp.join("book.bin");
    let key: u64 = 0x463b96181691fc9c;
    let raw: u16 = 28 | (12 << 6);
    let mut bytes = Vec::with_capacity(16);
    bytes.extend_from_slice(&key.to_be_bytes());
    bytes.extend_from_slice(&raw.to_be_bytes());
    bytes.extend_from_slice(&1u16.to_be_bytes());
    bytes.extend_from_slice(&0u16.to_be_bytes());
    bytes.extend_from_slice(&0u16.to_be_bytes());
    std::fs::write(&book, &bytes).expect("gagal menulis buku");

    let bin = env!("CARGO_BIN_EXE_lingyun");
    let mut child = Command::new(bin)
        .current_dir(&tmp)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("gagal menjalankan binary lingyun");
    let mut reader = BufReader::new(child.stdout.take().expect("stdout"));
    let mut stdin = child.stdin.take().expect("stdin");

    let mut read_until_bestmove = |out: &mut String| {
        let mut line = String::new();
        loop {
            line.clear();
            if reader.read_line(&mut line).expect("gagal membaca stdout") == 0 {
                break;
            }
            out.push_str(&line);
            if line.contains("bestmove") {
                break;
            }
        }
    };

    write!(
        stdin,
        "setoption name BookFile value {}\nposition startpos\ngo depth 2\n",
        book.display()
    )
    .expect("gagal menulis stdin");
    stdin.flush().expect("flush stdin");
    let mut first = String::new();
    read_until_bestmove(&mut first);
    assert!(
        first.contains("bestmove e2e4"),
        "go pertama harus dari book:\n{first}"
    );

    std::fs::remove_file(&book).expect("gagal hapus buku");
    writeln!(stdin, "go depth 2").expect("gagal menulis go");
    stdin.flush().expect("flush stdin");
    let mut second = String::new();
    read_until_bestmove(&mut second);
    assert!(
        second.contains("bestmove e2e4"),
        "book yang sudah di-cache tetap dipakai setelah file dihapus:\n{second}"
    );

    let _ = writeln!(stdin, "quit");
    let _ = stdin.flush();
    let _ = child.wait();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn uci_show_wdl_toggles_wdl_output() {
    let out = run_uci_until_bestmove(
        "uci\nisready\nsetoption name UCI_ShowWDL value true\nposition startpos\ngo depth 2\n",
    );
    assert!(
        out.contains(" wdl "),
        "UCI_ShowWDL=true harus mencetak wdl:\n{out}"
    );

    let line = out
        .lines()
        .find(|l| l.contains(" wdl "))
        .expect("baris wdl harus ada");
    let triple = line.split(" wdl ").nth(1).unwrap_or("");
    let mut it = triple.split_whitespace();
    let w: i32 = it.next().unwrap().parse().unwrap();
    let d: i32 = it.next().unwrap().parse().unwrap();
    let l: i32 = it.next().unwrap().parse().unwrap();
    for v in [w, d, l] {
        assert!(
            (0..=1000).contains(&v),
            "komponen wdl di luar 0..=1000: {w} {d} {l}"
        );
    }
    assert!(
        (995..=1005).contains(&(w + d + l)),
        "total wdl harus ~1000: {w} {d} {l}"
    );

    let out = run_uci_until_bestmove(
        "uci\nisready\nsetoption name UCI_ShowWDL value false\nposition startpos\ngo depth 2\n",
    );
    assert!(
        !out.contains(" wdl "),
        "UCI_ShowWDL=false tidak boleh mencetak wdl:\n{out}"
    );
}

#[test]
fn uci_ponder_stops_on_ponderhit_and_stop() {
    let out = run_uci_until_bestmove("uci\nisready\nposition startpos\ngo ponder\nponderhit\n");
    assert_eq!(
        out.matches("bestmove ").count(),
        1,
        "ponderhit harus menghentikan pencarian tepat satu kali:\n{out}"
    );

    let out = run_uci_until_bestmove("uci\nisready\nposition startpos\ngo ponder\nstop\n");
    assert_eq!(
        out.matches("bestmove ").count(),
        1,
        "stop harus menghentikan pencarian tepat satu kali:\n{out}"
    );
}

#[test]
fn uci_bullet_clock_returns_bestmove_in_time() {
    let out = run_uci_until_bestmove("uci\nisready\nposition startpos\ngo wtime 1000 btime 1000\n");
    assert!(out.contains("bestmove "), "harus ada bestmove:\n{out}");
    let time_ms = out
        .lines()
        .filter_map(|l| l.strip_prefix("info "))
        .filter_map(|rest| rest.split(" time ").nth(1))
        .filter_map(|r| r.split(' ').next())
        .filter_map(|v| v.parse::<u64>().ok())
        .max()
        .unwrap_or(0);
    assert!(
        time_ms < 800,
        "waktu search bullet harus di bawah jam ({time_ms} ms):\n{out}"
    );
}

#[test]
fn uci_go_infinite_ignores_clock_until_stop() {
    use std::time::{Duration, Instant};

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
            .write_all(b"uci\nisready\nposition startpos\ngo infinite wtime 100 btime 100\n")
            .expect("gagal menulis perintah UCI");
        stdin.flush().expect("gagal flush stdin");
    }
    let mut stdin = child.stdin.take().expect("stdin tersedia");
    let stopper = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(400));
        let _ = stdin.write_all(b"stop\n");
        let _ = stdin.flush();
        std::thread::sleep(Duration::from_millis(300));
    });
    let stdout = child.stdout.take().expect("stdout tersedia");
    let mut reader = BufReader::new(stdout);
    let start = Instant::now();
    let mut line = String::new();
    let mut out = String::new();
    let mut elapsed_ms = 0u128;
    while reader.read_line(&mut line).expect("gagal membaca stdout") > 0 {
        out.push_str(&line);
        let is_best = line.contains("bestmove");
        line.clear();
        if is_best {
            elapsed_ms = start.elapsed().as_millis();
            break;
        }
    }
    stopper.join().expect("thread stop gagal");
    let _ = child.kill();
    let _ = child.wait();
    assert!(out.contains("bestmove "), "harus ada bestmove:\n{out}");
    assert!(
        elapsed_ms >= 300,
        "go infinite tidak boleh berhenti sendiri karena clock ({elapsed_ms} ms):\n{out}"
    );
}

#[test]
fn uci_go_infinite_depth_returns_bestmove() {
    let out = run_uci_until_bestmove("uci\nisready\nposition startpos\ngo infinite depth 2\n");
    assert!(out.contains("bestmove "), "harus ada bestmove:\n{out}");
}

#[test]
fn uci_invalid_fen_keeps_previous_position() {
    let out =
        run_uci_session("uci\nisready\nposition startpos\nposition fen not a valid fen\nd\nquit\n");
    let fen_line = out.lines().find(|l| l.contains("Fen:")).unwrap_or("");
    assert!(
        fen_line.contains("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        "FEN sebelumnya harus dipertahankan:\n{out}"
    );
}

#[test]
fn uci_kingless_fen_is_rejected() {
    let out = run_uci_session(
        "uci\nisready\nposition startpos\nposition fen 8/8/8/8/8/8/8/8 w - - 0 1\nd\nquit\n",
    );
    let fen_line = out.lines().find(|l| l.contains("Fen:")).unwrap_or("");
    assert!(
        fen_line.contains("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        "FEN tanpa raja harus ditolak:\n{out}"
    );
}

#[test]
fn uci_default_position_is_startpos() {
    let out = run_uci_session("uci\nisready\nd\nquit\n");
    assert!(
        out.contains("Fen: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        "posisi default harus startpos:\n{out}"
    );
    let out2 = run_uci_until_bestmove("uci\nisready\ngo depth 2\n");
    assert!(
        out2.contains("bestmove "),
        "harus ada bestmove valid:\n{out2}"
    );
    assert!(
        !out2.trim_end().ends_with("bestmove"),
        "bestmove tidak boleh kosong:\n{out2}"
    );
}

#[test]
fn uci_ep_square_is_validated() {
    let valid = run_uci_session(
        "uci\nisready\nposition fen rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1\nd\nquit\n",
    );
    assert!(
        valid.contains("Fen: rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"),
        "ep valid harus dipertahankan:\n{valid}"
    );
    let invalid = run_uci_session(
        "uci\nisready\nposition fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e6 0 1\nd\nquit\n",
    );
    assert!(
        invalid.contains("Fen: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        "ep tanpa pion pendukung harus dibuang:\n{invalid}"
    );
}

#[test]
fn uci_ponder_ignores_clock_until_ponderhit() {
    use std::time::{Duration, Instant};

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
            .write_all(b"uci\nisready\nposition startpos\ngo ponder wtime 50 btime 50\n")
            .expect("gagal menulis perintah UCI");
        stdin.flush().expect("gagal flush stdin");
    }
    let mut stdin = child.stdin.take().expect("stdin tersedia");
    let stopper = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(400));
        let _ = stdin.write_all(b"ponderhit\n");
        let _ = stdin.flush();
        std::thread::sleep(Duration::from_millis(300));
    });
    let stdout = child.stdout.take().expect("stdout tersedia");
    let mut reader = BufReader::new(stdout);
    let start = Instant::now();
    let mut line = String::new();
    let mut out = String::new();
    let mut elapsed_ms = 0u128;
    while reader.read_line(&mut line).expect("gagal membaca stdout") > 0 {
        out.push_str(&line);
        let is_best = line.contains("bestmove");
        line.clear();
        if is_best {
            elapsed_ms = start.elapsed().as_millis();
            break;
        }
    }
    stopper.join().expect("thread ponderhit gagal");
    let _ = child.kill();
    let _ = child.wait();
    assert!(out.contains("bestmove "), "harus ada bestmove:\n{out}");
    assert!(
        elapsed_ms >= 300,
        "go ponder tidak boleh berhenti karena clock ({elapsed_ms} ms):\n{out}"
    );
}

#[test]
fn uci_illegal_move_is_ignored() {
    let out = run_uci_session("uci\nisready\nposition startpos moves e2e4 e7e7\nperft 2\nquit\n");
    assert!(
        out.contains("perft 2: 600"),
        "perft setelah e2e4 harus 600:\n{out}"
    );
    assert!(
        out.contains("info string illegal move ignored: e7e7"),
        "pesan info langkah ilegal harus di stdout:\n{out}"
    );
    assert!(!out.contains("panicked"), "tidak boleh panic:\n{out}");
}

#[test]
fn uci_go_depth_zero_runs_until_stop() {
    use std::time::{Duration, Instant};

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
            .write_all(b"uci\nisready\nposition startpos\ngo depth 0\n")
            .expect("gagal menulis perintah UCI");
        stdin.flush().expect("gagal flush stdin");
    }
    let mut stdin = child.stdin.take().expect("stdin tersedia");
    let stopper = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        let _ = stdin.write_all(b"stop\n");
        let _ = stdin.flush();
        std::thread::sleep(Duration::from_millis(200));
    });
    let stdout = child.stdout.take().expect("stdout tersedia");
    let mut reader = BufReader::new(stdout);
    let start = Instant::now();
    let mut line = String::new();
    let mut out = String::new();
    let mut elapsed_ms = 0u128;
    while reader.read_line(&mut line).expect("gagal membaca stdout") > 0 {
        out.push_str(&line);
        let is_best = line.contains("bestmove");
        line.clear();
        if is_best {
            elapsed_ms = start.elapsed().as_millis();
            break;
        }
    }
    stopper.join().expect("thread stop gagal");
    let _ = child.kill();
    let _ = child.wait();
    assert!(out.contains("bestmove "), "harus ada bestmove:\n{out}");
    assert!(
        elapsed_ms >= 200,
        "go depth 0 tidak boleh berhenti sendiri ({elapsed_ms} ms):\n{out}"
    );
}

#[test]
fn uci_newgame_resets_position() {
    let out =
        run_uci_session("uci\nisready\nposition startpos moves e2e4\nd\nucinewgame\nd\nquit\n");
    let fens: Vec<&str> = out.lines().filter(|l| l.contains("Fen:")).collect();
    assert_eq!(fens.len(), 2, "harus ada dua baris Fen:\n{out}");
    assert!(
        fens[1].contains("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        "ucinewgame harus reset ke startpos:\n{out}"
    );
}

#[test]
fn uci_setoption_invalid_values_do_not_panic() {
    let out = run_uci_session(
        "uci\nisready\nsetoption name Hash value abc\nsetoption name MultiPV value -5\nsetoption name Threads value nope\nsetoption name EvalFile value /no/such/file.ly1\nisready\nquit\n",
    );
    assert!(out.contains("readyok"), "engine harus tetap siap:\n{out}");
    assert!(!out.contains("panicked"), "tidak boleh panic:\n{out}");
}

#[test]
fn uci_castling_rights_are_sanitized() {
    let out = run_uci_session(
        "uci\nisready\nposition fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 w KQkq - 0 1\nd\nquit\n",
    );
    assert!(
        out.contains("Fen: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 w Qkq - 0 1"),
        "hak castling tanpa benteng harus dibuang:\n{out}"
    );
}

#[test]
fn uci_ponder_does_not_mutate_position() {
    let out = run_uci_session("uci\nisready\nposition startpos\ngo ponder\nstop\nd\nquit\n");
    let fen = out.lines().find(|l| l.contains("Fen:")).unwrap_or("");
    assert!(
        fen.contains("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        "go ponder tidak boleh mengubah posisi engine:\n{out}"
    );
}

#[test]
fn uci_bench_is_deterministic() {
    let script = "uci\nisready\nbench 4\nquit\n";
    let a = run_uci_session(script);
    let b = run_uci_session(script);
    fn bench_nodes(out: &str) -> String {
        out.lines()
            .find(|l| l.starts_with("info string bench"))
            .and_then(|l| l.split(" nodes ").nth(1))
            .and_then(|r| r.split(' ').next())
            .unwrap_or("")
            .to_string()
    }
    let na = bench_nodes(&a);
    let nb = bench_nodes(&b);
    assert!(!na.is_empty(), "bench harus melaporkan nodes:\n{a}");
    assert_eq!(na, nb, "bench 4 harus deterministik:\n{a}\n{b}");
}
