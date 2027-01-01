//! Lingyun UCI host binary.
//! Protokol UCI dibaca dari stdin dan respons ditulis ke stdout.
//! Mendukung argumen CLI `bench [depth] [threads]` dan `bench-nnue [depth] [threads]`.

mod uci;

use std::io::{self, BufRead};
use uci::Engine;
use uci::engine::commands::run_bench_with_threads;

fn load_default_model(engine: &Engine) {
    // Model Lingyun disediakan terpisah (GitHub Releases / Hugging Face),
    // tidak di-commit ke source repo. Resolusi:
    // 1. `LINGYUN_MODEL` env var (path eksplisit)
    // 2. `models/lingyun-model.ly1`, `models/lingyun-1.ly1`, `lingyun-model.ly1`, `lingyun-1.ly1`
    if let Ok(path) = std::env::var("LINGYUN_MODEL")
        && let Ok(bytes) = std::fs::read(&path)
        && engine.load_model(&bytes)
    {
        return;
    }
    for path in [
        "models/lingyun-model.ly1",
        "models/lingyun-1.ly1",
        "lingyun-model.ly1",
        "lingyun-1.ly1",
    ] {
        if let Ok(bytes) = std::fs::read(path)
            && engine.load_model(&bytes)
        {
            return;
        }
    }
}

fn main() {
    let engine = Engine::new();
    load_default_model(&engine);

    let args: Vec<String> = std::env::args().collect();
    if let Some(cmd) = args.get(1)
        && (cmd == "bench" || cmd == "bench-nnue")
    {
        let depth = args.get(2).and_then(|s| s.parse::<u32>().ok()).unwrap_or(8);
        let threads = args
            .get(3)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1);
        run_bench_with_threads(&engine, depth, threads, cmd == "bench-nnue");
        return;
    }

    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        uci::handle_command(&engine, &line);
    }
    engine.stop_and_join();
}
