//! Contoh binary SPRT benchmark.
//! Usage: cargo run --example sprt -- [depth_a] [depth_b] [max_games] [elo1]
//!
//! Bandingkan dua konfigurasi mesin (beda depth) menggunakan uji SPRT.
//! elo1 adalah selisih elo under H1 (default 5; naikkan untuk konvergensi lebih cepat).

use lingyun::sprt::{EngineConfig, SprtConfig, SprtHarness};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let depth_a: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(6);
    let depth_b: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let max_games: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(200);
    let elo1: i32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(5);

    let config_a = EngineConfig {
        depth: depth_a,
        contempt: 0,
        threads: 1,
    };
    let config_b = EngineConfig {
        depth: depth_b,
        contempt: 0,
        threads: 1,
    };
    let sprt_config = SprtConfig {
        elo1,
        ..SprtConfig::default()
    };

    println!(
        "SPRT benchmark: depth {} vs depth {}, max {} games, elo1={}\n",
        depth_a, depth_b, max_games, elo1
    );

    let harness = SprtHarness::new(config_a, config_b, sprt_config, max_games, 512);
    let result = harness.run();

    println!("Keputusan: {:?}", result.decision);
    println!("Games: {}", result.games);
    println!("W/D/L: {}/{}/{}", result.wins, result.draws, result.losses);
    println!("Elo estimasi (A vs B): {:.2}", result.elo);
    println!("LLR: {:.4}", result.llr);
    println!(
        "Bounds: [{:.4}, {:.4}]",
        result.lower_bound, result.upper_bound
    );

    match result.decision {
        lingyun::sprt::SprtDecision::AcceptH1 => {
            println!(
                "Simpulan: mesin A (depth {}) signifikan lebih kuat dari B (depth {})",
                depth_a, depth_b
            );
        }
        lingyun::sprt::SprtDecision::AcceptH0 => {
            println!("Simpulan: tidak cukup bukti bahwa A lebih kuat dari B");
        }
        lingyun::sprt::SprtDecision::Continue => {
            println!("Simpulan: SPRT belum konvergen dalam {} games", max_games);
        }
    }
}
