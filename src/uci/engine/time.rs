//! Utilitas manajemen waktu cerdas dengan batas keras panjang permainan dan perlindungan overhead.

use lingyun::core::position::board::square as sq;
use lingyun::core::types::types::u8x;

/// Batas waktu lunak dan keras yang dihitung (milidetik dari awal pencarian).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeBudget {
    /// Waktu target optimum untuk selesai dengan baik di antara iterasi iterative-deepening.
    pub soft_ms: u64,
    /// Batas keras mutlak: pencarian berhenti segera setelah tercapai.
    pub hard_ms: u64,
}

/// Hitung anggaran waktu seimbang mencegah pemikiran berlebihan pada jam panjang (mis. 16 menit)
/// serta menjaga cadangan aman pada jam kritis (tidak pernah panic pada nilai ekstrem).
#[allow(clippy::too_many_arguments)]
pub fn compute_budget(
    turn: u8x,
    movetime: Option<u64>,
    wtime: Option<u64>,
    btime: Option<u64>,
    winc: Option<u64>,
    binc: Option<u64>,
    movestogo: Option<u32>,
    move_overhead_ms: u64,
    max_move_time_ms: u64,
) -> Option<TimeBudget> {
    if let Some(mt) = movetime {
        let safe = mt.saturating_sub(move_overhead_ms.min(mt / 4)).max(1);
        let hard = if max_move_time_ms > 0 {
            safe.min(max_move_time_ms)
        } else {
            safe
        };
        return Some(TimeBudget {
            soft_ms: hard,
            hard_ms: hard,
        });
    }
    let (rem, inc) = if turn == sq::COLOR_WHITE {
        (wtime, winc.unwrap_or(0))
    } else {
        (btime, binc.unwrap_or(0))
    };
    rem.map(|ms| {
        let reserve = ms.saturating_sub(move_overhead_ms).max(1);
        let mtg = movestogo.unwrap_or(30).max(1) as u64;
        let base = if movestogo.is_some() {
            (ms / mtg).saturating_add((inc.saturating_mul(7)) / 10)
        } else {
            // Pembagi adaptif: alokasi sedikit lebih cepat pada jam sangat panjang (> 5 menit).
            let div = if ms >= 300_000 {
                38
            } else if ms < 5_000 {
                28
            } else {
                25
            };
            (ms / div).saturating_add((inc.saturating_mul(7)) / 10)
        };
        let cap = (reserve / 2).saturating_add(inc / 2).max(10);
        let mut hard = base.clamp(10, cap).min(reserve);
        if ms < 30_000 {
            hard = hard.min(400);
        }
        if max_move_time_ms > 0 {
            hard = hard.min(max_move_time_ms);
        }
        let soft = ((hard * 7) / 10).max(1).min(hard);
        TimeBudget {
            soft_ms: soft,
            hard_ms: hard,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extreme_low_time_never_panics_and_keeps_reserve() {
        let b = compute_budget(
            sq::COLOR_WHITE,
            None,
            Some(50),
            Some(50),
            Some(0),
            Some(0),
            None,
            20,
            20_000,
        )
        .expect("harus menghasilkan anggaran waktu");
        assert!(b.hard_ms <= 30);
        assert!(b.soft_ms <= b.hard_ms);
        assert!(b.soft_ms >= 1);
    }

    #[test]
    fn movetime_respects_cap() {
        let b = compute_budget(
            sq::COLOR_BLACK,
            Some(5_000),
            None,
            None,
            None,
            None,
            None,
            20,
            2_000,
        )
        .expect("harus menghasilkan anggaran waktu");
        assert_eq!(b.hard_ms, 2_000);
        assert_eq!(b.soft_ms, 2_000);
    }

    #[test]
    fn bullet_time_caps_hard_budget() {
        let b = compute_budget(
            sq::COLOR_WHITE,
            None,
            Some(15_000),
            Some(15_000),
            Some(0),
            Some(0),
            None,
            20,
            20_000,
        )
        .expect("harus menghasilkan anggaran waktu");
        assert!(b.hard_ms <= 400);
        assert!(b.soft_ms <= b.hard_ms);
        assert!(b.soft_ms >= 1);
    }

    #[test]
    fn increment_share_is_same_with_or_without_movestogo() {
        let with_mtg = compute_budget(
            sq::COLOR_WHITE,
            None,
            Some(60_000),
            Some(60_000),
            Some(1_000),
            Some(1_000),
            Some(30),
            20,
            20_000,
        )
        .expect("harus menghasilkan anggaran waktu");
        let without = compute_budget(
            sq::COLOR_WHITE,
            None,
            Some(60_000),
            Some(60_000),
            Some(1_000),
            Some(1_000),
            None,
            20,
            20_000,
        )
        .expect("harus menghasilkan anggaran waktu");
        assert_eq!(with_mtg.hard_ms, 2_700);
        assert_eq!(without.hard_ms, 3_100);
    }
}
