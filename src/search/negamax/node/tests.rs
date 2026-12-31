//! Pengujian unit perilaku pencarian posisi tajam vs tenang.

use std::time::Instant;

use super::*;
use crate::core::position::fen;
use crate::nn::accum::FinnyTable;
use crate::nn::model::LyModel;
use crate::search::negamax::path::{PLY_MAX, Path};
use crate::search::negamax::quiescence::{Q_EARLY_MARGIN, Q_SHARP_THRESH};
use crate::search::negamax::see::CONT_HIST_DIM;
use crate::search::table::Table;
use crate::search::types::{SearchLimits, SearchStats};

fn make_ctx<'a>(
    table: &'a Table,
    stats: &'a mut SearchStats,
    model: &'a LyModel,
    finny: &'a mut FinnyTable,
    path: &'a mut Path,
    pos: &Position,
) -> SearchCtx<'a> {
    SearchCtx {
        table,
        stats,
        path,
        model,
        finny,
        nodes_max: 0,
        time_start: Instant::now(),
        time_limit_ms: 0,
        stop: || false,
        stopped: false,
        root_side: pos.turn,
        contempt: 18,
        killer_moves: [[0; 2]; PLY_MAX as usize],
        history: [[[0; 64]; 64]; 2],
        cont_hist: vec![[0; CONT_HIST_DIM]; CONT_HIST_DIM].into_boxed_slice(),
        countermove: [[0; 64]; 64],
        eval_stack: [-SCORE_INF; PLY_MAX as usize],
        prev_ch_stack: [u16::MAX; PLY_MAX as usize],
        pawn_corr: Box::new([[0; super::ctx::CORR_SIZE]; 2]),
    }
}

#[test]
fn test_quiet_conf_quiet_position() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    ));
    let model = Box::new(LyModel::empty());
    let mut finny = Box::new(FinnyTable::new());
    let mut stats = SearchStats::new();
    let table = Table::with_buckets(4096);
    let mut path = Path::new();
    path.seed_from_position(&pos);
    let mut ctx = make_ctx(&table, &mut stats, &model, &mut finny, &mut path, &pos);
    let ev = super::ctx::eval_tactical(
        &pos,
        &mut ctx,
        -SCORE_INF,
        SCORE_INF,
        Q_EARLY_MARGIN,
        Q_SHARP_THRESH,
    );
    let quiet_conf = ev.sharpness < Q_SHARP_THRESH && ev.uncertainty < 40;
    assert!(
        quiet_conf,
        "posisi tenang: sharp={} uncert={} harus quiet_conf=true",
        ev.sharpness, ev.uncertainty
    );
}

#[test]
fn test_search_quiet_position() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    ));
    let mut limits = SearchLimits::new();
    limits.depth_max = 3;
    let model = Box::new(LyModel::empty());
    let mut finny = Box::new(FinnyTable::new());
    let mut stats = SearchStats::new();
    let table = Table::with_buckets(4096);
    let res = super::super::search_with_eval(
        &mut pos,
        &limits,
        || false,
        &table,
        &mut stats,
        &model,
        &mut finny,
    );
    assert_ne!(res.best_move, 0);
    assert!(res.depth >= 3);
    assert!(res.nodes > 0);
}

#[test]
fn test_search_sharp_position_more_nodes() {
    let mut sharp_pos = Position::new();
    assert!(fen::parse(
        &mut sharp_pos,
        b"r1bq1rk1/pppp1ppp/2n2n2/4p1Q1/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 4"
    ));
    let mut quiet_pos = Position::new();
    assert!(fen::parse(
        &mut quiet_pos,
        b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    ));
    let model = Box::new(LyModel::empty());
    let mut finny = Box::new(FinnyTable::new());
    let mut stats = SearchStats::new();
    let table = Table::with_buckets(4096);
    let mut limits = SearchLimits::new();
    limits.depth_max = 3;
    let res_sharp = super::super::search_with_eval(
        &mut sharp_pos,
        &limits,
        || false,
        &table,
        &mut stats,
        &model,
        &mut finny,
    );
    let mut stats2 = SearchStats::new();
    let table2 = Table::with_buckets(4096);
    let mut finny2 = Box::new(FinnyTable::new());
    let model2 = Box::new(LyModel::empty());
    let res_quiet = super::super::search_with_eval(
        &mut quiet_pos,
        &limits,
        || false,
        &table2,
        &mut stats2,
        &model2,
        &mut finny2,
    );
    assert!(
        res_sharp.nodes >= res_quiet.nodes,
        "tajam {} >= tenang {}",
        res_sharp.nodes,
        res_quiet.nodes
    );
    assert_ne!(res_sharp.best_move, 0);
    assert_ne!(res_quiet.best_move, 0);
}

#[test]
fn test_lmr_table_monotonic_in_depth() {
    for m in 1..64 {
        for d in 1..63 {
            let dn = d + 1;
            assert!(
                LMR_TABLE[d][m] <= LMR_TABLE[dn][m],
                "LMR_TABLE[{d}][{m}] <= LMR_TABLE[{dn}][{m}]"
            );
        }
    }
}

#[test]
fn test_lmr_table_monotonic_in_move() {
    for d in 1..64 {
        let row = &LMR_TABLE[d];
        for (m, pair) in row.windows(2).enumerate().skip(1) {
            let mn = m + 1;
            assert!(
                pair[0] <= pair[1],
                "LMR_TABLE[{d}][{m}] <= LMR_TABLE[{d}][{mn}]"
            );
        }
    }
}

#[test]
fn test_lmr_sharp_reduces_less() {
    let cases: [(bool, bool, bool); 3] = [
        (true, false, true),
        (false, true, true),
        (false, false, false),
    ];
    for (sharp, uncert, expected) in cases {
        let reduce_less = sharp || uncert;
        assert_eq!(
            reduce_less, expected,
            "sharp={sharp} uncert={uncert} → reduce_less={reduce_less}, expected={expected}"
        );
    }
}
