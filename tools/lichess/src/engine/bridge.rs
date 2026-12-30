//! Bridge engine in-process Lingyun dengan hot-reload bobot `.ly1` dan kontrol waktu tahan lag.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Instant, SystemTime};

use lingyun::core::position::board::execution::do_move;
use lingyun::core::position::board::move_::{FLAG_NONE, MoveList, move_to_uci, uci_to_move};
use lingyun::core::position::board::position::Position;
use lingyun::core::position::fen::parse as fen_parse;
use lingyun::core::position::movegen::generate::generate_legal;
use lingyun::nn::accum::FinnyTable;
use lingyun::nn::model::{LY_MAGIC, LyModel, load_into};
use lingyun::search::negamax::search_with_eval;
use lingyun::search::table::Table;
use lingyun::search::types::{SearchLimits, SearchStats};
use lingyun_training_core::network::model::SplitMix64;

use crate::engine::book::OpeningBook;

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// Kontrol berhenti global untuk pencarian Lazy SMP (aman & rendah overhead).
static SMP_DEADLINE_MS: AtomicU64 = AtomicU64::new(u64::MAX);
static SMP_ABORT: AtomicBool = AtomicBool::new(false);

fn now_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn smp_search_stopped() -> bool {
    SMP_ABORT.load(Ordering::Relaxed) || now_ms() >= SMP_DEADLINE_MS.load(Ordering::Relaxed)
}

fn configured_threads() -> usize {
    if let Ok(v) = std::env::var("LINGYUN_THREADS")
        && let Ok(n) = v.trim().parse::<usize>()
    {
        return n.clamp(1, 16);
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 4)
}

fn clone_pos(src: &Position) -> Position {
    let mut dst = Position::new();
    dst.by_piece = src.by_piece;
    dst.by_color = src.by_color;
    dst.occupied = src.occupied;
    dst.board_of = src.board_of;
    dst.turn = src.turn;
    dst.castling = src.castling;
    dst.ep = src.ep;
    dst.halfmove_clock = src.halfmove_clock;
    dst.fullmove_number = src.fullmove_number;
    dst.key = src.key;
    let copy_len = src.undo_len.min(dst.undo.len());
    dst.undo[..copy_len].copy_from_slice(&src.undo[..copy_len]);
    dst.undo_len = copy_len;
    dst.repetition_start = src.repetition_start.min(copy_len);
    dst
}

/// Model LY-Net v1 yang sedang dimuat (fallback otomatis ke PSQT bila belum dimuat).
pub struct LoadedModel {
    pub ly: Box<LyModel>,
    pub label: String,
}

impl LoadedModel {
    pub fn psqt_only() -> Self {
        Self {
            ly: Box::new(LyModel::empty()),
            label: "PSQT".to_string(),
        }
    }

    pub fn from_file(path: &Path) -> Self {
        let mut model = Self::psqt_only();
        if let Ok(bytes) = fs::read(path)
            && bytes.len() >= 3
            && bytes[0..3] == LY_MAGIC
            && load_into(&bytes, &mut model.ly)
        {
            model.label = format!("LY1({})", path.display());
        }
        model
    }
}

/// Kontainer model hot-reloadable: cek mtime file antar permainan tanpa downtime.
pub struct HotModelManager {
    path: PathBuf,
    watch: bool,
    last_mtime: Option<SystemTime>,
    current: Arc<LoadedModel>,
}

impl HotModelManager {
    pub fn new(path: &str, watch: bool) -> Self {
        let pb = PathBuf::from(path);
        let mtime = fs::metadata(&pb).and_then(|m| m.modified()).ok();
        let current = Arc::new(LoadedModel::from_file(&pb));
        Self {
            path: pb,
            watch,
            last_mtime: mtime,
            current,
        }
    }

    pub fn get_or_reload(&mut self) -> Arc<LoadedModel> {
        if self.watch
            && let Ok(meta) = fs::metadata(&self.path)
            && let Ok(mtime) = meta.modified()
            && self.last_mtime != Some(mtime)
        {
            let reloaded = LoadedModel::from_file(&self.path);
            if reloaded.label != "PSQT" {
                eprintln!("[model] hot-reloaded updated weights: {}", reloaded.label);
                self.current = Arc::new(reloaded);
                self.last_mtime = Some(mtime);
            }
        }
        Arc::clone(&self.current)
    }

    pub fn label(&self) -> &str {
        &self.current.label
    }
}

/// Rekonstruksi posisi papan dari `initial_fen` dan rangkaian `moves` UCI.
pub fn reconstruct_position(
    initial_fen: Option<&str>,
    moves_str: &str,
) -> Result<(Position, usize), String> {
    let mut pos = Position::new();
    let fen = match initial_fen {
        Some(f) if !f.is_empty() && f != "startpos" => f,
        _ => STARTPOS_FEN,
    };
    if !fen_parse(&mut pos, fen.as_bytes()) {
        return Err(format!("invalid initial FEN: '{fen}'"));
    }
    let mut list = MoveList::new();
    let mut ply = 0usize;
    for mv_str in moves_str.split_whitespace() {
        generate_legal(&mut pos, &mut list);
        let mv = uci_to_move(mv_str.as_bytes(), &list);
        if mv == FLAG_NONE {
            return Err(format!(
                "illegal or unrecognized move '{mv_str}' at ply {ply}"
            ));
        }
        do_move(&mut pos, mv);
        ply += 1;
    }
    Ok((pos, ply))
}

/// Hitung anggaran waktu adaptif tahan lag dalam milidetik.
pub fn compute_time_budget_ms(rem_ms: u64, inc_ms: u64, ply: usize, overhead_ms: u64) -> u64 {
    let safe_rem = rem_ms.saturating_sub(overhead_ms);
    if safe_rem <= 150 {
        return 25;
    }
    if safe_rem < 1_000 {
        return (safe_rem / 22 + inc_ms / 2).clamp(20, 90);
    }
    if safe_rem < 5_000 {
        return (safe_rem / 26 + inc_ms / 2).clamp(35, 320);
    }
    // Kurva mtg halus (tanpa lonjakan kasar di ply 16/50) agar ritme waktu stabil di bullet/blitz.
    let mtg: u64 = (38u64.saturating_sub((ply as u64) / 4)).max(22);
    let base = safe_rem / mtg + (inc_ms * 7) / 10;
    base.clamp(40, (safe_rem / 4).max(80))
}

#[derive(Debug, Clone)]
pub struct MoveDecision {
    pub uci: String,
    pub score_cp: i32,
    pub depth: u32,
    pub nodes: u64,
    pub elapsed_ms: u64,
    pub from_book: bool,
}

fn format_uci(m: u16) -> Option<String> {
    let mut buf = [0u8; 6];
    let len = move_to_uci(m, &mut buf);
    std::str::from_utf8(&buf[..len]).ok().map(str::to_string)
}

/// Pilih langkah legal terbaik untuk `pos` menggunakan opening book atau pencarian Lingyun.
pub fn choose_move(
    pos: &mut Position,
    table: &mut Table,
    model: &LoadedModel,
    book: Option<&OpeningBook>,
    budget_ms: u64,
    max_depth: u32,
    rng: &mut SplitMix64,
) -> Option<MoveDecision> {
    let mut legal = MoveList::new();
    generate_legal(pos, &mut legal);
    if legal.count == 0 {
        return None;
    }
    if legal.count == 1 {
        return Some(MoveDecision {
            uci: format_uci(legal.moves[0])?,
            score_cp: 0,
            depth: 1,
            nodes: 1,
            elapsed_ms: 0,
            from_book: false,
        });
    }
    if let Some(b) = book
        && let Some(uci) = b.probe(pos, rng)
    {
        return Some(MoveDecision {
            uci,
            score_cp: 0,
            depth: 0,
            nodes: 0,
            elapsed_ms: 0,
            from_book: true,
        });
    }

    let deadline = now_ms().saturating_add(budget_ms.max(20));
    SMP_ABORT.store(false, Ordering::Relaxed);
    SMP_DEADLINE_MS.store(deadline, Ordering::Relaxed);
    let limits = SearchLimits {
        depth_max: max_depth,
        time_ms: budget_ms,
        move_time_ms: budget_ms,
        contempt: 0,
        ..SearchLimits::new()
    };
    let threads = configured_threads();
    let start = Instant::now();
    thread_local! {
        static TL_FINNY: std::cell::RefCell<Box<FinnyTable>> =
            std::cell::RefCell::new(Box::new(FinnyTable::new()));
    }
    let res = if threads <= 1 || budget_ms < 60 {
        let mut stats = SearchStats::new();
        TL_FINNY.with(|cell| {
            let mut finny = cell.borrow_mut();
            search_with_eval(
                pos,
                &limits,
                smp_search_stopped,
                table,
                &mut stats,
                &model.ly,
                &mut finny,
            )
        })
    } else {
        let table_ref: &Table = table;
        let ly_ref = &model.ly;
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads - 1);
            for tid in 1..threads {
                let mut h_pos = clone_pos(pos);
                let h_limits = SearchLimits {
                    depth_max: if limits.depth_max > 0 {
                        limits.depth_max.saturating_add((tid as u32) & 1)
                    } else {
                        0
                    },
                    ..limits
                };
                handles.push(s.spawn(move || {
                    let mut stats = SearchStats::new();
                    TL_FINNY.with(|cell| {
                        let mut finny = cell.borrow_mut();
                        search_with_eval(
                            &mut h_pos,
                            &h_limits,
                            smp_search_stopped,
                            table_ref,
                            &mut stats,
                            ly_ref,
                            &mut finny,
                        )
                    })
                }));
            }
            let mut main_stats = SearchStats::new();
            let mut best_res = TL_FINNY.with(|cell| {
                let mut main_finny = cell.borrow_mut();
                search_with_eval(
                    pos,
                    &limits,
                    smp_search_stopped,
                    table_ref,
                    &mut main_stats,
                    ly_ref,
                    &mut main_finny,
                )
            });
            SMP_ABORT.store(true, Ordering::Relaxed);
            let mut sum_nodes = best_res.nodes;
            for h in handles {
                if let Ok(hr) = h.join() {
                    sum_nodes = sum_nodes.saturating_add(hr.nodes);
                    // Prioritaskan thread dengan depth lebih dalam untuk mencegah blunder akibat hasil dangkal.
                    let valid = hr.best_move != 0 && hr.best_move != FLAG_NONE;
                    let better_depth = hr.depth > best_res.depth;
                    let better_tie = hr.depth == best_res.depth && hr.score > best_res.score;
                    if valid && (better_depth || better_tie) {
                        best_res = hr;
                    }
                }
            }
            SMP_ABORT.store(false, Ordering::Relaxed);
            best_res.nodes = sum_nodes;
            best_res
        })
    };
    let elapsed_ms = start.elapsed().as_millis() as u64;
    let is_legal = (0..legal.count).any(|i| legal.moves[i] == res.best_move);
    let best = if res.best_move == FLAG_NONE || !is_legal {
        legal.moves[0]
    } else {
        res.best_move
    };
    Some(MoveDecision {
        uci: format_uci(best)?,
        score_cp: res.score.clamp(-30000, 30000),
        depth: res.depth.max(1),
        nodes: res.nodes,
        elapsed_ms,
        from_book: false,
    })
}
