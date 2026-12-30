# Merlin (v2.4)

**Merlin** adalah implementasi Rust **Edition 2024** tanpa dependensi eksternal (*zero external crates*) untuk **Arsitektur Orkestrator Pelatihan Otonom Berbasis Deteksi Gejala Dini Dua Arah, Time-Discounted Contextual Bandit, dan Micro-Branching untuk Model TinyML dan TinyNNUE (Edisi Revisi 2.4)**.

## Arsitektur Modul

| Modul | Peran & Spesifikasi v2.4 |
| :--- | :--- |
| `src/metrics.rs` | 7 metrik inti dalam 3 profil (`fast_noisy`, `medium`, `slow_drift`) + serialisasi JSONL ringan. |
| `src/detector.rs` | Uji **Two-Sided SW-PH** (lonjakan `+` & collapse `-`), **Welford Warm-Up** (`warmup_steps = 50`), dan **Periodic Re-Basing $O(1)$ teramortisasi** anti-*catastrophic cancellation* (`f32` & `f64`). |
| `src/bandit.rs` | **Time-Discounted Contextual UCB** berbasis $\Delta t$, kunci kalibrasi $\beta \in [0.20, 0.35]$, **Empirical-Bayes Smooth Backoff** ($n_0 = 5$), lantai skala **MAD dengan Guard Domain** $\sigma_{\min}^{\text{domain}}$, dan atribusi *timeout* kondisional. |
| `src/ring_buffer.rs` | **Async Lock-Free SPSC Ring Buffer** berbasis atomik + *batched observer thread* untuk memisahkan jalur kritis pelatihan ($\sim 11\ \mu\text{s/step}$) dari JSONL & penjadwalan *snapshot* berbasis waktu. |
| `src/safety_gate.rs` | **Dual-Tier Safety Gate**: **CRC-32 IEEE** untuk *ring buffer* RAM/tmpfs dan **SHA-256** (FIPS 180-4) untuk persistensi disk, lengkap dengan deteksi korupsi 1-byte dan *fallback* otomatis antar slot *snapshot*. |
| `src/fencing.rs` | **Fencing Token (`barrier_epoch`)** monoton, *fail-open* saat *timeout* ($T_{\text{barrier}}$), pembuangan *stale ACK/restore* deterministik, dan `safe_halt()` otomatis pada batas *fail-open* beruntun (baku: 3). |
| `src/oob_guard.rs` | **Out-of-Band System Guard** terpisah untuk pemantauan RSS (80%/90%), proyeksi OOM $< 15$ menit, latensi langkah ($2\times$/$5\times$), penguncian `HALTED_OOB`, dan pemulihan aman ($< 60\%$ + konfirmasi operator). |
| `src/worker.rs` | **Micro-Branching Workers** dengan isolasi `setpgid`, `PR_SET_CHILD_SUBREAPER` + sapuan `waitpid(-1, WNOHANG)` anti-*zombie*, direktori privat `/dev/shm/orch_<run>_<branch>/`, serta terminasi `SIGTERM` $\rightarrow$ `SIGKILL`. |
| `src/store.rs` | **Experience Store SQLite WAL Single-Writer** lewat *dynamic binding* `libsqlite3.so.0` dengan mode *durability* `Batch`, `Normal`, dan `Full` (nol `SQLITE_BUSY` pada multi-thread paralel). |
| `src/error.rs` | Tipe galat terpadu `MerlinError` / `MerlinResult<T>` (`std::error::Error`). |
| `src/daemon.rs` | *Sidecar daemon* Unix Domain Socket (`MerlinDaemon` & `MerlinClient`) tanpa algoritma tambahan. |
| `src/ipc.rs` | Protokol *wire framing* biner berproteksi CRC-32 untuk komunikasi *out-of-process* Trainer ↔ Merlin. |
| `src/sim.rs` | Simulator pelatihan nyata TinyNNUE ($128 \to 32 \to 1$, *batch* 16) + benchmark *overhead* & 4 skenario uji. |
| `src/orchestrator.rs` | Orkestrator *sidecar* `MerlinOrchestrator` yang mengintegrasikan seluruh subsistem. |

## Menjalankan Proyek

Pastikan toolchain Rust mendukung edisi 2024 (`rustc >= 1.85`):

```bash
# Jalankan seluruh unit test & integration test
cargo test --release

# Jalankan rangkaian verifikasi penuh v2.4 (Rollout 100% + Cold-Start 100 Seed + Stress Tests)
cargo run --release -- verify

# Jalankan Merlin sebagai Unix Domain Socket daemon (terima koneksi dari Python/C++/Rust trainer)
cargo run --release -- daemon /tmp/merlin.sock /tmp/merlin_data
# Di terminal lain:
python3 examples/python_trainer_client.py /tmp/merlin.sock

# Jalankan simulasi pelatihan nyata TinyNNUE (128 -> 32 -> 1, batch 16)
cargo run --release -- simulate

# Jalankan sweep sensitivitas koefisien eksplorasi beta (Bagian 7.1 / Gambar 2)
cargo run --release -- sweep

# Jalankan simulasi sidecar singkat
cargo run --release -- demo

# Tampilkan ringkasan konfigurasi & spesifikasi Merlin v2.4
cargo run --release -- info
```

## Status Verifikasi & Batasan Klaim

**Merlin belum berstatus *production-ready*.**

**Sudah dibuktikan di lingkungan uji (unit, integrasi, lintas-proses, dan *fault injection*):**
- Kompatibilitas protokol biner Python–Rust berproteksi CRC-32 dan komunikasi lintas-proses via Unix Domain Socket.
- Pemrosesan telemetri asinkron, alur *barrier/restore*, *lifecycle* socket, serta `SafeHalt`.
- Ketahanan daemon terhadap *partial/truncated frame* di tengah koneksi dan korupsi CRC, *restart* bersih di atas socket *stale* pasca-`SIGKILL`, *fail-open* *trainer* saat daemon terhenti mendadak, serta konkurensi multi-klien tanpa *deadlock* atau *head-of-line blocking*.
- Penulisan *snapshot* atomik dengan `fsync` berkas sementara + direktori induk (`DiskSha256`) dan *fallback* otomatis saat berkas korup / `.tmp` terputus.

**Belum dibuktikan (memerlukan pengujian di luar sandbox):**
- *Power-loss durability* perangkat keras nyata (uji pemutusan daya fisik / *filesystem crash replay*).
- Manfaat aktual terhadap kualitas model (*Final Anchor Score*, *Quantization Gap*, ketiadaan *reward hacking*) pada pelatihan TinyML/TinyNNUE sesungguhnya selama uji *soak* 24–72 jam.
