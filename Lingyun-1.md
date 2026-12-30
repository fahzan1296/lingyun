# Spesifikasi Arsitektur & Karakteristik Lingyun 1 (LY-Net v1)

Dokumen ini merumuskan rancangan konseptual, karakteristik perilaku, arsitektur jaringan saraf, metodologi pelatihan efisien, serta mekanisme koreksi diri untuk mesin catur **Lingyun 1** berbasis arsitektur kustom **LY-Net v1**.

Lingyun 1 dibangun dari nol sebagai entitas mandiri dengan empat pilar filosofis utama:
1. **Karakter Taktis & Agresif yang Terukur:** Mampu melihat dan menilai kompensasi pengorbanan materi, serangan langsung ke raja, serta dinamika papan asimetris secara jernih—berani menyerang tanpa menjadi nekat.
2. **Efisiensi Evaluasi Bertingkat:** Memisahkan beban komputasi antara posisi tenang dan posisi kritis secara adaptif agar kapasitas berpikir terkonsentrasi penuh pada variasi yang menentukan hasil pertandingan.
3. **Efisiensi Pelatihan Berdensitas Tinggi:** Memaksimalkan informasi yang dipelajari dari setiap posisi latih sehingga jaringan mencapai pemahaman mendalam dengan kebutuhan data dan waktu pelatihan yang jauh lebih hemat.
4. **Koreksi Diri Berkelanjutan (*Self-Correction*):** Mampu mendiagnosis akar kekalahan saat menghadapi lawan yang lebih kuat, menambal titik buta evaluasi secara terarah tanpa melupakan kekuatan dasarnya, sekaligus beradaptasi langsung selama pertandingan berlangsung.

* **Nama Arsitektur:** LY-Net v1 (*Threat-Aware Affine FiLM + Triple-Head Cascade*)
* **Format Model:** `.ly1`
* **Identitas Magic:** `LY1`

---

## 1. Karakteristik & Filosofi Desain LY-Net v1

Banyak jaringan evaluasi catur modern cenderung bermain terlalu materialistis atau lambat merespons pengorbanan karena skor akhir terlalu didominasi oleh penjumlahan nilai bidak linear. Sebaliknya, jaringan yang terlalu besar sering kali boros data latih dan lambat saat menjelajahi pohon variasi dalam.

**LY-Net v1** menyelesaikan pertentangan ini melalui lima karakteristik struktural:
* **Evaluasi Dua Tahap (*Cascade*):** Posisi yang jelas di luar batas pencarian cukup dijawab oleh jalur cepat (*Stage-1*), sementara posisi tajam, kritis, atau penuh pengorbanan diteruskan ke jalur mendalam (*Stage-2*).
* **Kontekstualisasi Ancaman Kontinu:** Alih-alih memecah jaringan menjadi banyak sub-model terpisah berdasarkan ambang materi (yang memecah data latih dan memicu lonjakan skor kaku), LY-Net v1 menggunakan satu jaringan inti bersama yang dimodulasi secara halus oleh sinyal ancaman papan (*Affine FiLM*).
* **Interaksi Kuadratik Alami:** Melalui aktivasi berpasangan (*Pairwise SCReLU*), jaringan secara alami menangkap sinergi antar-bidak (misalnya kombinasi perwira aktif dengan perisai pion lawan yang rusak) tanpa memerlukan tumpukan lapisan yang terlalu dalam.
* **Peredaman Bias Materi Saat Berbahaya:** Kontribusi skor materi dasar (*PSQT*) secara otomatis diredam ketika intensitas serangan raja meningkat, memberi ruang bagi jaringan non-linear untuk menilai kompensasi pengorbanan secara objektif.
* **Keluaran Tiga Dimensi (*Triple-Head*):** Selain menilai siapa yang unggul (`eval`), jaringan juga mengukur seberapa tajam posisi tersebut (`sharpness`) dan seberapa besar ketidakpastian penilaiannya sendiri (`uncertainty`).

---

## 2. Rincian Arsitektur Jaringan LY-Net v1

### 2.1 Representasi Papan & Akumulator Tunggal Relatif Raja
Jaringan memandang papan dari dua perspektif (sisi yang melangkah dan lawan) melalui sepasang akumulator relatif terhadap posisi raja masing-masing:
* **Ruang Fitur ($F = 768$):** Mengodekan seluruh kombinasi 12 jenis bidak pada 64 petak papan relatif terhadap letak raja.
* **Pemetaan 12 Zona Raja (*King Bucket*, $KB = 12$):** Papan dicerminkan secara horizontal agar raja selalu berada di sisi kiri (lajur `a`–`d`). Pembagian 12 zona memfokuskan ketelitian tertinggi pada area pertahanan rokade:
  * **Baris 1 (4 zona terpisah):** Membedakan secara presisi posisi raja pada petak `a1`, `b1`, `c1`, dan `d1` (rokade pendek, rokade panjang, maupun raja di sudut).
  * **Baris 2 (4 zona terpisah):** Menangkap struktur pertahanan *fianchetto* dan pergerakan raja dini pada petak `a2`, `b2`, `c2`, dan `d2`.
  * **Baris 3–4 (2 zona gabungan):** Membedakan area sayap (`a`–`b`) dan pusat (`c`–`d`).
  * **Baris 5–8 (2 zona gabungan):** Area aktif dan fase *endgame* yang terbagi menjadi sayap (`a`–`b`) dan pusat (`c`–`d`).
* **Lebar Akumulator ($H_K = 512$):** Menyediakan representasi ringkas namun padat per perspektif, diperbarui secara inkremental pada setiap langkah bidak.
* **Penyegaran Selisih Berbasis Memori (*Finny Table* 48-Entri):** Ketika raja berpindah zona atau melintasi sumbu cermin (seperti saat rokade), jaringan tidak menghitung ulang seluruh papan dari nol, melainkan hanya menghitung selisih bidak yang berubah dibandingkan kondisi terakhir yang tersimpan pada pasangan `[perspektif][cermin][zona raja]`. Karakteristik ini menjaga hasil tetap identik 100% dengan perhitungan penuh namun memangkas beban kerja saat raja bergerak.

### 2.2 Vektor Sinyal Ancaman Papan ($T[32]$)
Sebelum evaluasi utama dijalankan, sebuah ekstraktor ringan membaca 32 dimensi kondisi taktis langsung dari konfigurasi bidak di papan. Sinyal ini terbagi secara simetris untuk kedua pihak:

| Kelompok Sinyal | Dimensi | Karakteristik yang Ditangkap |
| :--- | :---: | :--- |
| **Tekanan Zona Raja (*King-Ring*)** | 8 | Intensitas serangan Kuda, Gajah, Benteng, dan Menteri ke area sekitar raja lawan maupun raja sendiri. |
| **Integritas Perisai Pion (*Pawn Shield*)** | 2 | Keutuhan struktur pion pelindung di depan masing-masing raja. |
| **Lajur Terbuka Menuju Raja** | 2 | Keberadaan lajur terbuka dan semi-terbuka yang mengarah langsung ke koridor raja. |
| **Petak Serang Aman & Mobilitas Zona Raja** | 2 | Jumlah petak aman di sekitar raja yang dapat digunakan untuk skak atau infiltrasi perwira. |
| **Tekanan Taktis Langsung** | 2 | Deteksi paku (*pin*) absolut terhadap raja serta perwira bernilai tinggi yang terancam bidak lebih murah. |
| **Skor Bahaya Raja Agregat** | 2 | Indeks gabungan non-linear antara jumlah penyerang unik dan tingkat kerusakan perisai pion. |
| **Asimetri Rokade & Badai Pion** | 2 | Indikator rokade berlawanan arah (*opposite-side castling*) dan kedekatan gerak maju pion penyerang. |
| **Ketimpangan Materi & Konteks Pengorbanan** | 4 | Deteksi defisit atau surplus perwira minor, kualitas (*exchange*), maupun menteri secara terpisah untuk memberi konteks pengorbanan. |
| **Aktivitas Bidak & Pion Lulus** | 4 | Kehadiran pion lulus maju (baris 5–7) dan penetrasi perwira berat ke baris ke-7/8. |
| **Fase & Ketegangan Papan** | 4 | Fase permainan non-pion, jumlah bidak aktif, tingkat ketegangan tangkapan (*tension*), serta keberadaan pasangan gajah. |

### 2.3 Jalur Tahap 1: *Threat-Aware Fast Early-Exit*
Jalur cepat menggabungkan isi akumulator kedua perspektif bersama vektor ancaman $T[32]$ melalui proyeksi linear ringan untuk menghasilkan tiga estimasi awal: `eval_fast`, `sharp_fast`, dan `sigma_fast`.

Evaluasi langsung berhenti di Tahap 1 (menghemat seluruh perhitungan lapisan dalam) **hanya apabila**:
$$\text{sharp\_fast} < \tau_{\text{sharp}} \quad \land \quad \left(\text{eval\_fast} + M(\sigma) \le \alpha \;\lor\; \text{eval\_fast} - M(\sigma) \ge \beta\right)$$
dengan margin keamanan adaptif berbasis ketidakpastian:
$$M(\sigma) = M_{\text{dasar}} + k_\sigma \cdot \text{sigma\_fast}$$

Dengan menyertakan sinyal ancaman dan ketidakpastian sejak Tahap 1, posisi yang memiliki potensi serangan mendadak atau pengorbanan tidak akan terpotong secara keliru.

### 2.4 Jalur Tahap 2: *Full Affine FiLM + Pairwise SCReLU + Triple-Head*
Posisi yang lolos ke Tahap 2 diproses melalui rangkaian interaksi non-linear penuh:

1. **Modulasi *Affine FiLM*:** Vektor ancaman yang telah disesuaikan dengan perspektif $p$ ($T^{(p)}$) diproyeksikan menjadi faktor skala ($\gamma^{(p)}$) dan faktor geser ($\beta^{(p)}$). Kedua faktor ini mengubah kepekaan neuron akumulator secara dinamis sesuai tingkat bahaya di papan.
2. **Aktivasi Kuadratik *Pairwise SCReLU*:** Separuh pertama akumulator ($a^{(p)}_{0..255}$) dikalikan secara berpasangan dengan separuh kedua ($a^{(p)}_{256..511}$) yang telah dimodulasi oleh *Affine FiLM* (dengan batas skala $Q$):
   $$z^{(p)}_i = \frac{\text{clamp}\!\left(a^{(p)}_i,\, 0,\, Q\right) \cdot \text{clamp}\!\left(\frac{(Q + \gamma^{(p)}_i) \cdot a^{(p)}_{i+256}}{Q} + \beta^{(p)}_i,\, 0,\, Q\right)}{Q}$$
   Hasil dari kedua perspektif digabungkan menjadi vektor aktivasi jarang berdimensi $512$.
3. **Lapisan Tersembunyi Bersama (`512 -> 64 -> 32`):**
   * Lapisan pertama (`L1`, 64 neuron) bersifat **bersama** di seluruh fase permainan sehingga menerima 100% gradien dari seluruh data latih. Aktivasi yang bernilai nol dilewati dalam blok kecil agar proses inferensi tetap cepat.
   * Lapisan kedua (`L2`, 32 neuron) merangkum interaksi spasial tingkat tinggi sebelum menuju lapisan keluaran.
4. **Keluaran *Triple-Head* dengan 4 Zona Fase Halus (`32 -> 3`):**
   Lapisan akhir memiliki 4 kelompok bobot fase berdasarkan jumlah bidak di papan (dengan transisi halus di perbatasan fase) yang menghasilkan:
   * **`eval`:** Penilaian probabilitas menang-imbang-kalah (*WDL*) yang dipetakan ke skala *centipawn*.
   * **`sharpness`:** Tingkat ketajaman posisi ($0$–$128$), menandakan seberapa sempit ruang kesalahan pada posisi tersebut.
   * **`uncertainty` ($\sigma$):** Estimasi tingkat keraguan evaluasi statis ($0$–$128$).

### 2.5 Jalur Pintas Materi Teredam Bahaya (*Danger-Damped PSQT*)
Skor dasar materi dan penempatan bidak (*PSQT*) tetap dipertahankan sebagai jangkar stabilitas, namun bobot pengaruhnya melemah secara proporsional saat skor bahaya raja meningkat:
$$\text{eval}_{\text{total}} = y_{\text{eval}} + d(T) \cdot \frac{\text{psqt}_{\text{sendiri}} - \text{psqt}_{\text{lawan}}}{2}$$
dengan faktor peredaman:
$$d(T) = 1 - \alpha_{\text{redam}} \cdot \text{clamp}\!\left(\frac{\max(T_{\text{bahaya sendiri}}, T_{\text{bahaya lawan}})}{64},\; 0,\; 1\right)$$
Saat papan tenang, jangkar materi bekerja penuh. Saat terjadi serangan raja yang intens, pengaruh skor materi otomatis menyusut hingga separuhnya agar evaluasi non-linear dapat menilai kompensasi pengorbanan secara leluasa.

---

## 3. Identitas & Struktur Ringkas Model `.ly1`

Setiap model terlatih Lingyun 1 dikemas dalam satu berkas mandiri berformat `.ly1` dengan identitas header **`LY1`**.

* **Header Identitas:** Diawali tanda pengenal `LY1` diikuti versi skema, dimensi arsitektur ($KB=12, H_K=512, T=32, L1=64, L2=32$, $4$ zona keluaran), konfigurasi skala kuantisasi, serta kode verifikasi integritas (*checksum*) untuk memastikan model utuh sebelum digunakan.
* **Proporsi Parameter (~4,81 Juta Parameter, $\approx 4{,}62$ MiB):**
  * **Lapisan Fitur & Jangkar Materi ($\approx 98{,}8\%$):** Menyimpan bobot `w_k` (hasil peleburan faktorisasi), bias akumulator, dan tabel `w_psqt`.
  * **Lapisan Evaluasi Aktif ($\approx 1{,}2\%$, hanya $\approx 54$ KiB):** Menyimpan seluruh bobot Tahap 1, matriks *Affine FiLM*, `L1`, `L2`, dan *Triple-Head*. Ukuran jalur aktif yang sangat ringkas ini membuat evaluasi harian terasa ringan dan responsif.

---

## 4. Metodologi Pelatihan Efisien

Untuk menghasilkan kekuatan tinggi tanpa bergantung pada volume data raksasa, pelatihan Lingyun 1 berfokus pada **kepadatan informasi per posisi**.

### 4.1 Faktorisasi Fitur Virtual (*Virtual Feature Factorization*)
Selama proses pelatihan, bobot fitur dipecah menjadi dua komponen: pengetahuan umum bidak di seluruh papan ditambah penyesuaian khusus per zona raja:
$$W_{\text{zona}, f} = W_{\text{umum}, f} + \Delta W_{\text{zona}, f}$$
Karakteristik ini memecahkan masalah kelangkaan data pada posisi raja yang tidak lazim (seperti raja di tengah papan saat serangan balasan), karena pembaruan pengetahuan tetap mengalir melalui $W_{\text{umum}}$. Setelah pelatihan selesai, kedua komponen dilebur menjadi satu tabel tunggal sehingga tidak menambah beban saat bertanding.

### 4.2 Kurasi Data & Pelabelan Objektif
1. **Penyaringan Posisi Tenang:** Data latih disaring agar hanya memuat posisi tanpa skak dan tanpa tangkapan/promosi langsung sebagai langkah terbaik. Tujuannya agar jaringan mempelajari nilai struktural dan kompensasi jangka menengah, bukan kebisingan taktis sesaat.
2. **Keseimbangan Pengorbanan (*Sound vs. Unsound*):** Korpus secara sengaja menyeimbangkan contoh pengorbanan yang berhasil (defisit materi namun unggul secara evaluasi) dengan pengorbanan gagal (defisit materi dan kalah). Keseimbangan inilah yang membentuk karakter agresif yang disiplin.
3. **Target Ketajaman Objektif (`sharpness`):** Dilabeli berdasarkan selisih skor antara langkah terbaik pertama dan kedua ($|\text{eval}(PV_1) - \text{eval}(PV_2)|$) serta perbedaan antara penilaian dangkal dan dalam. Posisi yang hanya memiliki satu langkah penyelamat/mematikan otomatis mendapat nilai ketajaman tertinggi.
4. **Target Ketidakpastian (`uncertainty`):** Dilatih secara langsung untuk memprediksi besarnya selisih absolut antara tebakan jaringan sendiri dan nilai referensi.

### 4.3 Distilasi Internal & Pemfokusan Sampel Sulit
* **Distilasi Tahap 2 ke Tahap 1:** Jalur cepat Tahap 1 dilatih bukan hanya mengikuti label referensi, melainkan juga meniru keluaran jalur dalam Tahap 2:
  $$\mathcal{L}_{S1} = (1 - \lambda)\,\mathcal{L}_{\text{WDL}}(y_{S1}, y^*) + \lambda\,\mathcal{L}_{\text{Huber}}\!\left(y_{S1},\; \text{stopgrad}(y_{S2})\right)$$
  Keselarasan ini membuat keputusan keluar dini menjadi sangat akurat.
* **Penekanan Sampel Kejutan (*Active Surprise Sampling*):** Setelah fase pemanasan, pelatihan mengalokasikan porsi lebih besar pada posisi di mana jaringan masih sering salah menebak (terutama posisi pengorbanan dan serangan balik), sehingga waktu latih tidak terbuang pada posisi sederhana.
* **Pelatihan Sadar Kuantisasi & Perataan Bobot:** Menggunakan perataan bobot bergerak (*EMA*) untuk stabilitas, serta menyimulasikan efek kuantisasi sejak paruh akhir pelatihan agar tidak ada penurunan kualitas saat model dikemas ke format `.ly1`.

---

## 5. Mekanisme Koreksi Diri (*Self-Correction*)

Saat Lingyun 1 kalah melawan lawan yang lebih kuat, kekalahan tersebut diperlakukan sebagai sumber sinyal pembelajaran bernilai tinggi melalui dua lapisan koreksi: **koreksi struktural pasca-pertandingan** dan **adaptasi langsung di dalam permainan**.

### 5.1 Lapisan Struktural: *Lingyun Reflex Loop* (Pasca-Kekalahan)
Setiap partai kekalahan (atau kegagalan mengonversi keunggulan) diproses secara sistematis dalam empat langkah:

1. **Lokalisasi Titik Belok (*Inflection Point*):**
   Jejak evaluasi internal Lingyun sepanjang partai dipindai untuk mengklasifikasikan akar masalah:
   * **Titik Buta Taktis (*Tactical Blindspot*):** Penurunan evaluasi mendadak dalam 1–2 langkah penuh.
   * **Agresi Berlebihan (*Over-Aggression*):** Lingyun mengorbankan materi dengan penilaian optimistis, lalu dibantah lawan hingga berbalik kalah.
   * **Kebocoran Posisional (*Positional Bleed*):** Penurunan evaluasi perlahan namun konsisten selama 5–8 langkah beruntun tanpa satu blunder besar (menandakan bias evaluasi statis).
2. **Panen Pohon Refutasi (*Counterexample Harvesting*):**
   Dari titik belok tersebut, sistem membangkitkan pohon analisis pendek (4–8 ply) pada dua cabang: cabang langkah salah Lingyun beserta bantahan lawan, serta cabang langkah koreksi terbaik. Sistem **hanya memanen posisi daun yang tenang** dari kedua cabang tersebut. Dengan demikian, jaringan mempelajari *konsekuensi nyata* dari kesalahannya tanpa tercemar posisi taktis yang bising.
3. **Pembaruan Terjangkar (*Anchor-Regularized Replay*):**
   Posisi hasil panen dikumpulkan dalam *Failure Replay Buffer*. Saat melakukan pembaruan korektif, setiap *batch* mencampurkan **25% data kegagalan + 75% data jangkar dasar**, disertai penalti pembatas perubahan bobot terhadap model sebelumnya ($\mu \|\theta - \theta_{\text{lama}}\|_2^2$). Mekanisme ini memastikan titik buta tertambal tanpa menghapus pemahaman umum atau memadamkan gaya bermain agresifnya.
4. **Gerbang Verifikasi Regresi:**
   Model hasil koreksi baru dinyatakan layak pakai setelah lolos dua ujian: (a) tidak lagi memilih langkah blunder pada seluruh himpunan posisi titik belok historis, dan (b) tidak mengalami penurunan performa pada pertandingan uji melawan versi sebelumnya.

### 5.2 Lapisan Adaptif: Koreksi *Real-Time* Selama & Antar-Pertandingan
* **Memori Koreksi Berindeks Pola Ancaman (*Threat-Indexed Correction History*):**
  Di dalam pertandingan yang sedang berjalan, mesin mencatat selisih konsisten antara evaluasi statis jaringan dan hasil pencarian mendalam, yang dikelompokkan berdasarkan pola bahaya raja. Jika melawan musuh tangguh ternyata suatu pola serangan tertentu terus-menerus dinilai terlalu optimistis oleh jaringan, mesin langsung mengoreksi bias tersebut pada sisa langkah di partai yang sama.
* **Memori Pengalaman Anti-Blunder:**
  Posisi kekalahan kritis beserta langkah jebakan yang harus dihindari dapat dicatat secara terpisah sebagai memori pengalaman. Apabila lawan yang sama kembali mengarahkan permainan ke pola jebakan tersebut di partai berikutnya, mesin otomatis menghindari langkah jebakan itu atau memperdalam analisisnya secara khusus.

---

## 6. Karakteristik Pencarian Taktis & Gaya Bermain

Evaluasi **LY-Net v1** bekerja selaras dengan strategi pencarian untuk membentuk identitas permainan Lingyun 1 yang tajam, aktif, dan sulit diprediksi:

1. **Pengaturan Kedalaman Berbasis Ketajaman & Ketidakpastian:**
   Pada cabang yang tenang dan diyakini jelas oleh jaringan (`sharpness` dan `uncertainty` rendah), pemangkasan dan pengurangan kedalaman dilakukan lebih tegas. Anggaran waktu yang dihemat dialihkan penuh untuk memperdalam cabang yang tajam, tidak pasti, atau memuat potensi pengorbanan.
2. **Pencarian Daun Sadar Skak & Kelonggaran Pengorbanan (*Threat-Aware SEE*):**
   * Pada batas akhir pencarian (*quiescence*), langkah skak tenang tetap diperiksa secara selektif ketika skor mendekati batas penting agar pola skakmat dan garpu tidak terlewat.
   * Langkah tangkapan yang tampak merugi secara materi (seperti mengorbankan perwira atau kualitas untuk menghancurkan perisai pion raja lawan) diberi kelonggaran agar tidak langsung dipangkas sebelum kompensasinya sempat dihitung.
3. **Keengganan Remis Adaptif (*Phase-Decaying Contempt*):**
   Pada fase *middlegame* saat papan masih penuh perwira, Lingyun 1 menerapkan penalti ringan terhadap pengulangan langkah/remis agar cenderung menjaga ketegangan dan mencari inisiatif. Namun, dorongan ini otomatis meluruh menuju nol saat memasuki *endgame* atau ketika posisi dinilai inferior melawan lawan yang lebih kuat, sehingga mesin tetap realistis saat harus bertahan.