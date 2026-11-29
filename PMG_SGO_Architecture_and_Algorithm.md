# Arsitektur, Cara Kerja, dan Formulasi Matematis `PMG-SGO` (*Patience-Guided Multi-Group Social Group Optimization*)

Dokumen ini menjelaskan konsep umum, arsitektur, mekanisme kerja, persamaan matematis, dan algoritma **PMG-SGO (*Patience-Guided Multi-Group Social Group Optimization*)** sebagai adaptasi arsitektural dari **Social Group Optimization (SGO)** standar untuk permasalahan optimasi pada **ruang pencarian heterogen multi-metode (*heterogeneous conditional search space*)**—yakni kondisi ketika kandidat solusi terdiri atas beberapa pilihan metode alternatif yang memiliki **jumlah parameter ($d_m$), tipe data, rentang nilai, dan makna fisis yang berbeda-beda**.

> [!NOTE]
> **Posisi Metodologis & Ruang Lingkup Aplikasi**
> `PMG-SGO` **bukan** dirancang semata-mata untuk satu domain tertentu. Penanganan ketidakseimbangan kelas (*class imbalance* pada klasifikasi penyakit kardiovaskular) hanyalah **salah satu contoh penerapan** dari pola masalah yang jauh lebih umum: bagaimana mengoptimasi sekumpulan metode/algoritma berbeda sekaligus (*method selection + hyperparameter configuration*) menggunakan SGO tanpa merusak konsistensi dimensi dan makna parameter.

---

## 1. Kepanjangan, Latar Belakang, dan Masalah pada SGO Standar

### 1.1 Kepanjangan Nama
- **PMG-SGO**: ***Patience-Guided Multi-Group Social Group Optimization***
  - ***Multi-Group***: Populasi dipecah ke dalam $G$ sub-populasi paralel (*group*), di mana tiap grup bertanggung jawab penuh mengeksplorasi satu keluarga/paradigma metode yang homogen.
  - ***Patience-Guided***: Setiap grup diawasi oleh penghitung stagnasi (*patience counter* $P_g$). Jika metode utama (*Primary*) pada suatu grup tertinggal dan stagnan selama $P$ iterasi berturut-turut, grup tersebut mengarsipkan solusi terbaiknya lalu mengalihkan seluruh agen grupnya ke metode cadangan (*Backup*) yang masih satu paradigma.
  - **Perbedaan dari *MSGO* (Naik et al., 2020):** *Modified Social Group Optimization* (*MSGO*) tetap menggunakan **satu populasi tunggal homogen** dan memodifikasi bobot *self-awareness* untuk optimasi kontinu klasik (*hydrothermal scheduling*). Sebaliknya, `PMG-SGO` mempertahankan persamaan pembaruan sosial dasar SGO standar (Satapathy & Naik, 2016) dan memodifikasi **topologi populasi menjadi multi-grup terisolasi + mekanisme transisi *Patience* + arsip anti-regresi** agar mampu menangani ruang pencarian multi-metode yang heterogen.

### 1.2 Rumusan Masalah Ruang Pencarian Heterogen Umum

Misalkan terdapat $G$ kelompok metode (*paradigm groups*), dan setiap kelompok $g \in \{1, \dots, G\}$ memiliki $S_g$ metode kandidat berurut (*slot* $s \in \{0, 1, \dots, S_g - 1\}$, dengan $s=0$ sebagai *Primary* dan $s \ge 1$ sebagai *Backup*). Setiap metode $(g, s)$ memiliki vektor parameter berdimensi $d_{g,s}$ dengan tipe campuran (*continuous linear*, *log-continuous*, *integer*, atau *categorical*) serta rentang nilai spesifik $\Omega_{g,s}$:

$$\mathcal{Z} = \bigcup_{g=1}^{G} \bigcup_{s=0}^{S_g - 1} \left( \{(g, s)\} \times \Omega_{g,s} \right), \qquad \Omega_{g,s} \subseteq \mathbb{R}^{d_{g,s}}$$

Secara opsional, dalam optimasi gabungan (*joint optimization*), setiap kandidat juga dapat membawa vektor variabel bersama $\mathbf{w} \in \mathcal{W}$ (misalnya masker seleksi fitur $\mathbf{x}_{\text{FS}}$ dan/atau hyperparameter model utama $\mathbf{x}_{\text{HP}}$) sehingga ruang lengkapnya menjadi $\mathcal{Z} \times \mathcal{W}$.

### 1.3 Empat Kelemahan SGO Standar jika Dipaksakan ke Ruang Pencarian Multi-Metode

SGO standar bekerja pada **satu vektor kontinu seragam** menggunakan operasi aljabar vektor $\mathbf{X}_i^{\text{new}} = c \cdot \mathbf{X}_i + r \cdot (\mathbf{gbest} - \mathbf{X}_i)$. Jika ruang pencarian berisi banyak metode dengan panjang dan rentang parameter yang berbeda-beda dimasukkan ke satu populasi SGO tunggal, muncul empat masalah fundamental:

1. **Ketidakcocokan Dimensi (*Dimension Mismatch*):** SGO standar mengasumsikan seluruh individu berdimensi sama ($\mathbf{X}_i, \mathbf{gbest} \in \mathbb{R}^D$). Operasi pengurangan $(\mathbf{gbest} - \mathbf{X}_i)$ menjadi tidak terdefinisi secara langsung bila Metode A memiliki $d_A = 2$ parameter dan Metode B memiliki $d_B = 5$ parameter.
2. **Distorsi Semantik Parameter (*Parameter Aliasing*):** Bila dipaksa memakai vektor padding berpanjang tetap $\max(d_{g,s})$, posisi koordinat ke-$k$ pada dua metode memiliki arti, tipe, dan sensitivitas yang bertolak belakang. Saat agen di Metode A ditarik menuju `gbest` di Metode B, SGO mencampur nilai dua parameter yang sama sekali tidak sejenis.
3. **Konvergensi Prematur ke Satu Paradigma (*Premature Paradigm Collapse*):** Dalam satu populasi datar, seluruh agen ditarik menuju satu `gbest` global. Jika satu metode kebetulan menghasilkan skor sedikit lebih baik pada iterasi ke-1 hanya karena inisialisasi acak, metode/paradigma lain langsung ditinggalkan sebelum parameternya sempat dioptimasi.
4. **Dilema Eksplorasi vs. Anggaran Evaluasi:** Membuka seluruh $M = \sum_{g=1}^G S_g$ metode ke dalam sub-populasi terpisah sejak awal akan memecah populasi menjadi terlalu tipis (misalnya hanya 2 agen per metode) atau melipatgandakan total evaluasi secara drastis.

---

## 2. Arsitektur Umum `PMG-SGO`

Untuk mengatasi keempat masalah tersebut, `PMG-SGO` memisahkan **isolasi pencarian intra-metode** dan **seleksi adaptif antar-metode** melalui lima komponen arsitektural berikut:

```mermaid
flowchart TD
    A["Input: G Kelompok Metode, Agen per Grup Ng, Batas Iterasi T atau Evaluasi B_max, Patience P"] --> B["Inisialisasi G Grup Paralel (Slot Aktif s = 0 Primary, P_g = 0, Arsip A_g = Kosong)"]
    B --> C["Sampling LHS Khusus Dimensi Grup: u_g,i di (0,1)^d_g,0 (+ Variabel Bersama Opsional w)"]
    C --> D["Decoder & Penjaga Kelayakan Spesifik Metode (d_g,s -> Parameter Asli)"]
    D --> E["Evaluasi Fungsi Objektif f(z) pada Seluruh Grup -> Tentukan gbest_g & Global Best"]
    E --> F{"Anggaran Tercukupi?"}
    F -- "Ya" --> G["Fase 1 - Improving (Intra-Grup): Update u_g,i Menuju gbest_g (c = 0.2)"]
    G --> H["Fase 2 - Acquiring (Intra-Grup): Interaksi Rekan Acak k != i & gbest_g di Grup g"]
    H --> I["Ranking G Grup Berdasarkan Best Fitness Grup f_best,g"]
    I --> J{"Apakah rank_g > 1 dan Delta Fit < eps?"}
    J -- "Ya" --> K["Tambah Stagnation Counter: P_g = P_g + 1"]
    J -- "Tidak (Pemimpin atau Masih Berkembang)" --> L["Reset/Jeda P_g (Jika rank_g = 1 -> P_g = 0; Jika Delta Fit >= eps -> Jeda)"]
    K --> M{"P_g >= P & Masih Ada Slot Backup & Sisa Budget Cukup?"}
    M -- "Ya" --> N["Simpan Best Primary ke Arsip A_g -> Naikkan Slot s_g = 1 (Backup)"]
    N --> O["Reset LHS u_g pada Dimensi Baru d_g,1 (+ Warm-Start Variabel Bersama w dari A_g)"]
    O --> E
    M -- "Tidak" --> E
    L --> E
    F -- "Tidak (Selesai)" --> P["Anti-Regression Archive: f*_g = min(Best Aktif Grup g, Arsip Primary A_g)"]
    P --> Q["Keluarkan Juara Global: argmin_g f*_g"]
```

### Penjelasan Lima Komponen Inti

1. **Partisi Multi-Grup Terisolasi ($G$ Grup × $N_g$ Agen):**
   - Populasi total $N_{\text{pop}} = \sum_{g=1}^G N_g$ dibagi ke dalam $G$ grup terpisah (umumnya $N_g = 5$ agen per grup, sehingga cukup kaya untuk interaksi rekan acak pada fase *Acquiring*).
   - Di dalam grup $g$, seluruh $N_g$ agen mewakili **5 kandidat kombinasi parameter berbeda milik 1 metode yang sama** ($s_g$) dengan dimensi $d_{g, s_g}$. Karena operator SGO (*Improving* dan *Acquiring*) hanya dijalankan **di dalam masing-masing grup**, dimensi $d_{1,s}$ pada Grup 1 boleh berbeda sama sekali dengan dimensi $d_{2,s}$ pada Grup 2—**nol *dimension mismatch* dan nol *parameter aliasing***.
2. **Representasi Gen Ternormalisasi $[0, 1]^{d_{g,s}}$ & Decoder Khusus Metode:**
   - Setiap agen $i$ di grup $g$ disimpan dalam ruang hiperkubus satuan $\mathbf{u}_{g,i} \in [0, 1]^{d_{g,s}}$ agar dinamika SGO seragam secara numerik, lalu fungsi *decoder* khusus metode $(g, s)$ memetakan tiap komponen $u_{g,i,j}$ ke tipe data, skala (`linear`, `log`, `integer`, `categorical`), rentang, serta batas aman (*feasibility guards*) milik metode tersebut.
3. **Pembaruan Sosial SGO Intra-Grup (*Improving* + *Acquiring*):**
   - Menjalankan eksploitasi terhadap pemimpin grup $\mathbf{gbest}_g$ dan interaksi antar-rekan dalam grup yang sama. Pada mode *joint* (jika ada variabel bersama $\mathbf{w}$), ruang bersama dan ruang parameter metode $\mathbf{u}_{g,i}$ diperbarui secara simultan dan dievaluasi oleh satu fungsi objektif terpadu.
4. **Pengawas Stagnasi & Transisi *Backup* (*Patience-Guided Switching*):**
   - Menjaga keseimbangan antara kedalaman tuning (*Primary*) dan keleluasaan mencoba metode alternatif (*Backup*) tanpa menghamburkan anggaran pada seluruh metode sekaligus. Jika grup non-pemimpin macet selama $P$ iterasi, grup tersebut langsung memutar seluruh 5 agennya ke metode *Backup* berdimensi $d_{g,1}$, menginisialisasi parameter baru lewat *Latin Hypercube Sampling* (LHS), serta (jika ada variabel bersama $\mathbf{w}$) melakukan *warm-start* di sekitar konfigurasi bersama terbaik milik arsip *Primary*.
5. **Arsip Anti-Regresi (*Anti-Regression Archive*):**
   - Sebelum beralih ke *Backup*, kandidat terbaik *Primary* disimpan di $\mathcal{A}_g$. Jika ternyata metode *Backup* gagal melampaui *Primary* hingga akhir anggaran, sistem mengembalikan kandidat dari $\mathcal{A}_g$ sehingga transisi metode **secara matematis dijamin tidak pernah menurunkan kualitas solusi**.

---

## 3. Formulasi Matematis Lengkap `PMG-SGO`

### 3.1 Inisialisasi & Pemetaan (*Decoding*) Variabel Spesifik Metode

Untuk setiap grup $g \in \{1, \dots, G\}$ pada slot awal $s_g = 0$ berdimensi $d_{g,0}$, populasi awal $\{\mathbf{u}_{g,i}^{(0)}\}_{i=1}^{N_g} \subset [0, 1]^{d_{g,0}}$ dibangkitkan menggunakan *Latin Hypercube Sampling* (LHS) pada setiap koordinat $j \in \{1, \dots, d_{g,s}\}$:

$$u_{g,i,j}^{(0)} = \frac{\pi_{g,j}(i) - 1 + \xi_{g,i,j}}{N_g}, \qquad \pi_{g,j} \sim \text{Perm}\{1, \dots, N_g\}, \; \xi_{g,i,j} \sim \mathcal{U}(0, 1)$$

Setiap koordinat $u \in [0, 1]$ diterjemahkan menjadi nilai parameter nyata $v_j = \mathcal{D}_{g,s,j}(u)$ sesuai tipe variabel ke-$j$ pada metode $(g, s)$:

$$v_j = \mathcal{D}_{g,s,j}(u) = \begin{cases} l_j + u \cdot (h_j - l_j), & \text{jika tipe } = \text{float (linear)} \\ \exp\!\big(\ln l_j + u \cdot (\ln h_j - \ln l_j)\big), & \text{jika tipe } = \text{log-uniform} \\ \operatorname{clamp}_{[l_j, h_j]}\!\big(\operatorname{round}(l_j + u \cdot (h_j - l_j))\big), & \text{jika tipe } = \text{integer} \\ C_j\!\left[\left\lfloor \min(u, 1 - 10^{-6}) \cdot |C_j| \right\rfloor\right], & \text{jika tipe } = \text{categorical } (C_j) \end{cases}$$

### 3.2 Fase 1 — *Improving Phase* (Intra-Grup)

Pada setiap iterasi $t \in \{1, \dots, T_{\text{eff}}\}$, tentukan pemimpin grup $\mathbf{gbest}_g^{(t)} = \arg\min_{i \in \{1,\dots,N_g\}} f\big(\mathcal{D}_{g,s_g}(\mathbf{u}_{g,i})\big)$. Setiap agen $i$ di grup $g$ bergerak ke arah pemimpin grupnya dengan koefisien introspeksi $c = 0.2$:

$$\mathbf{u}_{g,i}^{\text{imp}} = \operatorname{clip}_{[0, 1]^{d_{g,s_g}}}\!\left( c \cdot \mathbf{u}_{g,i} + \mathbf{r}_1 \odot \big(\mathbf{gbest}_g^{(t)} - \mathbf{u}_{g,i}\big) \right), \qquad \mathbf{r}_1 \sim \mathcal{U}(0, 1)^{d_{g,s_g}}$$

Penerimaan bersifat *greedy*:

$$\mathbf{u}_{g,i} \leftarrow \begin{cases} \mathbf{u}_{g,i}^{\text{imp}}, & \text{jika } f(\mathbf{u}_{g,i}^{\text{imp}}) < f(\mathbf{u}_{g,i}) \\ \mathbf{u}_{g,i}, & \text{sebaliknya} \end{cases}$$

### 3.3 Fase 2 — *Acquiring Phase* (Intra-Grup)

Pemimpin grup $\mathbf{gbest}_g^{(t)}$ diperbarui setelah Fase 1. Selanjutnya, untuk setiap agen $i$ di grup $g$, dipilih secara acak satu rekan grup berbeda $k \in \{1, \dots, N_g\} \setminus \{i\}$. Arah interaksi ditentukan oleh perbandingan fitness antara agen $i$ dan rekan $k$:

$$\mathbf{u}_{g,i}^{\text{acq}} = \operatorname{clip}_{[0, 1]^{d_{g,s_g}}}\!\left( \mathbf{u}_{g,i} + \mathbf{r}_2 \odot \sigma_{i,k}\big(\mathbf{u}_{g,k} - \mathbf{u}_{g,i}\big) + \mathbf{r}_3 \odot \big(\mathbf{gbest}_g^{(t)} - \mathbf{u}_{g,i}\big) \right)$$

dengan $\mathbf{r}_2, \mathbf{r}_3 \sim \mathcal{U}(0, 1)^{d_{g,s_g}}$, dan faktor tanda orientasi pembelajaran:

$$\sigma_{i,k} = \begin{cases} +1, & \text{jika } f(\mathbf{u}_{g,k}) < f(\mathbf{u}_{g,i}) \quad (\text{rekan } k \text{ lebih baik: mendekati } \mathbf{u}_{g,k}) \\ -1, & \text{sebaliknya} \quad (\text{agen } i \text{ lebih baik: menjauhi } \mathbf{u}_{g,k}) \end{cases}$$

Kandidat $\mathbf{u}_{g,i}^{\text{acq}}$ juga diterima secara *greedy* apabila $f(\mathbf{u}_{g,i}^{\text{acq}}) < f(\mathbf{u}_{g,i})$.

### 3.4 Monitor *Patience*, Penjaga Kemajuan (*Progress-Pause*), & Transisi *Backup*

Pada akhir iterasi $t$, hitung skor terbaik grup $f_{\text{best},g}^{(t)} = \min_{i=1..N_g} f(\mathbf{u}_{g,i})$ dan urutkan peringkat seluruh grup $\operatorname{rank}_g^{(t)} \in \{1, \dots, G\}$ secara menaik (*rank 1 = pemimpin global*). Penghitung stagnasi $P_g$ diperbarui mengikuti aturan tiga-kondisi:

$$P_g^{(t)} = \begin{cases} 0, & \text{jika } \operatorname{rank}_g^{(t)} = 1 \quad (\text{pemimpin global selalu direset}) \\ P_g^{(t-1)}, & \text{jika } \operatorname{rank}_g^{(t)} > 1 \;\land\; \big(f_{\text{best},g}^{(t-1)} - f_{\text{best},g}^{(t)}\big) \ge \varepsilon \quad (\text{jeda kemajuan}) \\ P_g^{(t-1)} + 1, & \text{jika } \operatorname{rank}_g^{(t)} > 1 \;\land\; \big(f_{\text{best},g}^{(t-1)} - f_{\text{best},g}^{(t)}\big) < \varepsilon \quad (\text{stagnan}) \end{cases}$$

dengan ambang perbaikan minimum bawaan $\varepsilon = 0.005$ (`0.5%` pengurangan loss).

**Syarat Pemicuan Perpindahan ke *Backup* (*Slot* $s_g \to s_g + 1$):**

$$\text{Switch}(g, t) \iff \Big(P_g^{(t)} \ge P\Big) \;\land\; \Big(s_g < S_g - 1\Big) \;\land\; \Big(t \le T_{\text{eff}} - P\Big) \;\land\; \Big(B_{\text{sisa}} \ge N_g\Big)$$

Jika $\text{Switch}(g, t)$ terpenuhi:
1. **Pengarsipan *Primary*:** $\mathcal{A}_g \leftarrow \arg\min_{i=1..N_g} f(\mathbf{u}_{g,i})$.
2. **Reset LHS pada Dimensi Metode Baru $d_{g, s_g+1}$:** Seluruh $N_g$ agen grup $g$ dibangkitkan ulang via LHS pada $\mathbf{u}_{g,i}^{\text{new}} \in [0, 1]^{d_{g, s_g+1}}$ khusus metode *Backup*.
3. ***Warm-Start* Variabel Bersama Opsional ($\mathbf{w}$):** Apabila terdapat ruang bersama (seperti *FS* $\mathbf{x}_{\text{FS}}$ dan *HPO* $\mathbf{x}_{\text{HP}}$), agen ke-1 mewarisi persis $\mathbf{w}_{\mathcal{A}_g}$, sedangkan agen $i = 2..N_g$ mengambil perturbasi Gaussian di sekitar $\mathbf{w}_{\mathcal{A}_g}$:
   $$\mathbf{w}_{g,1} = \mathbf{w}_{\mathcal{A}_g}, \qquad \mathbf{w}_{g,i} = \operatorname{clip}\!\big(\mathbf{w}_{\mathcal{A}_g} + \boldsymbol{\eta}_i\big), \quad \boldsymbol{\eta}_i \sim \mathcal{N}(\mathbf{0}, \sigma_w^2 \mathbf{I})$$
   (misalnya $\sigma_{\text{FS}} = 0.35$ dan $\sigma_{\text{HP}} = 0.08$).

### 3.5 Arsip Anti-Regresi, Juara Global, & Kompleksitas Anggaran

Di akhir optimasi, setiap grup mengevaluasi kandidat aktif terbaik terhadap arsipnya untuk menjamin sifat anti-regresi (*monotonic safety*), lalu juara global dipilih lintas grup:

$$\mathbf{z}_g^* = \arg\min_{\mathbf{z} \in \{\mathbf{z}_{\text{active},g}^*, \, \mathcal{A}_g\}} f(\mathbf{z}), \qquad \mathbf{z}_{\text{global}}^* = \arg\min_{g \in \{1,\dots,G\}} f(\mathbf{z}_g^*)$$

**Analisis Kompleksitas Evaluasi & Syarat Minimal Iterasi:**
Jika dijalankan selama $T_{\text{eff}}$ iterasi penuh dan terjadi $K_{\text{switch}}$ kali perpindahan *Backup*, total evaluasi fungsi objektif adalah:

$$E_{\text{total}} = \underbrace{G N_g}_{\text{inisialisasi}} + \underbrace{2 T_{\text{eff}} G N_g}_{\text{Improving + Acquiring}} + \underbrace{K_{\text{switch}} N_g}_{\text{reset Backup}}$$

Jika anggaran dibatasi ke $B_{\max}$ evaluasi, maka jumlah iterasi efektif dibatasi oleh $T_{\text{eff}} = \left\lfloor \frac{B_{\max} - G N_g}{2 G N_g} \right\rfloor$. Dari syarat pemicuan $t \le T_{\text{eff}} - P$ serta $t \ge P$ untuk mengumpulkan $P$ hitungan stagnasi, mekanisme *Patience* baru **dapat menyala secara matematis** apabila:

$$T_{\text{eff}} \ge 2P \iff B_{\max} \ge G N_g (4P + 1)$$

> [!IMPORTANT]
> **Implikasi Praktis Rumus $T_{\text{eff}} \ge 2P$:**
> Dengan $G = 4$ grup dan $N_g = 5$ agen ($G N_g = 20$), ketika memakai $P = 2$, minimal diperlukan $T_{\text{eff}} \ge 4$ ($B_{\max} \ge 180$ evaluasi). Namun ketika memakai $P = 3$, syarat minimalnya adalah **$T_{\text{eff}} \ge 6$ ($B_{\max} \ge 260$ evaluasi)**—atau $T = 10$ ($420$ evaluasi) untuk eksploitasi penuh pasca-perpindahan. Jika $P = 3$ dipasangkan dengan batas $B_{\max} = 200$ ($T_{\text{eff}} = 4$), maka syarat $t \le T_{\text{eff}} - P = 1$ membuat pergantian *Backup* **mustahil terpicu** ($0.0\%$ *Backup*).

---

## 4. Algoritma Lengkap (*Pseudocode*) `PMG-SGO`

```text
ALGORITMA: Patience-Guided Multi-Group Social Group Optimization (PMG-SGO)
--------------------------------------------------------------------------------
Input  : Fungsi objektif f(z), G grup paradigma (masing-masing S_g metode berurut
         dengan dimensi d_{g,s} dan decoder D_{g,s}), ukuran sub-populasi N_g,
         koefisien introspeksi c = 0.2, toleransi kemajuan eps = 0.005,
         batas patience P, maksimum iterasi T_max atau batas evaluasi B_max.
Output : Konfigurasi terbaik z_global* = (g*, s*, parameter D_{g*,s*}(u*), w*).

1.  Tentukan T_eff = min(T_max, floor((B_max - G*N_g) / (2*G*N_g))) jika B_max ada.
2.  FOR g = 1 .. G:
        Set slot aktif s_g = 0 (Primary), P_g = 0, Arsip A_g = Kosong.
        Bangkitkan u_{g,1..N_g} in [0,1]^{d_{g,0}} lewat LHS khusus dimensi d_{g,0}
        (dan inisialisasi komponen bersama w_{g,i} jika joint mode aktif).
        Decode via D_{g,0} dan evaluasi fitness f_{g,i}; catat f_prev[g] = min_i f_{g,i}.

3.  FOR t = 1 .. T_eff (selama jumlah evaluasi < B_max):
        // --- FASE 1: IMPROVING (Intra-Grup) ---
        FOR g = 1 .. G:
            gbest_g = argmin_i f_{g,i}.
            FOR i = 1 .. N_g:
                u_cand = clip_[0,1](c * u_{g,i} + rand(0,1) * (gbest_g - u_{g,i}))
                (Update komponen bersama w_cand jika ada)
                Evaluasi f_cand = f(g, s_g, D_{g,s_g}(u_cand), w_cand).
                IF f_cand < f_{g,i}: simpan (u_cand, w_cand, f_cand) ke agen (g, i).

        // --- FASE 2: ACQUIRING (Intra-Grup) ---
        FOR g = 1 .. G:
            gbest_g = argmin_i f_{g,i}.
            FOR i = 1 .. N_g:
                Pilih rekan acak k in {1..N_g} \ {i}.
                sigma = +1 jika f_{g,k} < f_{g,i}, selainnya -1.
                u_cand = clip_[0,1](u_{g,i} + rand_2 * sigma * (u_{g,k} - u_{g,i})
                                            + rand_3 * (gbest_g - u_{g,i}))
                Evaluasi f_cand = f(g, s_g, D_{g,s_g}(u_cand), w_cand).
                IF f_cand < f_{g,i}: simpan (u_cand, w_cand, f_cand) ke agen (g, i).

        // --- MONITORING PATIENCE & BACKUP SWITCHING ---
        Hitung f_cur[g] = min_i f_{g,i} dan peringkat rank[g] antar grup g = 1..G.
        FOR g = 1 .. G:
            IF rank[g] == 1:
                P_g = 0
            ELSE IF (f_prev[g] - f_cur[g]) >= eps:
                Pertahankan P_g (Progress-Pause)
            ELSE:
                P_g = P_g + 1

            IF (P_g >= P) AND (s_g < S_g - 1) AND (t <= T_eff - P) AND (sisa_eval >= N_g):
                A_g = kandidat terbaik grup g saat ini (arsip Primary).
                s_g = s_g + 1;  P_g = 0          // Naikkan ke metode Backup
                Bangkitkan ulang u_{g,1..N_g} in [0,1]^{d_{g,s_g}} via LHS
                (jika ada komponen bersama w: warm-start dari w(A_g)).
                Evaluasi ke-N_g agen baru dan perbarui f_cur[g].

        f_prev = f_cur.

4.  // --- SELEKSI ANTI-REGRESI & JUARA GLOBAL ---
    FOR g = 1 .. G:
        best_aktif = argmin_i f_{g,i}
        z*_g = kandidat terbaik antara best_aktif dan A_g.
5.  RETURN z_global* = argmin_{g=1..G} f(z*_g).
```

---

## 5. Ilustrasi Contoh Penerapan pada Masalah Multi-Metode

### 5.1 Contoh Umum: 4 Metode dengan Dimensi Berbeda-Beda

Misalkan suatu masalah optimasi memiliki 4 pilihan metode dengan panjang parameter berbeda ($d_1=2$, $d_2=5$, $d_3=3$, $d_4=4$). Cara `PMG-SGO` bekerja:
- **Grup 1 (5 agen × 2D):** Hanya mencari kombinasi optimal $(p_1, p_2)$ untuk Metode 1 (*2 dimensi*).
- **Grup 2 (5 agen × 5D):** Hanya mencari kombinasi optimal $(q_1, \dots, q_5)$ untuk Metode 2 (*5 dimensi*).
- **Grup 3 (5 agen × 3D):** Hanya mencari $(r_1, r_2, r_3)$ untuk Metode 3 (*3 dimensi*), dan jika stagnan, *switch* ke cadangannya (misalnya Metode 3b berdimensi $d=2$) lewat reset LHS 2D.
- **Grup 4 (5 agen × 4D):** Hanya mencari $(s_1, \dots, s_4)$ untuk Metode 4 (*4 dimensi*).

Seluruh operasi $(gbest_g - u_{g,i})$ selalu membandingkan **vektor yang dimensi dan makna koordinatnya identik** ($2\text{D} - 2\text{D}$, $5\text{D} - 5\text{D}$, $3\text{D} - 3\text{D}$, $4\text{D} - 4\text{D}$).

### 5.2 Studi Kasus Utama: Penanganan *Class Imbalance* pada Skrining CVD

Dalam penelitian ini, `PMG-SGO` diterapkan pada ruang pencarian **4 paradigma × 2 metode = 8 operator** untuk mengklasifikasi penyakit kardiovaskular lintas 6 dataset (seimbang maupun sangat timpang hingga prevalensi positif `8.08%`):

| Grup Paradigma | Primary ($s=0$) | Backup ($s=1$) | Contoh Perbedaan Tipe & Rentang Parameter |
| :--- | :--- | :--- | :--- |
| **G0: *Oversampling*** | `SMOTE-ENC` | *Type-Routed Native SMOTE* | `sampling_strategy` (float `[0.25, 1.00]`), `k_neighbors` (int `{3..15}`), `assoc_scale` / `out_step` |
| **G1: *Undersampling*** | *Cluster Undersampling* | *Fast IHT* | `n_clusters` (`{3..20}`) & `selection_mode` (kat.) vs. `estimator` (`{LR, DT, ET}`) & `hardness_mix` (`[0, 1]`) |
| **G2: *Hybrid Dual*** | `SMOTE-ENC + Cluster` | `SMOTE-ENC + Gower-ENN` | `over_strength` (`[0.05, 0.75]`), `final_ratio` (`[0.50, 1.00]`), `n_clusters` vs. `k_enn` (`{3..9}`) |
| **G3: *Algorithm-Level*** | *Adaptive Cost-Sensitive* | *Threshold + Calibration* | `weight_mode` (`{none, sqrt_ir, linear_ir}`), `max_weight_cap` vs. `decision_threshold` (`[0.20, 0.80]`), `prob_temp` |

*Catatan kasus ini:* pada implementasi studi kasus *class imbalance* ini, kedelapan operator sama-sama dikonfigurasi dengan $d_{g,s} = 4$ parameter spesifik per metode (`Table 2` pada manuskrip), dengan tipe data, rentang, dan makna parameter yang berbeda antar-operator. Hasil strukturalnya membuktikan efektivitas desain `PMG-SGO`:
- **Tingkat Kegagalan `0.0%`:** Seluruh `360+` percobaan bebas error (*crash*), berbanding terbalik dengan ko-optimasi *unguarded* pada studi awal yang mengalami **`27.2%` kegagalan (`22/81`)**.
- **Keberagaman Pemenang Paradigma:** Tidak ada satu paradigma pun yang mendominasi semua kondisi—di `Joint-3` ($n=36$), seluruh 4 grup ikut menyumbang kemenangan: *Algorithm-Level* **`36.1%`**, *Undersampling* **`33.3%`**, *Hybrid* **`19.4%`**, dan *Oversampling* **`11.1%`**.
- **Kontribusi *Patience Backup* & *Anti-Regression*:** Di `Joint-3` ($144$ lintasan grup), **`41.7%` (`60/144`)** juara grup berasal dari perpindahan *Backup*, dan **`12.5%` (`18/144`)** lintasan terselamatkan oleh arsip anti-regresi.
- **Stabilitas Skrining Pasien Sakit:** Pada komparasi 3-seed terhadap 4 penelitian terdahulu, juara kerangka kerja meraih *Balanced Accuracy* **`79.01%`** dan *Recall Positif* **`79.10%`**, memangkas kasus sakit yang terlewat (*False Negative*) pada cohort timpang sebesar **`53.0%–68.1%`**.

### 5.3 Contoh Penerapan Potensial Lainnya (*Domain-Agnostic*)

Arsitektur yang persis sama dapat dipakai tanpa mengubah persamaan intinya untuk:
- **Seleksi & Tuning Multi-Klasifier (*Combined Algorithm Selection and Hyperparameter Tuning / CASH*):**
  Grup 1 = `KNN` ($1\text{D}$: `k`), Grup 2 = `RBF-SVM` ($2\text{D}$: `C, gamma`), Grup 3 = `Random Forest` ($3\text{D}$) dengan *Backup* `ExtraTrees` ($3\text{D}$), Grup 4 = `CatBoost` ($4\text{D}$) dengan *Backup* `XGBoost` ($5\text{D}$).
- **Seleksi Pipeline Pra-Pemrosesan Data:**
  Grup 1 = Imputasi (*Simple* $1\text{D}$ vs. *KNN-Imputer* $2\text{D}$ vs. *Iterative* $3\text{D}$), Grup 2 = Reduksi Dimensi (*PCA* $1\text{D}$ vs. *UMAP* $3\text{D}$), dst.

---

## 6. Poin Ringkas untuk Slide Presentasi (PPT)

- **Kepanjangan:** `PMG-SGO` = ***Patience-Guided Multi-Group Social Group Optimization***.
- **Ide Inti (General):** Adaptasi arsitektur SGO untuk ruang pencarian **multi-metode yang panjang ($d_{g,s}$), tipe, dan rentang parameternya berbeda-beda**—di mana *class imbalance* pada CVD adalah salah satu studi kasus penerapannya.
- **Cara Kerja dalam 4 Langkah:**
  1. Bagi populasi menjadi **$G$ grup paralel** (tiap grup berisi 5 agen = 5 kombinasi parameter khusus milik 1 metode).
  2. Jalankan update sosial SGO (**Improving** & **Acquiring**) **hanya di dalam grup yang sama** → bebas bentrok dimensi & bebas *parameter aliasing*.
  3. Gunakan ***Patience Monitor*** untuk mengarsipkan metode *Primary* yang stagnan lalu memutar agen grup ke metode *Backup* secara efisien (LHS berdimensi metode baru + *warm-start* komponen bersama).
  4. Lindungi kualitas akhir dengan ***Anti-Regression Archive*** agar perpindahan metode tidak pernah menurunkan performa terbaik.
