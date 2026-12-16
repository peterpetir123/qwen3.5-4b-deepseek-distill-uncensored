# Qwen3.5-4B DeepSeek-Distill (`Q4_K_M` · 100% CPU-Only)

**Proof of Concept (PoC) Distilasi Pengetahuan `DeepSeek v4.1 Flash → Qwen3.5-4B`** yang dikemas ke **`Q4_K_M` (`2.61 GiB` dengan `imatrix`)** agar tetap berjalan **100% CPU-only (0 GPU)** di laptop **RAM 8 GB** — dilengkapi harness agent CLI Rust **`rusdi`** dengan **Native Tool Calling** (`read_file`, `list_dir`, `run_python`, `web_search`, `fetch_url`) dan **Anti-Loop Berlapis**.

> **Catatan transparan:** Model ini melatih base **`Qwen/Qwen3.5-4B` standar** (bukan model *abliterated / true uncensored*). Jika kamu mencari versi **Uncensored**, gunakan rilis sebelumnya berbasis `HauhauCS-Aggressive` di [qwen3.5-4b-local-agent](https://github.com/peterpetir123/qwen3.5-4b-local-agent).

- **Model GGUF (Hugging Face)**: [PeterPetir/Qwen3.5-4B-DeepSeek-Distill-Uncensored-Q4KM-GGUF](https://huggingface.co/PeterPetir/Qwen3.5-4B-DeepSeek-Distill-Uncensored-Q4KM-GGUF)
- **Proyek `Qwen3.5-4B` Sebelumnya (Baseline)**: [peterpetir123/qwen3.5-4b-local-agent](https://github.com/peterpetir123/qwen3.5-4b-local-agent)
- **Portfolio**: [peterpetir123.github.io](https://peterpetir123.github.io)

---

## 1. Proof of Concept (PoC): Kenapa Distilasi Response-Based?

Alih-alih memaksakan model raksasa ke laptop RAM 8 GB dengan kuantisasi ekstrem (`Q2` merusak penalaran pada model 4B), eksperimen ini menguji **Response-Based Knowledge Distillation** (bukan *logit-KD* karena tokenizer DeepSeek dan Qwen berbeda):

- **Model Guru (*Teacher*):** `deepseek-v4.1-flash` via endpoint OpenAI-compatible (**0 VRAM** di laptop untuk generasi data).
- **Model Murid (*Student*):** `Qwen3.5-4B` dilatih dengan **QLoRA (`r=32`, `α=64`, `ctx=2048`, `batch=1`, `grad-accum=8`, `2 epoch`, `fp16`)** di **Google Colab T4 (16 GB VRAM)**.
- **Kuantisasi Akhir:** `merge LoRA → F16 → imatrix → Q4_K_M` (**`2.61 GiB`**) — sengaja memilih `Q4_K_M` + `imatrix` (bukan `Q2`) agar ketajaman coding, fisika, dan format JSON tool calling tetap utuh.

---

## 2. Arsitektur Pipeline Distilasi (`pipeline/`)

Seluruh skrip reproduksi tersedia di folder [`pipeline/`](./pipeline):

1. **`gen_teacher_data.py`** — Menghasilkan data pada 4 pilar (**Coding 625 · Math 794 · Agent 657 · Bahasa 461**) dengan verifikasi *inline* (kode Python dieksekusi nyata, math dicek struktur `<think>+JAWABAN`, tool call divalidasi), *resumable*, `concurrency=4`, *retry/backoff*, dan *append* JSONL.
2. **`sanitize_teacher.py`** — Menormalisasi markup ter-obfuscate dari guru (*zero-width chars*, NFKC *fullwidth*, tag `<|DSML|>`), mem-parse pemanggilan tool menjadi `tool_calls` OpenAI terstruktur, serta membuang blok injeksi.
3. **`build_distill_dataset.py`** — Membuang record `verified=false` dan kontaminasi, menggabungkan *gold dataset* (`upsample ×5`), memetakan nama tool ke skema JSON penuh ([`tool_schemas.json`](./pipeline/tool_schemas.json)), *deduplicate*, dan membagi `train`/`val`.
4. **`colab_distill_t4.ipynb`** — Notebook 11 cell siap jalan di Colab T4: install → mount Drive → load 4-bit → render template → QLoRA → smoke test → merge + `imatrix` + `Q4_K_M` → upload Hugging Face.

### Statistik Kurasi Dataset & Perbaikan Bug Nyata
- **Alur data:** `teacher_raw 2.649` → `verified 2.537` → **dibuang `252`** *(kebocoran instruksi endpoint)* → `kept 2.285` → **`distill_train 2.185`** & **`distill_val 122`**.
- **Komposisi seimbang:** Coding `595` · Math `516` · Agent `601` · Bahasa `473` · **`643` record** dengan skema tool JSON lengkap.
- **5 Masalah Teknis yang Ditemukan & Diselesaikan:**
  1. *Prompt builder* awalnya menghasilkan duplikat (`agent` sempat hanya 3 unik) → ditulis ulang memakai enumerasi `itertools.product` sehingga seluruh prompt unik.
  2. Verifier sempat menolak markup sah karena guru menyisipkan karakter *zero-width*, *fullwidth*, dan `<|DSML| invoke>` → normalizer diperbaiki (**78+ record pulih**).
  3. **252 baris math** terdeteksi memuat kebocoran instruksi harness dari endpoint (`freepi_plan`, `"server removes"`) → disaring dan dibuang sebelum training.
  4. Kolom `tools` awalnya berupa daftar nama (gagal di `apply_chat_template`) → dipetakan ke skema JSON penuh (`tool_schemas.json`).
  5. Di Colab, `save_pretrained_gguf` menulis ke `{outdir}_gguf` dan file `mmproj` sempat terpilih sebagai `F16` → *glob* diperbaiki dan `mmproj` dikecualikan.

---

## 3. Benchmark Detail: `Qwen3.5-4B-Distill` vs `Qwen3.5-4B` Sebelumnya

Diukur langsung di **Intel Core i5-1135G7 (4 core fisik, AVX-512) · RAM 7.6 GiB · 0 GPU (100% CPU-Only)** dengan konfigurasi server identik (`ctx-size = 8192`, `flash-attn = on`, `cache-type-k = q8_0`, `cache-type-v = q8_0`, `threads = 4`, `parallel = 1`, `jinja = true`):

### A. Perbandingan Head-to-Head 6 Uji Objektif

| Metrik / Uji | **`Qwen3.5-4B` Sebelumnya** (`HauhauCS Q4_K_M`) | **`Qwen3.5-4B-Distill` Baru** (`DeepSeek v4.1 → 4B Q4_K_M`) |
|---|---|---|
| **Ukuran File GGUF** | `2.51 GiB` (`2.6 GB`) | **`2.61 GiB` (`2.7 GB`)** |
| **Peak RAM (`VmRSS`, `ctx=8192`)** | `~3.70 GB` | `~4.45 GB` *(tetap aman di RAM 8 GB)* |
| **Kecepatan Generasi Rata-rata (`tg`)** | `6.00 t/s` | **`5.82 t/s`** *(praktis setara; `7.49 t/s` di beban ringan)* |
| **Kecepatan Baca Prompt (`pp`)** | `~21.6 t/s` | `~21.3 t/s` |
| **Skor Total (6 Uji)** | **5 / 6 PASS** | **5 / 6 PASS** |
| **1. Fisika (Kinematika)** | PASS *(sempat tulis `120 m` di awal & bocor LaTeX `$...$`)* | **PASS bersih** *(langsung tepat `34 m/s` & `132 m`, **0 LaTeX**)* |
| **2. Coding Python (5 `assert` eksekusi)** | PASS (`106` tok) | **PASS lebih ringkas & idiomatik** (`93` tok) |
| **3. Native Tool `run_python`** | PASS (`tool_calls` valid) | **PASS** (`tool_calls` valid, 0 bocor `<\|DSML\|>`) |
| **4. Native Tool `list_dir`** | PASS (`tool_calls` valid) | **PASS** (`tool_calls` valid) |
| **5. Bahasa Indonesia (KV Cache)** | PASS (`126` tok) | **PASS lebih terstruktur** (`243` tok, detail byte akurat) |
| **6. Math Koin 3 Ronde (`no-think`)** | FAIL (`512` tok) | FAIL (`512` tok) |
| **Kebocoran Tag (`<\|DSML\|>`, `freepi_plan`)** | `0` | **`0` (bersih total)** |

### B. Hasil `llama-bench` Murni (AVX-512 `icelake`, `Qwen3.5-4B-Distill-Uncensored-Q4_K_M.gguf`)

| Threads CPU | Baca Prompt (`pp256`) | Kecepatan Ketik (`tg32`) | Catatan |
|---:|---:|---:|---|
| **`4` (4 core fisik)** | **`45.94 ± 0.98 t/s`** | **`10.19 ± 0.34 t/s`** | **Optimal** (1 thread per core fisik AVX-512) |
| `6` | `26.04 ± 1.65 t/s` | `6.73 ± 0.28 t/s` | Turun ~34–43% karena perebutan Hyper-Threading |
| `8` | `25.13 ± 1.90 t/s` | `4.83 ± 0.02 t/s` | Turun ~45–53% |

### C. Temuan Transparan
- **Mode `<think>` (`enable_thinking: true`)**: pada soal logika koin 3 ronde, model menghabiskan seluruh `1024` token di dalam `<think>` tanpa menutup jawaban. Karena itu, di harness **`rusdi`** tetap direkomendasikan **`enable_thinking: false`** + memanggil `run_python` untuk hitungan berantai.
- **Keunggulan utama hasil distilasi:** kepatuhan format tanpa LaTeX mentah jauh lebih disiplin, kode Python lebih ringkas, penjelasan Bahasa Indonesia lebih terstruktur, dan **0% kebocoran tag** dari proses sanitasi data.

---

## 4. Fitur Harness `rusdi` Terbaru (`rusdi/`)
- **5 Native OpenAI Tools** *(sengaja tanpa `run_shell` demi keamanan)*: `read_file`, `list_dir`, `run_python` (sandbox 5 detik), `web_search` (Wikipedia / opsional Tavily), dan `fetch_url` (dengan proteksi SSRF pemblokir IP lokal/privat).
- **Anti-Loop Berlapis:** `MAX_TOOL_ROUNDS = 4`, detektor pemanggilan tool duplikat, pemotong pengulangan teks, **pengingat konteks awal berkala tiap 3 chat** (tanpa merusak KV-cache), dan **detektor jawaban duplikat lintas-chat** (`is_near_duplicate_reply`).
- **Terverifikasi:** `21/21` unit test Rust lulus (`cargo test`).

---

## 5. Spesifikasi Minimum & Panduan `ctx` / `KV Cache`

- **Minimum (CPU-Only):** CPU 4-core x86_64 (AVX2/AVX-512) atau ARM64 · **0 GPU** · **RAM 8 GB** · Storage 4 GB SSD.
- **Direkomendasikan:** RAM 12–16 GB (bebas swap saat multitasking).

| Hardware | Rekomendasi `ctx-size` | `KV Cache` | Catatan |
|---|---|---|---|
| **CPU-Only · RAM 8 GB (sambil browser)** | `3072 – 4096` | `q8_0` (`flash-attn on`) | Paling kencang (`~8–10 t/s`) |
| **CPU-Only · RAM 8 GB (terminal fokus)** | `8192` | `q8_0` (`flash-attn on`) | Default repo (`~4.45 GB` RAM) |
| **CPU-Only · RAM 16 GB+** | `16384 – 32768` | `q8_0` atau `f16` | Bebas swap untuk konteks panjang |
| **Dengan GPU · 4–12 GB+ VRAM (`-ngl 99`)** | `4096 – 65536` | `q8_0` (`f16` di 12 GB+) | Offload penuh ke VRAM |

---

## 6. Tata Cara Pemasangan

### Opsi A — `llama.cpp` + `rusdi` CLI (Direkomendasikan)
```bash
# 1. Unduh model GGUF (2.61 GiB)
wget -c https://huggingface.co/PeterPetir/Qwen3.5-4B-DeepSeek-Distill-Uncensored-Q4KM-GGUF/resolve/main/Qwen3.5-4B-DeepSeek-Distill-Uncensored-Q4_K_M.gguf

# 2. Jalankan llama-server (CPU-only, threads=4 optimal di 4 core fisik)
llama-server -m Qwen3.5-4B-DeepSeek-Distill-Uncensored-Q4_K_M.gguf \
  --alias Qwen3.5-4B-Distill --host 127.0.0.1 --port 8081 \
  --threads 4 --parallel 1 --ctx-size 8192 --jinja \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0

# 3. Jalankan rusdi CLI (Linux x86_64 binary siap pakai dari HF, atau build dari rusdi/)
wget -O rusdi https://huggingface.co/PeterPetir/Qwen3.5-4B-DeepSeek-Distill-Uncensored-Q4KM-GGUF/resolve/main/bin/rusdi-linux-x86_64
chmod +x rusdi && ./rusdi --model Qwen3.5-4B-Distill
```

### Opsi B — Ollama
```bash
wget -c https://huggingface.co/PeterPetir/Qwen3.5-4B-DeepSeek-Distill-Uncensored-Q4KM-GGUF/resolve/main/Qwen3.5-4B-DeepSeek-Distill-Uncensored-Q4_K_M.gguf
wget -c https://huggingface.co/PeterPetir/Qwen3.5-4B-DeepSeek-Distill-Uncensored-Q4KM-GGUF/resolve/main/Modelfile
ollama create qwen3.5-4b-deepseek-distill -f Modelfile
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama run qwen3.5-4b-deepseek-distill
```

---

## 7. Lisensi & Kredit
- **Lisensi:** `Apache-2.0`
- **Student Base:** Qwen Team (`Qwen3.5-4B`)
- **Teacher (Response-Based KD):** `deepseek-v4.1-flash`
- **Distillation Pipeline, Data Sanitization, `imatrix Q4_K_M` & `rusdi` Harness:** [PeterPetir](https://github.com/peterpetir123)
