# Status Model dan Hasil

Terakhir diperbarui: 10 Des 2026. Sumber: folder `runs/` (`metrics_summary.csv`, `eval_metrics.json`, `trainer_state.json`).

Semua angka adalah nilai terbaik di validation set selama training. CER dan WER: makin kecil makin baik.

## Dataset

| Kode | Isi | Split |
|---|---|---|
| `combined` | DHP + RxHand digabung | 80% train / 20% val |
| `dhp` | DHP saja | 80 / 20 |
| `rxhand` | RxHand (RxHandBD) saja | 80 / 20 (split resmi belum dipakai) |

Dataset tidak disimpan di repo. Letakkan di `Dataset/DHP/` dan `Dataset/RxHand/`, atau atur `VLM_DATASET_ROOT`.

## Config terbaru

Config saat ini: commit `5e817c2` (26 Nov 2026). Semua hyperparameter ada di blok `EXPERIMENT SETUP` di `main.py` dan sama di setiap mesin. Run sebelum commit ini memakai config lama dan tidak dibandingkan langsung dengan run baru.

Ringkasan Qwen-VL / MS-MGCA: LoRA r64, alpha 16, dropout 0.1 di semua layer linear; LR 1.4e-4 (modul MS-MGCA 1.8e-4); warmup 10%; max grad norm 0.3; gambar maks 512×512; maks 3 epoch, early stopping pada val CER (patience 4).

Ringkasan YOLO / YOLO26 (commit `77b3fa2`, 6 Des 2026): AdamW 5e-4 untuk semua ukuran, warmup 5%, cosine 60 epoch (`5756591`), weight decay 0.05, label smoothing 0.1, dropout 0.2, early stopping 5 epoch. Detail di README.

| Model | Mesin | Dataset | Aug | Status | Run | Val akurasi | Val akurasi norm. | Val CER | Test akurasi | Test CER |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B | pc_5070 | rxhand held-out | offline | training selesai, infer belum | `run_20261201-101108_pc_5070_rxhand-heldout_offline` | 69.0% | 74.1% | 0.105 | - | - |
| Qwen3-VL-8B | pc_5070 | rxhand held-out | offline | training selesai, infer belum | `run_20261130-155421_pc_5070_rxhand-heldout_offline` | 66.7% | 72.9% | 0.115 | - | - |
| Qwen3-VL-4B | pc_3070ti | rxhand held-out | offline | selesai | `run_20261128-221315_pc_3070ti_rxhand-heldout_offline` | 66.9% | 73.2% | 0.116 | 41.3% (norm. 49.1%) | 0.294 |
| Qwen3-VL-2B | pc_3070ti | rxhand held-out | offline | selesai | `run_20261201-010040_pc_3070ti_rxhand-heldout_offline` | 68.4% | 73.8% | 0.123 | 40.0% (norm. 46.2%) | 0.308 |
| YOLO26l-cls | pc_5070 | rxhand held-out | offline | training selesai, infer belum | `run_20261206-124031_pc_5070_rxhand-heldout_offline` | 62.4% | 65.6% | 0.228 | - | - |
| YOLO26x-cls | pc_5070 | rxhand held-out | offline | training selesai, infer belum | `run_20261206-140834_pc_5070_rxhand-heldout_offline` | 61.3% | 64.2% | 0.247 | - | - |
| YOLO26n-cls | pc_3070ti | rxhand held-out | offline | selesai | `run_20261210-103249_pc_3070ti_rxhand-heldout_offline` | 59.9% | 63.0% | 0.257 | 22.2% (norm. 28.3%) | 0.562 |
| YOLO26s-cls | pc_3070ti | rxhand held-out | offline | selesai | `run_20261210-111047_pc_3070ti_rxhand-heldout_offline` | 61.1% | 63.8% | 0.253 | 23.0% (norm. 28.1%) | 0.540 |
| YOLO26m-cls | pc_3070ti | rxhand held-out | offline | selesai | `run_20261210-115728_pc_3070ti_rxhand-heldout_offline` | 63.2% | 66.3% | 0.228 | 24.0% (norm. 29.9%) | 0.503 |

Semua run di bagian "Sudah dijalankan (config lama)" di bawah memakai config sebelum `5e817c2`.

Setelah run dengan config baru selesai, isi kolom Run dan hasilnya, lalu ubah Status menjadi "selesai". Angka val diambil dari checkpoint terbaik (val CER terendah), angka test dari `inference_metrics.json`.

Catatan Qwen3-VL-4B (config baru): checkpoint terbaik di step 5000 (epoch 1.4), early stopping di step 7000 (epoch 2.0). Val loss terendah 0.56 di step 2500, lalu naik ke 0.69. Di test, kata yang ada di train (653 gambar) akurasi norm. 66.9%, kata baru (462 gambar) 24.0%, jadi selisih val dan test terutama karena kosakata baru di Test_Set.

Catatan Qwen3-VL-2B (config baru): checkpoint terbaik di epoch 2.5. Di test, kata yang ada di train (653 gambar) akurasi norm. 66.2%, kata baru (462 gambar) 18.0%. Dibanding 4B, hasil kata yang ada di train hampir sama; selisihnya ada di kata baru (4B 24.0%).

Catatan YOLO26 (config baru): YOLO hanya bisa menebak kata yang ada di label train. Di Test_Set kata seperti itu hanya 653 dari 1115 gambar, jadi akurasi test maksimal 58.6%. Pada kata yang ada di train, akurasi norm. test n 48.4%, s 47.9%, m 51.0% (Qwen-VL 66–67%); kata baru selalu salah.

Catatan Qwen3-VL-8B (config baru): dua run dengan config identik. Run `20261130-155421` berhenti oleh early stopping di step 6500 (terbaik step 4500); run `20261201-101108` jalan 3 epoch penuh (terbaik step 10000). Val loss naik dari 0.49 ke 0.76 di run kedua, tetapi val CER tetap turun.

## Sudah dijalankan (config lama)

### Qwen3-VL (LoRA)

| Run | Model | Dataset | Aug | Epoch | Akurasi | Akurasi norm. | CER | WER | Eval |
|---|---|---|---|---|---|---|---|---|---|
| `run_20261007-160021_pc_5070` | Qwen3-VL-8B | combined | online | 10 | 64% | 73% | 0.121 | 0.360 | 100 sampel |
| `run_20261003-062700_pc_5070` | Qwen3-VL-2B | combined | online | 25 | 66% | 71% | 0.133 | 0.316 | 100 sampel |
| `run_20261004-111109_pc_5070` | Qwen3-VL-2B | combined | online | 50 | 66% | 71% | 0.131 | 0.333 | 100 sampel |
| `run_20261005-190331_pc_5070` | Qwen3-VL-2B | combined | online | 15 | 63% | 70% | 0.154 | 0.360 | 100 sampel |
| `run_20261002-214530_pc_5070` | Qwen3-VL-2B | combined | online | 10 | 61% | 71% | 0.135 | 0.377 | 100 sampel |
| `runs/checkpoints/` (tanpa nama run) | Qwen3-VL-2B | combined | online | 3 | 59% | 65% | 0.159 | 0.395 | 100 sampel |
| `run_20261004-100819_pc_5070` | Qwen3-VL-2B | combined | online | 3 | 56% | 64% | 0.170 | 0.412 | 100 sampel |

### MS-MGCA-Qwen3-VL

| Run | Eksperimen | Backbone | Dataset | Aug | Akurasi | Akurasi norm. | CER | WER | Eval |
|---|---|---|---|---|---|---|---|---|---|
| `run_20261112-104833_pc_5070_e6_full_model_8B_rxhand_offline` | E6 full model | 8B | rxhand | offline | 71% | 75% | 0.138 | 0.303 | 100 sampel |
| `run_20261111-231207_pc_5070_e1_baseline_2B_rxhand_offline` | E1 baseline | 2B | rxhand | offline | 59% | 70% | 0.152 | 0.404 | 100 sampel |

Catatan:
- E6 selesai 10 epoch (commit `9e35fd7`, 22 Nov). Evaluasi final di `eval_metrics.json` memakai checkpoint dengan val loss terendah: akurasi 58%, akurasi norm. 68%, CER 0.177, WER 0.422. Angka 71% di tabel adalah puncak selama training, di checkpoint lain.
- E6: val loss naik dari 0.63 ke 1.15 di akhir training (overfitting).
- `experiments/MS-MGCA-Qwen3-VL/results/E1_baseline/val/eval_summary.json` (50 sampel) memberi akurasi 16% dan CER 0.471, jauh di bawah angka training. Perlu dicek checkpoint mana yang dipakai.

### YOLO (klasifikasi kata, 1.600 kelas)

| Run | Model | Dataset | Aug | Epoch | Akurasi | Akurasi norm. | CER | WER | Eval |
|---|---|---|---|---|---|---|---|---|---|
| `run_20261021-054427_pc_5070_offline` | YOLO26x | combined | offline | 29 | 61.5% | 65.8% | 0.236 | 0.409 | full val |
| `run_20261020-210121_pc_5070_offline` | YOLO26m | combined | offline | 14 | 59.9% | 64.3% | 0.252 | 0.429 | full val |
| `run_20261020-213734_pc_5070_offline` | YOLO26l | combined | offline | 21 | 59.7% | 63.2% | 0.256 | 0.426 | full val |
| `run_20261020-190128_pc_5070_offline` | YOLO26s | combined | offline | 14 | 58.9% | 63.1% | 0.268 | 0.440 | full val |
| `run_20261014-095445_pc_5070` | YOLOv8m | combined | online | 33 | 58.7% | 63.4% | 0.265 | 0.442 | full val |
| `run_20261020-192818_pc_5070_offline` | YOLO26n | combined | offline | 18 | 57.8% | 62.4% | 0.271 | 0.444 | full val |

YOLO hanya bisa menebak kata yang ada di label training, jadi akurasinya punya batas atas (~79% pada split ini).

### CRNN

| Run | Dataset | Aug | Akurasi | CER | WER | Eval |
|---|---|---|---|---|---|---|
| `run_20261110-220305_pc_5070_rxhand_offline` | rxhand | offline | 37.9% | 0.356 | 0.640 | full val |
| `run_20261110-200934_pc_5070_dhp_offline` | dhp | offline | 0% | 0.636 | 0.719 | full val |

## Dimulai, tidak selesai

| Run | Keterangan |
|---|---|
| CRNN `run_20261110-104639_pc_5070_dhp_offline` | Berhenti di awal (CER 0.93) |
| MS-MGCA E6 2B `run_20261118-155311_laptop_3050ti_rxhand_offline` | Hanya `run_config.json` |
| MS-MGCA E6 8B `run_20261118-154716_laptop_3050ti_rxhand_offline` | Hanya `run_config.json`, 8B tidak muat di 4GB |

## Belum dijalankan

### Sudah didukung `main.py`

| Model | Perintah |
|---|---|
| MS-MGCA E2 multiscale | `python main.py --model ms-mgca --experiment e2_multiscale` |
| MS-MGCA E3 cross-attention | `python main.py --model ms-mgca --experiment e3_cross_attention` |
| MS-MGCA E4 confidence | `python main.py --model ms-mgca --experiment e4_confidence` |
| MS-MGCA E5 multiscale + cross-attn | `python main.py --model ms-mgca --experiment e5_multiscale_crossattn` |

### Perlu loader baru di `models/models.py`

| Model | Pembuat | Ukuran yang realistis (8–16GB) |
|---|---|---|
| Llama 3.2 Vision | Meta | 11B (QLoRA, butuh 12GB+) |
| PaliGemma / Gemma 3 / Gemma 4 | Google DeepMind | 3B–12B |
| LLaVA / LLaVA-NeXT | Komunitas | 7B |
| Pixtral | Mistral AI | 12B (QLoRA, butuh 12GB+) |
| Phi-4 Multimodal | Microsoft | ~5.6B |
| InternVL | OpenGVLab | 1B–8B |
| DeepSeek Janus | DeepSeek | 1B–7B |
| CogVLM | THUDM | 17B (butuh 16GB) |
| Moondream2 | vikhyatk | ~2B |

## Catatan perbandingan

Angka di atas belum setara antar model:
- Dataset berbeda: Qwen/YOLO `combined`, MS-MGCA `rxhand`, CRNN `dhp`/`rxhand`.
- Jumlah sampel eval berbeda: Qwen/MS-MGCA 100 sampel, YOLO/CRNN seluruh val set.

Untuk paper, latih ulang semua model dengan dataset dan split yang sama (`--dataset rxhand --heldout-test`, lihat aturan split di [how_to_run.md](how_to_run.md)). Cukup mengulang `infer` saja tidak bisa: model lama pernah melihat gambar `Test_Set` saat training.

## Catatan per model

### Qwen3-VL-2B-Instruct
- Config baru dengan `--heldout-test` sudah dijalankan; hasil di bagian "Config terbaru".
- Config lama: terbaik di 25 epoch (66%, combined). `runs/checkpoints/` berisi satu run 2B tanpa nama folder.

### Qwen3-VL-4B-Instruct
- Sudah dijalankan dengan config baru dan `--heldout-test`. Hasil dan catatan ada di bagian "Config terbaru".

### Qwen3-VL-8B-Instruct
- Config baru dengan `--heldout-test` sudah di-train (pc_5070); infer test belum. Hasil val di bagian "Config terbaru".
- Butuh GPU 12GB+ (4-bit QLoRA), tidak disarankan di GPU 8GB.

### MS-MGCA-Qwen3-VL
- Kode model ada di `experiments/MS-MGCA-Qwen3-VL/`, dijalankan lewat `main.py --model ms-mgca`.
- E6 8B overfitting; evaluasi final (58%) di bawah puncak training (71%).
- Hasil `evaluate.py` E1 (16%) memakai split lain (seed 3407), jadi tidak sebanding.
- Rencana: jalankan E1–E6 dengan `--heldout-test` (`run_ms_mgca_ablations.py --heldout-test`).

### YOLO26 (n/s/m/l/x) dan YOLOv8m
- Terbaik YOLO26x (61.5%). Ukuran lain berbeda tipis (57.8–59.9%).
- Hanya bisa menebak kata yang ada di label training, jadi akurasinya punya batas atas.
- Ukuran model dipilih dengan `--checkpoint yolo26{n,s,m,l,x}-cls.pt`.
- Config baru dengan `--heldout-test`: n, s, m (pc_3070ti) selesai; l dan x (pc_5070) sudah di-train, infer belum. Hasil di bagian "Config terbaru".

### CRNN
- Gagal di DHP (0%); dugaan: data terlalu sedikit untuk melatih dari nol. RxHand 37.9%.
- Run DHP `run_20261110-104639` berhenti di awal, tidak dipakai.
- Rencana: latih ulang di RxHand dengan `--heldout-test` sebagai baseline paper.

## Cara memperbarui file ini

Panduan menjalankan training ada di [how_to_run.md](how_to_run.md) dan [NOTEBOOK_GUIDE.md](NOTEBOOK_GUIDE.md).

Setelah run selesai:
1. Commit file kecil di `runs/<model>/<run>/` (CSV, JSON, plot). Bobot model otomatis diabaikan git.
2. Tambahkan satu baris di tabel yang sesuai, dan pindahkan model dari "Belum dijalankan" bila perlu.
3. Tulis alasan, masalah, atau temuan di "Catatan per model".
4. Plot yang dipakai di paper disalin ke `paper/manuscript/fig/`.
