# Routing pakar CVRP: eksperimen pilot

Kode dan hasil studi pendahuluan untuk pra-proposal disertasi *Ketahanan Solver Neural CVRP terhadap Keketatan Kapasitas melalui Routing Pakar Berbasis Pengetahuan* (Faruq, Program Studi Doktor Ilmu Komputer, Universitas Brawijaya).

Repositori ini hanya memuat skrip tambahan dan hasil per instans. Model dasar, data uji, dan checkpoint berasal dari [Rethinking_Constraint_Tightness](https://github.com/CIAM-Group/Rethinking_Constraint_Tightness) (Luo et al., NeurIPS 2025), commit `c9ac094`.

## Isi

| Berkas di `CVRP/LEHD_main/CVRP/` | Fungsi | Hasil |
| --- | --- | --- |
| `VRPModel_kb.py`, `VRPTester_kb.py` | Salinan model dan penguji asli dengan pilihan aturan routing | – |
| `test_head_matrix.py` | Memaksa tiap head pada tujuh kapasitas | `result/head_matrix_results.csv` |
| `test_kb_routing.py` | Membandingkan empat aturan routing | `result/kb_routing_results.csv` |
| `test_paired.py`, `analyze_paired.py` | Aturan kapasitas melawan aturan rasio, berpasangan per instans | `result/paired/` |
| `test_boundary.py`, `analyze_boundary.py` | Peralihan keras melawan Entmax di sekitar ambang 163 dan 326 | `result/boundary/` |
| `label_boundary.py`, `analyze_boundary_gap.py` | Label HGS untuk 1.000 instans per sel dan gap terhadap HGS | `result/boundary/labels/` |
| `test_equal_budget.py`, `analyze_equal_budget.py` | Tiga head melawan satu head pada tiga salinan simetri | Uji penuh belum dijalankan |

`patches/local-changes.patch` memuat perubahan kecil pada tiga berkas asli (seed, lanjutan pelatihan, dan memori GPU). Patch ini hanya diperlukan untuk pelatihan ulang.

Aturan routing (`route_by`): `capacity` (aturan asli), `ratio` (kapasitas efektif C_eff = 5n/r), `blend_capacity`, `blend_ratio`, dan `head0` sampai `head2`.

## Memeriksa hasil tanpa GPU

Biaya per instans sudah disertakan, sehingga analisis dapat diulang langsung:

```bash
pip install numpy scipy
cd CVRP/LEHD_main/CVRP
python analyze_paired.py
python analyze_boundary.py tune
python analyze_boundary.py test
python analyze_boundary_gap.py
```

Seed bootstrap tetap, sehingga angkanya sama dengan berkas ringkasan `.csv`.

## Menjalankan ulang dari model

1. Ambil kode dasar, lalu salin isi repositori ini ke dalamnya:

   ```bash
   git clone https://github.com/CIAM-Group/Rethinking_Constraint_Tightness.git
   cd Rethinking_Constraint_Tightness
   git checkout c9ac094
   cp -r ../cvrp-expert-routing/CVRP .
   ```

2. Unduh data uji dan checkpoint lewat tautan pada README repositori dasar. Letakkan data di `CVRP/LEHD_main/data/testset/`, dan checkpoint di `CVRP/LEHD_main/CVRP/result/20250118_221129_train/checkpoint-40.pt`.
3. Pasang PyTorch dan dependensi lain. Studi pendahuluan memakai PyTorch 2.15.0 dengan CUDA 13.4 (`requirements-model.txt`); versi pustaka lain mengikuti README repositori dasar.
4. Jalankan skrip dari `CVRP/LEHD_main/CVRP/`, misalnya `python test_paired.py`.

`test_paired.py`, `test_boundary.py`, dan `test_equal_budget.py` melewati sel yang hasilnya sudah ada. Pindahkan dahulu folder `result/paired` atau `result/boundary` bila ingin menghitung ulang. Untuk pemeriksaan singkat, jalankan `python test_equal_budget.py quick` (100 instans).

## Konfigurasi

Parameter berada pada bagian `settings` di awal tiap skrip: kapasitas, jumlah instans, ukuran batch, lebar zona peralihan, dan checkpoint. Lebar zona peralihan h = 30 dipilih pada 2.000 instans demand seragam yang terpisah dari 8.000 instans uji.

## Data

Set uji, data latih, dan checkpoint milik Luo et al. (2025) tidak disertakan. Berkas `.npz` memuat biaya rute model dan, bila tersedia, biaya HGS per instans.

## Lisensi

MIT, mengikuti repositori dasar. Lihat `LICENSE`.
