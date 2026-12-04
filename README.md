# Ekstraksi Entitas Dokumen Surat Menggunakan LayoutLMv3

## Deskripsi Proyek

Proyek ini merupakan implementasi Machine Learning menggunakan LayoutLMv3 untuk melakukan ekstraksi informasi penting (*Key Information Extraction*) pada citra dokumen surat berbahasa Indonesia.

Model memanfaatkan informasi teks, visual, dan tata letak dokumen untuk mengidentifikasi lima entitas utama:

- Tanggal Surat
- Nomor Surat
- Perihal
- Pengirim
- Penerima

Model hasil pelatihan digunakan pada fitur Scan Otomatis dalam aplikasi Sistem Informasi Pengarsipan Surat (SIPS) untuk membantu pengisian metadata surat secara semiotomatis.

Repository ini berfokus pada proses pengolahan dataset, pelatihan, evaluasi, dan penyimpanan model LayoutLMv3. Implementasi aplikasi SIPS tersedia pada repository terpisah.

## Struktur Repository

```text
Ektraksi-Entitas-Dokumen-Surat/
├── dataset/
│   ├── annotations/
│   └── images/
├── .gitignore
├── environment.yml
├── requirements.txt
├── Training.ipynb
└── README.md
```

| File/Folder | Keterangan |
|---|---|
| `dataset/annotations/` | Data anotasi dokumen dalam format JSON |
| `dataset/images/` | Dataset citra dokumen surat |
| `Training.ipynb` | Notebook pengolahan data, pelatihan, dan evaluasi model |
| `environment.yml` | Referensi konfigurasi environment Conda |
| `requirements.txt` | Daftar dependensi Python |
| `.gitignore` | Konfigurasi file dan folder yang tidak disertakan dalam Git |

## Teknologi yang Digunakan

- Python 3.11
- PyTorch
- CUDA 12.6
- Hugging Face Transformers
- LayoutLMv3
- PaddleOCR
- OpenCV
- Pillow
- Scikit-learn
- Hugging Face Datasets
- Seqeval
- Jupyter Notebook

## Prasyarat

Sebelum menjalankan proyek, pastikan perangkat telah memiliki:

- Git
- Miniconda, Anaconda, atau Miniforge
- Visual Studio Code atau Jupyter Notebook
- Koneksi internet untuk mengunduh dependensi dan pretrained model

Penggunaan GPU NVIDIA dengan driver yang mendukung CUDA 12.6 sangat disarankan untuk mempercepat proses pelatihan.

Notebook dapat mendeteksi penggunaan CUDA atau CPU melalui PyTorch. Namun, pelatihan menggunakan CPU dapat membutuhkan waktu yang jauh lebih lama dan memerlukan penyesuaian instalasi PyTorch.

## Cara Menjalankan Proyek

### 1. Clone Repository

```bash
git clone https://github.com/Oxiliya/Ektraksi-Entitas-Dokumen-Surat.git
cd Ektraksi-Entitas-Dokumen-Surat
```

Repository juga dapat diunduh melalui fitur Download ZIP pada GitHub.

### 2. Membuat Virtual Environment

Buat environment Conda dengan Python 3.11.

```bash
conda create -n ocr python=3.11 -y
conda activate ocr
```

### 3. Instalasi Dependensi

Perbarui pip terlebih dahulu.

```bash
python -m pip install --upgrade pip
```

Instal seluruh dependensi yang terdapat pada `requirements.txt` dengan tambahan package index PyTorch CUDA 12.6.

```bash
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

File `environment.yml` juga disediakan sebagai referensi konfigurasi environment yang digunakan dalam pengembangan proyek.

Konfigurasi tersebut berasal dari environment Windows sehingga penyesuaian dependensi mungkin diperlukan apabila menggunakan sistem operasi atau perangkat yang berbeda.

### 4. Memeriksa Ketersediaan GPU

Jalankan perintah berikut:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Apabila menghasilkan `True`, GPU CUDA dapat digunakan oleh PyTorch.

### 5. Menyiapkan Dataset

Pastikan dataset memiliki struktur berikut:

```text
dataset/
├── annotations/
│   └── project-8-at-2026-10-07-16-33-a8a62f7a.json
└── images/
    ├── gambar_001.png
    ├── gambar_002.jpeg
    └── ...
```

Dataset yang digunakan dalam pengembangan model terdiri dari 669 dokumen surat beserta data anotasinya.

Pastikan nama file gambar sesuai dengan data anotasi yang digunakan.

Konfigurasi lokasi dataset terdapat pada bagian awal notebook `Training.ipynb`.

```python
MODEL_ID = "microsoft/layoutlmv3-base"

JSON_PATH = "dataset/annotations/project-8-at-2026-10-07-16-33-a8a62f7a.json"

IMAGE_DIR = "dataset/images"

OUTPUT_DIR = "./layoutlmv3-bio-model"

SAVE_PATH = "./layoutlmv3-bio-model"
```

Apabila menggunakan dataset berbeda, sesuaikan lokasi file anotasi dan folder gambar pada seluruh bagian notebook yang merujuk pada dataset tersebut.

### 6. Menjalankan Training.ipynb

Buka repository menggunakan Visual Studio Code.

```bash
code .
```

Kemudian lakukan langkah berikut:

1. Pastikan ekstensi Python dan Jupyter telah terpasang.
2. Buka file `Training.ipynb`.
3. Pilih kernel Python dari environment `ocr`.
4. Jalankan seluruh cell secara berurutan menggunakan Run All.
5. Tunggu hingga proses pelatihan, evaluasi, dan penyimpanan model selesai.

Sebagai alternatif, notebook dapat dijalankan menggunakan Jupyter Notebook.

```bash
jupyter notebook
```

Kemudian buka `Training.ipynb` melalui browser.

## Tahapan Pelatihan Model

Proses pelatihan model pada notebook mencakup:

1. Inisialisasi library dan konfigurasi model.
2. Pembacaan dataset dan data anotasi.
3. Pemrosesan teks dan posisi teks menggunakan OCR.
4. Pengolahan data anotasi.
5. Pembentukan label BIO.
6. Pembagian dataset.
7. Pemrosesan data menggunakan LayoutLMv3Processor.
8. Fine-tuning LayoutLMv3.
9. Evaluasi performa model.
10. Penyimpanan model hasil pelatihan.

Dataset yang telah diproses dibagi dengan proporsi sebagai berikut:

| Dataset | Proporsi |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

Model dasar yang digunakan adalah `microsoft/layoutlmv3-base` dengan pendekatan token classification.

## Evaluasi Model

Evaluasi dilakukan terhadap testing dataset menggunakan beberapa metrik, yaitu:

- Precision
- Recall
- F1-Score
- Accuracy

Hasil evaluasi dan classification report ditampilkan pada bagian akhir notebook `Training.ipynb`.

## Hasil Pelatihan

Setelah proses pelatihan selesai, model dan processor akan disimpan pada folder:

```text
layoutlmv3-bio-model/
```

Folder tersebut berisi bobot model hasil fine-tuning, konfigurasi model, konfigurasi processor, tokenizer, dan pemetaan label `label_map.json`.

Folder hasil pelatihan tidak disertakan dalam repository GitHub karena ukuran file model yang relatif besar.

Konfigurasi pengecualian folder model telah ditambahkan pada `.gitignore`.

## Integrasi dengan Aplikasi SIPS

Model LayoutLMv3 yang dikembangkan pada repository ini digunakan sebagai komponen Machine Learning dalam aplikasi Sistem Informasi Pengarsipan Surat (SIPS).

Repository aplikasi SIPS tersedia melalui tautan berikut:

**[Project SIPS Deluxe Edition](https://github.com/Billy-AR/Project-Sips-Deluxe-Edition)**

Kedua repository memiliki fungsi yang berbeda:

| Repository | Fungsi |
|---|---|
| Ektraksi-Entitas-Dokumen-Surat | Pengolahan dataset, pelatihan, evaluasi, dan penyimpanan model LayoutLMv3 |
| Project-Sips-Deluxe-Edition | Implementasi aplikasi pengarsipan surat berbasis web dan penggunaan model hasil pelatihan |

### Alur Penggunaan Model pada SIPS

```mermaid
flowchart TD
    A[Dataset Dokumen Surat] --> B[Pengolahan Data dan Anotasi]
    B --> C[Training LayoutLMv3]
    C --> D[Model Hasil Fine-tuning]
    D --> E[Implementasi Model pada SIPS]
    E --> F[Fitur Scan Otomatis]
    F --> G[Ekstraksi Informasi Surat]
    G --> H[Pengisian Metadata Surat]
    H --> I[Validasi oleh Pengguna]
```

### Penggunaan Model pada Repository SIPS

Setelah model berhasil dilatih, salin folder `layoutlmv3-bio-model` ke direktori utama proyek SIPS.

```text
Project-Sips-Deluxe-Edition/
├── apps/
├── db_docs/
├── docker/
├── docs/
├── ocr/
├── packages/
├── storage/
├── layoutlmv3-bio-model/
├── docker-compose.sips.yml
└── ...
```

Folder model tersebut digunakan oleh layanan OCR pada aplikasi SIPS.

Konfigurasi Docker Compose pada repository SIPS memasang folder model ke dalam container sebagai volume read-only.

Setelah model tersedia dan konfigurasi aplikasi telah disiapkan sesuai dokumentasi SIPS, layanan dapat dijalankan menggunakan:

```bash
docker compose -f docker-compose.sips.yml up -d --build
```

Apabila aplikasi SIPS sudah berjalan dan hanya model yang diperbarui, layanan OCR dapat dimulai ulang menggunakan:

```bash
docker compose -f docker-compose.sips.yml restart ocr
```

Pastikan konfigurasi dan pemetaan label model kompatibel dengan layanan prediksi pada aplikasi SIPS.

Panduan lengkap instalasi, konfigurasi database, dan menjalankan website dapat dilihat pada README repository SIPS.

## Repository Terkait

- Repository Machine Learning:
  https://github.com/Oxiliya/Ektraksi-Entitas-Dokumen-Surat

- Repository Aplikasi SIPS:
  https://github.com/Billy-AR/Project-Sips-Deluxe-Edition

## Pengembang

Muhammad Lutfi Nurhakim

Pengembangan Machine Learning dan pelatihan model LayoutLMv3 sebagai komponen fitur Scan Otomatis pada Sistem Informasi Pengarsipan Surat (SIPS).
