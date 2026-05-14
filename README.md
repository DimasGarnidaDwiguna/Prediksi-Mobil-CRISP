# Car Price Prediction — CRISP-DM Data Science Project

Prediksi harga mobil menggunakan **Linear Regression** berdasarkan data `Car_sales.xlsx`.  
Aplikasi web dibuat dengan **Flask** dan dapat dijalankan di **VS Code** maupun di-deploy ke server.

---

## 📁 Struktur Folder

```
car_price_prediction/
│
├── data/
│   └── Car_sales.xlsx          ← Dataset utama
│
├── models/
│   └── car_price_model.pkl     ← Model terlatih (auto-generated)
│
├── notebooks/
│   └── CRISP_DM_Notebook.ipynb ← Notebook Google Colab / Jupyter
│
├── src/
│   ├── data_preprocessing.py   ← Load & bersihkan data
│   ├── model.py                ← Train, simpan & prediksi model
│   ├── train.py                ← Jalankan pipeline CRISP-DM lengkap
│   └── visualization.py        ← Generate semua grafik EDA
│
├── static/
│   ├── css/style.css           ← Stylesheet aplikasi
│   ├── js/main.js              ← Interaksi frontend
│   └── images/                 ← Grafik EDA (auto-generated)
│
├── templates/
│   ├── index.html              ← Halaman utama (dashboard + prediksi)
│   └── eda.html                ← Halaman grafik EDA
│
├── app.py                      ← Flask web application
├── requirements.txt            ← Dependensi Python
└── README.md                   ← Dokumen ini
```

---

# Cara Menjalankan (VS Code)

### 1. Install Dependensi

```bash
pip install -r requirements.txt
```

### 2. Train Model (opsional — app.py otomatis melatih jika belum ada model)

```bash
python src/train.py
```

Output:
- `models/car_price_model.pkl` — model tersimpan
- `static/images/*.png`        — semua grafik EDA

### 3. Jalankan Aplikasi Web

```bash
python app.py
```

Buka browser: **http://127.0.0.1:5000**

---

## 🌐 Deployment (Production)

### Menggunakan Gunicorn (Linux/Mac)

```bash
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```

### Menggunakan Render / Railway / Heroku

Tambahkan `Procfile`:
```
web: gunicorn app:app
```

---

## 📊 CRISP-DM Steps

| # | Fase | Deskripsi |
|---|------|-----------|
| 1 | Business Understanding | Prediksi harga mobil untuk mendukung keputusan produksi |
| 2 | Data Understanding | 157 baris × 16 kolom dari Car_sales.xlsx |
| 3 | Data Preparation | Imputasi nilai hilang, decode kolom date-encoded, normalisasi |
| 4 | Exploratory Analysis | Top 10 penjualan, harga, horsepower, efisiensi, heatmap korelasi |
| 5 | Modeling | Linear Regression — split 80/20 — RMSE & R² evaluation |
| 6 | Deployment | Flask web app dengan form prediksi real-time |

---

## 🔌 API Endpoints

| Method | URL | Deskripsi |
|--------|-----|-----------|
| GET | `/` | Dashboard utama + form prediksi |
| GET | `/eda` | Halaman grafik EDA |
| POST | `/predict` | JSON API prediksi harga |
| GET | `/api/top10` | JSON data top 10 mobil |
| GET | `/api/metrics` | JSON metrik evaluasi model |

### Contoh Request `/predict`

```json
POST /predict
Content-Type: application/json

{
  "Engine_size": 2.5,
  "Horsepower": 180,
  "Wheelbase": 107.0,
  "Width": 70.0,
  "Length": 185.0,
  "Curb_weight": 3200,
  "Fuel_capacity": 16.0,
  "Fuel_efficiency": 26,
  "Vehicle_type": "Passenger"
}
```

### Contoh Response

```json
{
  "success": true,
  "price": 28.54,
  "price_full": 28540
}
```

---

## 🐍 Teknologi

- **Python 3.10+**
- **pandas** — manipulasi data
- **scikit-learn** — model machine learning
- **matplotlib & seaborn** — visualisasi
- **Flask** — web framework
- **openpyxl** — baca file Excel

---

## 📝 Catatan Dataset

Beberapa kolom di `Car_sales.xlsx` tersimpan sebagai tanggal Excel (`Engine_size`, `Price_in_thousands`, `Fuel_capacity`). Modul `data_preprocessing.py` secara otomatis mengkonversinya kembali ke nilai numerik dengan formula:

```
nilai_numerik = day + month / 10
Contoh: 2026-08-01 → day=1, month=8 → 1.8 (liter)
```
