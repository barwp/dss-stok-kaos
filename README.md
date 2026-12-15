# DSS Prediksi Kebutuhan Stok Kaos Custom

Sistem Pendukung Keputusan untuk memprediksi kebutuhan stok per **jenis kaos × size**
(Regular / Boxy / Oversize / Crop Top × S–XXL) berdasarkan data penjualan simulasi 1 Jan – 27 Okt 2026.

```
training/Training_DSS_Stok_Kaos.ipynb   ← notebook Google Colab (tahap 1: training)
training/train_dss_kaos.py              ← isi yang sama dalam bentuk script
artifacts/                              ← output training (dibaca dashboard)
dashboard/app.py                        ← dashboard Streamlit (tahap 2)
```

## 1. Training di Google Colab
1. Buka https://colab.research.google.com → **Upload** → pilih `training/Training_DSS_Stok_Kaos.ipynb`.
2. **Runtime → Run all**. Data diambil langsung dari Google Sheets (link harus bisa dibuka publik).
3. Di akhir, `artifacts.zip` terunduh otomatis.

Isi notebook (mengikuti PPT progres 25 Nov – 1 Des):
| Tahap | Isi | Output |
|---|---|---|
| Validasi & cleaning | 11 aturan (ID unik, kategori, qty vs paket, harga vs referensi, total = qty×harga−diskon, …) | `clean_sales.csv`, `validation_log.csv` |
| Koreksi anomali | 14 hari WhatsApp suspend (10–23 Okt) diimputasi rata-rata 28 hari sebelumnya | `anomaly_log.csv` |
| EDA | heatmap jenis × size, tren bulanan | grafik di notebook |
| Training | pilih n terbaik (2–12) untuk SMA & WMA pada data latih Jan–Agu | `train_grid.csv` |
| Backtesting | data uji Sep–Okt, MAE & WAPE, dengan vs tanpa koreksi | `metrics.csv`, `backtest_predictions.csv` |
| Forecast | 4 minggu ke depan + σ galat untuk safety stock | `forecast.csv`, `model.json` |

## 2. Dashboard Streamlit
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
```bash
.venv/bin/streamlit run dashboard/app.py
```
Ekstrak `artifacts.zip` ke folder `artifacts/`, **atau** unggah `artifacts.zip` lewat sidebar dashboard.

Halaman: Ringkasan • Analitik (EDA) • Evaluasi Model • Prediksi & Rekomendasi Stok • Data & Validasi.

### Kriteria keputusan stok
- Safety stock = z × σ × √(lead time + horizon), z dari service level
- Kebutuhan = forecast × horizon + safety stock; ROP = forecast × lead time + safety stock
- Status: **Segera produksi** (stok < ROP), **Perlu ditambah** (stok < kebutuhan), **Aman**
- Rekomendasi produksi = max(0, ⌈kebutuhan − stok⌉)
