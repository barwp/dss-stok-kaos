# %% [markdown]
# # Training Model — DSS Prediksi Kebutuhan Stok Kaos Custom
# **Pengantar Sains Data • Laporan progres 25 Nov – 1 Des 2026**
#
# Alur notebook ini mengikuti PPT progres:
# 1. **Validasi & cleaning data penjualan** (Rian) → dataset bersih + log validasi
# 2. **Koreksi anomali simulasi** (WhatsApp suspend 10–23 Okt)
# 3. **EDA jenis kaos × ukuran** (Salsa) → heatmap + tren bulanan
# 4. **Backtesting WMA vs SMA** (Kevin) → pemisahan data berdasarkan waktu, metrik MAE & WAPE,
#    dibandingkan *dengan* dan *tanpa* koreksi anomali
# 5. **Kriteria keputusan stok** (Akbar) → forecast + safety stock per jenis × size
# 6. **Simpan artefak** → folder `artifacts/` (di-zip) yang dibaca dashboard Streamlit (Vincent)
#
# Jalankan semua cell (Runtime → Run all). Di akhir, file `artifacts.zip` akan terunduh.
# Ekstrak ke folder `artifacts/` di samping folder `dashboard/`, lalu jalankan dashboard.

# %%
# !pip -q install pandas numpy openpyxl matplotlib seaborn
import json, os, shutil
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.width", 160)
sns.set_theme(style="whitegrid")

# %% [markdown]
# ## 0. Konfigurasi
# Data diambil langsung dari Google Sheets (link harus "Anyone with the link can view").

# %%
SHEET_ID = "1WSFwbh7hgyUrn44-C2Am1ytmUXDiZRKXgo4RWfn_zcM"
DATA_URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=xlsx"
LOCAL_XLSX = os.environ.get("DSS_XLSX", "")  # opsional: path file lokal

OUT_DIR = "artifacts"
SPLIT_DATE = "2026-08-31"       # minggu mulai >= tanggal ini = data uji (Sep–Okt)
WINDOWS = list(range(2, 13))    # kandidat panjang periode n untuk SMA/WMA
LOOKBACK_IMPUTE_DAYS = 28       # jendela rata-rata untuk koreksi anomali suspend
HORIZON_WEEKS = 4               # forecast 4 minggu ke depan

os.makedirs(OUT_DIR, exist_ok=True)

# %% [markdown]
# ## 1. Load data

# %%
src = LOCAL_XLSX if LOCAL_XLSX else DATA_URL
xls = pd.read_excel(src, sheet_name=None)
print("Sheet:", list(xls))

raw = xls["Data Penjualan"].copy()
rekap = xls["Rekap Harian"].copy()
ref = xls["Referensi"].copy()
print(raw.shape)
raw.head()

# %% [markdown]
# ## 2. Validasi & cleaning data (output: dataset bersih + log validasi)
# Aturan validasi:
# - kolom wajib tidak kosong, ID transaksi unik
# - tanggal valid dan berada di periode data
# - kategori sesuai referensi (jenis, size, paket)
# - Qty sesuai paket (Satuan = 1, Couple = 2)
# - harga = harga dasar referensi (+Rp5.000 untuk XXL)
# - diskon hanya untuk paket Couple
# - Total = Qty × Harga − Diskon

# %%
COLS = {
    "ID Transaksi": "id", "Tanggal": "tanggal", "Bulan": "bulan", "Jenis Kaos": "jenis",
    "Size": "size", "Paket": "paket", "Qty Kaos": "qty", "Harga / Kaos (Rp)": "harga",
    "Diskon (Rp)": "diskon", "Total Penjualan (Rp)": "total", "Channel": "channel", "Status": "status",
}
df = raw.rename(columns=COLS)[list(COLS.values())].copy()

# normalisasi teks
for c in ["id", "jenis", "size", "paket", "channel", "status"]:
    df[c] = df[c].astype(str).str.strip()
df["size"] = df["size"].str.upper()
df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")
for c in ["qty", "harga", "diskon", "total"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# referensi
ref_jenis = ref.dropna(subset=["Harga Dasar (Rp)"])
HARGA_DASAR = dict(zip(ref_jenis["Jenis Kaos"].str.strip(), ref_jenis["Harga Dasar (Rp)"].astype(int)))
ref_paket = ref.dropna(subset=["Qty per Transaksi"])
QTY_PAKET = dict(zip(ref_paket["Paket"].str.strip(), ref_paket["Qty per Transaksi"].astype(int)))
SIZES = ["S", "M", "L", "XL", "XXL"]
JENIS = list(HARGA_DASAR)
XXL_SURCHARGE = 5000
print("Harga dasar:", HARGA_DASAR, "| Qty paket:", QTY_PAKET)

checks = {
    "Nilai kosong": df[list(COLS.values())].isna().any(axis=1),
    "ID duplikat": df["id"].duplicated(keep="first"),
    "Tanggal tidak valid": df["tanggal"].isna(),
    "Jenis tidak dikenal": ~df["jenis"].isin(JENIS),
    "Size tidak dikenal": ~df["size"].isin(SIZES),
    "Paket tidak dikenal": ~df["paket"].isin(QTY_PAKET),
    "Qty tidak sesuai paket": df["qty"] != df["paket"].map(QTY_PAKET),
    "Harga tidak sesuai referensi": df["harga"] != (
        df["jenis"].map(HARGA_DASAR) + np.where(df["size"] == "XXL", XXL_SURCHARGE, 0)),
    "Diskon pada paket Satuan": (df["paket"] == "Satuan") & (df["diskon"] > 0),
    "Total tidak konsisten": df["total"] != df["qty"] * df["harga"] - df["diskon"],
    "Status bukan Selesai": df["status"] != "Selesai",
}

log_rows = []
for name, mask in checks.items():
    mask = mask.fillna(True)
    log_rows.append({"pemeriksaan": name, "jumlah_baris": int(mask.sum()),
                     "contoh_id": ", ".join(df.loc[mask, "id"].head(5)),
                     "tindakan": "baris dibuang" if mask.sum() else "-"})
validation_log = pd.DataFrame(log_rows)

# koreksi yang bisa dihitung ulang dilakukan dulu, sisanya dibuang
fix_total = checks["Total tidak konsisten"] & ~checks["Nilai kosong"]
df.loc[fix_total, "total"] = df["qty"] * df["harga"] - df["diskon"]
validation_log.loc[validation_log.pemeriksaan == "Total tidak konsisten", "tindakan"] = (
    "total dihitung ulang" if fix_total.sum() else "-")

drop_mask = np.zeros(len(df), dtype=bool)
for name, mask in checks.items():
    if name not in ("Total tidak konsisten",):
        drop_mask |= mask.fillna(True).values
clean = df.loc[~drop_mask].copy()
clean["qty"] = clean["qty"].astype(int)
clean["bulan"] = clean["tanggal"].dt.to_period("M").astype(str)

print(validation_log.to_string(index=False))
print(f"\nBaris awal: {len(df)} | baris bersih: {len(clean)} | dibuang: {drop_mask.sum()}")

# %% [markdown]
# ## 3. Deteksi & koreksi anomali simulasi (WhatsApp suspend)
# Periode suspend diambil dari sheet **Rekap Harian** (`Keterangan = WhatsApp suspend`).
# Pada hari-hari itu permintaan tidak tercatat (0), padahal bukan berarti tidak ada permintaan.
# **Koreksi:** permintaan harian setiap kombinasi jenis × size diganti dengan rata-rata harian
# kombinasi tersebut pada 28 hari sebelum suspend.

# %%
rekap["Tanggal"] = pd.to_datetime(rekap["Tanggal"])
suspend_days = pd.DatetimeIndex(rekap.loc[rekap["Keterangan"].str.contains("suspend", case=False, na=False), "Tanggal"])
start_date, end_date = rekap["Tanggal"].min(), rekap["Tanggal"].max()
calendar = pd.date_range(start_date, end_date, freq="D")
print(f"Periode data: {start_date.date()} s/d {end_date.date()} | hari suspend: {len(suspend_days)} "
      f"({suspend_days.min().date()} – {suspend_days.max().date()})")

combos = pd.MultiIndex.from_product([JENIS, SIZES], names=["jenis", "size"])
daily_raw = (clean.groupby(["tanggal", "jenis", "size"])["qty"].sum()
             .unstack(["jenis", "size"]).reindex(index=calendar, columns=combos).fillna(0.0))
daily_raw.index.name = "tanggal"

daily_corr = daily_raw.copy()
win = daily_raw.loc[(daily_raw.index < suspend_days.min()) &
                    (daily_raw.index >= suspend_days.min() - pd.Timedelta(days=LOOKBACK_IMPUTE_DAYS))]
impute_value = win.mean()
daily_corr.loc[suspend_days] = np.tile(impute_value.values, (len(suspend_days), 1))

anomaly_log = pd.DataFrame({
    "tanggal": suspend_days.date,
    "qty_tercatat": daily_raw.loc[suspend_days].sum(axis=1).values,
    "qty_koreksi": daily_corr.loc[suspend_days].sum(axis=1).round(2).values,
    "keterangan": "WhatsApp suspend — diimputasi rata-rata 28 hari sebelumnya",
})
print(f"Total kaos yang diimputasi: {anomaly_log.qty_koreksi.sum():.1f} kaos")
anomaly_log.head()

# %% [markdown]
# ## 4. EDA jenis kaos × size

# %%
heat = clean.pivot_table(index="jenis", columns="size", values="qty", aggfunc="sum").reindex(index=JENIS, columns=SIZES)
monthly = clean.groupby("bulan").agg(transaksi=("id", "count"), qty=("qty", "sum"), omzet=("total", "sum")).reset_index()
monthly_jenis = clean.pivot_table(index="bulan", columns="jenis", values="qty", aggfunc="sum").fillna(0)

fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
sns.heatmap(heat, annot=True, fmt=".0f", cmap="Blues", ax=ax[0])
ax[0].set_title("Total kaos terjual: jenis × size")
monthly_jenis.plot(marker="o", ax=ax[1])
ax[1].set_title("Tren bulanan per jenis (kaos)")
ax[1].set_xlabel("")
plt.tight_layout(); plt.show()

print("Share size (%):")
print((heat.sum() / heat.values.sum() * 100).round(1).to_string())
print("\nShare jenis (%):")
print((heat.sum(axis=1) / heat.values.sum() * 100).round(1).to_string())

# %% [markdown]
# ## 5. Agregasi mingguan (unit perencanaan stok)
# Senin–Minggu. Minggu pertama & terakhir yang tidak lengkap dibuang agar setiap periode setara.

# %%
def to_weekly(daily):
    w = daily.resample("W-SUN", label="left", closed="left").sum()  # label = Senin awal minggu
    w.index = w.index + pd.Timedelta(days=1)
    w.index.name = "minggu"
    return w

days_per_week = pd.Series(1, index=calendar).resample("W-SUN", label="left", closed="left").sum()
days_per_week.index = days_per_week.index + pd.Timedelta(days=1)
full_weeks = days_per_week[days_per_week == 7].index

weekly_raw = to_weekly(daily_raw).loc[full_weeks].rename_axis("minggu")
weekly_corr = to_weekly(daily_corr).loc[full_weeks].rename_axis("minggu")
suspend_weeks = sorted({(d - pd.Timedelta(days=d.dayofweek)).normalize() for d in suspend_days})
suspend_weeks = [w for w in suspend_weeks if w in full_weeks]

print(f"Jumlah minggu penuh: {len(full_weeks)} ({full_weeks.min().date()} – {full_weeks.max().date()})")
print("Minggu terdampak suspend:", [w.date().isoformat() for w in suspend_weeks])

plt.figure(figsize=(14, 4))
plt.plot(weekly_raw.sum(axis=1), label="tanpa koreksi", marker=".")
plt.plot(weekly_corr.sum(axis=1), label="dengan koreksi", marker=".")
plt.axvline(pd.Timestamp(SPLIT_DATE), color="gray", ls="--", label="batas latih / uji")
plt.title("Total kaos per minggu"); plt.legend(); plt.show()

# %% [markdown]
# ## 6. Model: SMA vs WMA
# - **SMA(n)**: rata-rata n minggu terakhir (pembanding)
# - **WMA(n)**: bobot linear 1..n, minggu terbaru berbobot paling besar (kandidat utama)
#
# Forecast satu langkah ke depan (rolling one-step-ahead).

# %%
def wma_weights(n):
    w = np.arange(1, n + 1, dtype=float)
    return w / w.sum()

def forecast_one(history, method, n):
    h = np.asarray(history[-n:], dtype=float)
    if method == "SMA":
        return h.mean()
    return float(np.dot(h, wma_weights(n)))

def rolling_forecast(series, method, n, start_idx):
    """forecast untuk indeks t = start_idx..len-1 menggunakan data s/d t-1"""
    y = series.values
    return np.array([forecast_one(y[:t], method, n) for t in range(start_idx, len(y))])

def mae(a, f):  return float(np.mean(np.abs(a - f)))
def wape(a, f): return float(np.sum(np.abs(a - f)) / np.sum(np.abs(a)) * 100) if np.sum(a) else np.nan

# %% [markdown]
# ## 7. Training — pemilihan panjang periode n (hanya data latih)
# Pemisahan berdasarkan waktu: **latih = Jan–Agu**, **uji = Sep–Okt**.
# Untuk setiap metode, n terbaik dipilih dari MAE gabungan seluruh kombinasi jenis × size pada data latih.

# %%
weeks = weekly_corr.index
test_start = int(np.searchsorted(weeks, pd.Timestamp(SPLIT_DATE)))
start_train_eval = max(WINDOWS)  # semua n dievaluasi pada target yang sama
print(f"Minggu latih: {test_start} | minggu uji: {len(weeks) - test_start}")

def train_select(weekly):
    rows = []
    for method in ["SMA", "WMA"]:
        for n in WINDOWS:
            a_all, f_all = [], []
            for combo in weekly.columns:
                s = weekly[combo].iloc[:test_start]
                f_all.append(rolling_forecast(s, method, n, start_train_eval))
                a_all.append(s.values[start_train_eval:])
            a, f = np.concatenate(a_all), np.concatenate(f_all)
            rows.append({"metode": method, "n": n, "MAE_latih": mae(a, f), "WAPE_latih": wape(a, f)})
    return pd.DataFrame(rows)

train_grid = {"dengan_koreksi": train_select(weekly_corr), "tanpa_koreksi": train_select(weekly_raw)}
best_n = {sc: g.loc[g.groupby("metode")["MAE_latih"].idxmin()].set_index("metode")["n"].to_dict()
          for sc, g in train_grid.items()}
print("n terbaik:", best_n)
train_grid["dengan_koreksi"].pivot(index="n", columns="metode", values="MAE_latih").round(3)

# %% [markdown]
# ## 8. Backtesting pada data uji (Sep–Okt): WMA vs SMA, dengan vs tanpa koreksi
# Metrik:
# - **MAE** — rata-rata besar kesalahan absolut (kaos/minggu/kombinasi)
# - **WAPE** — total kesalahan relatif terhadap total aktual (%)
#
# Untuk skenario *tanpa koreksi* aktual = data tercatat; *dengan koreksi* aktual = data terkoreksi.
# Kolom `*_normal` hanya menghitung minggu tanpa suspend.
# `WAPE_total_mingguan` = WAPE pada total kaos per minggu (semua kombinasi dijumlah).

# %%
pred_rows, metric_rows = [], []
for scenario, weekly in [("dengan_koreksi", weekly_corr), ("tanpa_koreksi", weekly_raw)]:
    for method in ["SMA", "WMA"]:
        n = best_n[scenario][method]
        for combo in weekly.columns:
            s = weekly[combo]
            f = rolling_forecast(s, method, n, test_start)
            for wk, a, fc in zip(weeks[test_start:], s.values[test_start:], f):
                pred_rows.append({"skenario": scenario, "metode": method, "n": n, "jenis": combo[0],
                                  "size": combo[1], "minggu": wk, "aktual": a, "prediksi": fc,
                                  "suspend": wk in suspend_weeks})
backtest = pd.DataFrame(pred_rows)

for (scenario, method), g in backtest.groupby(["skenario", "metode"]):
    gn = g[~g["suspend"]]
    metric_rows.append({"skenario": scenario, "metode": method, "n": int(g["n"].iloc[0]),
                        "MAE": mae(g.aktual, g.prediksi), "WAPE": wape(g.aktual, g.prediksi),
                        "MAE_normal": mae(gn.aktual, gn.prediksi), "WAPE_normal": wape(gn.aktual, gn.prediksi),
                        "WAPE_total_mingguan": wape(*g.groupby("minggu")[["aktual", "prediksi"]].sum().values.T)})
metrics = pd.DataFrame(metric_rows).sort_values(["skenario", "WAPE"])
print(metrics.round(3).to_string(index=False))

# metrik per kombinasi (analisis galat per produk)
per_combo = (backtest.assign(abs_err=(backtest.aktual - backtest.prediksi).abs())
             .groupby(["skenario", "metode", "jenis", "size"])
             .agg(MAE=("abs_err", "mean"), abs_err_total=("abs_err", "sum"), aktual_total=("aktual", "sum"))
             .reset_index())
per_combo["WAPE"] = per_combo.abs_err_total / per_combo.aktual_total.replace(0, np.nan) * 100
per_combo = per_combo.drop(columns="abs_err_total")

# %%
fig, ax = plt.subplots(figsize=(14, 4))
tot = backtest.groupby(["skenario", "metode", "minggu"])[["aktual", "prediksi"]].sum().reset_index()
for sc, ls in [("dengan_koreksi", "-"), ("tanpa_koreksi", ":")]:
    t = tot[tot.skenario == sc]
    ax.plot(t[t.metode == "WMA"].minggu, t[t.metode == "WMA"].aktual, color="black", ls=ls, label=f"aktual ({sc})")
    for m, c in [("WMA", "tab:blue"), ("SMA", "tab:orange")]:
        tm = t[t.metode == m]
        ax.plot(tm.minggu, tm.prediksi, color=c, ls=ls, marker="o", label=f"{m} ({sc})")
ax.set_title("Backtest total kaos per minggu (data uji)"); ax.legend(fontsize=8, ncol=3); plt.show()

# %% [markdown]
# ## 9. Pemilihan metode akhir
# Kriteria: WAPE terendah pada data uji skenario **dengan koreksi** (data yang mencerminkan permintaan sebenarnya).
# Jika WAPE berbeda < 0.5 poin, WMA diutamakan (lebih responsif terhadap tren terbaru).

# %%
mc = metrics[metrics.skenario == "dengan_koreksi"].set_index("metode")
diff = mc.loc["SMA", "WAPE"] - mc.loc["WMA", "WAPE"]
chosen = "WMA" if diff > -0.5 else "SMA"
chosen_n = int(best_n["dengan_koreksi"][chosen])
print(f"WAPE WMA = {mc.loc['WMA','WAPE']:.2f}% | WAPE SMA = {mc.loc['SMA','WAPE']:.2f}%")
print(f"==> Metode terpilih: {chosen}({chosen_n})")

# %% [markdown]
# ## 10. Forecast & dasar rekomendasi stok
# - Forecast permintaan per minggu untuk 4 minggu ke depan (metode terpilih, data terkoreksi, seluruh histori)
# - **sigma** = simpangan baku galat backtest per kombinasi → dipakai untuk safety stock di dashboard:
#   `safety stock = z × sigma × √lead time`, `kebutuhan = forecast × horizon + safety stock`
# - Forecast tanpa koreksi juga disimpan untuk menunjukkan risiko *under-stock* jika anomali tidak dikoreksi.

# %%
next_weeks = pd.date_range(weeks[-1] + pd.Timedelta(days=7), periods=HORIZON_WEEKS, freq="7D")
bt_sel = backtest[(backtest.skenario == "dengan_koreksi") & (backtest.metode == chosen)]
sigma = bt_sel.assign(err=bt_sel.aktual - bt_sel.prediksi).groupby(["jenis", "size"])["err"].std(ddof=1)

fc_rows = []
for combo in weekly_corr.columns:
    f_corr = forecast_one(weekly_corr[combo].values, chosen, chosen_n)
    f_raw = forecast_one(weekly_raw[combo].values, chosen, best_n["tanpa_koreksi"][chosen])
    for wk in next_weeks:  # SMA/WMA menghasilkan forecast datar untuk h langkah ke depan
        fc_rows.append({"jenis": combo[0], "size": combo[1], "minggu": wk,
                        "forecast": f_corr, "forecast_tanpa_koreksi": f_raw,
                        "sigma": float(sigma.get(combo, 0.0)),
                        "rata2_mingguan_hist": float(weekly_corr[combo].mean())})
forecast = pd.DataFrame(fc_rows)
f1 = forecast[forecast.minggu == next_weeks[0]]
print(f"Forecast minggu {next_weeks[0].date()}: {f1.forecast.sum():.1f} kaos (dengan koreksi) vs "
      f"{f1.forecast_tanpa_koreksi.sum():.1f} kaos (tanpa koreksi)")
f1.pivot(index="jenis", columns="size", values="forecast").reindex(index=JENIS, columns=SIZES).round(1)

# %% [markdown]
# ## 11. Simpan artefak untuk dashboard

# %%
def save(df_, name):
    df_.to_csv(os.path.join(OUT_DIR, name), index=False)

save(clean, "clean_sales.csv")
save(validation_log, "validation_log.csv")
save(anomaly_log, "anomaly_log.csv")
save(weekly_raw.melt(ignore_index=False, value_name="qty").reset_index(), "weekly_raw.csv")
save(weekly_corr.melt(ignore_index=False, value_name="qty").reset_index(), "weekly_corrected.csv")
save(pd.concat({k: v for k, v in train_grid.items()}, names=["skenario"]).reset_index(level=0), "train_grid.csv")
save(backtest, "backtest_predictions.csv")
save(metrics, "metrics.csv")
save(per_combo, "metrics_per_combo.csv")
save(forecast, "forecast.csv")

model = {
    "dibuat": datetime.now().isoformat(timespec="seconds"),
    "sumber_data": SHEET_ID,
    "periode_data": [str(start_date.date()), str(end_date.date())],
    "minggu_penuh": [str(weeks[0].date()), str(weeks[-1].date())],
    "split_date": SPLIT_DATE,
    "jumlah_minggu_latih": int(test_start),
    "jumlah_minggu_uji": int(len(weeks) - test_start),
    "suspend": [str(suspend_days.min().date()), str(suspend_days.max().date())],
    "suspend_weeks": [str(w.date()) for w in suspend_weeks],
    "kandidat_n": WINDOWS,
    "best_n": best_n,
    "metode_terpilih": chosen,
    "n_terpilih": chosen_n,
    "bobot_wma": wma_weights(chosen_n).round(4).tolist() if chosen == "WMA" else None,
    "horizon_minggu": HORIZON_WEEKS,
    "jenis": JENIS, "size": SIZES,
    "harga_dasar": HARGA_DASAR, "xxl_surcharge": XXL_SURCHARGE,
    "baris_awal": int(len(df)), "baris_bersih": int(len(clean)),
}
with open(os.path.join(OUT_DIR, "model.json"), "w") as fp:
    json.dump(model, fp, indent=2, default=str)

shutil.make_archive("artifacts", "zip", OUT_DIR)
print("Artefak tersimpan:", sorted(os.listdir(OUT_DIR)))

try:  # unduh otomatis jika di Google Colab
    from google.colab import files
    files.download("artifacts.zip")
except ImportError:
    pass
