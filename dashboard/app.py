"""
Dashboard DSS Prediksi Kebutuhan Stok Kaos Custom
Membaca artefak hasil training (folder artifacts/ dari notebook Colab).

Jalankan:  streamlit run dashboard/app.py
"""
import io
import json
import math
import os
import zipfile
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="DSS Stok Kaos Custom", page_icon="👕", layout="wide")

DEFAULT_DIR = Path(os.environ.get("DSS_ARTIFACTS", Path(__file__).resolve().parent.parent / "artifacts"))
SCEN_LABEL = {"dengan_koreksi": "Dengan koreksi", "tanpa_koreksi": "Tanpa koreksi"}
COLOR = {"WMA": "#2563eb", "SMA": "#f59e0b", "aktual": "#111827"}
FILES = ["model.json", "clean_sales.csv", "validation_log.csv", "anomaly_log.csv", "weekly_raw.csv",
         "weekly_corrected.csv", "train_grid.csv", "backtest_predictions.csv", "metrics.csv",
         "metrics_per_combo.csv", "forecast.csv"]


def rupiah(x):
    return "Rp " + f"{x:,.0f}".replace(",", ".")


# ---------------------------------------------------------------- data loading
@st.cache_data(show_spinner=False)
def load_from_bytes(blobs: dict):
    model = json.loads(blobs["model.json"])
    dfs = {k[:-4]: pd.read_csv(io.BytesIO(v)) for k, v in blobs.items() if k.endswith(".csv")}
    for k in ["weekly_raw", "weekly_corrected", "backtest_predictions", "forecast"]:
        dfs[k]["minggu"] = pd.to_datetime(dfs[k]["minggu"])
    dfs["clean_sales"]["tanggal"] = pd.to_datetime(dfs["clean_sales"]["tanggal"])
    return model, dfs


def read_dir(path: Path):
    return {f: (path / f).read_bytes() for f in FILES}


def read_zip(file):
    with zipfile.ZipFile(file) as z:
        names = {Path(n).name: n for n in z.namelist()}
        missing = [f for f in FILES if f not in names]
        if missing:
            raise ValueError("File tidak ada di zip: " + ", ".join(missing))
        return {f: z.read(names[f]) for f in FILES}


st.sidebar.title("👕 DSS Stok Kaos")
uploaded = st.sidebar.file_uploader("Artefak training (artifacts.zip)", type="zip",
                                    help="Hasil notebook Colab. Kosongkan untuk memakai folder artifacts/ lokal.")
try:
    blobs = read_zip(uploaded) if uploaded else read_dir(DEFAULT_DIR)
except Exception as e:  # noqa: BLE001
    st.error(f"Artefak belum tersedia ({e}). Jalankan notebook training lalu unggah `artifacts.zip` "
             f"atau ekstrak ke `{DEFAULT_DIR}`.")
    st.stop()

M, D = load_from_bytes(blobs)
JENIS, SIZES = M["jenis"], M["size"]
sales = D["clean_sales"]
method, n_sel = M["metode_terpilih"], M["n_terpilih"]
metrics = D["metrics"]
best_row = metrics[(metrics.skenario == "dengan_koreksi") & (metrics.metode == method)].iloc[0]

st.sidebar.caption(f"Model: **{method}({n_sel})** • dilatih {M['dibuat'].replace('T', ' ')}")
st.sidebar.caption(f"Data: {M['periode_data'][0]} s/d {M['periode_data'][1]}")
# "Data & Validasi" disembunyikan dari menu; kodenya tetap ada di bawah
PAGES = ["Ringkasan", "Analitik", "Evaluasi Model", "Prediksi & Rekomendasi Stok"]
_q = st.query_params.get("page", "").lower()  # link langsung, mis. ?page=prediksi
_idx = next((i for i, p in enumerate(PAGES) if _q and p.lower().startswith(_q)), 0)
page = st.sidebar.radio("Halaman", PAGES, index=_idx)


def suspend_band(fig):
    fig.add_vrect(x0=M["suspend"][0], x1=M["suspend"][1], fillcolor="red", opacity=0.08, line_width=0,
                  annotation_text="WA suspend", annotation_position="top left")
    return fig


# ---------------------------------------------------------------- Ringkasan
if page == "Ringkasan":
    st.title("Ringkasan Penjualan & Model")
    st.caption("Sistem Pendukung Keputusan — Prediksi Kebutuhan Stok Kaos Custom")

    c = st.columns(5)
    c[0].metric("Total transaksi", f"{len(sales):,}".replace(",", "."))
    c[1].metric("Total kaos", f"{sales.qty.sum():,}".replace(",", "."))
    c[2].metric("Total omzet", f"Rp {sales.total.sum() / 1e6:,.1f} jt".replace(".", ","),
                help=rupiah(sales.total.sum()))
    c[3].metric("Metode terpilih", f"{method}({n_sel})")
    c[4].metric("WAPE uji (total/minggu)", f"{best_row.WAPE_total_mingguan:.1f}%")

    wr = D["weekly_raw"].groupby("minggu").qty.sum().rename("Tanpa koreksi")
    wc = D["weekly_corrected"].groupby("minggu").qty.sum().rename("Dengan koreksi")
    w = pd.concat([wr, wc], axis=1).reset_index().melt("minggu", var_name="seri", value_name="kaos")
    fig = px.line(w, x="minggu", y="kaos", color="seri", markers=True,
                  color_discrete_map={"Tanpa koreksi": "#9ca3af", "Dengan koreksi": "#2563eb"},
                  title="Total kaos terjual per minggu")
    fig.add_vline(x=pd.Timestamp(M["split_date"]), line_dash="dash", line_color="gray")
    fig.add_annotation(x=pd.Timestamp(M["split_date"]), y=w.kaos.max(), text="data uji →", showarrow=False,
                       xanchor="left")
    st.plotly_chart(suspend_band(fig), use_container_width=True)

    f1 = D["forecast"][D["forecast"].minggu == D["forecast"].minggu.min()]
    a, b = f1.forecast.sum(), f1.forecast_tanpa_koreksi.sum()
    st.info(f"**Forecast minggu {f1.minggu.min():%d %b %Y}: {a:.0f} kaos.** Tanpa koreksi anomali WhatsApp suspend, "
            f"model hanya memprediksi {b:.0f} kaos ({(b - a) / a * 100:+.0f}%) — berisiko kekurangan stok.")

    col1, col2 = st.columns(2)
    m = sales.groupby("bulan").agg(transaksi=("id", "count"), kaos=("qty", "sum"), omzet=("total", "sum")).reset_index()
    col1.plotly_chart(px.bar(m, x="bulan", y="omzet", title="Omzet per bulan (Rp)", text_auto=".3s"),
                      use_container_width=True)
    col2.plotly_chart(px.bar(m, x="bulan", y="transaksi", title="Transaksi per bulan", text_auto=True),
                      use_container_width=True)
    st.caption("Oktober hanya sampai 27 Okt dan mencakup 14 hari WhatsApp suspend (10–23 Okt).")

# ---------------------------------------------------------------- Analitik
elif page == "Analitik":
    st.title("Analitik Penjualan (EDA jenis × size)")
    f = st.columns(3)
    sel_j = f[0].multiselect("Jenis kaos", JENIS, default=JENIS)
    sel_c = f[1].multiselect("Channel", sorted(sales.channel.unique()), default=sorted(sales.channel.unique()))
    sel_p = f[2].multiselect("Paket", sorted(sales.paket.unique()), default=sorted(sales.paket.unique()))
    s = sales[sales.jenis.isin(sel_j) & sales.channel.isin(sel_c) & sales.paket.isin(sel_p)]
    if s.empty:
        st.warning("Tidak ada data untuk filter ini.")
        st.stop()

    col1, col2 = st.columns([1.1, 1])
    heat = s.pivot_table(index="jenis", columns="size", values="qty", aggfunc="sum").reindex(
        index=[j for j in JENIS if j in sel_j], columns=SIZES).fillna(0)
    col1.plotly_chart(px.imshow(heat, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                                title="Heatmap kaos terjual: jenis × size"), use_container_width=True)
    share = s.groupby("size").qty.sum().reindex(SIZES).reset_index()
    col2.plotly_chart(px.bar(share, x="size", y="qty", text_auto=True, title="Kaos terjual per size"),
                      use_container_width=True)

    mj = s.groupby(["bulan", "jenis"]).qty.sum().reset_index()
    st.plotly_chart(px.line(mj, x="bulan", y="qty", color="jenis", markers=True,
                            title="Tren bulanan per jenis kaos"), use_container_width=True)

    col1, col2 = st.columns(2)
    ch = s.groupby("channel").agg(transaksi=("id", "count"), omzet=("total", "sum")).reset_index()
    col1.plotly_chart(px.pie(ch, names="channel", values="transaksi", hole=0.45, title="Transaksi per channel"),
                      use_container_width=True)
    dow = s.assign(hari=s.tanggal.dt.dayofweek).groupby("hari").qty.sum().reindex(range(7), fill_value=0)
    dow.index = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]
    col2.plotly_chart(px.bar(dow.reset_index(), x="index", y="qty", text_auto=True, title="Kaos terjual per hari",
                             labels={"index": "hari"}), use_container_width=True)

    with st.expander("Interpretasi otomatis"):
        top = heat.stack().sort_values(ascending=False)
        tot = heat.values.sum()
        st.markdown(
            f"- Kombinasi terlaris: **{top.index[0][0]} {top.index[0][1]}** ({top.iloc[0]:.0f} kaos), "
            f"lalu {top.index[1][0]} {top.index[1][1]} dan {top.index[2][0]} {top.index[2][1]}.\n"
            f"- Size M + L menyumbang **{heat[['M', 'L']].values.sum() / tot * 100:.0f}%** penjualan; "
            f"XXL hanya {heat['XXL'].sum() / tot * 100:.0f}%.\n"
            f"- Kombinasi paling sepi: {top.index[-1][0]} {top.index[-1][1]} ({top.iloc[-1]:.0f} kaos) — stok minimal.")

# ---------------------------------------------------------------- Evaluasi Model
elif page == "Evaluasi Model":
    st.title("Evaluasi Algoritma: WMA vs SMA")
    st.caption(f"Pemisahan berdasarkan waktu: latih {M['jumlah_minggu_latih']} minggu (Jan–Agu), "
               f"uji {M['jumlah_minggu_uji']} minggu (mulai {M['split_date']}). Forecast rolling satu minggu ke depan "
               f"per kombinasi jenis × size.")

    tbl = metrics.assign(skenario=metrics.skenario.map(SCEN_LABEL)).rename(columns={
        "MAE_normal": "MAE (minggu normal)", "WAPE_normal": "WAPE % (minggu normal)",
        "WAPE": "WAPE %", "WAPE_total_mingguan": "WAPE % total/minggu"})
    st.dataframe(tbl.style.format(precision=2).highlight_min(subset=["MAE", "WAPE %"],
                                                                       props="background-color:#2563eb;color:white"),
                 use_container_width=True, hide_index=True)
    st.success(f"**Keputusan metode: {method}({n_sel})** — WAPE terendah pada data uji dengan koreksi anomali. "
               f"Bobot WMA linear 1..{n_sel}: minggu terbaru berbobot "
               f"{(M['bobot_wma'] or [0])[-1] * 100:.1f}%." if M.get("bobot_wma") else
               f"**Keputusan metode: {method}({n_sel})**")

    col1, col2 = st.columns(2)
    mm = metrics.assign(skenario=metrics.skenario.map(SCEN_LABEL))
    col1.plotly_chart(px.bar(mm, x="skenario", y="MAE", color="metode", barmode="group", text_auto=".2f",
                             color_discrete_map=COLOR, title="MAE (kaos/minggu/kombinasi)"), use_container_width=True)
    col2.plotly_chart(px.bar(mm, x="skenario", y="WAPE", color="metode", barmode="group", text_auto=".1f",
                             color_discrete_map=COLOR, title="WAPE (%)"), use_container_width=True)

    g = D["train_grid"]
    g = g[g.skenario == "dengan_koreksi"]
    st.plotly_chart(px.line(g, x="n", y="MAE_latih", color="metode", markers=True, color_discrete_map=COLOR,
                            title="Training: MAE data latih vs panjang periode n (dengan koreksi)"),
                    use_container_width=True)

    st.subheader("Aktual vs prediksi (data uji)")
    f = st.columns(3)
    sc = f[0].selectbox("Skenario", list(SCEN_LABEL), format_func=SCEN_LABEL.get)
    sj = f[1].selectbox("Jenis", ["(semua)"] + JENIS)
    ss = f[2].selectbox("Size", ["(semua)"] + SIZES)
    bt = D["backtest_predictions"]
    bt = bt[bt.skenario == sc]
    if sj != "(semua)":
        bt = bt[bt.jenis == sj]
    if ss != "(semua)":
        bt = bt[bt["size"] == ss]
    agg = bt.groupby(["metode", "minggu"])[["aktual", "prediksi"]].sum().reset_index()
    fig = go.Figure()
    act = agg[agg.metode == method]
    fig.add_scatter(x=act.minggu, y=act.aktual, name="Aktual", line=dict(color=COLOR["aktual"], width=3))
    for mth in ["WMA", "SMA"]:
        a = agg[agg.metode == mth]
        fig.add_scatter(x=a.minggu, y=a.prediksi, name=mth, mode="lines+markers", line=dict(color=COLOR[mth]))
    fig.update_layout(yaxis_title="kaos / minggu", height=380)
    st.plotly_chart(suspend_band(fig), use_container_width=True)

    st.subheader("Analisis galat per produk")
    pc = D["metrics_per_combo"]
    pc = pc[(pc.skenario == "dengan_koreksi") & (pc.metode == method)]
    hm = pc.pivot(index="jenis", columns="size", values="MAE").reindex(index=JENIS, columns=SIZES)
    st.plotly_chart(px.imshow(hm, text_auto=".2f", color_continuous_scale="Reds", aspect="auto",
                              title=f"MAE {method} per jenis × size (kaos/minggu)"), use_container_width=True)
    st.caption("Volume per kombinasi kecil (rata-rata ±4 kaos/minggu) sehingga WAPE per kombinasi tinggi; "
               "pada level total mingguan WAPE jauh lebih rendah. Safety stock di halaman prediksi menutup galat ini.")

# ---------------------------------------------------------------- Prediksi & Rekomendasi
elif page == "Prediksi & Rekomendasi Stok":
    st.title("Prediksi Kebutuhan & Rekomendasi Stok")
    fc = D["forecast"]
    start = fc.minggu.min()

    with st.sidebar:
        st.subheader("Parameter keputusan")
        horizon = st.slider("Horizon perencanaan (minggu)", 1, int(M["horizon_minggu"]), 2)
        lead = st.slider("Lead time produksi (minggu)", 0, 4, 1)
        service = st.slider("Service level", 0.80, 0.99, 0.95, 0.01, format="%.2f")
        use_corr = st.toggle("Pakai forecast dengan koreksi anomali", value=True)

    z = NormalDist().inv_cdf(service)
    base = fc[fc.minggu == start].set_index(["jenis", "size"])
    f_week = base["forecast"] if use_corr else base["forecast_tanpa_koreksi"]

    st.markdown(f"Periode: **{start:%d %b %Y} – {start + pd.Timedelta(weeks=horizon) - pd.Timedelta(days=1):%d %b %Y}** "
                f"• metode **{method}({n_sel})** • z = {z:.2f}")

    st.subheader("1. Input stok saat ini")
    # basis editor dibuat ulang hanya saat editor baru muncul, agar input tidak hilang saat rerun
    saved = st.session_state.get("stok_saved", pd.DataFrame(0, index=JENIS, columns=SIZES))
    if "stok_editor" not in st.session_state:
        st.session_state["stok_base"] = saved.copy()
    stok = st.data_editor(st.session_state["stok_base"], use_container_width=True, key="stok_editor",
                          column_config={s: st.column_config.NumberColumn(s, min_value=0, step=1) for s in SIZES})
    st.session_state["stok_saved"] = stok.fillna(0)
    stok = st.session_state["stok_saved"]

    rows = []
    for (j, s), fw in f_week.items():
        sigma = base.loc[(j, s), "sigma"]
        ss_ = z * sigma * math.sqrt(max(lead, 0) + horizon)
        demand = fw * horizon
        need = demand + ss_
        rop = fw * lead + ss_
        cur = float(stok.loc[j, s])
        order = max(0, math.ceil(need - cur))
        if cur < rop:
            status = "Segera produksi"
        elif cur < need:
            status = "Perlu ditambah"
        else:
            status = "Aman"
        cover = cur / fw if fw > 0 else np.inf
        rows.append({"jenis": j, "size": s, "forecast/minggu": fw, "permintaan horizon": demand,
                     "safety stock": ss_, "kebutuhan": need, "titik pesan ulang": rop, "stok saat ini": cur,
                     "cakupan (minggu)": cover, "rekomendasi produksi": order, "status": status})
    rec = pd.DataFrame(rows)
    rank = {"Segera produksi": 0, "Perlu ditambah": 1, "Aman": 2}
    rec = rec.sort_values(["status", "rekomendasi produksi"], key=lambda c: c.map(rank) if c.name == "status" else -c)

    st.subheader("2. Rekomendasi")
    c = st.columns(4)
    c[0].metric("Forecast total / minggu", f"{f_week.sum():.0f} kaos")
    c[1].metric(f"Kebutuhan {horizon} minggu (+safety)", f"{rec.kebutuhan.sum():.0f} kaos")
    c[2].metric("Total rekomendasi produksi", f"{rec['rekomendasi produksi'].sum():.0f} kaos")
    c[3].metric("Kombinasi 'Segera produksi'", int((rec.status == "Segera produksi").sum()))

    def color_status(v):
        return {"Segera produksi": "background-color:#b91c1c;color:white",
                "Perlu ditambah": "background-color:#b45309;color:white",
                "Aman": "background-color:#15803d;color:white"}.get(v, "")

    rec = rec[["jenis", "size", "status", "rekomendasi produksi"] +
              [c for c in rec.columns if c not in ("jenis", "size", "status", "rekomendasi produksi")]]

    st.dataframe(rec.style.format({"forecast/minggu": "{:.1f}", "permintaan horizon": "{:.1f}",
                                   "safety stock": "{:.1f}", "kebutuhan": "{:.1f}", "titik pesan ulang": "{:.1f}",
                                   "stok saat ini": "{:.0f}", "cakupan (minggu)": "{:.1f}"})
                 .map(color_status, subset=["status"]),
                 use_container_width=True, hide_index=True, height=420)
    st.download_button("⬇️ Unduh rekomendasi (CSV)", rec.to_csv(index=False).encode(),
                       f"rekomendasi_stok_{start:%Y%m%d}.csv", "text/csv")

    col1, col2 = st.columns(2)
    hm = rec.pivot(index="jenis", columns="size", values="rekomendasi produksi").reindex(index=JENIS, columns=SIZES)
    col1.plotly_chart(px.imshow(hm, text_auto=True, color_continuous_scale="Oranges", aspect="auto",
                                title="Rekomendasi produksi (kaos)"), use_container_width=True)
    cmp_ = base.groupby(level="jenis")[["forecast", "forecast_tanpa_koreksi"]].sum().reindex(JENIS).reset_index()
    cmp_ = cmp_.melt("jenis", var_name="seri", value_name="kaos/minggu")
    cmp_["seri"] = cmp_.seri.map({"forecast": "Dengan koreksi", "forecast_tanpa_koreksi": "Tanpa koreksi"})
    col2.plotly_chart(px.bar(cmp_, x="jenis", y="kaos/minggu", color="seri", barmode="group", text_auto=".1f",
                             color_discrete_map={"Dengan koreksi": "#2563eb", "Tanpa koreksi": "#9ca3af"},
                             title="Forecast per jenis: dampak koreksi anomali"), use_container_width=True)

    with st.expander("Kriteria keputusan stok"):
        st.markdown(f"""
- **Forecast/minggu** = {method}({n_sel}) atas permintaan mingguan terkoreksi.
- **Safety stock** = z × σ × √(lead time + horizon), σ = simpangan baku galat backtest per kombinasi,
  z dari service level ({service:.0%} → {z:.2f}).
- **Kebutuhan** = forecast × horizon + safety stock.
- **Titik pesan ulang (ROP)** = forecast × lead time + safety stock.
- **Status**: *Segera produksi* jika stok < ROP; *Perlu ditambah* jika ROP ≤ stok < kebutuhan; *Aman* jika stok ≥ kebutuhan.
- **Rekomendasi produksi** = max(0, ⌈kebutuhan − stok saat ini⌉).
""")

# ---------------------------------------------------------------- Data & Validasi
else:
    st.title("Data & Validasi")
    c = st.columns(3)
    c[0].metric("Baris awal", M["baris_awal"])
    c[1].metric("Baris bersih", M["baris_bersih"])
    c[2].metric("Hari diimputasi (suspend)", len(D["anomaly_log"]))
    st.subheader("Log validasi data")
    st.dataframe(D["validation_log"], use_container_width=True, hide_index=True)
    st.subheader("Log koreksi anomali (WhatsApp suspend)")
    st.dataframe(D["anomaly_log"], use_container_width=True, hide_index=True)
    st.subheader("Dataset bersih")
    st.dataframe(sales, use_container_width=True, hide_index=True, height=360)
    st.download_button("⬇️ Unduh dataset bersih (CSV)", sales.to_csv(index=False).encode(), "clean_sales.csv",
                       "text/csv")
