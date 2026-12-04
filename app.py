"""
Dashboard Streamlit: Analisis Kemiskinan Kabupaten/Kota di Indonesia
Metode : Regresi Linear Berganda (OLS)
Jalankan: streamlit run app.py
Data    : Data_Kemiskinan.csv (13 kolom: Provinsi, Kab/Kota, Y, X1..X10), taruh di folder yang sama.
"""
import os
import warnings
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st
from scipy import stats
from scipy.special import inv_boxcox
from statsmodels.stats.diagnostic import (het_breuschpagan, het_white, lilliefors,
                                          acorr_breusch_godfrey, linear_reset)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------- konfigurasi
DEFAULT_FILE = "Data_Kemiskinan.csv"
TARGET = "Y"
VAR_X = [f"X{i}" for i in range(1, 11)]
ALPHA = 0.05

# Batas slider simulasi (batas bawah 0). Variabel yang tidak tercantum dihitung otomatis dari data.
BATAS_SIM = {
    "X1": (0.0, 20.0),    # Rata-rata lama sekolah (tahun)
    "X3": (0.0, 100.0),   # IPM
    "X4": (0.0, 100.0),   # Umur harapan hidup (tahun)
    "X5": (0.0, 100.0),   # Akses sanitasi layak (%)
    "X6": (0.0, 100.0),   # Akses air minum layak (%)
    "X7": (0.0, 30.0),    # Tingkat pengangguran terbuka (%)
    "X8": (0.0, 100.0),   # TPAK (%)
}


def batas_slider(x, seri):
    dmin, dmax = float(seri.min()), float(seri.max())
    if x in BATAS_SIM:
        mn, mx = BATAS_SIM[x]
    else:
        # tanpa batas alami: 0 sampai 1,5x nilai maksimum data, dibulatkan ke atas
        target = max(dmax * 1.5, 1.0)
        mag = 10 ** int(np.floor(np.log10(target)))
        mn, mx = 0.0, float(np.ceil(target / mag) * mag)
    return min(mn, dmin), max(mx, dmax)   # pengaman jika data di luar batas

NAMA = {
    "Y": "Persentase Penduduk Miskin (P0)",
    "X1": "Rata-rata Lama Sekolah",
    "X2": "Pengeluaran per Kapita Disesuaikan",
    "X3": "Indeks Pembangunan Manusia",
    "X4": "Umur Harapan Hidup",
    "X5": "Akses Sanitasi Layak",
    "X6": "Akses Air Minum Layak",
    "X7": "Tingkat Pengangguran Terbuka",
    "X8": "Tingkat Partisipasi Angkatan Kerja",
    "X9": "PDRB ADHK",
    "X10": "Jumlah Penduduk",
}
LABEL = {k: f"{k} · {v}" for k, v in NAMA.items()}          # label panjang untuk tampilan
KODE = {v: k for k, v in LABEL.items()}                       # label -> kode

# Palet: 1 warna utama (indigo), 1 turunan lembut, 1 aksen (oranye) untuk hal yang perlu disorot
BIRU, TEAL, KUNING, ORANYE = "#4F46E5", "#A5B4FC", "#FDBA74", "#F97316"
TEKS, GARIS = "#1E1B4B", "#CBD5E1"

LOGO_STAT = "logo_statistika.png"   # dibuat oleh sel logo di notebook
LOGO_ITK = "logo_itk.png"           # opsional: dipakai otomatis jika file-nya ada

st.set_page_config(page_title="Analisis Regresi Kemiskinan Kab/Kota",
                   page_icon=LOGO_STAT if os.path.exists(LOGO_STAT) else "📊", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3,
.stApp button, .stApp input, [data-testid="stMetricLabel"], [data-testid="stMetricValue"],
[data-testid="stMetricDelta"] { font-family: 'Plus Jakarta Sans', system-ui, sans-serif; }
.block-container { padding-top: 2.2rem; max-width: 1240px; }
.stApp h1 { font-weight: 800; letter-spacing: -0.025em; font-size: 2.1rem; color: #1E1B4B; }
.stApp h2, .stApp h3 { font-weight: 700; letter-spacing: -0.015em; color: #1E1B4B; }
footer { visibility: hidden; }
[data-testid="stSidebar"] { background: #F7F7FC; }

/* kartu KPI */
[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 14px;
    padding: 14px 18px; box-shadow: 0 1px 2px rgba(30,27,75,.06); }
[data-testid="stMetricLabel"] { color: #6B7280; }
[data-testid="stMetricValue"] { font-size: 1.7rem; font-weight: 700; color: #1E1B4B; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
    white-space: normal !important; overflow: visible !important;
    text-overflow: clip !important; word-break: break-word; }

/* menu navigasi berbentuk pil */
div[role="radiogroup"] { gap: .5rem; flex-wrap: wrap; }
div[role="radiogroup"] > label { background: #FFFFFF; border: 1px solid #D1D5DB; border-radius: 999px;
    padding: .35rem 1rem; margin: 0; cursor: pointer; }
div[role="radiogroup"] > label > div:first-child { display: none; }
div[role="radiogroup"] > label:has(input:checked) { background: #4F46E5; border-color: #4F46E5; }
div[role="radiogroup"] > label:has(input:checked) p { color: #FFFFFF; }

/* kotak kesimpulan singkat */
.insight { background: #EEF2FF; border-left: 4px solid #4F46E5; border-radius: 10px;
    padding: .8rem 1rem; margin: .4rem 0 1.1rem; color: #1E1B4B; line-height: 1.55; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data & model
def _angka_koma(x):
    """'1.234,56' -> 1234.56 (desimal koma, titik ribuan)."""
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    if x in ("", "-"):
        return np.nan
    return pd.to_numeric(x.replace(".", "").replace(",", "."), errors="coerce")


def _angka_ribuan(x):
    """'1.234.567' -> 1234567 (titik = pemisah ribuan)."""
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    if x in ("", "-"):
        return np.nan
    return pd.to_numeric(x.replace(".", ""), errors="coerce")


def _baca_csv(path):
    for enc in ("utf-8-sig", "latin-1"):
        try:
            with open(path, encoding=enc) as f:
                header = f.readline()
            sep = ";" if header.count(";") > header.count(",") else ","
            return pd.read_csv(path, dtype=str, sep=sep, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Encoding file tidak dikenali.")


@st.cache_data(show_spinner="Membaca dan membersihkan data...")
def muat_data(path, _mtime):
    raw = _baca_csv(path)
    if raw.shape[1] < 13:
        raise ValueError(f"File harus punya 13 kolom (Provinsi, Kab/Kota, Y, X1-X10), tetapi hanya {raw.shape[1]}.")
    df = raw.iloc[:, :13].copy()
    df.columns = ["Provinsi", "Kab_Kota", "Y"] + VAR_X
    df["Provinsi"] = df["Provinsi"].astype(str).str.strip()
    df["Kab_Kota"] = df["Kab_Kota"].astype(str).str.strip()

    for k in ["Y", "X1", "X3", "X4", "X5", "X6", "X7", "X8", "X9"]:
        df[k] = df[k].apply(_angka_koma)
    for k in ["X2", "X10"]:
        df[k] = df[k].apply(_angka_ribuan)

    lengkap = df[["Y"] + VAR_X].notna().all(axis=1)
    info = {
        "baris": len(df),
        "lengkap": int(lengkap.sum()),
        "duplikat": int(df.duplicated(subset=["Provinsi", "Kab_Kota"]).sum()),
        "missing": df[["Y"] + VAR_X].isna().sum(),
        "missing_prov": df.groupby("Provinsi")[["Y"] + VAR_X].apply(lambda g: g.isna().sum()),
    }
    return df, info


@st.cache_resource(show_spinner="Mengestimasi model regresi...")
def fit_model(data):
    X = sm.add_constant(data[VAR_X])
    y = data["Y"]
    ols = sm.OLS(y, X)
    return ols.fit(), ols.fit(cov_type="HC3")


def hitung_vif(data):
    Xc = sm.add_constant(data[VAR_X]).values
    return pd.Series([variance_inflation_factor(Xc, i + 1) for i in range(len(VAR_X))], index=VAR_X)


def metrik_model(res):
    """Ringkasan kecocokan model dan hasil uji asumsi utama untuk satu hasil OLS."""
    resid, exog = res.resid, res.model.exog
    out = {"n": int(res.nobs), "r2": res.rsquared, "adj": res.rsquared_adj, "aic": res.aic, "bic": res.bic,
           "sh_p": stats.shapiro(resid)[1], "bp_p": het_breuschpagan(resid, exog)[1],
           "dw": durbin_watson(resid), "k": exog.shape[1] - 1}
    out["vif"] = (max(variance_inflation_factor(exog, i) for i in range(1, exog.shape[1]))
                  if exog.shape[1] > 2 else 1.0)
    try:
        out["reset_p"] = float(np.squeeze(linear_reset(res, power=2, use_f=True).pvalue))
    except Exception:
        out["reset_p"] = np.nan
    return out


def lulus_asumsi(mt):
    hasil_ = {"Normalitas (Shapiro-Wilk)": mt["sh_p"] > ALPHA,
              "Homoskedastisitas (Breusch-Pagan)": mt["bp_p"] > ALPHA,
              "Autokorelasi (Durbin-Watson)": 1.5 <= mt["dw"] <= 2.5,
              "Multikolinearitas (VIF < 10)": mt["vif"] < 10}
    if pd.notna(mt["reset_p"]):
        hasil_["Linearitas (Ramsey RESET)"] = mt["reset_p"] > ALPHA
    return hasil_


def seleksi_backward(y, X, alpha=0.05):
    """Mengeluarkan variabel dengan p-value terbesar satu per satu sampai semuanya signifikan."""
    var, langkah = list(X.columns), []
    while len(var) > 1:
        res = sm.OLS(y, sm.add_constant(X[var])).fit()
        p = res.pvalues.drop("const")
        keluar = p.idxmax() if p.max() > alpha else None
        langkah.append({"Langkah": len(langkah) + 1, "Jumlah variabel": len(var), "Adj R²": res.rsquared_adj,
                        "AIC": res.aic, "P-value terbesar": p.max(),
                        "Dikeluarkan": LABEL[keluar] if keluar else "Tidak ada, semua signifikan"})
        if keluar is None:
            break
        var.remove(keluar)
    return var, pd.DataFrame(langkah)


def seleksi_stepwise_aic(y, X):
    """Stepwise dua arah: tambah atau keluarkan variabel yang paling menurunkan AIC."""
    def aic_dari(v):
        return sm.OLS(y, sm.add_constant(X[v])).fit().aic if v else sm.OLS(y, np.ones(len(y))).fit().aic
    var, sisa, langkah = [], list(X.columns), []
    aic_kini = aic_dari(var)
    while True:
        kandidat = [("Tambah", v, aic_dari(var + [v])) for v in sisa]
        if len(var) > 1:
            kandidat += [("Keluarkan", v, aic_dari([w for w in var if w != v])) for v in var]
        if not kandidat:
            break
        aksi, v, a = min(kandidat, key=lambda t: t[2])
        if a >= aic_kini - 1e-9:
            break
        if aksi == "Tambah":
            var.append(v)
            sisa.remove(v)
        else:
            var.remove(v)
            sisa.append(v)
        aic_kini = a
        adj = sm.OLS(y, sm.add_constant(X[var])).fit().rsquared_adj
        langkah.append({"Langkah": len(langkah) + 1, "Aksi": aksi, "Variabel": LABEL[v], "AIC": a, "Adj R²": adj})
    return [x for x in X.columns if x in var], pd.DataFrame(langkah)


def tabel_koef(res):
    ci = np.asarray(res.conf_int())
    return pd.DataFrame({
        "Variabel": ["Konstanta"] + [LABEL.get(v, v) for v in res.params.index[1:]],
        "Koefisien": res.params.values, "Std Error": res.bse.values, "t-statistic": res.tvalues.values,
        "P-value": res.pvalues.values, "CI 95% bawah": ci[:, 0], "CI 95% atas": ci[:, 1],
        "Signifikan (5%)": ["Ya" if p < ALPHA else "Tidak" for p in res.pvalues.values]})


def tampil_koef(res):
    t = tabel_koef(res)
    st.dataframe(t.style.format({"Koefisien": "{:.6g}", "Std Error": "{:.6g}", "t-statistic": "{:.3f}",
                                 "P-value": "{:.4f}", "CI 95% bawah": "{:.6g}", "CI 95% atas": "{:.6g}"}).apply(
        lambda r_: ["background-color: #EEF2FF" if r_["Signifikan (5%)"] == "Ya" else ""] * len(r_), axis=1),
        hide_index=True)


def bangun_model():
    ols = make_pipeline(StandardScaler(), LinearRegression())
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 50)))
    svr = GridSearchCV(
        TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), SVR(kernel="rbf")),
                                   transformer=StandardScaler()),
        param_grid={"regressor__svr__C": [1, 3, 10],
                    "regressor__svr__epsilon": [0.1, 0.3],
                    "regressor__svr__gamma": ["scale", 0.01, 0.03]},
        cv=KFold(3, shuffle=True, random_state=42), scoring="r2", n_jobs=1)
    return {"OLS (regresi linear)": ols, "Ridge": ridge, "SVR (kernel RBF)": svr}

@st.cache_data(show_spinner="Melatih OLS, Ridge, dan SVR...")
def bandingkan(data, var_x, k=5, seed=42):
    X, y = data[list(var_x)].to_numpy(float), data["Y"].to_numpy(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
    kf = KFold(k, shuffle=True, random_state=seed)
    hasil, oof, info = [], {}, {}
    for nama, mdl in bangun_model().items():
        mdl.fit(Xtr, ytr)
        p_tr, p_te = mdl.predict(Xtr), mdl.predict(Xte)
        pred = np.zeros_like(y)
        r2f, rmsef, maef = [], [], []
        for itr, ite in kf.split(X):
            m_ = clone(mdl).fit(X[itr], y[itr])
            pred[ite] = m_.predict(X[ite])
            r2f.append(r2_score(y[ite], pred[ite]))
            rmsef.append(np.sqrt(mean_squared_error(y[ite], pred[ite])))
            maef.append(mean_absolute_error(y[ite], pred[ite]))
        hasil.append({"Model": nama,
                      "R² latih": r2_score(ytr, p_tr), "R² uji (20%)": r2_score(yte, p_te),
                      f"R² CV {k}-fold": float(np.mean(r2f)), "Std R² CV": float(np.std(r2f)),
                      "RMSE CV": float(np.mean(rmsef)), "MAE CV": float(np.mean(maef))})
        oof[nama] = pred
        mdl.fit(X, y)
        if not nama.startswith("SVR"):
            info.setdefault("coef", {})[nama] = np.asarray(mdl[-1].coef_, float)
        if nama == "Ridge":
            info["alpha"] = float(mdl[-1].alpha_)
        if nama.startswith("SVR"):
            info["svr"] = {k_.split("__")[-1]: v for k_, v in mdl.best_params_.items()}
    return pd.DataFrame(hasil), oof, info


def tampil(fig, tinggi=None):
    fig.update_layout(template="plotly_white", font=dict(family="Plus Jakarta Sans, sans-serif", color=TEKS),
                      margin=dict(l=14, r=14, t=55, b=14), title_font=dict(size=16),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(gridcolor="#EEF0F6", zeroline=False)
    fig.update_yaxes(gridcolor="#EEF0F6", zeroline=False)
    if tinggi:
        fig.update_layout(height=tinggi)
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def fmt_p(p):
    return "< 0,0001" if p < 1e-4 else f"{p:.4f}".replace(".", ",")
def fmt_id(x, d=2):
    """Format angka Indonesia: 1234.5 -> 1.234,50"""
    return f"{x:,.{d}f}".replace(",", "@").replace(".", ",").replace("@", ".")


def insight(teks):
    """Kotak kesimpulan singkat (boleh berisi tag <b>)."""
    st.markdown(f'<div class="insight">{teks}</div>', unsafe_allow_html=True)


def muat_geojson(path_gj):
  with open(path_gj, encoding="utf-8") as f:
    return json.load(f)
def _key_wilayah_geojson(gj):
  for feat in gj.get("features", []):
    props = feat.get("properties", {})
    for k in [
        "PROVINSI",
        "provinsi",
        "Province",
        "province",
        "NAME_1",
        "Propinsi",
    ]:
      if k in props and props[k]:
        return f"properties.{k}", k
    for k, v in props.items():
      if isinstance(v, str) and v.strip():
        return f"properties.{k}", k
  return "properties.PROVINSI", "PROVINSI"

# ---------------------------------------------------------------------- sidebar
_ada_itk, _ada_stat = os.path.exists(LOGO_ITK), os.path.exists(LOGO_STAT)
if _ada_itk and _ada_stat:
    _c1, _c2 = st.sidebar.columns([5, 3], vertical_alignment="center")
    _c1.image(LOGO_ITK, width=150)
    _c2.image(LOGO_STAT, width=80)
elif _ada_itk or _ada_stat:
    st.sidebar.image(LOGO_ITK if _ada_itk else LOGO_STAT, width=150)
st.sidebar.title("Dashboard Interaktif")
st.sidebar.caption("Kemiskinan kabupaten/kota Indonesia · regresi linear berganda")

if not os.path.exists(DEFAULT_FILE):
    st.title("Analisis Regresi Kemiskinan Kabupaten/Kota")
    st.warning(f"File `{DEFAULT_FILE}` tidak ditemukan. Jalankan sel unggah data di notebook "
               f"agar file berada di folder yang sama dengan `app.py`.")
    st.stop()

ANGGOTA = [
    "Dwi Melati (16241015)",
    "Frisca Khairunnisa Alzahraa (16241023)",
    "Shaka Dinata Ramadhani (16241049)",
]

try:
    df, info = muat_data(DEFAULT_FILE, os.path.getmtime(DEFAULT_FILE))
except Exception as e:
    st.error(f"Gagal membaca data: {e}")
    st.stop()

data_reg = df[["Y"] + VAR_X].dropna()
if len(data_reg) <= len(VAR_X) + 1:
    st.error("Observasi lengkap terlalu sedikit untuk mengestimasi regresi. Periksa format file.")
    st.stop()
data_reg = df.loc[data_reg.index, ["Provinsi", "Kab_Kota", "Y"] + VAR_X]
model, model_hc3 = fit_model(data_reg[["Y"] + VAR_X])
beta_std = pd.Series({x: model.params[x] * data_reg[x].std() / data_reg["Y"].std() for x in VAR_X})

st.sidebar.divider()
st.sidebar.subheader("Filter data")
prov_all = sorted(df["Provinsi"].unique())
f_prov_pilih = st.sidebar.multiselect("Provinsi", prov_all, key="f_prov", placeholder="Semua provinsi")
f_prov = f_prov_pilih or prov_all          # kosong = semua provinsi
lo, hi = float(np.floor(df["Y"].min())), float(np.ceil(df["Y"].max()))
f_rng = st.sidebar.slider("Penduduk miskin (%)", lo, hi, (lo, hi), step=0.1, key="f_rng")


def _reset_filter():
    st.session_state["f_prov"] = []
    st.session_state["f_rng"] = (lo, hi)


st.sidebar.button("Reset filter", on_click=_reset_filter)
st.sidebar.caption("Filter memengaruhi grafik eksplorasi dan tabel data. Model regresi selalu memakai seluruh data lengkap.")

mask = df["Provinsi"].isin(f_prov) & (df["Y"].between(*f_rng) | df["Y"].isna())
dff = df[mask]
st.sidebar.markdown(f"**{len(dff)}** dari {len(df)} kab/kota ditampilkan")
st.sidebar.divider()
with st.sidebar.expander("Tim penyusun · Kelompok 5"):
    for i, nama in enumerate(ANGGOTA, start=1):
        st.markdown(f"{i}. {nama}")

# ------------------------------------------------------------------------ header
st.title("Analisis Regresi Kemiskinan Kabupaten/Kota")
st.caption("Analisis OLS (dengan pembanding Ridge dan SVR) terhadap Persentase Penduduk Miskin P0 dan indikator pembangunan")

if df["Provinsi"].nunique() > 40:
    st.warning(f"Kolom **Provinsi** berisi {df['Provinsi'].nunique()} nilai unik, padahal Indonesia hanya punya 38 provinsi. "
               "Kemungkinan urutan kolom pada CSV belum sesuai (kolom 1 = Provinsi, kolom 2 = Kab/Kota). "
               "Filter provinsi dan grafik per provinsi baru bermakna setelah ini diperbaiki.")

slot_metrik = st.container()

MENU_IKON = {"Ringkasan Utama": "🏠 Ringkasan Utama", "Cek Kualitas": "✅ Cek Kualitas",
             "Eksplorasi Data": "🔍 Eksplorasi Data", "Model Regresi": "📈 Model Regresi",
             "Seleksi Variabel": "🎯 Seleksi Variabel", "Uji Klasik": "🧪 Uji Klasik",
             "Perbaikan Model": "🛠️ Perbaikan Model", "Pembanding Model": "⚖️ Pembanding Model",
             "Simulasi": "🎛️ Simulasi", "Kesimpulan": "📝 Kesimpulan"}
menu = st.radio("Menu", list(MENU_IKON), format_func=MENU_IKON.get,
                horizontal=True, label_visibility="collapsed")
st.divider()

if menu == "Ringkasan Utama":
    with slot_metrik:
        k1, k2, k3, k4, k5 = st.columns([1, 1, 1.6, 1, 1])
        k1.metric("Kabupaten/Kota", f"{len(dff)}", help=f"Jumlah setelah filter (total data: {len(df)})")
        k2.metric("Rata-rata kemiskinan", f"{fmt_id(dff['Y'].mean())}%" if dff["Y"].notna().any() else "-")
        if dff["Y"].notna().any():
            _top = dff.loc[dff["Y"].idxmax()]
            k3.metric("Kemiskinan tertinggi", f"{_top['Kab_Kota']}", delta=f"{fmt_id(_top['Y'])}% · {_top['Provinsi']}",
            delta_color="off", delta_arrow="off", help="Kab/kota dengan persentase penduduk miskin tertinggi pada data terfilter")
        else:
            k3.metric("Kemiskinan tertinggi", "-")
        k4.metric("R²", fmt_id(model.rsquared, 3), help="Proporsi variasi persentase penduduk miskin yang dijelaskan model (0 sampai 1)")
        k5.metric("Adjusted R²", fmt_id(model.rsquared_adj, 3), help="R² yang disesuaikan dengan jumlah variabel")

# ---------------------------------------------------------------------- ringkasan
if menu == "Ringkasan Utama":
    st.subheader("Gambaran umum")
    if dff["Y"].notna().any():
        _top = dff.loc[dff["Y"].idxmax()]
        _sig = [x for x in VAR_X if model.pvalues[x] < ALPHA]
        _kal = (f"Rata-rata <b>{fmt_id(dff['Y'].mean())}%</b> penduduk kab/kota tergolong miskin; "
                f"tertinggi di <b>{_top['Kab_Kota']}</b> ({fmt_id(_top['Y'])}%). ")
        if _sig:
            _k = beta_std[_sig].abs().idxmax()
            _kal += (f"Model menjelaskan <b>{fmt_id(model.rsquared * 100, 1)}%</b> variasinya. "
                     f"Faktor paling berpengaruh: <b>{NAMA[_k]}</b> "
                     f"({'menurunkan' if model.params[_k] < 0 else 'menaikkan'} kemiskinan).")
        insight(_kal)
    with st.expander("Tentang dataset dan variabel"):
        st.markdown(f"""
**Dataset:** `{DEFAULT_FILE}`

Dataset berisi **{len(df)} kabupaten/kota** di **{df['Provinsi'].nunique()} provinsi**. Analisis dilakukan untuk
mengetahui pengaruh indikator pembangunan terhadap **{NAMA['Y']}** menggunakan regresi linear berganda.

**Variabel dependen (Y):** {NAMA['Y']}

**Variabel independen (X1 sampai X10):** {", ".join(NAMA[x] for x in VAR_X)}.

**Observasi lengkap untuk regresi:** {info['lengkap']} dari {info['baris']} kabupaten/kota
(baris dengan data kosong tidak diikutkan dalam estimasi model).
""")
    dv = dff.dropna(subset=["Y"])
    if dv.empty:
        st.info("Tidak ada data yang cocok dengan filter.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(dv, x="Y", nbins=30, color_discrete_sequence=[BIRU],
                               labels={"Y": "Penduduk miskin (%)"}, title="Distribusi Persentase Penduduk Miskin")
            fig.add_vline(x=dv["Y"].mean(), line_dash="dash", line_color=ORANYE,
                          annotation_text=f"Rata-rata {dv['Y'].mean():.2f}%", annotation_position="top right")
            fig.update_layout(yaxis_title="Jumlah kab/kota", bargap=0.05)
            tampil(fig, 400)
        with c2:
            n_top = st.slider("Tampilkan kab/kota teratas", 5, 25, 12, key="ntop")
            top = dv.nlargest(n_top, "Y").iloc[::-1]
            lab = top["Kab_Kota"] + " (" + top["Provinsi"] + ")"
            fig = go.Figure(go.Bar(x=top["Y"], y=lab, orientation="h", marker_color=ORANYE,
                                   text=top["Y"].round(2).astype(str) + "%", textposition="outside"))
            fig.update_layout(title=f"{n_top} Kab/Kota dengan Kemiskinan Tertinggi",
                              xaxis_title="Penduduk miskin (%)", xaxis_range=[0, top["Y"].max() * 1.15])
            tampil(fig, 400)

        with st.expander("Tabel statistik deskriptif dan data lengkap"):
            st.subheader("Statistik deskriptif")
            desk = dff[["Y"] + VAR_X].describe().T[["count", "mean", "std", "min", "50%", "max"]]
            desk.index = [LABEL[i] for i in desk.index]
            desk.columns = ["N", "Rata-rata", "Std", "Minimum", "Median", "Maksimum"]
            st.dataframe(desk.style.format("{:,.2f}"))
            st.subheader("Data hasil filter")
            tampil_df = dff.rename(columns={"Kab_Kota": "Kabupaten/Kota", **LABEL}).reset_index(drop=True)
            st.dataframe(tampil_df)
            st.download_button("Unduh data (CSV)", tampil_df.to_csv(index=False).encode("utf-8-sig"),
                           "data_filter.csv", "text/csv")

# --------------------------------------------------------------------- eksplorasi
if menu == "Eksplorasi Data":
    dx = dff.dropna(subset=["Y"])
    if len(dx) < 3:
        st.info("Data terlalu sedikit setelah filter.")
    else:
        a, b = st.columns([1, 2])
        with a:
            x_lab = st.selectbox("Variabel sumbu X", [LABEL[x] for x in VAR_X], index=0)
            x_var = KODE[x_lab]
            pair = dx[[x_var, "Y"]].dropna()
            r = pair[x_var].corr(pair["Y"]) if len(pair) > 2 else np.nan
            st.caption("Sumbu Y: Persentase Penduduk Miskin (P0)")
            st.metric("Korelasi (Pearson)", f"{r:.3f}" if pd.notna(r) else "-")
            if pd.notna(r):
                arah = "negatif" if r < 0 else "positif"
                kuat = "kuat" if abs(r) >= .6 else "sedang" if abs(r) >= .3 else "lemah"
                insight(f"Hubungan <b>{arah}</b> dan <b>{kuat}</b> (r = {fmt_id(r, 3)}). "
                        f"Semakin tinggi {NAMA[x_var].lower()}, kemiskinan cenderung "
                        f"<b>{'lebih rendah' if r < 0 else 'lebih tinggi'}</b>.")
            st.caption("Korelasi bukan bukti sebab-akibat.")
        with b:
            fig = px.scatter(dx, x=x_var, y="Y", hover_name="Kab_Kota", hover_data=["Provinsi"],
                             trendline="ols" if len(pair) > 2 else None,
                             trendline_color_override=ORANYE, color_discrete_sequence=[BIRU],
                             labels={x_var: NAMA[x_var], "Y": "Penduduk miskin (%)"},
                             title=f"{NAMA[x_var]} vs Penduduk Miskin")
            fig.update_traces(marker=dict(size=8, opacity=.8, line=dict(width=.6, color="white")),
                              selector=dict(mode="markers"))
            tampil(fig, 450)

        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(dx, x=x_var, nbins=25, color_discrete_sequence=[TEAL],
                               labels={x_var: NAMA[x_var]}, title=f"Distribusi {NAMA[x_var]}")
            fig.update_layout(yaxis_title="Jumlah kab/kota")
            tampil(fig, 340)
        with c2:
            rata = dx.groupby("Provinsi")[x_var].mean().sort_values().tail(15)
            fig = go.Figure(go.Bar(x=rata.values, y=rata.index, orientation="h", marker_color=TEAL))
            fig.update_layout(title=f"Rata-rata {NAMA[x_var]} (15 provinsi tertinggi)",
                              xaxis_title=NAMA[x_var])
            tampil(fig, 340)

        with st.expander("Matriks korelasi antar variabel"):
            corr = dx[VAR_X].corr()
            corr.index = corr.columns = VAR_X
            fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1, title="Matriks Korelasi Antar Variabel Independen")
            tampil(fig, 560)
            st.caption("; ".join(f"{x} = {NAMA[x]}" for x in VAR_X))

# ------------------------------------------------------------------------ regresi
if menu == "Model Regresi":
    st.subheader("Hasil estimasi regresi linear berganda")
    robust = st.checkbox("Gunakan standard error robust (HC3)", value=False,
                         help="Berguna bila terdapat indikasi heteroskedastisitas. Koefisien tidak berubah, "
                              "hanya standard error, t, dan p-value.")
    m = model_hc3 if robust else model
    vif = hitung_vif(data_reg[["Y"] + VAR_X])
    beta_std = pd.Series({x: model.params[x] * data_reg[x].std() / data_reg["Y"].std() for x in VAR_X})

    tabel = pd.DataFrame({
        "Variabel": ["Konstanta"] + [LABEL[x] for x in VAR_X],
        "Koefisien": m.params.values,
        "Std Error": m.bse.values,
        "t-statistic": m.tvalues.values,
        "P-value": m.pvalues.values,
        "CI 95% bawah": np.asarray(m.conf_int())[:, 0],
        "CI 95% atas": np.asarray(m.conf_int())[:, 1],
        "Signifikan (5%)": ["Ya" if p < ALPHA else "Tidak" for p in m.pvalues.values],
        "Beta terstandar": [np.nan] + beta_std.tolist(),
        "VIF": [np.nan] + vif.tolist(),
    })

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R²", f"{model.rsquared:.4f}")
    m2.metric("Adjusted R²", f"{model.rsquared_adj:.4f}")
    m3.metric("F-statistic", f"{m.fvalue:.2f}" if np.isscalar(m.fvalue) else f"{float(np.squeeze(m.fvalue)):.2f}")
    m4.metric("Prob (F)", fmt_p(float(m.f_pvalue)))
    st.caption(f"Jumlah observasi: {int(model.nobs)}. Model signifikan secara simultan jika Prob (F) < {ALPHA}.")
    _n_sig = int((m.pvalues[VAR_X] < ALPHA).sum())
    insight(f"Model <b>{'signifikan' if float(m.f_pvalue) < ALPHA else 'tidak signifikan'}</b> secara simultan dan menjelaskan "
            f"<b>{fmt_id(model.rsquared * 100, 1)}%</b> variasi kemiskinan. "
            f"<b>{_n_sig} dari {len(VAR_X)}</b> variabel berpengaruh signifikan pada taraf 5%.")

    def _sorot_sig(row):
        return ["background-color: #EEF2FF" if row["Signifikan (5%)"] == "Ya" else ""] * len(row)

    st.dataframe(tabel.style.format({
        "Koefisien": "{:.6g}", "Std Error": "{:.6g}", "t-statistic": "{:.3f}", "CI 95% bawah": "{:.6g}", "CI 95% atas": "{:.6g}",
        "P-value": "{:.4f}", "Beta terstandar": "{:.3f}", "VIF": "{:.2f}"}, na_rep="-").apply(_sorot_sig, axis=1),
        hide_index=True)
    st.caption("Baris berlatar indigo = variabel signifikan pada taraf 5%.")

    persamaan = f"Ŷ = {model.params['const']:.4f}" + "".join(
        f" {'+' if model.params[x] >= 0 else '-'} {abs(model.params[x]):.6g}·{x}" for x in VAR_X)
    st.markdown("**Persamaan regresi:**")
    st.code(persamaan, language=None)

    sig = [x for x in VAR_X if m.pvalues[x] < ALPHA]
    st.markdown("**Interpretasi:**")
    if sig:
        for x in sig:
            arah = "menurunkan" if model.params[x] < 0 else "menaikkan"
            st.markdown(f"- **{NAMA[x]} ({x})** signifikan: kenaikan 1 satuan {arah} persentase penduduk miskin "
                        f"sekitar **{abs(model.params[x]):.4g}** poin, dengan variabel lain tetap.")
    else:
        st.markdown("- Tidak ada variabel yang signifikan pada taraf 5%.")
    nonsig = [x for x in VAR_X if x not in sig]
    if nonsig:
        st.markdown("- Tidak signifikan: " + ", ".join(f"{NAMA[x]} ({x})" for x in nonsig) + ".")
    st.markdown(f"- Model menjelaskan sekitar **{model.rsquared * 100:.1f}%** variasi persentase penduduk miskin.")

    c1, c2 = st.columns(2)
    with c1:
        bs = beta_std.sort_values()
        warna = [BIRU if m.pvalues[x] < ALPHA else GARIS for x in bs.index]
        fig = go.Figure(go.Bar(x=bs.values, y=[f"{x} · {NAMA[x]}" for x in bs.index], orientation="h",
                               marker_color=warna))
        fig.add_vline(x=0, line_color=TEKS, line_width=1)
        fig.update_layout(title="Pengaruh relatif (koefisien terstandar)", xaxis_title="Beta terstandar")
        tampil(fig, 440)
        st.caption("Indigo = signifikan pada 5%, abu-abu = tidak signifikan.")
    with c2:
        d = data_reg.assign(Prediksi=model.fittedvalues)
        fig = px.scatter(d, x="Prediksi", y="Y", hover_name="Kab_Kota", hover_data=["Provinsi"],
                         color_discrete_sequence=[BIRU], labels={"Y": "Aktual (%)", "Prediksi": "Prediksi (%)"},
                         title="Nilai Aktual vs Prediksi")
        mn, mx = min(d["Y"].min(), d["Prediksi"].min()), max(d["Y"].max(), d["Prediksi"].max())
        fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines", name="Garis ideal",
                                 line=dict(color=ORANYE, dash="dash")))
        fig.update_traces(marker=dict(size=7, opacity=.75), selector=dict(mode="markers"))
        tampil(fig, 440)

# --------------------------------------------------------------------- uji asumsi
if menu == "Uji Klasik":
    st.subheader("Uji asumsi klasik")
    resid, fitted = model.resid, model.fittedvalues
    sh_stat, sh_p = stats.shapiro(resid)
    bp_lm, bp_p, _, _ = het_breuschpagan(resid, model.model.exog)
    dw = durbin_watson(resid)
    vif = hitung_vif(data_reg[["Y"] + VAR_X])

    u1, u2, u3, u4 = st.columns(4)
    u1.metric("Normalitas (Shapiro-Wilk)", fmt_p(sh_p), "Terpenuhi" if sh_p > ALPHA else "Tidak terpenuhi",
              delta_color="normal" if sh_p > ALPHA else "inverse")
    u2.metric("Heteroskedastisitas (Breusch-Pagan)", fmt_p(bp_p), "Homoskedastis" if bp_p > ALPHA else "Heteroskedastis",
              delta_color="normal" if bp_p > ALPHA else "inverse")
    u3.metric("Durbin-Watson", f"{dw:.3f}", "Sekitar 2" if 1.5 <= dw <= 2.5 else "Di luar 1,5 sampai 2,5",
              delta_color="normal" if 1.5 <= dw <= 2.5 else "inverse")
    u4.metric("VIF maksimum", f"{vif.max():.2f}", "Aman (< 10)" if vif.max() < 10 else "Ada multikolinearitas",
              delta_color="normal" if vif.max() < 10 else "inverse")
    _lulus = [sh_p > ALPHA, bp_p > ALPHA, 1.5 <= dw <= 2.5, vif.max() < 10]
    _msg = f"<b>{sum(_lulus)} dari 4</b> asumsi terpenuhi."
    if not _lulus[1]:
        _msg += " Ada heteroskedastisitas, jadi gunakan standard error robust (HC3) di menu <b>Model Regresi</b>."
    if not _lulus[0]:
        _msg += " Residual tidak normal; pada sampel besar, inferensi OLS umumnya masih cukup andal."
    if not _lulus[3]:
        _msg += " Ada multikolinearitas, jadi tafsirkan koefisien tiap variabel dengan hati-hati."
    insight(_msg)
    st.caption(f"Angka di bawah judul adalah p-value untuk Shapiro dan Breusch-Pagan (kriteria p > {ALPHA}). "
               "Durbin-Watson pada data cross-section kab/kota bergantung urutan baris, jadi interpretasinya hanya indikatif.")

    st.subheader("Ringkasan seluruh uji asumsi")
    _baris = []

    def _catat(asumsi, uji, fungsi, kriteria):
        try:
            stat, p = fungsi()
            _baris.append({"Asumsi": asumsi, "Uji": uji, "Statistik": f"{float(stat):.4f}",
                           "P-value": "-" if p is None else fmt_p(float(p)),
                           "Kesimpulan": "Terpenuhi" if kriteria(float(stat), p) else "Tidak terpenuhi"})
        except Exception:
            _baris.append({"Asumsi": asumsi, "Uji": uji, "Statistik": "-", "P-value": "-",
                           "Kesimpulan": "Gagal dihitung"})

    _p_ok = lambda s_, p_: p_ > ALPHA
    _exog = model.model.exog
    _catat("Normalitas residual", "Shapiro-Wilk", lambda: (sh_stat, sh_p), _p_ok)
    _catat("Normalitas residual", "Jarque-Bera", lambda: jarque_bera(resid)[:2], _p_ok)
    _catat("Normalitas residual", "Kolmogorov-Smirnov (Lilliefors)", lambda: lilliefors(resid, dist="norm"), _p_ok)
    _catat("Homoskedastisitas", "Breusch-Pagan", lambda: (bp_lm, bp_p), _p_ok)
    _catat("Homoskedastisitas", "White", lambda: het_white(resid, _exog)[:2], _p_ok)
    _catat("Homoskedastisitas", "Glejser",
           lambda: (lambda r_: (r_.fvalue, r_.f_pvalue))(sm.OLS(np.abs(np.asarray(resid)), _exog).fit()), _p_ok)
    _catat("Non-autokorelasi", "Durbin-Watson", lambda: (dw, None), lambda s_, p_: 1.5 <= s_ <= 2.5)
    _catat("Non-autokorelasi", "Breusch-Godfrey (lag 1)", lambda: acorr_breusch_godfrey(model, nlags=1)[:2], _p_ok)
    _catat("Non-multikolinearitas", "VIF maksimum (< 10)", lambda: (vif.max(), None), lambda s_, p_: s_ < 10)
    _catat("Linearitas model", "Ramsey RESET",
           lambda: (lambda r_: (np.squeeze(r_.statistic), r_.pvalue))(linear_reset(model, power=2, use_f=True)), _p_ok)
    st.dataframe(pd.DataFrame(_baris).style.apply(
        lambda r_: ["background-color: #FFF1E6" if r_["Kesimpulan"] != "Terpenuhi" else ""] * len(r_), axis=1),
        hide_index=True)
    st.caption(f"Terpenuhi berarti H0 tidak ditolak (p > {ALPHA}), kecuali Durbin-Watson (1,5 sampai 2,5) dan VIF (< 10). "
               "Linearitas diuji dengan Ramsey RESET; H0 = bentuk fungsi linear sudah memadai.")

    c1, c2 = st.columns(2)
    with c1:
        d = pd.DataFrame({"Fitted": fitted, "Residual": resid, "Kab_Kota": data_reg["Kab_Kota"],
                          "Provinsi": data_reg["Provinsi"]})
        fig = px.scatter(d, x="Fitted", y="Residual", hover_name="Kab_Kota", hover_data=["Provinsi"],
                         color_discrete_sequence=[BIRU], labels={"Fitted": "Nilai prediksi"},
                         title="Residual vs Fitted (homoskedastisitas)")
        fig.add_hline(y=0, line_dash="dash", line_color=ORANYE)
        fig.update_traces(marker=dict(size=7, opacity=.75))
        tampil(fig, 400)
    with c2:
        (tq, sq), (slope, intercept, _) = stats.probplot(resid, dist="norm")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tq, y=sq, mode="markers", marker=dict(color=BIRU, size=6, opacity=.75),
                                 name="Residual"))
        fig.add_trace(go.Scatter(x=[tq.min(), tq.max()], y=[slope * tq.min() + intercept, slope * tq.max() + intercept],
                                 mode="lines", line=dict(color=ORANYE, dash="dash"), name="Normal"))
        fig.update_layout(title="Q-Q Plot Residual (normalitas)", xaxis_title="Kuantil teoretis",
                          yaxis_title="Kuantil sampel", showlegend=False)
        tampil(fig, 400)

    c3, c4 = st.columns(2)
    with c3:
        fig = px.histogram(resid.rename("Residual"), x="Residual", nbins=25, color_discrete_sequence=[TEAL],
                           title="Histogram Residual")
        fig.update_layout(yaxis_title="Frekuensi", bargap=.05)
        tampil(fig, 360)
    with c4:
        v = vif.sort_values()
        fig = go.Figure(go.Bar(x=v.values, y=[f"{x} · {NAMA[x]}" for x in v.index], orientation="h",
                               marker_color=[ORANYE if t >= 10 else TEAL for t in v.values]))
        fig.add_vline(x=10, line_dash="dash", line_color=GARIS, annotation_text="VIF = 10")
        fig.update_layout(title="Multikolinearitas (VIF)", xaxis_title="VIF")
        tampil(fig, 360)

    st.subheader("Observasi berpengaruh dan residual terbesar")
    infl = model.get_influence()
    out = data_reg[["Provinsi", "Kab_Kota", "Y"]].copy()
    out["Prediksi"] = fitted
    out["Residual"] = resid
    out["Studentized residual"] = infl.resid_studentized_external
    out["Cook's distance"] = infl.cooks_distance[0]
    out = out.reindex(out["Studentized residual"].abs().sort_values(ascending=False).index).head(10)
    st.dataframe(out.rename(columns={"Kab_Kota": "Kabupaten/Kota", "Y": "Aktual"}).style.format(
        {"Aktual": "{:.2f}", "Prediksi": "{:.2f}", "Residual": "{:.2f}",
         "Studentized residual": "{:.2f}", "Cook's distance": "{:.4f}"}), hide_index=True)
    st.caption("Nilai |studentized residual| di atas 3 menandakan kab/kota yang tidak terjelaskan baik oleh model.")

# ----------------------------------------------------------------------- simulasi
if menu == "Simulasi":
    st.subheader("Simulasi prediksi persentase penduduk miskin")
    st.caption("Atur nilai indikator, lalu model dari seluruh data memprediksi persentase penduduk miskin. "
               "Ini simulasi, bukan prediksi resmi.")
    awal = st.selectbox("Mulai dari nilai", ["Median seluruh data"] + [
        f"{r.Kab_Kota} ({r.Provinsi})" for r in data_reg.sort_values(["Provinsi", "Kab_Kota"]).itertuples()])
    if awal == "Median seluruh data":
        basis, kunci = data_reg[VAR_X].median(), "median"
    else:
        idx = data_reg.sort_values(["Provinsi", "Kab_Kota"]).index[
            [f"{r.Kab_Kota} ({r.Provinsi})" for r in data_reg.sort_values(["Provinsi", "Kab_Kota"]).itertuples()].index(awal)]
        basis, kunci = data_reg.loc[idx, VAR_X], str(idx)

    with st.form("form_prediksi"):
        kolom = st.columns(2)
        nilai = {}
        for i, x in enumerate(VAR_X):
            mn, mx = batas_slider(x, data_reg[x])
            fmt = "%.0f" if mx > 1000 else "%.2f"
            step = 0.1 if mx <= 100 else mx / 200
            nilai[x] = kolom[i % 2].slider(LABEL[x], mn, mx, float(basis[x]),
                                            step=step, format=fmt, key=f"sl_{kunci}_{x}")
        kirim = st.form_submit_button("Prediksi")
    if kirim or st.session_state.get("sudah_prediksi"):
        st.session_state["sudah_prediksi"] = True
        baris = pd.DataFrame([{"const": 1.0, **nilai}])[model.params.index]
        sf = model.get_prediction(baris).summary_frame(alpha=ALPHA).iloc[0]
        pred, bawah, atas = sf["mean"], sf["obs_ci_lower"], sf["obs_ci_upper"]
        r1, r2, r3 = st.columns(3)
        r1.metric("Prediksi penduduk miskin", f"{fmt_id(pred)}%",
                  delta=f"{pred - data_reg['Y'].mean():+.2f} poin dari rata-rata data", delta_color="inverse")
        r2.metric("Batas bawah (95%)", f"{bawah:.2f}%")
        r3.metric("Batas atas (95%)", f"{atas:.2f}%")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=data_reg["Y"], nbinsx=25, marker_color="#F3E8FF", name="Data aktual"))
        fig.add_vrect(x0=bawah, x1=atas, fillcolor=KUNING, opacity=.3, line_width=0)
        fig.add_vline(x=pred, line_color=ORANYE, line_width=3, annotation_text=f"Prediksi {pred:.2f}%")
        fig.update_layout(title="Posisi prediksi pada sebaran data (area kuning = interval prediksi 95%)",
                          xaxis_title="Penduduk miskin (%)", yaxis_title="Jumlah kab/kota", showlegend=False)
        tampil(fig, 340)
        if pred < 0 or pred > 100:
            st.warning("Prediksi di luar rentang 0-100%. Nilai indikator kemungkinan tidak realistis bersamaan.")
        st.caption("Interval prediksi menggambarkan ketidakpastian untuk satu kab/kota baru. "
                   "Hati-hati dengan kombinasi nilai yang jauh dari data asli, karena model linear tidak andal di luar rentang data.")

# ------------------------------------------------------------------ seleksi variabel
if menu == "Seleksi Variabel":
    st.subheader("Seleksi variabel")
    st.caption("Mencari himpunan variabel yang lebih ringkas tetapi tetap menjelaskan kemiskinan dengan baik.")
    metode = st.selectbox("Metode seleksi", ["Backward elimination (p-value)", "Stepwise dua arah (AIC)"])
    y0, X0 = data_reg["Y"], data_reg[VAR_X]
    if metode.startswith("Backward"):
        var_akhir, langkah = seleksi_backward(y0, X0, ALPHA)
    else:
        var_akhir, langkah = seleksi_stepwise_aic(y0, X0)
    if not var_akhir:
        st.info("Tidak ada variabel yang memperbaiki AIC dibanding model tanpa variabel.")
        st.stop()
    res_akhir = sm.OLS(y0, sm.add_constant(X0[var_akhir])).fit()
    mt_pen, mt_akh = metrik_model(model), metrik_model(res_akhir)
    insight(f"Metode ini mempertahankan <b>{len(var_akhir)} dari {len(VAR_X)}</b> variabel: "
            f"{', '.join(NAMA[x] for x in var_akhir)}. Adjusted R² <b>{fmt_id(mt_akh['adj'], 3)}</b> "
            f"(model penuh {fmt_id(mt_pen['adj'], 3)}); AIC "
            f"{'lebih rendah (lebih baik)' if mt_akh['aic'] < mt_pen['aic'] else 'lebih tinggi'} "
            f"dibanding model penuh.")

    st.markdown("**Langkah seleksi**")
    fm = {c: "{:.3f}" for c in langkah.columns if c in ("Adj R²", "AIC", "P-value terbesar")}
    st.dataframe(langkah.style.format(fm), hide_index=True)

    st.markdown("**Model penuh vs model hasil seleksi**")
    bandingan = pd.DataFrame([
        {"Model": f"Penuh ({len(VAR_X)} variabel)", "R²": mt_pen["r2"], "Adjusted R²": mt_pen["adj"],
         "AIC": mt_pen["aic"], "BIC": mt_pen["bic"], "VIF maksimum": mt_pen["vif"]},
        {"Model": f"Hasil seleksi ({len(var_akhir)} variabel)", "R²": mt_akh["r2"], "Adjusted R²": mt_akh["adj"],
         "AIC": mt_akh["aic"], "BIC": mt_akh["bic"], "VIF maksimum": mt_akh["vif"]}])
    st.dataframe(bandingan.style.format({c: "{:.3f}" for c in bandingan.columns[1:]}), hide_index=True)
    st.caption("AIC dan BIC lebih kecil = lebih baik. Model yang lebih ringkas dengan Adjusted R² hampir sama "
               "biasanya lebih disukai (prinsip parsimoni).")

    st.markdown("**Koefisien model hasil seleksi**")
    tampil_koef(res_akhir)
    st.markdown("**Persamaan regresi:**")
    st.code(f"Ŷ = {res_akhir.params['const']:.4f}" + "".join(
        f" {'+' if res_akhir.params[x] >= 0 else '-'} {abs(res_akhir.params[x]):.6g}·{x}" for x in var_akhir), language=None)

# -------------------------------------------------------------------- perbaikan model
if menu == "Perbaikan Model":
    st.subheader("Perbaikan model bila asumsi terlanggar")
    st.caption("Coba seleksi variabel, transformasi Y, pengeluaran observasi berpengaruh, atau standard error robust, "
               "lalu bandingkan hasil dan uji asumsinya dengan model awal.")
    y0, X0 = data_reg["Y"], data_reg[VAR_X]
    opsi_t = ["Tanpa transformasi", "Akar kuadrat"] + (["Log natural", "Box-Cox"] if (y0 > 0).all() else [])
    pa, pb = st.columns(2)
    pilih_var = pa.selectbox("Variabel independen", ["Semua variabel (X1 sampai X10)", "Hasil backward elimination"])
    trans = pb.selectbox("Transformasi Y", opsi_t)
    pc, pd_ = st.columns(2)
    buang = pc.checkbox("Keluarkan observasi berpengaruh", help="|studentized residual| > 3 atau Cook's distance > 4/n; satu putaran.")
    robust_p = pd_.checkbox("Standard error robust (HC3)")

    var_pakai = seleksi_backward(y0, X0, ALPHA)[0] if pilih_var.startswith("Hasil") else VAR_X
    if trans == "Log natural":
        yt, balik = np.log(y0), np.exp
    elif trans == "Akar kuadrat":
        yt, balik = np.sqrt(y0), (lambda z: np.clip(np.asarray(z), 0, None) ** 2)
    elif trans == "Box-Cox":
        _arr, _lam = stats.boxcox(y0.to_numpy(float))
        yt, balik = pd.Series(_arr, index=y0.index), (lambda z, l_=_lam: inv_boxcox(np.asarray(z), l_))
    else:
        yt, balik = y0, (lambda z: np.asarray(z))
    Xp = sm.add_constant(X0[var_pakai])
    res = sm.OLS(yt, Xp).fit()
    keep = pd.Series(True, index=y0.index)
    if buang:
        _infl = res.get_influence()
        keep = pd.Series((np.abs(_infl.resid_studentized_external) <= 3) & (_infl.cooks_distance[0] <= 4 / len(y0)),
                         index=y0.index)
        res = sm.OLS(yt[keep], Xp[keep]).fit()

    mt0, mt1 = metrik_model(model), metrik_model(res)
    r2_asli = r2_score(y0[keep], balik(res.fittedvalues))

    def _fmt(mt, r2a):
        return {"Jumlah observasi": f"{mt['n']}", "Jumlah variabel X": f"{mt['k']}", "R²": fmt_id(mt["r2"], 3),
                "Adjusted R²": fmt_id(mt["adj"], 3), "R² pada skala asli Y": fmt_id(r2a, 3),
                "AIC": fmt_id(mt["aic"], 1), "Shapiro-Wilk (p)": fmt_p(mt["sh_p"]),
                "Breusch-Pagan (p)": fmt_p(mt["bp_p"]), "Durbin-Watson": fmt_id(mt["dw"], 3),
                "VIF maksimum": fmt_id(mt["vif"], 2),
                "Ramsey RESET (p)": fmt_p(mt["reset_p"]) if pd.notna(mt["reset_p"]) else "-"}

    l0, l1 = lulus_asumsi(mt0), lulus_asumsi(mt1)
    membaik = [k_ for k_ in l1 if l1[k_] and not l0.get(k_, False)]
    masih = [k_ for k_ in l1 if not l1[k_]]
    _kal = f"Asumsi terpenuhi: <b>{sum(l0.values())} dari {len(l0)}</b> pada model awal menjadi <b>{sum(l1.values())} dari {len(l1)}</b> setelah perbaikan."
    if membaik:
        _kal += " Membaik: " + ", ".join(membaik) + "."
    if masih:
        _kal += " Masih terlanggar: " + ", ".join(masih) + "."
    insight(_kal)

    st.dataframe(pd.DataFrame({"Model awal (OLS, semua X)": _fmt(mt0, model.rsquared),
                               "Model perbaikan": _fmt(mt1, r2_asli)}))
    st.caption("R² dan AIC pada skala Y yang sudah ditransformasi tidak bisa dibandingkan langsung dengan model awal; "
               "gunakan baris R² pada skala asli Y. Koefisien model yang Y-nya ditransformasi memakai satuan baru "
               "(log: perubahan relatif; akar kuadrat: satuan akar).")
    if buang:
        with st.expander(f"{int((~keep).sum())} observasi dikeluarkan"):
            st.dataframe(data_reg.loc[~keep, ["Provinsi", "Kab_Kota", "Y"]], hide_index=True)
            st.caption("Pengeluaran observasi harus dapat dipertanggungjawabkan (misalnya salah input), "
                       "bukan sekadar demi memperbaiki hasil uji.")
    st.markdown("**Koefisien model perbaikan**" + (" (standard error HC3)" if robust_p else ""))
    tampil_koef(sm.OLS(yt[keep], Xp[keep]).fit(cov_type="HC3") if robust_p else res)

# ----------------------------------------------------------------- pembanding model
if menu == "Pembanding Model":
    st.subheader("Pembanding: OLS vs Ridge vs SVR")
    st.caption("Apakah R² yang rendah berubah jika dipakai model lain? Ketiga model memakai X1 sampai X10 yang sama "
               "(distandarisasi), dan dinilai pada data yang tidak ikut dilatih supaya adil.")
    k_cv = st.selectbox("Jumlah lipatan validasi silang (CV)", [5, 10], index=0)
    hasil, oof, info = bandingkan(data_reg[["Y"] + VAR_X], tuple(VAR_X), k_cv)
    kol_cv = f"R² CV {k_cv}-fold"
    terbaik = hasil.loc[hasil[kol_cv].idxmax()]
    r2_ols = float(hasil.loc[0, kol_cv])
    if terbaik["Model"].startswith("OLS") or terbaik[kol_cv] - r2_ols < 0.03:
        insight(f"R² validasi silang ketiga model hampir sama, yaitu <b>{fmt_id(hasil[kol_cv].min(), 3)}</b> sampai "
                f"<b>{fmt_id(hasil[kol_cv].max(), 3)}</b>. Jadi R² yang rendah tampaknya bukan karena bentuk model "
                "(linear atau non-linear) atau multikolinearitas, melainkan karena X1 sampai X10 memang hanya "
                "menjelaskan sebagian variasi kemiskinan antar kab/kota.")
    else:
        insight(f"<b>{terbaik['Model']}</b> memberi R² validasi silang <b>{fmt_id(terbaik[kol_cv], 3)}</b> dibanding OLS "
                f"<b>{fmt_id(r2_ols, 3)}</b> (selisih {fmt_id(terbaik[kol_cv] - r2_ols, 3)}). Ini mengindikasikan ada pola "
                "non-linear yang tidak tertangkap model linear.")

    st.dataframe(hasil.style.format({c: "{:.3f}" for c in hasil.columns[1:]}), hide_index=True)
    _ap = f"Parameter terpilih: Ridge α = {fmt_id(info['alpha'], 3)}"
    if "svr" in info:
        _p = info["svr"]
        _ap += f"; SVR C = {_p['C']}, ε = {_p['epsilon']}, γ = {_p['gamma']}"
    st.caption(_ap + ". R² latih/uji memakai pembagian 80:20; R² CV adalah rata-rata dari semua lipatan. "
               "Nilai R² OLS di sini berbeda dari menu Model Regresi karena dihitung pada data uji, bukan data yang sama dengan yang dilatih.")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for kol, warna in [("R² latih", GARIS), ("R² uji (20%)", TEAL), (kol_cv, BIRU)]:
            fig.add_trace(go.Bar(name=kol, x=hasil["Model"], y=hasil[kol], marker_color=warna,
                                 text=hasil[kol].round(3), textposition="outside"))
        fig.update_layout(barmode="group", title="R² per model: latih vs uji vs validasi silang",
                          yaxis_title="R²", legend=dict(orientation="h", y=-0.15))
        tampil(fig, 420)
    with c2:
        pilih = st.selectbox("Lihat prediksi model", list(oof), index=0, key="pilih_model_pred")
        d = data_reg.assign(Prediksi=oof[pilih])
        fig = px.scatter(d, x="Prediksi", y="Y", hover_name="Kab_Kota", hover_data=["Provinsi"],
                         color_discrete_sequence=[BIRU], labels={"Y": "Aktual (%)", "Prediksi": "Prediksi (%)"},
                         title=f"Aktual vs prediksi di luar data latih: {pilih}")
        mn, mx = min(d["Y"].min(), d["Prediksi"].min()), max(d["Y"].max(), d["Prediksi"].max())
        fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines", name="Garis ideal",
                                 line=dict(color=ORANYE, dash="dash")))
        fig.update_traces(marker=dict(size=7, opacity=.7), selector=dict(mode="markers"))
        tampil(fig, 380)

    st.subheader("Koefisien OLS vs Ridge")
    dc = pd.DataFrame({"OLS": info["coef"]["OLS (regresi linear)"], "Ridge": info["coef"]["Ridge"]},
                      index=[LABEL[x] for x in VAR_X]).sort_values("OLS")
    fig = go.Figure()
    fig.add_trace(go.Bar(name="OLS", y=dc.index, x=dc["OLS"], orientation="h", marker_color=BIRU))
    fig.add_trace(go.Bar(name="Ridge", y=dc.index, x=dc["Ridge"], orientation="h", marker_color=ORANYE))
    fig.add_vline(x=0, line_color=TEKS, line_width=1)
    fig.update_layout(barmode="group", title="Koefisien per 1 simpangan baku X (poin persen)",
                      xaxis_title="Perubahan penduduk miskin (poin %)", legend=dict(orientation="h", y=-0.15))
    tampil(fig, 480)
    st.caption("Ridge menyusutkan koefisien ke arah nol, terutama untuk variabel yang saling berkorelasi. "
               "Jika batangnya hampir sama dengan OLS, berarti multikolinearitas tidak banyak memengaruhi model. "
               "SVR kernel RBF tidak memiliki koefisien yang bisa ditafsirkan langsung.")

# ----------------------------------------------------------------- kualitas data
if menu == "Cek Kualitas":
    st.subheader("Kelengkapan data")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Baris di file", info["baris"])
    q2.metric("Observasi lengkap (dipakai model)", info["lengkap"])
    q3.metric("Observasi tidak lengkap", info["baris"] - info["lengkap"])
    q4.metric("Duplikat (Provinsi + Kab/Kota)", info["duplikat"])
    st.markdown(
        "- Angka berformat Indonesia (`1.234,56`) dikonversi otomatis: titik = pemisah ribuan, koma = desimal.\n"
        "- Tanda `-` dan sel kosong dianggap data hilang (`NaN`).\n"
        "- Baris dengan data hilang pada Y atau salah satu X **tidak diikutkan** dalam estimasi regresi (listwise deletion)."
    )
    ms = pd.DataFrame({"Variabel": [LABEL[k] for k in info["missing"].index], "Missing": info["missing"].values})
    ms["% Missing"] = (ms["Missing"] / info["baris"] * 100).round(1)
    st.dataframe(ms, hide_index=True)
    mp = info["missing_prov"]
    mp = mp.loc[mp.sum(axis=1) > 0, mp.sum(axis=0) > 0]
    if not mp.empty:
        st.caption("Missing per provinsi")
        st.dataframe(mp)

    st.subheader("Cek variabel identik atau terlalu mirip")
    _dr = data_reg
    _rows = []
    for x in VAR_X:
        _r = _dr[x].corr(_dr["Y"])
        if np.allclose(_dr[x].to_numpy(float), _dr["Y"].to_numpy(float)):
            _st = "Identik dengan Y"
        elif abs(_r) >= 0.999:
            _st = "Kembaran linear Y"
        elif abs(_r) >= 0.9:
            _st = "Korelasi sangat tinggi, periksa"
        else:
            _st = "Aman"
        _rows.append({"Variabel independen": LABEL[x], "Korelasi dengan Y": _r, "Status": _st})
    _cek = pd.DataFrame(_rows)
    if (_cek["Status"] == "Aman").all():
        st.success("Tidak ada variabel independen yang identik atau terlalu mirip dengan variabel dependen (Y).")
    else:
        st.error("Ada variabel independen yang identik atau sangat mirip dengan Y. Ini bisa membuat R² menggembung palsu.")
    st.dataframe(_cek.style.format({"Korelasi dengan Y": "{:.3f}"}), hide_index=True)

    _kor = _dr[VAR_X].corr()
    _pasang = [{"Variabel A": LABEL[a], "Variabel B": LABEL[b], "Korelasi": _kor.loc[a, b],
                "Status": "Identik" if np.allclose(_dr[a].to_numpy(float), _dr[b].to_numpy(float)) else "Sangat tinggi"}
               for i, a in enumerate(VAR_X) for b in VAR_X[i + 1:] if abs(_kor.loc[a, b]) >= 0.9]
    if _pasang:
        st.warning("Pasangan variabel independen berikut berkorelasi sangat tinggi (|r| >= 0,9). "
                   "Pertimbangkan salah satunya dikeluarkan, atau andalkan Ridge di menu Pembanding Model.")
        st.dataframe(pd.DataFrame(_pasang).style.format({"Korelasi": "{:.3f}"}), hide_index=True)
    else:
        st.success("Tidak ada pasangan variabel independen dengan korelasi >= 0,9 atau yang identik.")
    st.caption("Identik berarti nilainya sama persis; kembaran linear berarti |r| >= 0,999. "
               "Catatan: IPM (X3) disusun dari komponen pendidikan, umur harapan hidup, dan pengeluaran, "
               "sehingga wajar berkorelasi tinggi dengan X1, X2, dan X4.")


# ----------------------------------------------------------------------- kesimpulan
if menu == "Kesimpulan":
    st.subheader("Kesimpulan analisis")
    st.caption("Ringkasan otomatis dari seluruh tahap analisis; dapat diunduh untuk bahan laporan.")
    mt = metrik_model(model)
    lulus = lulus_asumsi(mt)
    sig = [x for x in VAR_X if model.pvalues[x] < ALPHA]
    var_b, _ = seleksi_backward(data_reg["Y"], data_reg[VAR_X], ALPHA)
    mb = metrik_model(sm.OLS(data_reg["Y"], sm.add_constant(data_reg[var_b])).fit())
    hasil_k, _, _ = bandingkan(data_reg[["Y"] + VAR_X], tuple(VAR_X), 5)
    kol = "R² CV 5-fold"
    best = hasil_k.loc[hasil_k[kol].idxmax()]
    r2_ols_cv = float(hasil_k.loc[0, kol])

    T = []
    T.append("### 1. Kecocokan model")
    T.append(f"Regresi linear berganda (OLS) dengan {mt['n']} kab/kota dan {len(VAR_X)} variabel independen. "
             f"Secara simultan model {'signifikan' if model.f_pvalue < ALPHA else 'tidak signifikan'} "
             f"(uji F, p = {fmt_p(float(model.f_pvalue))}). R² = {fmt_id(mt['r2'], 3)} dan Adjusted R² = {fmt_id(mt['adj'], 3)}, "
             f"artinya sekitar {fmt_id(mt['r2'] * 100, 1)}% variasi persentase penduduk miskin dijelaskan model, "
             f"sedangkan {fmt_id(100 - mt['r2'] * 100, 1)}% dipengaruhi faktor lain di luar model.")
    T.append("### 2. Variabel yang berpengaruh (uji t, taraf 5%)")
    if sig:
        for x in sig:
            T.append(f"- **{NAMA[x]} ({x})**: koefisien {model.params[x]:.4g}, "
                     f"{'menurunkan' if model.params[x] < 0 else 'menaikkan'} persentase penduduk miskin "
                     f"(p = {fmt_p(float(model.pvalues[x]))}).")
        T.append("Tidak signifikan: " + (", ".join(NAMA[x] for x in VAR_X if x not in sig) or "tidak ada") + ".")
    else:
        T.append("Tidak ada variabel yang signifikan secara parsial.")
    T.append("### 3. Uji asumsi klasik")
    for nama_u, ok in lulus.items():
        T.append(f"- {nama_u}: {'terpenuhi' if ok else 'tidak terpenuhi'}")
    T.append(f"(Shapiro-Wilk p = {fmt_p(mt['sh_p'])}; Breusch-Pagan p = {fmt_p(mt['bp_p'])}; "
             f"Durbin-Watson = {fmt_id(mt['dw'], 3)}; VIF maksimum = {fmt_id(mt['vif'], 2)}.)")
    saran = []
    if not lulus["Homoskedastisitas (Breusch-Pagan)"]:
        saran.append("Heteroskedastisitas terdeteksi: gunakan standard error robust (HC3) agar uji t tetap valid.")
    if not lulus["Normalitas (Shapiro-Wilk)"]:
        saran.append("Residual tidak normal: coba transformasi Y atau periksa observasi berpengaruh di menu Perbaikan Model; "
                     "pada sampel besar inferensi OLS umumnya masih cukup andal.")
    if not lulus["Multikolinearitas (VIF < 10)"]:
        saran.append("Multikolinearitas tinggi: pertimbangkan seleksi variabel atau gunakan Ridge.")
    if lulus.get("Linearitas (Ramsey RESET)") is False:
        saran.append("Bentuk fungsi linear kurang memadai: ada indikasi pola non-linear.")
    if saran:
        T.append("**Tindak lanjut yang disarankan:**")
        T += [f"- {x}" for x in saran]
    T.append("### 4. Seleksi variabel (backward elimination)")
    T.append(f"Model ringkas mempertahankan {len(var_b)} variabel ({', '.join(NAMA[x] for x in var_b)}) dengan "
             f"Adjusted R² = {fmt_id(mb['adj'], 3)} (model penuh {fmt_id(mt['adj'], 3)}) dan AIC "
             f"{fmt_id(mb['aic'], 1)} (model penuh {fmt_id(mt['aic'], 1)}).")
    T.append("### 5. Pembanding Ridge dan SVR")
    T.append("R² validasi silang 5-fold: " + "; ".join(
        f"{r_['Model']} = {fmt_id(r_[kol], 3)}" for _, r_ in hasil_k.iterrows()) + ".")
    if best["Model"].startswith("OLS") or best[kol] - r2_ols_cv < 0.03:
        T.append("Ridge dan SVR tidak memberi peningkatan berarti dibanding OLS, sehingga R² yang rendah lebih "
                 "disebabkan keterbatasan variabel independen, bukan bentuk model.")
    else:
        T.append(f"{best['Model']} memberi peningkatan R² validasi silang sebesar {fmt_id(best[kol] - r2_ols_cv, 3)} "
                 "dibanding OLS, menandakan adanya pola non-linear.")
    T.append("### 6. Kesimpulan")
    T.append(f"Model regresi linear berganda menjelaskan {fmt_id(mt['r2'] * 100, 1)}% variasi kemiskinan kab/kota. "
             f"Faktor yang signifikan: {', '.join(NAMA[x] for x in sig) if sig else 'tidak ada'}. "
             f"Asumsi klasik terpenuhi {sum(lulus.values())} dari {len(lulus)}"
             + ("; pelanggaran yang ada telah diberi tindak lanjut di atas." if saran else ".")
             + " Hasil ini menunjukkan hubungan statistik, bukan bukti sebab-akibat.")
    teks = "\n\n".join(T)
    st.markdown(teks)
    st.download_button("Unduh kesimpulan (.md)", teks.encode("utf-8"), "kesimpulan_regresi.md", "text/markdown")
