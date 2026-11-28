# -*- coding: utf-8 -*-
"""Simulador de portafolios (educativo). Ejecutar:  streamlit run app.py"""
import io
import os

import numpy as np
import pandas as pd
import plotly.express as pe
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.optimize import minimize

st.set_page_config(page_title="Simulador de portafolios", page_icon="📈", layout="wide")
AQUI = os.path.dirname(os.path.abspath(__file__))
CSV_BASE = os.path.join(AQUI, "precios_reales_TIF.csv")

META = {  # ticker: (clase, nombre)
    "BIL": ("Renta fija", "Letras del Tesoro 1-3m"), "IEF": ("Renta fija", "Bonos del Tesoro 7-10a"),
    "EMB": ("Renta fija", "Bonos soberanos emergentes"), "BAP": ("Renta variable", "Credicorp"),
    "SCCO": ("Renta variable", "Southern Copper"), "MSFT": ("Renta variable", "Microsoft"),
    "JNJ": ("Renta variable", "Johnson & Johnson"), "KO": ("Renta variable", "Coca-Cola"),
    "NVS": ("Renta variable", "Novartis"), "VEA": ("Renta variable", "ETF desarrollados ex-EE.UU."),
    "VOO": ("Renta variable", "ETF S&P 500"), "GLD": ("Alternativos", "Oro"),
}
PROPUESTO = {"BIL": .25, "IEF": .128, "KO": .12, "JNJ": .12, "BAP": .10, "GLD": .10, "MSFT": .087, "VOO": .062, "NVS": .033}
# Choques ILUSTRATIVOS (% a 12 meses): primero por ticker, si no por clase. Son editables en la app.
ESC = {
    "Crisis financiera global": {"Renta variable": -28, "Renta fija": 2, "Alternativos": 6, "EMB": -12, "BAP": -38, "SCCO": -40},
    "Choque local (Perú)": {"Renta variable": -2, "Renta fija": 0, "Alternativos": 3, "EMB": -6, "BAP": -25, "SCCO": -15},
    "Alza de tasas e inflación": {"Renta variable": -8, "Renta fija": -3, "Alternativos": 2, "BIL": 1, "IEF": -10, "EMB": -9},
    "Expansión y boom de metales": {"Renta variable": 14, "Renta fija": 3, "Alternativos": 5, "BAP": 18, "SCCO": 35},
}
clase = lambda t: META.get(t, ("Renta variable", t))[0]
nombre = lambda t: META.get(t, ("", t))[1]


# ---------------------------------------------------------------- datos
@st.cache_data(show_spinner=False)
def leer_csv(b: bytes):
    df = pd.read_csv(io.BytesIO(b), sep=None, engine="python", index_col=0)
    df.index = pd.to_datetime(df.index, dayfirst=True)
    return df.sort_index().apply(pd.to_numeric, errors="coerce").dropna(how="all")


@st.cache_data(show_spinner="Descargando precios de Yahoo Finance...", ttl=3600)
def bajar(tickers: tuple, anios: int):
    import yfinance as yf
    d = yf.download(list(tickers), period=f"{anios}y", interval="1mo", auto_adjust=True, progress=False, threads=False)["Close"]
    if isinstance(d, pd.Series):
        d = d.to_frame(tickers[0])
    return d.dropna()


# ---------------------------------------------------------------- matemática
@st.cache_data(show_spinner=False)
def optimizar(m, C, rf, idx_rf, wmax, rf_min, cap, obj, tgt=None):
    n = len(m)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    if idx_rf and rf_min > 0:
        cons.append({"type": "ineq", "fun": lambda w: w[list(idx_rf)].sum() - rf_min})
    if cap:
        cons.append({"type": "ineq", "fun": lambda w: cap ** 2 - w @ C @ w})
    if tgt is not None:
        cons.append({"type": "eq", "fun": lambda w: w @ m - tgt})
    f = {"sharpe": lambda w: -(w @ m - rf) / np.sqrt(w @ C @ w + 1e-12),
         "var": lambda w: w @ C @ w, "ret": lambda w: -(w @ m)}[obj]
    r = minimize(f, np.full(n, 1 / n), method="SLSQP", bounds=[(0, wmax)] * n, constraints=cons, options={"maxiter": 500})
    return r.x if r.success else None


@st.cache_data(show_spinner=False)
def frontera(m, C, idx_rf, wmax, rf_min, k=25):
    a = optimizar(m, C, 0, idx_rf, wmax, rf_min, None, "var")
    b = optimizar(m, C, 0, idx_rf, wmax, rf_min, None, "ret")
    if a is None or b is None:
        return None
    out = [a] + [w for tg in np.linspace(a @ m, b @ m, k)[1:-1]
                 if (w := optimizar(m, C, 0, idx_rf, wmax, rf_min, None, "var", tg)) is not None] + [b]
    return np.array(out)


def stats(w, m, C, rf):
    r, v = float(w @ m), float(np.sqrt(w @ C @ w))
    return r, v, (r - rf) / v if v > 0 else np.nan


# ---------------------------------------------------------------- barra lateral
st.title("📈 Simulador de portafolios")
st.caption("Herramienta educativa: no constituye asesoría financiera. Rentabilidades pasadas no garantizan resultados futuros.")
with st.sidebar:
    st.header("1. Datos")
    fuente = st.radio("Fuente de precios", ["Archivo del proyecto", "Subir mi CSV", "Yahoo Finance"])
    if fuente == "Archivo del proyecto":
        P = leer_csv(open(CSV_BASE, "rb").read())
    elif fuente == "Subir mi CSV":
        up = st.file_uploader("CSV mensual (primera columna = fecha)", type="csv")
        if up is None:
            st.info("Sube un CSV para continuar."); st.stop()
        P = leer_csv(up.getvalue())
    else:
        txt = st.text_input("Tickers separados por coma", "BIL,IEF,EMB,BAP,SCCO,MSFT,JNJ,KO,NVS,VEA,GLD,VOO")
        P = bajar(tuple(t.strip().upper() for t in txt.split(",") if t.strip()), st.slider("Años", 2, 10, 5))
    tick = st.multiselect("Activos", list(P.columns), default=list(P.columns))
    st.header("2. Supuestos")
    rf = st.number_input("Tasa libre de riesgo (% anual)", 0.0, 15.0, 3.8, 0.1) / 100
    lam = st.slider("Encogimiento de retornos esperados (%)", 0, 100, 30,
                    help="0% = usar el promedio histórico tal cual; 100% = todos los activos con el mismo retorno esperado.") / 100
    st.header("3. Política de inversión")
    wmax = st.slider("Peso máximo por activo (%)", 5, 100, 25) / 100
    rf_min = st.slider("Mínimo en renta fija (%)", 0, 80, 30) / 100
    cap = st.slider("Tope de volatilidad anual (%)", 3.0, 30.0, 8.0, 0.5) / 100

if len(tick) < 2:
    st.warning("Elige al menos 2 activos."); st.stop()
P = P[tick].dropna()
n = len(tick)
if wmax * n < 1:
    st.error("Con ese peso máximo no se puede sumar 100%. Súbelo o agrega activos."); st.stop()
R = P.pct_change().dropna()
mu_h = R.mean() * 12
mu = (1 - lam) * mu_h + lam * mu_h.mean()
S = R.cov() * 12
m, C = mu.values, S.values
vol_i = np.sqrt(np.diag(C))
idx_rf = tuple(i for i, t in enumerate(tick) if clase(t) == "Renta fija")

w_sh = optimizar(m, C, rf, idx_rf, wmax, rf_min, cap, "sharpe")
w_mv = optimizar(m, C, rf, idx_rf, wmax, rf_min, None, "var")
w_eq = np.full(n, 1 / n)
rv = [i for i, t in enumerate(tick) if clase(t) == "Renta variable"]
w_64 = w_eq.copy()
if rv and idx_rf:
    w_64 = np.zeros(n); w_64[rv] = .6 / len(rv); w_64[list(idx_rf)] = .4 / len(idx_rf)
presets = {"Personalizado": None, "Propuesto (tesis)": np.array([PROPUESTO.get(t, 0) for t in tick]),
           "Equiponderado": w_eq, "Referencia 60/40": w_64}
if w_mv is not None: presets["Mínima varianza"] = w_mv
if w_sh is not None: presets["Máx. Sharpe con mi política"] = w_sh

t1, t2, t3, t4, t5 = st.tabs(["1 · Activos", "2 · Simulador", "3 · Optimizador", "4 · Estrés y backtest", "5 · Exportar"])

# ---------------------------------------------------------------- 1. activos
with t1:
    base = P / P.iloc[0] * 100
    fig = go.Figure([go.Scatter(x=base.index, y=base[t], name=t, hovertemplate=f"{nombre(t)}<br>%{{x|%b %Y}}: %{{y:.0f}}<extra></extra>") for t in tick])
    fig.update_layout(title="Precios (base 100). Clic en la leyenda para ocultar un activo; doble clic para aislarlo", yaxis_title="Índice", hovermode="x unified", height=450)
    st.plotly_chart(fig)
    tabla = pd.DataFrame({"Nombre": [nombre(t) for t in tick], "Clase": [clase(t) for t in tick], "Retorno histórico %": mu_h.values * 100,
                          "Retorno usado %": m * 100, "Volatilidad %": vol_i * 100, "Sharpe": (m - rf) / vol_i}, index=tick).round(2)
    st.dataframe(tabla)
    fc = pe.imshow(R.corr(), zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f", title="Correlaciones de retornos mensuales")
    fc.update_layout(height=550)
    st.plotly_chart(fc)
    with st.expander("📘 Qué aprender aquí"):
        st.markdown("- **Retorno y riesgo** van juntos: busca activos arriba y a la izquierda (más retorno por unidad de riesgo).\n"
                    "- **Correlación baja o negativa** = mejor diversificación. Dos activos con correlación 0.9 se comportan casi igual.\n"
                    "- **El retorno histórico no es el futuro:** un activo que se disparó en la muestra (p. ej. SCCO o BAP) infla su retorno esperado y atrae al optimizador. Por eso existe el control de *encogimiento* en la barra lateral.")

# ---------------------------------------------------------------- 2. simulador
with t2:
    izq, der = st.columns([1, 2])
    for t in tick:
        st.session_state.setdefault(f"w_{t}", 0.0)
    with izq:
        sel = st.selectbox("Punto de partida", list(presets))
        if sel != "Personalizado" and st.session_state.get("_prev") != sel:
            for t, v in zip(tick, presets[sel]):
                st.session_state[f"w_{t}"] = float(round(v * 100, 1))
        st.session_state["_prev"] = sel
        for t in tick:
            st.slider(f"{t} · {nombre(t)}", 0.0, 100.0, step=0.5, key=f"w_{t}")
    raw = np.array([st.session_state[f"w_{t}"] for t in tick])
    wn = raw / raw.sum() if raw.sum() > 0 else w_eq
    r_p, v_p, s_p = stats(wn, m, C, rf)
    with izq:
        st.caption(f"Suma de sliders: {raw.sum():.1f}% (se normaliza a 100%)")
    with der:
        a, b, c, d = st.columns(4)
        a.metric("Retorno esperado", f"{r_p:.1%}"); b.metric("Volatilidad", f"{v_p:.1%}")
        c.metric("Sharpe", f"{s_p:.2f}"); d.metric("Peor año probable (95%)", f"{r_p - 1.645 * v_p:.1%}")
        rc = wn * (C @ wn) / (wn @ C @ wn) * 100
        fb = go.Figure([go.Bar(name="Peso (%)", x=tick, y=wn * 100), go.Bar(name="Contribución al riesgo (%)", x=tick, y=rc)])
        fb.update_layout(barmode="group", title="Peso vs. contribución al riesgo", height=350)
        st.plotly_chart(fb)
        prom = float(wn @ vol_i)
        fd = go.Figure(go.Bar(x=["Promedio ponderado de volatilidades", "Volatilidad real del portafolio"], y=[prom * 100, v_p * 100],
                              marker_color=["#999", "#1f4e79"], text=[f"{prom:.1%}", f"{v_p:.1%}"]))
        fd.update_layout(title=f"Efecto de la diversificación: reduces {(prom - v_p) * 100:.1f} puntos de riesgo", yaxis_title="%", height=330)
        st.plotly_chart(fd)
        ok = lambda c_: "✅" if c_ else "❌"
        st.markdown(f"**Cumple tu política:** {ok(v_p <= cap + 1e-6)} volatilidad ≤ {cap:.1%} · "
                    f"{ok(wn[list(idx_rf)].sum() >= rf_min - 1e-6 if idx_rf else True)} renta fija ≥ {rf_min:.0%} · {ok(wn.max() <= wmax + 1e-6)} máx. por activo ≤ {wmax:.0%}")
    with st.expander("📘 Qué aprender aquí"):
        st.markdown("- Un activo con **peso pequeño puede aportar mucho riesgo** si es volátil y está poco diversificado: compara las dos barras.\n"
                    "- Si la volatilidad del portafolio es menor que el promedio ponderado, la diferencia es **el beneficio de diversificar**.\n"
                    "- Prueba mover un solo slider y observa qué pasa con el Sharpe: más retorno no siempre mejora la relación retorno/riesgo.")

# ---------------------------------------------------------------- 3. optimizador
with t3:
    nsim = st.slider("Portafolios aleatorios a simular", 1000, 30000, 8000, 1000)
    W = np.random.default_rng(42).dirichlet(np.full(n, 0.7), nsim)
    sr, sv = W @ m, np.sqrt(np.einsum("ij,jk,ik->i", W, C, W))
    ssh = (sr - rf) / sv
    cumple = (W.max(1) <= wmax) & (sv <= cap) & ((W[:, list(idx_rf)].sum(1) >= rf_min) if idx_rf else True)
    F = frontera(m, C, idx_rf, wmax, rf_min)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=sv[~cumple] * 100, y=sr[~cumple] * 100, mode="markers", name="No cumplen la política", marker=dict(size=4, color="#d0d0d0")))
    fig.add_trace(go.Scattergl(x=sv[cumple] * 100, y=sr[cumple] * 100, mode="markers", name="Cumplen la política",
                               marker=dict(size=5, color=ssh[cumple], colorscale="Viridis", showscale=True, colorbar=dict(title="Sharpe"))))
    if F is not None:
        fv = np.sqrt(np.einsum("ij,jk,ik->i", F, C, F))
        fig.add_trace(go.Scatter(x=fv * 100, y=(F @ m) * 100, mode="lines", name="Frontera eficiente (restringida)", line=dict(color="#c62828", width=3)))
    xs = np.array([0, vol_i.max() * 1.1]); mkt = w_sh if w_sh is not None else w_eq
    sh_mkt = (mkt @ m - rf) / np.sqrt(mkt @ C @ mkt)
    fig.add_trace(go.Scatter(x=xs * 100, y=(rf + sh_mkt * xs) * 100, mode="lines", name="Línea del mercado de capitales", line=dict(dash="dash", color="#2e7d32")))
    fig.add_trace(go.Scatter(x=vol_i * 100, y=m * 100, mode="markers+text", text=tick, textposition="top center", name="Activos individuales", marker=dict(color="black", size=8)))
    fig.add_trace(go.Scatter(x=[v_p * 100], y=[r_p * 100], mode="markers", name="Mi portafolio (pestaña 2)", marker=dict(symbol="star", size=18, color="#c62828", line=dict(width=1, color="black"))))
    if w_sh is not None:
        r_s, v_s, _ = stats(w_sh, m, C, rf)
        fig.add_trace(go.Scatter(x=[v_s * 100], y=[r_s * 100], mode="markers", name="Máx. Sharpe con mi política", marker=dict(symbol="diamond", size=14, color="#2e7d32", line=dict(width=1, color="black"))))
    fig.add_vline(x=cap * 100, line_dash="dot", line_color="gray", annotation_text="tope de volatilidad")
    fig.update_layout(title="Monte Carlo y frontera eficiente", xaxis_title="Volatilidad anual (%)", yaxis_title="Retorno esperado anual (%)", height=600)
    st.plotly_chart(fig)
    if w_sh is not None:
        st.success("Máx. Sharpe con tu política: " + ", ".join(f"{t} {w:.1%}" for t, w in sorted(zip(tick, w_sh), key=lambda z: -z[1]) if w > 0.005))
    else:
        st.error("No hay portafolio factible con esa política: relaja el tope de volatilidad o el mínimo en renta fija.")
    if F is not None:
        fa = go.Figure([go.Scatter(x=fv * 100, y=F[:, i] * 100, stackgroup="u", name=t) for i, t in enumerate(tick)])
        fa.update_layout(title="Cómo cambia la composición a lo largo de la frontera", xaxis_title="Volatilidad de la frontera (%)", yaxis_title="Composición (%)", height=420)
        fa.add_vline(x=cap * 100, line_dash="dash", line_color="black")
        st.plotly_chart(fa)
    with st.expander("📘 Qué aprender aquí"):
        st.markdown("- Cada punto es un portafolio con pesos aleatorios. **Ninguno supera la frontera**: ese es el mejor retorno posible para cada nivel de riesgo.\n"
                    "- Los puntos grises incumplen tu política; los de color la cumplen. **Una política más estricta recorta las opciones** (y la frontera).\n"
                    "- Mueve el tope de volatilidad en la barra lateral y mira cómo cambia la composición óptima.")

# ---------------------------------------------------------------- 4. estrés y backtest
carteras = {"Mi portafolio": wn, "Referencia 60/40": w_64, "Equiponderado": w_eq}
if w_mv is not None: carteras["Mínima varianza"] = w_mv
if w_sh is not None: carteras["Máx. Sharpe (política)"] = w_sh
with t4:
    cap0 = st.number_input("Capital inicial (US$)", 1000, 10_000_000, 20000, 1000)
    val = cap0 * (1 + pd.DataFrame({k: R.values @ v for k, v in carteras.items()}, index=R.index)).cumprod()
    val = pd.concat([pd.DataFrame([[cap0] * len(carteras)], index=[P.index[0]], columns=val.columns), val])
    dd = (val / val.cummax() - 1) * 100
    fb = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.62, .38], vertical_spacing=.06)
    for k in val:
        fb.add_trace(go.Scatter(x=val.index, y=val[k], name=k, legendgroup=k), row=1, col=1)
        fb.add_trace(go.Scatter(x=dd.index, y=dd[k], name=k, legendgroup=k, showlegend=False), row=2, col=1)
    fb.update_yaxes(title_text="Valor (US$)", row=1, col=1); fb.update_yaxes(title_text="Caída desde el máximo (%)", row=2, col=1)
    fb.update_layout(title="Backtest dentro de la muestra (pesos constantes, rebalanceo mensual)", height=650, hovermode="x unified")
    st.plotly_chart(fb)
    anios = len(R) / 12
    met = pd.DataFrame({k: {"Retorno anual (CAGR) %": ((val[k].iloc[-1] / cap0) ** (1 / anios) - 1) * 100,
                            "Volatilidad %": (R.values @ v).std(ddof=1) * 12 ** .5 * 100, "Máx. caída %": dd[k].min()} for k, v in carteras.items()}).T.round(2)
    st.dataframe(met)
    st.subheader("Pruebas de estrés (editables)")
    st.caption("Choques ilustrativos a 12 meses por activo (%). Cámbialos para crear tu propio escenario.")
    sh0 = pd.DataFrame({t: [ESC[e].get(t, ESC[e].get(clase(t), 0)) for e in ESC] for t in tick}, index=list(ESC)).astype(float)
    sh = st.data_editor(sh0)
    est = pd.DataFrame({k: (sh.values / 100) @ v * 100 for k, v in carteras.items()}, index=sh.index)
    fe = pe.bar(est.reset_index().melt("index"), x="index", y="value", color="variable", barmode="group",
                labels={"index": "", "value": "Retorno a 12 meses (%)", "variable": ""}, title="Pruebas de estrés")
    st.plotly_chart(fe)
    with st.expander("📘 Qué aprender aquí"):
        st.markdown("- El **drawdown** mide cuánto duele caer desde el máximo: dos portafolios con el mismo retorno pueden tener caídas muy distintas.\n"
                    "- El estrés muestra **qué pasa si la correlación y los precios se comportan mal**, algo que la volatilidad histórica no captura.\n"
                    "- El backtest es *dentro de la muestra*: los pesos se eligieron mirando esos mismos datos, así que luce mejor de lo que sería fuera de ella.")

# ---------------------------------------------------------------- 5. exportar
with t5:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame({"Activo": tick, "Nombre": [nombre(t) for t in tick], "Clase": [clase(t) for t in tick], "Peso %": wn * 100}).to_excel(xw, sheet_name="Pesos", index=False)
        pd.DataFrame({"Retorno esperado": [r_p], "Volatilidad": [v_p], "Sharpe": [s_p], "Tasa libre de riesgo": [rf]}).to_excel(xw, sheet_name="Metricas", index=False)
        tabla.to_excel(xw, sheet_name="Activos"); met.to_excel(xw, sheet_name="Backtest"); est.to_excel(xw, sheet_name="Estres")
    st.download_button("⬇️ Descargar resultados en Excel", buf.getvalue(), "portafolio_resultados.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.caption("Incluye pesos, métricas, estadísticas de activos, backtest y estrés con tus supuestos actuales.")
