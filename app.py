"""
IonosHF — Simulateur de liaison HF Casablanca <-> navire pendant une éruption solaire.
Lancer :  python -m streamlit run app.py
"""
import inspect

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import models as m
from models import CLASSES, F_GRID, SCENARIOS, T_GRID, Params

st.set_page_config(page_title="IonosHF — Liaison HF Casablanca", page_icon="📡",
                   layout="wide", initial_sidebar_state="expanded")


# ------------------------------------------------------------------ compatibilité versions Streamlit
def stretch(fn):
    return {"width": "stretch"} if "width" in inspect.signature(fn).parameters else {"use_container_width": True}


W_BTN, W_CHART, W_DF = stretch(st.button), stretch(st.plotly_chart), stretch(st.dataframe)


def show(fig):
    st.plotly_chart(fig, **W_CHART)


# ------------------------------------------------------------------ style
st.markdown("""
<style>
.app-header{display:flex;justify-content:space-between;align-items:center;padding:1.1rem 1.6rem;
  background:linear-gradient(100deg,#0b1220 0%,#1e3a8a 55%,#2563eb 100%);border-radius:14px;color:#fff;margin-bottom:1rem}
.app-header h1{margin:0;font-size:1.75rem;font-weight:700;color:#fff}.app-header h1 span{color:#93c5fd}
.app-header .sub{font-size:.85rem;opacity:.9;margin-top:4px}
.badge{background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.25);padding:.25rem .7rem;
  border-radius:20px;font-size:.72rem;margin-left:.3rem}
.kpi{background:#fff;border:1px solid #e5e7eb;border-top:4px solid var(--c,#3b82f6);border-radius:10px;
  padding:.8rem .5rem;text-align:center;box-shadow:0 1px 3px rgba(0,0,0,.06)}
.kpi .l{font-size:.68rem;color:#6b7280;text-transform:uppercase;letter-spacing:1px;font-weight:600}
.kpi .v{font-size:1.75rem;font-weight:700;color:var(--c,#111827);margin:.15rem 0}
.kpi .u{font-size:.8rem;color:#6b7280}
.status{padding:.9rem 1.1rem;border-radius:10px;border-left:6px solid;font-weight:600;margin:.8rem 0}
.s-vert{background:#f0fdf4;border-color:#22c55e;color:#166534}
.s-orange{background:#fffbeb;border-color:#f59e0b;color:#92400e}
.s-rouge{background:#fef2f2;border-color:#ef4444;color:#991b1b}
.sec{font-size:1.05rem;font-weight:600;margin:1.3rem 0 .6rem;padding-bottom:.35rem;border-bottom:2px solid #3b82f6}
.note{background:#eff6ff;border-left:3px solid #3b82f6;padding:.6rem .9rem;border-radius:4px;
  font-size:.86rem;color:#1e3a8a;margin:.5rem 0}
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ état de session (clés = widgets)
PD = Params()
ADV = dict(foF2=PD.foF2, h_F=PD.h_F, h_D=PD.h_D, P_min=PD.P_min, G_t=PD.G_t, G_r=PD.G_r,
           L_misc=PD.L_misc, tau_r=PD.tau_r, tau_d=PD.tau_d, eta=PD.eta, L_D0=PD.L_D0, marge=PD.marge)
MAIN = dict(f=16.0, P=100, D=1400, classe="X1", t=60)
for k, v in {**ADV, **MAIN, "msg": None}.items():
    st.session_state.setdefault(k, v)


def get_params() -> Params:
    return Params(**{k: float(st.session_state[k]) for k in ADV})


# Les callbacks s'exécutent AVANT la création des widgets : seul endroit où modifier leurs clés.
def cb_reset():
    st.session_state.update(MAIN)
    st.session_state.msg = None


def cb_eruption():
    st.session_state.t = 69          # pic de l'éruption ≈ 13h09


def cb_optim():
    s, p = st.session_state, get_params()
    sol = m.optimiser(s.t - 60, s.D, s.classe, p)
    if sol:
        s.f, s.P, s.msg = sol["f"], int(sol["P"]), ("ok", sol)
    else:
        s.msg = ("ko", None)


def cb_scenario(sc):
    st.session_state.update(t=sc["t"], f=sc["f"], P=sc["P"], D=sc["D"], classe=sc["classe"], msg=None)
    if sc["opt"]:
        cb_optim()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### 📡 Paramètres d'émission")
    st.slider("Fréquence (MHz)", 3.0, 30.0, step=0.1, key="f", help="Bande HF. λ = 300/f (m)")
    st.slider("Puissance (W)", 10, 1000, step=10, key="P", help="Puissance de la station de Casablanca")
    st.slider("Distance navire (km)", 100, 3000, step=50, key="D")
    st.selectbox("Classe d'éruption (GOES)", list(CLASSES), key="classe")
    st.markdown("### 🎮 Contrôles")
    st.button("💥 Aller au pic de l'éruption (13h09)", on_click=cb_eruption, type="primary", **W_BTN)
    st.button("✨ Optimisation automatique", on_click=cb_optim, **W_BTN)
    st.button("🔄 Réinitialiser", on_click=cb_reset, **W_BTN)
    st.markdown("### 🎬 Scénarios S01–S09")
    for sc in SCENARIOS:
        st.button(f"{sc['id']} · {sc['label']}", key=f"b_{sc['id']}", on_click=cb_scenario, args=(sc,), **W_BTN)

# ------------------------------------------------------------------ paramètres avancés
p = get_params()
with st.expander("🔬 Paramètres physiques avancés", expanded=False):
    st.caption("Ionosphère (Casablanca, 33,57°N)")
    c = st.columns(3)
    c[0].slider("foF2 (MHz)", 2.0, 15.0, step=0.5, key="foF2", help="Diurne : 7–10 MHz")
    c[1].slider("h_F (km)", 200.0, 400.0, step=10.0, key="h_F", help="Diurne : 250–350 km")
    c[2].slider("h_D (km)", 60.0, 90.0, step=1.0, key="h_D", help="Intervient dans l'angle de traversée de la couche D")
    st.caption("Radio")
    c = st.columns(5)
    c[0].slider("Seuil récepteur (dBm)", -120.0, -80.0, step=1.0, key="P_min")
    c[1].slider("Gain antenne Casablanca (dBi)", -5.0, 15.0, step=0.5, key="G_t")
    c[2].slider("Gain antenne navire (dBi)", -5.0, 15.0, step=0.5, key="G_r")
    c[3].slider("Pertes diverses (dB)", 0.0, 10.0, step=0.5, key="L_misc")
    c[4].slider("Marge d'évanouissement (dB)", 0.0, 10.0, step=0.5, key="marge",
                help="Marge exigée par l'optimiseur (QSB). 0 dB = résultats du rapport.")
    st.caption("Éruption et absorption")
    c = st.columns(4)
    c[0].slider("τ_r montée (min)", 1.0, 30.0, step=1.0, key="tau_r")
    c[1].slider("τ_d décroissance (min)", 15.0, 180.0, step=5.0, key="tau_d")
    c[2].slider("Facteur de sécurité η", 0.80, 1.00, step=0.01, key="eta")
    c[3].slider("L_D0 à 16 MHz, 1400 km (dB)", 1.0, 20.0, step=0.1, key="L_D0")
    p = get_params()
    errs, warns = m.valider(p, st.session_state.D)
    for e in errs:
        st.error(e)
    for w in warns:
        st.warning(w)
    if not errs and not warns:
        st.success("✅ Paramètres dans les plages physiques valides.")
if errs:
    st.stop()

# ------------------------------------------------------------------ en-tête
st.markdown("""
<div class="app-header"><div><h1>📡 Ionos<span>HF</span></h1>
<div class="sub">Maintien d'une liaison HF Casablanca ↔ navire pendant une éruption solaire — saut unique sur la couche F2</div></div>
<div style="text-align:right"><span class="badge">📍 Casablanca 33,57°N · 7,59°W</span><span class="badge">🌊 Atlantique</span><div class="sub" style="margin-top:10px">Réalisé par : <b>Hajar Aabou</b></div></div></div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ calculs instantanés
s = st.session_state
f, P, D, classe = float(s.f), int(s.P), int(s.D), s.classe
tE = s.t - 60                                  # minutes depuis 13h
heure_txt = m.hfmt(s.t)
muf, fop = float(m.MUF(D, p)), float(m.f_max_op(D, p))
pr = float(m.P_r(tE, f, D, P, classe, p))
ld = float(m.L_D(tE, f, D, classe, p))
lfs = float(m.L_FS(f, D, p))
luf = m.LUF(tE, D, P, classe, p)
etat = m.etat(tE, f, D, P, classe, p)
marge = pr - p.P_min
OK_C, KO_C = "#16a34a", "#dc2626"

s_ = st.slider("🕐 Temps écoulé depuis 12h00 (min) — éruption à 13h00", 0, 300, step=1, key="t")
tE = s.t - 60
st.markdown(f"""<div class="note"><b>{m.hfmt(s.t)}</b> · classe <b>{classe}</b> · f = <b>{f:.1f} MHz</b> ·
P = <b>{P} W</b> · D = <b>{D} km</b> · trajet réel = {float(m.distance_trajet(D, p)):.0f} km ·
incidence F2 = {float(m.angle_incidence_F(D, p)):.1f}°</div>""", unsafe_allow_html=True)
if 0 <= tE < m.t_pic(p):
    st.info(f"⚠️ Phase de montée : le pic d'absorption est atteint à 13h{int(round(m.t_pic(p))):02d} (τ_r = {p.tau_r:.0f} min).")

# recalcul après éventuel déplacement du curseur temporel
heure_txt = m.hfmt(s.t)
pr = float(m.P_r(tE, f, D, P, classe, p))
ld = float(m.L_D(tE, f, D, classe, p))
luf = m.LUF(tE, D, P, classe, p)
etat = m.etat(tE, f, D, P, classe, p)
marge = pr - p.P_min
col_pr = OK_C if marge >= 0 else KO_C


def kpi(col, label, val, unit, color="#1e3a8a"):
    col.markdown(f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div>'
                 f'<div class="v">{val}</div><div class="u">{unit}</div></div>', unsafe_allow_html=True)


k = st.columns(6)
kpi(k[0], "MUF", f"{muf:.1f}", "MHz")
kpi(k[1], "f max op. (η·MUF)", f"{fop:.1f}", "MHz", "#2563eb")
kpi(k[2], "LUF", f"{luf:.1f}" if luf < 30 else ">30", "MHz", "#dc2626")
kpi(k[3], "Absorption D", f"{ld:.1f}", "dB", "#f59e0b")
kpi(k[4], "P reçue", f"{pr:.1f}", "dBm", col_pr)
kpi(k[5], "Marge", f"{marge:+.1f}", "dB", col_pr)

TXT = {"vert": "🟢 VERT — Liaison opérationnelle.",
       "orange": "🟠 ORANGE — Liaison coupée mais récupérable : une combinaison (f, P) admissible existe (voir « Optimisation auto »).",
       "rouge": "🔴 ROUGE — Liaison irrécupérable : aucune combinaison (f ≤ η·MUF, P ≤ P_max) ne satisfait le seuil."}
st.markdown(f'<div class="status s-{etat}">{TXT[etat]}</div>', unsafe_allow_html=True)

if s.msg:
    kind, sol = s.msg
    if kind == "ok":
        st.success(f"✅ Optimum : **{sol['f']:.1f} MHz / {sol['P']:.0f} W** → P_r = {sol['P_r']:.1f} dBm "
                   f"(puissance minimale respectant f ≤ η·MUF ; curseurs mis à jour).")
    else:
        st.error("❌ Aucune solution admissible à cet instant : la liaison ne peut pas être rétablie.")


# ------------------------------------------------------------------ séries temporelles (cache)
@st.cache_data(show_spinner=False)
def serie(f, P, D, classe, p):
    t = T_GRID
    return pd.DataFrame({
        "heure": 13 + t / 60, "t_min": t,
        "P_r_dBm": m.P_r(t, f, D, P, classe, p),
        "L_D_dB": m.L_D(t, f, D, classe, p),
        "L_FS_dB": float(m.L_FS(f, D, p)),
        "flux_X_Wm2": m.flux_X(t, classe, p),
        "N_e_m3": m.densite_electronique(t, classe, p),
        "LUF_MHz": m.LUF(t, D, P, classe, p),
        "LUF_Pmax_MHz": m.LUF(t, D, p.P_t_max, classe, p)})


@st.cache_data(show_spinner=False)
def carte(D, P, classe, p):
    t, fr = np.arange(-60, 241, 3.0), F_GRID[::2]
    z = m.P_r(t[None, :], fr[:, None], D, P, classe, p) - p.P_min
    return t, fr, np.where(fr[:, None] > m.f_max_op(D, p), np.nan, z)


@st.cache_data(show_spinner=False)
def traj(D, classe, p):
    return m.trajectoire_optimale(D, classe, p)


@st.cache_data(show_spinner=False)
def classes(D, p):
    return m.tableau_classes(D, p)


ser = serie(f, P, D, classe, p)
ser["L_tot_dB"] = ser.L_FS_dB + ser.L_D_dB + p.L_misc
ser["liaison_ok"] = (ser.P_r_dBm >= p.P_min) & (f <= fop)
TICKV = np.arange(12, 17.01, 0.5)
TICKT = [m.hfmt((h - 12) * 60) for h in TICKV]


def base(ytitle, height=340, **kw):
    fg = go.Figure()
    fg.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=30, b=10),
                     xaxis=dict(title="Heure locale", tickvals=TICKV, ticktext=TICKT),
                     yaxis_title=ytitle, legend=dict(orientation="h", y=-0.25), **kw)
    fg.add_vline(x=13, line_color="#f59e0b", line_dash="dot")
    fg.add_vline(x=12 + s.t / 60, line_color="#6b7280", line_dash="dot")
    return fg


tab1, tab2, tab3, tab4 = st.tabs(["📊 Tableau de bord", "🔬 Analyses avancées", "✅ Validation S01–S09", "📚 Théorie & limites"])

# ================================================================== TAB 1
with tab1:
    st.markdown('<div class="sec">📈 Fenêtre des fréquences utilisables</div>', unsafe_allow_html=True)
    fg = base("Fréquence (MHz)", 470, yaxis_range=[0, 30])
    x = ser.heure
    fg.add_scatter(x=x, y=np.full(len(x), fop), name=f"f max op. = η·MUF ({fop:.1f} MHz)", line=dict(color="#2563eb", width=2, dash="dash"))
    fg.add_scatter(x=x, y=np.minimum(ser.LUF_MHz, fop), name="Fenêtre utilisable", fill="tonexty",
                   fillcolor="rgba(34,197,94,.28)", line=dict(width=0), hoverinfo="skip")
    fg.add_scatter(x=x, y=ser.LUF_MHz, name=f"LUF ({P} W)", line=dict(color="#ef4444", width=3))
    fg.add_scatter(x=x, y=ser.LUF_Pmax_MHz, name=f"LUF ({p.P_t_max:.0f} W)", line=dict(color="#f97316", width=2, dash="dot"))
    fg.add_scatter(x=x, y=np.full(len(x), muf), name=f"MUF ({muf:.1f} MHz)", line=dict(color="#93c5fd", width=1, dash="dot"))
    fg.add_hline(y=f, line_color="#16a34a", line_width=2, annotation_text=f"f = {f:.1f} MHz")
    for a, b in m.segments(~ser.liaison_ok.values, ser.heure.values):
        fg.add_vrect(x0=a, x1=b, fillcolor="rgba(239,68,68,.12)", line_width=0)
    show(fg)
    st.caption("Zone rouge : liaison coupée avec les réglages actuels. Zone verte : fréquences utilisables (LUF ≤ f ≤ η·MUF).")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### 📡 Puissance reçue au navire")
        fg = base("P_r (dBm)")
        fg.add_scatter(x=ser.heure, y=ser.P_r_dBm, line=dict(color="#3b82f6", width=3), name="P_r")
        fg.add_hline(y=p.P_min, line_dash="dash", line_color="#ef4444", annotation_text=f"Seuil {p.P_min:.0f} dBm")
        show(fg)
    with c2:
        st.markdown("##### ☀️ Flux de rayons X (GOES)")
        fg = base("Flux (W/m²)", yaxis_type="log")
        fg.add_scatter(x=ser.heure, y=ser.flux_X_Wm2, line=dict(color="#f59e0b", width=3), fill="tozeroy",
                       fillcolor="rgba(245,158,11,.2)", name="F_X")
        show(fg)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### 🌐 Densité électronique couche D")
        fg = base("N_e (électrons/m³)", yaxis_type="log")
        fg.add_scatter(x=ser.heure, y=ser.N_e_m3, line=dict(color="#8b5cf6", width=3), name="N_e")
        show(fg)
    with c2:
        st.markdown("##### 📉 Affaiblissement total")
        fg = base("L_tot (dB)")
        fg.add_scatter(x=ser.heure, y=ser.L_FS_dB + 0 * ser.heure + p.L_misc, name="Espace libre + divers", stackgroup="a", line=dict(color="#ef4444"))
        fg.add_scatter(x=ser.heure, y=ser.L_D_dB, name="Couche D", stackgroup="a", line=dict(color="#f59e0b"))
        show(fg)

    st.markdown('<div class="sec">🌐 Trajet Casablanca → Navire (vue en coupe, hauteur virtuelle)</div>', unsafe_allow_html=True)
    fg = go.Figure()
    fg.add_hrect(y0=60, y1=90, fillcolor="#fca5a5", opacity=.35, line_width=0,
                 annotation_text=f"Couche D — absorption {ld:.1f} dB", annotation_position="top left")
    fg.add_hrect(y0=90, y1=150, fillcolor="#e0f2fe", opacity=.35, line_width=0, annotation_text="Couche E", annotation_position="top left")
    fg.add_hrect(y0=220, y1=400, fillcolor="#93c5fd", opacity=.35, line_width=0,
                 annotation_text=f"Couche F2 — foF2 = {p.foF2:.1f} MHz, MUF = {muf:.1f} MHz", annotation_position="top left")
    fg.add_scatter(x=[0, D / 2, D], y=[0, p.h_F, 0], mode="lines", line=dict(color="#2563eb", width=4), name="Trajet virtuel")
    fg.add_scatter(x=[0, D], y=[0, 0], mode="markers+text", marker=dict(size=14, color="#1e3a8a", symbol="square"),
                   text=["📡 Casablanca", f"🚢 Navire ({D} km)"], textposition="bottom center", name="Stations")
    fg.add_scatter(x=[D / 2], y=[p.h_F], mode="markers+text", marker=dict(size=14, color="#f59e0b", symbol="star"),
                   text=[f"i = {float(m.angle_incidence_F(D, p)):.1f}°"], textposition="top center", name="Réflexion F2")
    fg.update_layout(template="plotly_white", height=400, xaxis_title="Distance au sol depuis Casablanca (km)",
                     yaxis_title="Altitude (km)", yaxis_range=[-40, 430], legend=dict(orientation="h", y=-0.2),
                     margin=dict(l=10, r=10, t=10, b=10))
    show(fg)
    st.caption("Schéma : l'écartement vertical/horizontal n'est pas à l'échelle et la courbure terrestre n'est pas dessinée (elle est prise en compte dans les calculs).")

    st.markdown('<div class="sec">⚡ Bilan de liaison à l\'instant choisi</div>', unsafe_allow_html=True)
    Pt_dBm = 30 + 10 * np.log10(P)
    wf = go.Figure(go.Waterfall(
        x=["P émise", "Gains antennes", "Espace libre", "Couche D", "Pertes diverses", "P reçue"],
        measure=["absolute", "relative", "relative", "relative", "relative", "total"],
        y=[Pt_dBm, p.G_t + p.G_r, -lfs, -ld, -p.L_misc, 0],
        text=[f"{Pt_dBm:.1f}", f"{p.G_t + p.G_r:+.1f}", f"-{lfs:.1f}", f"-{ld:.1f}", f"-{p.L_misc:.1f}", f"{pr:.1f}"],
        connector=dict(line=dict(color="#9ca3af")),
        decreasing=dict(marker=dict(color="#ef4444")), increasing=dict(marker=dict(color="#22c55e")),
        totals=dict(marker=dict(color=col_pr))))
    wf.add_hline(y=p.P_min, line_dash="dash", line_color="#ef4444", annotation_text="Seuil récepteur")
    wf.update_layout(template="plotly_white", height=360, yaxis_title="dBm", margin=dict(l=10, r=10, t=10, b=10))
    show(wf)

    st.markdown('<div class="sec">📊 Périodes de fonctionnement / interruption (réglages actuels)</div>', unsafe_allow_html=True)
    seg_ok, seg_ko = m.segments(ser.liaison_ok.values, ser.heure.values), m.segments(~ser.liaison_ok.values, ser.heure.values)
    h2 = lambda h: m.hfmt((h - 12) * 60)
    c1, c2 = st.columns(2)
    c1.markdown("**✅ Liaison active**")
    for a, b in seg_ok:
        c1.write(f"- {h2(a)} → {h2(b)} ({(b - a) * 60:.0f} min)")
    c2.markdown("**❌ Liaison coupée**")
    for a, b in seg_ko:
        c2.write(f"- {h2(a)} → {h2(b)} ({(b - a) * 60:.0f} min)")
    if not seg_ko:
        c2.write("- aucune")
    st.download_button("⬇️ Exporter la simulation (CSV)", ser.drop(columns="liaison_ok").to_csv(index=False).encode("utf-8-sig"),
                       "ionoshf_simulation.csv", "text/csv")

# ================================================================== TAB 2
with tab2:
    st.markdown('<div class="sec">🗺️ Carte de la marge de liaison (fréquence × heure)</div>', unsafe_allow_html=True)
    t_, fr_, z_ = carte(D, P, classe, p)
    fg = go.Figure(go.Heatmap(x=13 + t_ / 60, y=fr_, z=z_, colorscale="RdYlGn", zmid=0, zmin=-40, zmax=40,
                              colorbar=dict(title="Marge (dB)")))
    fg.add_trace(go.Contour(x=13 + t_ / 60, y=fr_, z=z_, showscale=False, hoverinfo="skip",
                            contours=dict(start=0, end=0, size=1, coloring="none"), line=dict(color="black", width=2)))
    fg.add_hline(y=f, line_color="#1e3a8a", line_dash="dash", annotation_text=f"f = {f:.1f} MHz")
    fg.add_vline(x=13, line_color="#f59e0b", line_dash="dot")
    fg.update_layout(template="plotly_white", height=460, xaxis=dict(title="Heure locale", tickvals=TICKV, ticktext=TICKT),
                     yaxis_title="Fréquence (MHz)", margin=dict(l=10, r=10, t=10, b=10))
    show(fg)
    st.caption(f"Vert : P_r > seuil. Rouge : liaison impossible. Trait noir : marge 0 dB. Fréquences > η·MUF masquées. Puissance = {P} W.")

    st.markdown('<div class="sec">🛠️ Comparaison des stratégies d\'adaptation</div>', unsafe_allow_html=True)
    STRAT = {"Sans adaptation (16 MHz, 100 W)": "fixe", "Fréquence seule (100 W)": "frequence",
             "Puissance seule (16 MHz, ≤ 1000 W)": "puissance", "Fréquence + puissance": "optimal"}
    dur = {n: int((~m.disponibilite(k_, T_GRID, D, classe, p)).sum()) for n, k_ in STRAT.items()}
    fg = go.Figure(go.Bar(x=list(dur.values()), y=list(dur), orientation="h", text=[f"{v} min" for v in dur.values()],
                          marker_color=["#ef4444", "#f59e0b", "#f59e0b", "#22c55e"]))
    fg.update_layout(template="plotly_white", height=250, xaxis_title=f"Durée totale de coupure — éruption {classe}, D = {D} km (min)",
                     margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"))
    show(fg)
    tj = traj(D, classe, p)
    fg = make_subplots(specs=[[{"secondary_y": True}]])
    fg.add_scatter(x=tj.heure, y=tj.f_opt, name="f optimale (MHz)", line=dict(color="#2563eb", width=3), secondary_y=False)
    fg.add_scatter(x=tj.heure, y=tj.P_opt, name="P optimale (W)", line=dict(color="#f97316", width=3), secondary_y=True)
    fg.add_vline(x=13, line_color="#f59e0b", line_dash="dot")
    fg.update_layout(template="plotly_white", height=330, margin=dict(l=10, r=10, t=10, b=10),
                     xaxis=dict(title="Heure locale", tickvals=TICKV, ticktext=TICKT), legend=dict(orientation="h", y=-0.25))
    fg.update_yaxes(title_text="Fréquence (MHz)", secondary_y=False)
    fg.update_yaxes(title_text="Puissance (W)", secondary_y=True)
    show(fg)
    st.caption("Consigne optimale instant par instant (trou = aucune solution : voyant rouge). L'optimiseur minimise la puissance, "
               "puis retient la fréquence la plus haute.")

    st.markdown('<div class="sec">☀️ Comparaison des classes d\'éruption (au pic)</div>', unsafe_allow_html=True)
    st.dataframe(classes(D, p), hide_index=True, **W_DF)

# ================================================================== TAB 3
with tab3:
    st.markdown('<div class="sec">✅ Validation automatique des scénarios (calculés avec les paramètres actuels)</div>', unsafe_allow_html=True)
    dfv = pd.DataFrame([m.evaluer_scenario(sc, p) for sc in SCENARIOS])
    ICON = {"vert": "🟢 vert", "orange": "🟠 orange", "rouge": "🔴 rouge"}
    dfv["Voyant"] = dfv["Voyant"].map(ICON)
    st.dataframe(dfv, hide_index=True, **W_DF)
    st.download_button("⬇️ Exporter le tableau (CSV)", dfv.to_csv(index=False).encode("utf-8-sig"), "scenarios_S01_S09.csv", "text/csv")
    st.markdown("""<div class="note"><b>Lecture.</b> S03→S05 sont évalués <b>au pic</b> de l'éruption : c'est là que les stratégies
    se distinguent. S07 montre que la MUF <b>augmente</b> avec la distance (incidence plus rasante) mais que l'absorption D
    augmente aussi (traversée plus oblique, trajet plus long).</div>""", unsafe_allow_html=True)

# ================================================================== TAB 4
with tab4:
    st.markdown("##### Équations")
    st.latex(r"i_F=\arctan\frac{R_T\sin\alpha_1}{R_T+h_F-R_T\cos\alpha_1},\quad \alpha_1=\frac{D}{2R_T}\qquad MUF=\frac{f_oF2}{\cos i_F}\quad(\text{NBS 80})")
    st.latex(r"F_X(t)=F_{X0}+(F_{X,pic}-F_{X0})\,g(t),\quad g(t)=\frac{e^{-t/\tau_d}-e^{-t/\tau_r}}{e^{-t_p/\tau_d}-e^{-t_p/\tau_r}},\quad t_p=\frac{\tau_r\tau_d}{\tau_d-\tau_r}\ln\frac{\tau_d}{\tau_r}")
    st.latex(r"N_e(t)=N_{e0}\sqrt{F_X(t)/F_{X0}}\qquad(\text{équilibre production}=\alpha N_e^2)")
    st.latex(r"L_D(t,f,D)=L_{D0}\,\frac{N_e(t)}{N_{e0}}\left(\frac{f_0}{f}\right)^2\frac{\sec i_D(D)}{\sec i_D(D_{ref})}\qquad(\text{Davies 1990})")
    st.latex(r"L_{FS}=32{,}44+20\log_{10}f_{MHz}+20\log_{10}d_{km}\quad(\text{ITU-R P.525})")
    st.latex(r"P_r=P_t+G_t+G_r-L_{FS}-L_D-L_{misc}\ \ge\ P_{min}")
    st.markdown("""
##### Hypothèses de calibration
- **L_D0 = 3,6 dB** est une hypothèse de calibration : elle impose LUF ≈ 5 MHz au calme (P_t = 100 W, P_min = −100 dBm). Ce n'est pas une mesure.
- **N_e0 = 10⁹ m⁻³** : ordre de grandeur diurne de la couche D (≈ 10³ cm⁻³) ; il n'influence pas le bilan, seul le rapport N_e/N_e0 compte.
- Le facteur **sec i_D** utilise la hauteur h_D et la géométrie sphérique ; il vaut 1 à D = 1400 km.

##### Limites du modèle
- Ionosphère horizontalement homogène ; couche F2 inchangée pendant l'éruption ; un seul saut.
- Loi d'absorption en 1/f² (la correction gyromagnétique 1/(f+f_L)² et l'angle zénithal solaire sont négligés).
- Seuil de réception fixe : pas de bruit atmosphérique/galactique (ITU-R P.372), pas d'évanouissements (utiliser la marge).
- L'éruption est supposée éclairer tout le trajet simultanément.
- Pour une étude opérationnelle : ITU-R P.533 + données d'ionosondes.

##### Références
ITU-R P.533-14 · ITU-R P.525 · Davies K., *Ionospheric Radio* (1990) · NBS Monograph 80 (1965) · NOAA SWPC D-RAP · Bilitza D., IRI (2016)
""")

st.markdown("---")
st.caption("IonosHF — Simulateur de liaison HF Casablanca ↔ Navire · ITU-R P.533 · NOAA D-RAP · IRI  |  Réalisé par : Hajar Aabou")