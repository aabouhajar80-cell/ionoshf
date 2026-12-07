"""
Mini-projet 17 — Électromagnétisme · Réalisé par Hajar Aabou · ENSA · Décembre 2026
IonosHF — Simulateur de liaison HF Casablanca <-> navire pendant une éruption solaire.
Lancer :  python -m streamlit run app.py

Organisation du fichier
  1. Configuration, style et état de session (clés des widgets)
  2. Callbacks des boutons (modifient les widgets avant leur création)
  3. Barre latérale : curseurs, sélecteur de classe, boutons, scénarios S01–S09
  4. Calculs instantanés, indicateurs (MUF, LUF, P_r, marge), voyants
  5. Onglets : tableau de bord · analyses avancées · validation S01–S09 · théorie et limites
Le modèle physique est dans models.py (fonctions pures, vectorisées).
"""
import inspect

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import models1 as m
from models1 import CLASSES, F_GRID, SCENARIOS, T_GRID, Params

st.set_page_config(page_title="IonosHF — Liaison HF Casablanca", page_icon="📡",
                   layout="wide", initial_sidebar_state="expanded")


# ------------------------------------------------------------------ compatibilité versions Streamlit
def stretch(fn):
    """Paramètre de largeur compatible avec les anciennes et nouvelles versions de Streamlit."""
    return {"width": "stretch"} if "width" in inspect.signature(fn).parameters else {"use_container_width": True}


W_BTN, W_CHART, W_DF = stretch(st.button), stretch(st.plotly_chart), stretch(st.dataframe)


def show(fig):
    """Affiche une figure Plotly sur toute la largeur."""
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
MAIN = dict(f=16.0, P=100, D=1400, classe="X1", t=60, eruption=False)
for k, v in {**ADV, **MAIN, "msg": None}.items():
    st.session_state.setdefault(k, v)


def get_params() -> Params:
    """Construit l'objet Params à partir des curseurs avancés."""
    return Params(**{k: float(st.session_state[k]) for k in ADV})


# Les callbacks s'exécutent AVANT la création des widgets : seul endroit où modifier leurs clés.
def cb_reset():
    """Bouton Réinitialiser : conditions normales, sans éruption, paramètres avancés par défaut."""
    st.session_state.update({**ADV, **MAIN})      # réinitialise aussi les paramètres avancés
    st.session_state.msg = None


def cb_eruption():
    """Bouton Déclencher : relance l'éruption depuis la configuration initiale (16 MHz, 100 W) au pic calculé."""
    st.session_state.update(f=MAIN["f"], P=MAIN["P"], msg=None)   # retour à la configuration initiale (16 MHz, 100 W)
    st.session_state.eruption = True
    st.session_state.t = 60 + int(round(m.t_pic(get_params())))   # on se place au pic calculé (≈ 13h09)


def cb_optim():
    """Bouton Optimisation : applique la solution (f, P) de puissance minimale si elle existe."""
    s, p = st.session_state, get_params()
    sol = m.optimiser(s.t - 60, s.D, s.classe, p)
    if sol:
        s.f, s.P, s.msg = sol["f"], int(sol["P"]), ("ok", sol)
    else:
        s.msg = ("ko", None)


def cb_scenario(sc):
    """Charge un scénario S01–S09 (temps, f, P, D, classe, éruption, optimisation)."""
    t_sc = 60 + int(round(m.t_pic(get_params()))) if sc.get("pic") else sc["t"]
    st.session_state.update(t=t_sc, f=sc["f"], P=sc["P"], D=sc["D"], classe=sc["classe"], eruption=sc.get("eruption", True), msg=None)
    if sc["opt"]:
        cb_optim()


st.session_state.setdefault("msg_t", None)


def cb_t_set(val):
    """Place le curseur temporel (minutes depuis 12h00) ; 'pic' = pic de l'éruption calculé."""
    st.session_state.msg_t = None
    st.session_state.t = 60 + int(round(m.t_pic(get_params()))) if val == "pic" else int(val)


def cb_t_shift(delta):
    """Avance ou recule l'heure simulée de delta minutes (bornée à 12h00–17h00)."""
    st.session_state.msg_t = None
    st.session_state.t = int(min(300, max(0, st.session_state.t + delta)))


def cb_jump(kind):
    """Saute à la première coupure ou au rétablissement, pour les réglages (f, P, D, classe) actuels."""
    s, p = st.session_state, get_params()
    cl = s.classe if s.eruption else "Aucune"
    ok = (m.P_r(T_GRID, s.f, s.D, s.P, cl, p) >= p.P_min) & (s.f <= m.f_max_op(s.D, p))
    seg = m.segments(~ok, T_GRID)
    if not seg:
        s.msg_t = "Aucune coupure avec les réglages actuels."
        return
    s.msg_t = None
    s.t = int(min(300, 60 + (seg[0][0] if kind == "coupure" else seg[-1][1] + 1)))


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### 📡 Paramètres d'émission")
    st.slider("Fréquence (MHz)", 3.0, 30.0, step=0.1, key="f", help="Bande HF. λ = 300/f (m)")
    st.slider("Puissance (W)", 10, 1000, step=10, key="P", help="Puissance de la station de Casablanca")
    st.slider("Distance navire (km)", 100, 3000, step=50, key="D")
    st.selectbox("Classe d'éruption (GOES)", list(CLASSES), key="classe")
    st.markdown("### 🎮 Contrôles")
    st.button("💥 Déclencher l'éruption solaire", on_click=cb_eruption, type="primary", **W_BTN)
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
f, P, D, classe_sel = float(s.f), int(s.P), int(s.D), s.classe
classe = classe_sel if s.eruption else "Aucune"            # "Aucune" = absence d'éruption (S01)
statut = f"éruption {classe_sel}" if s.eruption else "aucune éruption" 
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

st.markdown('<div class="sec">🕐 Heure simulée</div>', unsafe_allow_html=True)
st.caption("Choisissez l'heure observée, de 12h00 à 17h00. L'éruption démarre à 13h00. Le voyant, les indicateurs et le bilan "
           "correspondent à l'heure choisie ; sur les graphiques, la ligne grise verticale « Heure choisie » la repère.")
nb = st.columns(7)
nb[0].button("⏮ 12h00", key="n0", on_click=cb_t_set, args=(0,), **W_BTN)
nb[1].button("◀ −5 min", key="n1", on_click=cb_t_shift, args=(-5,), **W_BTN)
nb[2].button("+5 min ▶", key="n2", on_click=cb_t_shift, args=(5,), **W_BTN)
nb[3].button("13h00", key="n3", on_click=cb_t_set, args=(60,), **W_BTN)
nb[4].button("📈 Pic", key="n4", on_click=cb_t_set, args=("pic",), **W_BTN)
nb[5].button("⛔ 1re coupure", key="n5", on_click=cb_jump, args=("coupure",), **W_BTN)
nb[6].button("✅ Rétablissement", key="n6", on_click=cb_jump, args=("retablissement",), **W_BTN)
st.select_slider("Heure simulée", options=list(range(301)), key="t", format_func=m.hfmt, label_visibility="collapsed")
st.caption(f"Heure choisie : **{m.hfmt(s.t)}** — " + ("avant l'éruption." if s.t < 60 else
           f"{s.t - 60} min après le début de l'éruption (pic à {m.hfmt(60 + round(m.t_pic(p)))})."))
if s.msg_t:
    st.info(s.msg_t)
tE = s.t - 60
st.markdown(f"""<div class="note"><b>{m.hfmt(s.t)}</b> · <b>{statut}</b> · f = <b>{f:.1f} MHz</b> ·
P = <b>{P} W</b> · D = <b>{D} km</b> · trajet réel = {float(m.distance_trajet(D, p)):.0f} km ·
incidence F2 = {float(m.angle_incidence_F(D, p)):.1f}°</div>""", unsafe_allow_html=True)
if not s.eruption:
    st.info("☀️ Aucune éruption : conditions normales (S01). Cliquez sur « Déclencher l'éruption solaire » dans le menu de gauche. Les courbes grises en pointillés montrent l'éruption prévue à 13h (aperçu).")
if s.eruption and 0 <= tE < m.t_pic(p):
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
    """Carte d'indicateur numérique."""
    col.markdown(f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div>'
                 f'<div class="v">{val}</div><div class="u">{unit}</div></div>', unsafe_allow_html=True)


k = st.columns(6)
kpi(k[0], "MUF", f"{muf:.1f}", "MHz")
kpi(k[1], "f max op. (η·MUF)", f"{fop:.1f}", "MHz", "#2563eb")
kpi(k[2], "LUF", f"{luf:.1f}" if np.isfinite(luf) else "—", "MHz" if np.isfinite(luf) else "aucune fréquence admissible", "#dc2626")
kpi(k[3], "Absorption D", f"{ld:.1f}", "dB", "#f59e0b")
kpi(k[4], "P reçue", f"{pr:.1f}", "dBm", col_pr)
kpi(k[5], "Marge", f"{marge:+.1f}", "dB", col_pr)

TXT = {"vert": "🟢 Liaison opérationnelle.",
       "orange": "🟠 Liaison coupée mais récupérable : une combinaison (f, P) admissible existe (voir « Optimisation auto »).",
       "rouge": "🔴 Liaison irrécupérable : aucune combinaison (f ≤ η·MUF, P ≤ P_max) ne satisfait le seuil."}
st.markdown(f'<div class="status s-{etat}">{TXT[etat]}</div>', unsafe_allow_html=True)

if np.isfinite(luf) and luf <= fop:
    _pl = f"Fréquences assurant la liaison à cet instant avec {P} W : **{luf:.1f} – {fop:.1f} MHz**."
else:
    _lp = m.LUF(tE, D, p.P_t_max, classe, p)
    _pl = (f"Aucune fréquence ne convient avec {P} W ; avec {p.P_t_max:.0f} W : **{_lp:.1f} – {fop:.1f} MHz**."
           if np.isfinite(_lp) and _lp <= fop else
           "**Aucune fréquence admissible à cet instant, même à puissance maximale.**")
st.markdown(f'<div class="note">🎯 {_pl}</div>'.replace("**", ""), unsafe_allow_html=True)
_Pt_req = p.P_min + lfs + ld + p.L_misc - p.G_t - p.G_r              # dBm nécessaires à f actuelle
_P_req_W = 10 ** ((_Pt_req - 30) / 10)
if _P_req_W <= p.P_t_max:
    _comp = f"⚡ Puissance nécessaire à {f:.1f} MHz pour tenir le seuil : {_P_req_W:,.0f} W (limite {p.P_t_max:.0f} W)."
else:
    _comp = (f"⚡ Puissance nécessaire à {f:.1f} MHz : {_P_req_W:,.0f} W, au-delà de la limite de {p.P_t_max:.0f} W : "
             "la puissance seule ne peut pas compenser à cette fréquence.")
_budget = 30 + 10 * np.log10(P) + p.G_t + p.G_r - p.P_min - lfs - p.L_misc
_Amax = _budget / float(m.L_D(-1000.0, f, D, "Aucune", p))
if _Amax >= 1:
    _cond = (f"🔁 Condition de rétablissement (f = {f:.1f} MHz, P = {P} W) : N_e/N_e0 ≤ {_Amax:.1f}, soit un flux X ≤ "
             f"{m.F_X0 * _Amax ** 2:.1e} W/m² (≈ classe X{m.F_X0 * _Amax ** 2 / 1e-4:.2f}).")
else:
    _cond = f"🔁 Avec f = {f:.1f} MHz et P = {P} W, la liaison est impossible même sans éruption."
st.markdown(f'<div class="note">{_comp}<br>{_cond}</div>', unsafe_allow_html=True)
with st.expander("ℹ️ Que signifient les voyants ?"):
    st.markdown("- 🟢 : la configuration actuelle (f, P) fonctionne.\n"
                "- 🟠 : la configuration actuelle échoue, mais une autre configuration admissible existe.\n"
                "- 🔴 : aucune configuration admissible n'existe (f ≤ η·MUF, P ≤ P_max).")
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
    """Séries temporelles de la simulation (12h–17h) pour les réglages courants."""
    t = T_GRID
    return pd.DataFrame({
        "heure": 13 + t / 60, "t_min": t,
        "P_r_dBm": m.P_r(t, f, D, P, classe, p),
        "L_D_dB": m.L_D(t, f, D, classe, p),
        "L_FS_dB": float(m.L_FS(f, D, p)),
        "flux_X_Wm2": m.flux_X(t, classe, p),
        "N_e_m3": m.densite_electronique(t, classe, p),
        "f_plasma_MHz": m.frequence_plasma(t, classe, p),
        "LUF_MHz": m.LUF(t, D, P, classe, p),
        "LUF_Pmax_MHz": m.LUF(t, D, p.P_t_max, classe, p)})


@st.cache_data(show_spinner=False)
def carte(D, P, classe, p):
    """Carte de marge de liaison (fréquence × heure)."""
    t, fr = np.arange(-60, 241, 3.0), F_GRID[::2]
    z = m.P_r(t[None, :], fr[:, None], D, P, classe, p) - p.P_min
    return t, fr, np.where(fr[:, None] > m.f_max_op(D, p), np.nan, z)


@st.cache_data(show_spinner=False)
def traj(D, classe, p):
    """Consigne optimale (f, P) en fonction du temps."""
    return m.trajectoire_optimale(D, classe, p)


@st.cache_data(show_spinner=False)
def classes(D, p):
    """Tableau comparatif des classes d'éruption."""
    return m.tableau_classes(D, p)


@st.cache_data(show_spinner=False)
def balayage(classe, p):
    """Durée de coupure et MUF en fonction de la distance (S07)."""
    return m.balayage_distance(classe, p)


ser = serie(f, P, D, classe, p)
ser["L_tot_dB"] = ser.L_FS_dB + ser.L_D_dB + p.L_misc
ser["liaison_ok"] = (ser.P_r_dBm >= p.P_min) & (f <= fop)
# Aperçu de l'éruption prévue (classe choisie) tant qu'elle n'est pas déclenchée : évite des courbes plates
ser_prev = None if s.eruption else serie(f, P, D, classe_sel, p).copy()
if ser_prev is not None:
    ser_prev["L_tot_dB"] = ser_prev.L_FS_dB + ser_prev.L_D_dB + p.L_misc


def apercu(fg, col, x_=None):
    """Ajoute la courbe grise en pointillés de l'éruption prévue (non déclenchée)."""
    if ser_prev is not None:
        fg.add_scatter(x=ser_prev.heure, y=ser_prev[col], name=f"Aperçu éruption {classe_sel} (non déclenchée)",
                       line=dict(color="#9ca3af", width=2, dash="dash"))
hh = lambda h: m.hfmt((h - 12) * 60)
_ko = m.segments(~ser.liaison_ok.values, ser.heure.values)
_d_sans = int((~ser.liaison_ok).sum())
_d_avec = int((~m.disponibilite("optimal", T_GRID, D, classe, p)).sum())
st.markdown('<div class="sec">⏱️ Indisponibilité de la liaison (' + statut + ')</div>', unsafe_allow_html=True)
q = st.columns(4)
kpi(q[0], "Première coupure", hh(_ko[0][0]) if _ko else "aucune", "réglages actuels", "#dc2626" if _ko else OK_C)
kpi(q[1], "Rétablissement", hh(_ko[-1][1]) if _ko else "—", "réglages actuels", "#2563eb")
kpi(q[2], "Durée de coupure", _d_sans, "min · réglages actuels", "#dc2626" if _d_sans else OK_C)
kpi(q[3], "Durée avec adaptation", _d_avec, "min · f + P optimisées", "#dc2626" if _d_avec else OK_C)
if _d_sans > 0:
    st.caption(f"Gain de l'adaptation : {_d_sans - _d_avec} min de coupure évitées"
               f" ({100 * (_d_sans - _d_avec) / _d_sans:.0f} %).")
TICKV = np.arange(12, 17.01, 0.5)
TICKT = [m.hfmt((h - 12) * 60) for h in TICKV]


def base(ytitle, height=340, **kw):
    """Figure Plotly standard : axe des heures, repères 13h00 (éruption) et instant courant."""
    fg = go.Figure()
    fg.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=30, b=10),
                     xaxis=dict(title="Heure locale", tickvals=TICKV, ticktext=TICKT),
                     yaxis_title=ytitle, legend=dict(orientation="h", y=-0.25), **kw)
    fg.add_vline(x=13, line_color="#f59e0b", line_dash="dot", annotation_text="Éruption", annotation_position="top left")
    fg.add_vline(x=12 + s.t / 60, line_color="#6b7280", line_dash="dot", annotation_text="Heure choisie", annotation_position="top right")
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
    apercu(fg, "LUF_MHz")
    fg.add_scatter(x=x, y=ser.LUF_Pmax_MHz, name=f"LUF ({p.P_t_max:.0f} W)", line=dict(color="#f97316", width=2, dash="dot"))
    fg.add_scatter(x=x, y=np.full(len(x), muf), name=f"MUF ({muf:.1f} MHz)", line=dict(color="#93c5fd", width=1, dash="dot"))
    fg.add_hline(y=f, line_color="#16a34a", line_width=2, annotation_text=f"f = {f:.1f} MHz")
    for a, b in m.segments(~ser.liaison_ok.values, ser.heure.values):
        fg.add_vrect(x0=a, x1=b, fillcolor="rgba(107,114,128,.20)", line_width=0, annotation_text="Coupure", annotation_position="bottom left")
    show(fg)
    st.caption("Zone grisée « Coupure » : liaison coupée avec les réglages actuels (le voyant est alors orange si une solution existe, rouge sinon). Zone verte : fréquences utilisables (LUF ≤ f ≤ η·MUF). Si la courbe LUF disparaît : aucune fréquence admissible à cet instant.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### 📡 Puissance reçue au navire")
        fg = base("P_r (dBm)")
        apercu(fg, "P_r_dBm")
        fg.add_scatter(x=ser.heure, y=ser.P_r_dBm, line=dict(color="#3b82f6", width=3), name="P_r")
        fg.add_hline(y=p.P_min, line_dash="dash", line_color="#ef4444", annotation_text=f"Seuil {p.P_min:.0f} dBm")
        show(fg)
    with c2:
        st.markdown("##### ☀️ Flux de rayons X (GOES)")
        fg = base("Flux (W/m²)", yaxis_type="log")
        apercu(fg, "flux_X_Wm2")
        fg.add_scatter(x=ser.heure, y=ser.flux_X_Wm2, line=dict(color="#f59e0b", width=3), fill="tozeroy",
                       fillcolor="rgba(245,158,11,.2)", name="F_X")
        show(fg)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### 🌐 Densité électronique couche D")
        fg = base("N_e (électrons/m³)", yaxis_type="log")
        apercu(fg, "N_e_m3")
        fg.add_scatter(x=ser.heure, y=ser.N_e_m3, line=dict(color="#8b5cf6", width=3), name="N_e")
        fg.add_scatter(x=ser.heure, y=ser.f_plasma_MHz, line=dict(color="#0ea5e9", width=2, dash="dot"), name="f_p (MHz)", yaxis="y2")
        fg.update_layout(yaxis2=dict(title="Fréquence de plasma f_p (MHz)", overlaying="y", side="right", type="log"))
        show(fg)
    with c2:
        st.markdown("##### 📉 Affaiblissement total")
        fg = base("L_tot (dB)")
        apercu(fg, "L_tot_dB")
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
    dur = {n: int((~m.disponibilite(k_, T_GRID, D, classe_sel, p)).sum()) for n, k_ in STRAT.items()}
    fg = go.Figure(go.Bar(x=list(dur.values()), y=list(dur), orientation="h", text=[f"{v} min" for v in dur.values()],
                          marker_color=["#ef4444", "#f59e0b", "#f59e0b", "#22c55e"]))
    fg.update_layout(template="plotly_white", height=250, xaxis_title=f"Durée totale de coupure — éruption {classe_sel}, D = {D} km (min)",
                     margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"))
    show(fg)
    tj = traj(D, classe_sel, p)
    fg = make_subplots(specs=[[{"secondary_y": True}]])
    fg.add_scatter(x=tj.heure, y=tj.f_opt, name="f optimale (MHz)", line=dict(color="#2563eb", width=3), secondary_y=False)
    fg.add_scatter(x=tj.heure, y=tj.P_opt, name="P optimale (W)", line=dict(color="#f97316", width=3), secondary_y=True)
    fg.add_vline(x=13, line_color="#f59e0b", line_dash="dot")
    fg.update_layout(template="plotly_white", height=330, margin=dict(l=10, r=10, t=10, b=10),
                     xaxis=dict(title="Heure locale", tickvals=TICKV, ticktext=TICKT), legend=dict(orientation="h", y=-0.25))
    fg.update_yaxes(title_text="Fréquence (MHz)", secondary_y=False)
    fg.update_yaxes(title_text="Puissance (W)", secondary_y=True)
    show(fg)
    st.caption("Consigne optimale instant par instant (trou = aucune solution : liaison irrécupérable). L'optimiseur minimise la puissance, "
               "puis retient la fréquence la plus haute.")

    st.markdown(f'<div class="sec">📍 Influence de la distance du navire (S07) — éruption {classe_sel}</div>', unsafe_allow_html=True)
    bd = balayage(classe_sel, p)
    fg = make_subplots(specs=[[{"secondary_y": True}]])
    fg.add_scatter(x=bd["D (km)"], y=bd["Coupure sans adaptation (min)"], name="Coupure sans adaptation (min)", line=dict(color="#ef4444", width=3), secondary_y=False)
    fg.add_scatter(x=bd["D (km)"], y=bd["Coupure avec adaptation (min)"], name="Coupure avec adaptation (min)", line=dict(color="#22c55e", width=3), secondary_y=False)
    fg.add_scatter(x=bd["D (km)"], y=bd["MUF (MHz)"], name="MUF (MHz)", line=dict(color="#2563eb", width=2, dash="dash"), secondary_y=True)
    fg.add_vline(x=D, line_color="#6b7280", line_dash="dot", annotation_text="D actuelle")
    fg.update_layout(template="plotly_white", height=340, margin=dict(l=10, r=10, t=10, b=10),
                     xaxis_title="Distance du navire (km)", legend=dict(orientation="h", y=-0.25))
    fg.update_yaxes(title_text="Durée de coupure (min)", secondary_y=False)
    fg.update_yaxes(title_text="MUF (MHz)", secondary_y=True)
    show(fg)
    st.caption("Plus le navire est loin, plus la MUF monte (incidence plus rasante) mais plus le trajet est long et oblique à travers la couche D : "
               "la continuité de la liaison se dégrade.")

    st.markdown('<div class="sec">☀️ Comparaison des classes d\'éruption (au pic)</div>', unsafe_allow_html=True)
    st.dataframe(classes(D, p), hide_index=True, **W_DF)
    st.markdown("##### Puissance reçue pour chaque classe d'éruption (f, P et D actuels)")
    fg = base("P_r (dBm)")
    for c_, col_ in zip(CLASSES, ["#22c55e", "#3b82f6", "#f59e0b", "#ef4444"]):
        fg.add_scatter(x=ser.heure, y=m.P_r(T_GRID, f, D, P, c_, p), name=c_, line=dict(color=col_, width=2.5))
    fg.add_hline(y=p.P_min, line_dash="dash", line_color="#111827", annotation_text="Seuil récepteur")
    show(fg)

# ================================================================== TAB 3
with tab3:
    st.markdown('<div class="sec">✅ Validation automatique des scénarios (calculés avec les paramètres actuels)</div>', unsafe_allow_html=True)
    dfv = pd.DataFrame([m.evaluer_scenario(sc, p) for sc in SCENARIOS])
    ICON = {"vert": "🟢", "orange": "🟠", "rouge": "🔴"}
    dfv["Voyant"] = dfv["Voyant"].map(ICON)
    st.dataframe(dfv, hide_index=True, **W_DF)
    st.download_button("⬇️ Exporter le tableau (CSV)", dfv.to_csv(index=False).encode("utf-8-sig"), "scenarios_S01_S09.csv", "text/csv")
    st.markdown("""<div class="note"><b>Lecture.</b> S03→S05 sont évalués <b>au pic</b> de l'éruption : c'est là que les stratégies
    se distinguent. S07 montre que la MUF <b>augmente</b> avec la distance (incidence plus rasante) mais que l'absorption D
    augmente aussi (traversée plus oblique, trajet plus long).</div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec">🔴 Conditions de coupure totale (S09)</div>', unsafe_allow_html=True)
    sc9 = m.seuil_coupure_totale(D, p)
    if sc9 and sc9["F"]:
        st.markdown(f"""Pour D = **{D} km**, aucune configuration admissible (f ≤ η·MUF = {fop:.1f} MHz, P ≤ {p.P_t_max:.0f} W) ne maintient la liaison
dès que **N_e/N_e0 > {sc9['A']:.1f}**, soit un flux X de pic supérieur à **{sc9['F']:.1e} W/m²** (≈ classe **X{sc9['classe_X']:.1f}**).
Le meilleur compromis se situe à f = {sc9['f']:.1f} MHz, avec P = P_max. Les éruptions plus intenses (X5, X10) provoquent donc une coupure totale **au pic**,
tant que le flux dépasse ce seuil.""")
    else:
        st.error("À cette distance, la liaison est déjà impossible au calme (MUF trop basse ou pertes trop élevées).")
    st.caption("Seuil calculé analytiquement (L_D ∝ N_e) et non fixé arbitrairement ; les durées de coupure en découlent.")
    st.dataframe(balayage(classe_sel, p)[["D (km)", "MUF (MHz)", "Seuil de coupure totale (classe X)"]], hide_index=True, **W_DF)

# ================================================================== TAB 4
with tab4:
    st.markdown("""##### Mécanisme physique de l'absorption
1. Une éruption émet un fort flux de **rayons X (0,1–0,8 nm)** qui atteint la Terre en ≈ 8 min (vitesse de la lumière).
2. Ces photons **ionisent N₂, O₂ et NO** dans la couche D (60–90 km) : la densité électronique N_e augmente de plusieurs ordres de grandeur côté jour.
3. À cette altitude l'air est dense et la recombinaison rapide : N_e **suit presque instantanément** le flux X, puis décroît avec lui.
4. L'onde HF fait osciller les électrons ; ceux-ci subissent des **collisions avec les molécules neutres** (fréquence ν élevée) et cèdent l'énergie en chaleur : c'est l'**absorption non déviante**, ∝ N_e·ν / f².
5. L'onde traverse la couche D à l'aller et au retour avant/après la réflexion sur F2, ce qui double le trajet absorbant. C'est le « fadeout » des ondes courtes (SID).
6. Conséquence : à f fixée la puissance reçue chute ; monter en fréquence réduit l'absorption en 1/f², limité par la MUF.
""")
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

##### Critères des voyants et limites techniques (hypothèses justifiées)
- **Seuil récepteur −100 dBm** : ordre de grandeur de sensibilité d'un récepteur HF phonie.
- **f ≤ η·MUF, η = 0,9** : pratique usuelle (fréquence optimale de trafic) pour garder une marge face aux fluctuations de la MUF.
- **P ≤ 1000 W** : limite technique retenue pour une station côtière ; un navire dépasse rarement 150–400 W.
- 🟢 P_r ≥ P_min et f ≤ η·MUF · 🟠 sinon, mais ∃ (f, P) admissible · 🔴 aucun (f, P) admissible.

##### Limites du modèle
- Ionosphère horizontalement homogène ; couche F2 inchangée pendant l'éruption ; un seul saut.
- Loi d'absorption en 1/f² (la correction gyromagnétique 1/(f+f_L)² et l'angle zénithal solaire sont négligés).
- Seuil de réception fixe : pas de bruit atmosphérique/galactique (ITU-R P.372), pas d'évanouissements (utiliser la marge).
- La perte en espace libre est une approximation : le bilan réel d'une liaison HF inclut aussi pertes au sol, polarisation et focalisation ionosphérique.
- L'éruption est supposée éclairer tout le trajet simultanément.
- Pour une étude opérationnelle : ITU-R P.533 + données d'ionosondes.

##### Références
ITU-R P.533-14 · ITU-R P.525 · Davies K., *Ionospheric Radio* (1990) · NBS Monograph 80 (1965) · NOAA SWPC D-RAP · Bilitza D., IRI (2016)
""")

st.markdown("---")
st.caption("IonosHF — Simulateur de liaison HF Casablanca ↔ Navire · ITU-R P.533 · NOAA D-RAP · IRI  |  Réalisé par : Hajar Aabou")
