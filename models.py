"""
Mini-projet 17 — Électromagnétisme · Réalisé par Hajar Aabou · ENSA · Décembre 2026
models.py — Modèle physique IonosHF (liaison HF Casablanca <-> navire, éruption solaire)

Contenu : géométrie sphérique (angle d'incidence, MUF), profil temporel de l'éruption (flux X -> N_e),
absorption de la couche D, bilan de liaison, LUF, optimisation (f, P), voyants, scénarios S01–S09,
seuil de coupure totale.

Conventions
-----------
* t        : minutes écoulées depuis le début de l'éruption (13h00). t < 0 => avant l'éruption.
* Toutes les fonctions sont vectorisées (numpy) et PURES : les paramètres sont passés
  via l'objet immuable `Params` (aucun état global partagé entre utilisateurs Streamlit).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- constantes
R_T = 6371.0                                   # rayon terrestre moyen (km)
F_X0 = 1e-6                                    # flux X de fond, classe C1 (W/m²)
CLASSES = {"M5": 5e-5, "X1": 1e-4, "X5": 5e-4, "X10": 1e-3}   # pic GOES (W/m²)
CLASSES_ALL = {**CLASSES, "Aucune": F_X0}      # "Aucune" = pas d'éruption (flux de fond)
T_GRID = np.arange(-60.0, 241.0, 1.0)          # 12h00 -> 17h00, pas 1 min
F_GRID = np.round(np.arange(3.0, 30.01, 0.1), 1)


@dataclass(frozen=True)
class Params:
    foF2: float = 8.0        # fréquence critique F2 (MHz)
    h_F: float = 250.0       # hauteur virtuelle F2 (km)
    h_D: float = 75.0        # hauteur couche D (km)
    eta: float = 0.9         # facteur de sécurité (FOT = eta·MUF)
    P_min: float = -100.0    # seuil récepteur (dBm)
    P_t_max: float = 1000.0  # puissance max émetteur (W)
    G_t: float = 0.0         # gain antenne Casablanca (dBi)
    G_r: float = 0.0         # gain antenne navire (dBi)
    L_misc: float = 3.0      # pertes diverses (dB)
    L_D0: float = 3.6        # absorption D au calme à f_0 et D_ref (dB)
    f_0: float = 16.0        # fréquence de référence de L_D0 (MHz)
    D_ref: float = 1400.0    # distance de référence de L_D0 (km)
    tau_r: float = 3.0       # constante de montée (min)
    tau_d: float = 45.0      # constante de décroissance (min)
    N_e0: float = 1e9        # densité électronique couche D diurne calme (m^-3)
    marge: float = 0.0       # marge d'évanouissement exigée par l'optimiseur (dB)


def hfmt(minutes_depuis_12h: float) -> str:
    """Formate un temps (minutes depuis 12h00) en heure locale, ex. 13h09."""
    mm = int(round(minutes_depuis_12h))
    return f"{12 + mm // 60}h{mm % 60:02d}"


def valider(p: Params, D: float | None = None) -> tuple[list[str], list[str]]:
    """Retourne (erreurs bloquantes, avertissements de plausibilité physique)."""
    err, warn = [], []
    if p.tau_r >= p.tau_d:
        err.append("τ_r doit être strictement inférieur à τ_d (profil d'éruption non défini).")
    if not 7 <= p.foF2 <= 10:
        warn.append("foF2 hors de la plage diurne usuelle à Casablanca (7–10 MHz).")
    if not 250 <= p.h_F <= 350:
        warn.append("h_F hors de la plage diurne usuelle (250–350 km).")
    if D is not None and p.f_0 > f_max_op(D, p):
        warn.append("La fréquence de référence (16 MHz) dépasse f_max_op pour cette distance.")
    return err, warn


# ---------------------------------------------------------------- géométrie
def _alpha1(D):
    """Demi-angle au centre de la Terre (rad) : D / (2·R_T)."""
    return np.asarray(D, float) / (2 * R_T)


def angle_incidence_F(D, p: Params):
    """Angle d'incidence (°) par rapport à la verticale locale au point de réflexion F2."""
    a = _alpha1(D)
    return np.degrees(np.arctan2(R_T * np.sin(a), R_T + p.h_F - R_T * np.cos(a)))


def distance_trajet(D, p: Params):
    """Longueur du trajet oblique émetteur -> hauteur virtuelle -> récepteur (km)."""
    a, r = _alpha1(D), R_T + p.h_F
    return 2 * np.sqrt(R_T**2 + r**2 - 2 * R_T * r * np.cos(a))


def MUF(D, p: Params):
    """Fréquence maximale utilisable (MHz) : loi de la sécante foF2 / cos(i_F)."""
    return p.foF2 / np.cos(np.radians(angle_incidence_F(D, p)))


def f_max_op(D, p: Params):
    """Fréquence maximale opérationnelle (MHz) : η·MUF."""
    return p.eta * MUF(D, p)


def secante_D(D, p: Params):
    """sec(i_D) : angle de traversée de la couche D (loi des sinus, Terre sphérique)."""
    z0 = _alpha1(D) + np.radians(angle_incidence_F(D, p))     # angle zénithal au sol
    iD = np.arcsin(np.clip(R_T * np.sin(z0) / (R_T + p.h_D), 0, 1))
    return 1 / np.cos(iD)


# ---------------------------------------------------------------- éruption
def t_pic(p: Params) -> float:
    """Instant du pic de l'éruption (min après 13h) pour le profil à deux exponentielles."""
    return p.tau_r * p.tau_d / (p.tau_d - p.tau_r) * np.log(p.tau_d / p.tau_r)


def flux_X(t, classe: str, p: Params):
    """Flux de rayons X (W/m²) à l'instant t ; 'Aucune' = flux de fond (pas d'éruption)."""
    t = np.asarray(t, float)
    tp = t_pic(p)
    den = np.exp(-tp / p.tau_d) - np.exp(-tp / p.tau_r)
    tt = np.maximum(t, 0)
    g = np.where(t > 0, (np.exp(-tt / p.tau_d) - np.exp(-tt / p.tau_r)) / den, 0.0)
    return F_X0 + (CLASSES_ALL[classe] - F_X0) * g


def facteur_A(t, classe: str, p: Params):
    """N_e / N_e0 = sqrt(F_X / F_X0)  (équilibre production–recombinaison)."""
    return np.sqrt(flux_X(t, classe, p) / F_X0)


def frequence_plasma(t, classe: str, p: Params):
    """Fréquence de plasma de la couche D (MHz) : f_p = 8,98·√N_e (Hz, N_e en m⁻³) — propriété électromagnétique du milieu."""
    return 8.98 * np.sqrt(densite_electronique(t, classe, p)) / 1e6


def densite_electronique(t, classe: str, p: Params):
    """Densité électronique de la couche D (m⁻³)."""
    return p.N_e0 * facteur_A(t, classe, p)


# ---------------------------------------------------------------- bilan de liaison
def L_FS(f, D, p: Params):
    """Pertes en espace libre (dB) sur le trajet oblique réel (ITU-R P.525)."""
    return 32.44 + 20 * np.log10(f) + 20 * np.log10(distance_trajet(D, p))


def L_D(t, f, D, classe: str, p: Params):
    """Absorption non déviante ∝ N_e / f² · sec(i_D), calibrée sur L_D0 (f_0, D_ref)."""
    geo = secante_D(D, p) / secante_D(p.D_ref, p)
    return p.L_D0 * facteur_A(t, classe, p) * (p.f_0 / np.asarray(f, float)) ** 2 * geo


def P_r(t, f, D, P_t, classe: str, p: Params):
    """Puissance reçue (dBm)."""
    return (30 + 10 * np.log10(P_t) + p.G_t + p.G_r
            - L_FS(f, D, p) - L_D(t, f, D, classe, p) - p.L_misc)


def LUF(t, D, P_t, classe: str, p: Params):
    """Plus basse fréquence assurant P_r >= P_min ; NaN si aucune fréquence admissible."""
    scal = np.ndim(t) == 0
    t = np.atleast_1d(np.asarray(t, float))
    ok = P_r(t[None, :], F_GRID[:, None], D, P_t, classe, p) >= p.P_min
    res = np.where(ok.any(axis=0), F_GRID[ok.argmax(axis=0)], np.nan)
    return float(res[0]) if scal else res


# ---------------------------------------------------------------- optimisation
def optimiser(t, D, classe: str, p: Params, pas_P: float = 10.0):
    """
    Minimise la puissance émise sous les contraintes  P_r >= P_min + marge,
    f <= f_max_op, P <= P_t_max ; à puissance égale, retient la fréquence la plus haute
    (moins d'absorption D, plus loin du bruit basse fréquence).
    Retourne {'f','P','P_r'} ou None.
    """
    f = F_GRID[(F_GRID >= 3.0) & (F_GRID <= f_max_op(D, p) + 1e-9)]
    if f.size == 0:
        return None
    Pt_dBm = (p.P_min + p.marge + L_FS(f, D, p) + L_D(t, f, D, classe, p)
              + p.L_misc - p.G_t - p.G_r)
    P_w = np.maximum(np.ceil(10 ** (np.minimum(Pt_dBm, 120) / 10 - 3) / pas_P) * pas_P, pas_P)
    ok = P_w <= p.P_t_max
    if not ok.any():
        return None
    P_best = P_w[ok].min()
    i = np.flatnonzero(ok & np.isclose(P_w, P_best))[-1]
    return {"f": float(f[i]), "P": float(P_best),
            "P_r": float(P_r(t, f[i], D, P_best, classe, p))}


def etat(t, f, D, P_t, classe: str, p: Params) -> str:
    """vert : liaison OK | orange : coupée mais récupérable | rouge : irrécupérable."""
    if P_r(t, f, D, P_t, classe, p) >= p.P_min and f <= f_max_op(D, p) + 1e-9:
        return "vert"
    return "orange" if optimiser(t, D, classe, p) else "rouge"


# ---------------------------------------------------------------- analyses
def segments(mask, x):
    """Intervalles contigus où mask est vrai -> [(x_debut, x_fin), ...]."""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((x[start], x[i - 1]))
            start = None
    if start is not None:
        out.append((x[start], x[-1]))
    return out


def disponibilite(strategie: str, t, D, classe: str, p: Params, f0=16.0, P0=100.0):
    """Vecteur booléen : la liaison peut-elle être maintenue selon la stratégie ?"""
    t = np.asarray(t, float)
    fm = f_max_op(D, p)
    if strategie == "fixe":
        return (P_r(t, f0, D, P0, classe, p) >= p.P_min) & (f0 <= fm)
    if strategie == "puissance":
        return (P_r(t, f0, D, p.P_t_max, classe, p) >= p.P_min) & (f0 <= fm)
    f = F_GRID[F_GRID <= fm][:, None]
    Pw = P0 if strategie == "frequence" else p.P_t_max
    return (P_r(t[None, :], f, D, Pw, classe, p) >= p.P_min).any(axis=0)


def trajectoire_optimale(D, classe: str, p: Params) -> pd.DataFrame:
    """Consigne optimale (f, P) à chaque instant de T_GRID ; NaN si aucune solution."""
    sols = [optimiser(t, D, classe, p) for t in T_GRID]
    return pd.DataFrame({
        "heure": 13 + T_GRID / 60,
        "f_opt": [s["f"] if s else np.nan for s in sols],
        "P_opt": [s["P"] if s else np.nan for s in sols]})


def tableau_classes(D, p: Params, f0=16.0, P0=100.0) -> pd.DataFrame:
    """Tableau comparatif M5/X1/X5/X10 au pic de l'éruption (S06)."""
    tp, rows = t_pic(p), []
    for c in CLASSES:
        sol = optimiser(tp, D, c, p)
        rows.append({
            "Classe": c,
            "Amplification N_e (A)": round(float(facteur_A(tp, c, p)), 2),
            "L_D pic (dB)": round(float(L_D(tp, f0, D, c, p)), 1),
            "P_r pic (dBm)": round(float(P_r(tp, f0, D, P0, c, p)), 1),
            "Coupure sans adaptation (min)": int((~disponibilite("fixe", T_GRID, D, c, p, f0, P0)).sum()),
            "Coupure avec adaptation (min)": int((~disponibilite("optimal", T_GRID, D, c, p)).sum()),
            "Réglage optimal au pic": f"{sol['f']:.1f} MHz / {sol['P']:.0f} W" if sol else "aucun",
            "Voyant au pic": etat(tp, f0, D, P0, c, p)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- scénarios S01–S09
# t = minutes depuis 12h00 (éruption à 60 ; pic X1 à ≈ 69 min = 13h09)
SCENARIOS = [
    dict(id="S01", label="absence d'éruption (conditions normales)", t=60, f=16.0, P=100, D=1400, classe="X1", opt=False, eruption=False),
    dict(id="S02", label="13h05 — montée de l'éruption X1",   t=65, f=16.0, P=100,  D=1400, classe="X1",  opt=False),
    dict(id="S03", label="13h09 — pic X1, maintien 16 MHz",   t=69, pic=True, f=16.0, P=100,  D=1400, classe="X1",  opt=False),
    dict(id="S04", label="13h09 — pic X1, f = 18,5 MHz",      t=69, pic=True, f=18.5, P=100,  D=1400, classe="X1",  opt=False),
    dict(id="S05", label="13h09 — pic X1, P = 1000 W",        t=69, pic=True, f=16.0, P=1000, D=1400, classe="X1",  opt=False),
    dict(id="S06", label="13h09 — pic X5 (comparaison classes)", t=69, pic=True, f=16.0, P=100, D=1400, classe="X5", opt=False),
    dict(id="S07", label="13h09 — pic X1, D = 2000 km",       t=69, pic=True, f=16.0, P=100,  D=2000, classe="X1",  opt=False),
    dict(id="S08", label="13h09 — pic X1, optimisation auto", t=69, pic=True, f=16.0, P=100,  D=1400, classe="X1",  opt=True),
    dict(id="S09", label="13h30 — éruption extrême X10",      t=90, f=16.0, P=100,  D=1400, classe="X10", opt=False),
]


def seuil_coupure_totale(D, p: Params):
    """
    Amplification A = N_e/N_e0 au-delà de laquelle AUCUNE configuration (f <= η·MUF, P <= P_max)
    ne tient le seuil. Comme L_D ∝ A, le seuil est analytique : A_crit = max_f (budget(f) / L_D(A=1, f)).
    Retourne {'A','F','classe_X','f'} (F=None si la liaison est déjà impossible au calme) ou None.
    """
    f = F_GRID[(F_GRID >= 3.0) & (F_GRID <= f_max_op(D, p) + 1e-9)]
    if f.size == 0:
        return None
    budget = (30 + 10 * np.log10(p.P_t_max) + p.G_t + p.G_r - p.P_min
              - L_FS(f, D, p) - p.L_misc)                       # dB disponibles pour l'absorption D
    A = budget / L_D(-1000.0, f, D, "Aucune", p)
    i = int(np.argmax(A))
    Ac = float(A[i])
    if Ac < 1:
        return {"A": Ac, "F": None, "classe_X": None, "f": float(f[i])}
    F = F_X0 * Ac**2
    return {"A": Ac, "F": F, "classe_X": F / 1e-4, "f": float(f[i])}


def balayage_distance(classe: str, p: Params, f0=16.0, P0=100.0) -> pd.DataFrame:
    rows = []
    for D in range(100, 3001, 100):
        sc = seuil_coupure_totale(D, p)
        rows.append({"D (km)": D, "MUF (MHz)": round(float(MUF(D, p)), 1),
                     "Coupure sans adaptation (min)": int((~disponibilite("fixe", T_GRID, D, classe, p, f0, P0)).sum()),
                     "Coupure avec adaptation (min)": int((~disponibilite("optimal", T_GRID, D, classe, p)).sum()),
                     "Seuil de coupure totale (classe X)": round(sc["classe_X"], 2) if sc and sc["classe_X"] else np.nan})
    return pd.DataFrame(rows)


def evaluer_scenario(sc: dict, p: Params) -> dict:
    cl = sc["classe"] if sc.get("eruption", True) else "Aucune"
    t = (60 + round(t_pic(p)) if sc.get("pic") else sc["t"]) - 60
    f, P, D = sc["f"], sc["P"], sc["D"]
    if sc["opt"]:
        sol = optimiser(t, D, cl, p)
        if sol:
            f, P = sol["f"], sol["P"]
    pr = float(P_r(t, f, D, P, cl, p))
    return {"Scénario": f"{sc['id']} — {sc['label']}", "Classe": cl if cl != "Aucune" else "—",
            "D (km)": D, "f (MHz)": f, "P (W)": P,
            "MUF (MHz)": round(float(MUF(D, p)), 1),
            "L_D (dB)": round(float(L_D(t, f, D, cl, p)), 1),
            "P_r (dBm)": round(pr, 1), "Marge (dB)": round(pr - p.P_min, 1),
            "Voyant": etat(t, f, D, P, cl, p)}
