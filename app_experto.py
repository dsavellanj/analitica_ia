# -*- coding: utf-8 -*-
"""
Plataforma de preparación, EDA y análisis de factores que afectan la nota final.

Ejecutar:
    pip install -r requirements.txt
    streamlit run app.py

Flujo del pipeline (todo configurable desde la barra lateral):
    carga -> limpieza/tipado -> validación de rangos -> atípicos -> imputación
    -> variables derivadas -> EDA / tendencias / correlaciones / modelo -> exportar
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler

try:  # necesario en versiones de scikit-learn donde IterativeImputer es experimental
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
except ImportError:  # pragma: no cover
    pass
from sklearn.impute import IterativeImputer, KNNImputer

st.set_page_config(page_title="Análisis de notas", page_icon="🎓", layout="wide")

# --------------------------------------------------------------------------- #
# Constantes
# --------------------------------------------------------------------------- #
EXPECTED_COLUMNS = [
    "id_estudiante", "facultad", "horario_estudio", "participacion_clase",
    "asistencia_pct", "horas_biblioteca_virtual", "clics_material_extra",
    "uso_tutorias", "nota_corte1", "nota_corte2", "nota_final", "comentario_retro",
]
ROLES = ["numérica", "categórica", "texto", "id", "ignorar"]
NUM_IMP = ["Mediana", "Media", "Moda", "KNN (vecinos cercanos)", "Iterativo (regresión)",
           "Constante", "Eliminar filas", "No imputar"]
CAT_IMP = ["Moda", "Constante ('Desconocido')", "Eliminar filas", "No imputar"]
OUT_METHODS = ["Ninguno", "IQR (Tukey)", "Z-score", "Z robusto (MAD)", "Percentiles"]
OUT_TREAT = ["Solo marcar (no modificar)", "Winsorizar (recortar a los límites)",
             "Reemplazar por nulo (luego se imputa)", "Reemplazar por la mediana",
             "Eliminar filas"]
RANGE_ACTIONS = ["Convertir a nulo", "Recortar al límite", "Solo reportar"]
NULL_TOKENS = {"", "nan", "na", "n/a", "null", "none", "-", "--", "s/d", "sin dato", "?"}
KNOWN_ORDERS = [
    ["nula", "baja", "media", "alta"],
    ["ninguna", "baja", "media", "alta"],
    ["bajo", "medio", "alto"],
    ["no", "si"],
]
STOPWORDS = set("""de la que el en y a los del se las por un para con no una su al lo como más mas pero sus le ya o
este sí si porque esta entre cuando muy sin sobre también me hasta hay donde quien desde todo nos durante todos uno
les ni contra otros ese eso ante ellos e esto mí antes algunos qué unos yo otro otras otra él tanto esa estos mucho
quienes nada muchos cual poco ella estar estas algunas algo nosotros mi mis tú te ti tu tus ellas nosotras vosotros
fue era sentí fue ser materia semestre""".split())
PALETTES = {
    "Set2": px.colors.qualitative.Set2, "Plotly": px.colors.qualitative.Plotly,
    "D3": px.colors.qualitative.D3, "Safe": px.colors.qualitative.Safe,
    "Pastel": px.colors.qualitative.Pastel, "Bold": px.colors.qualitative.Bold,
    "Dark24": px.colors.qualitative.Dark24,
}
TEMPLATES = ["plotly_white", "plotly", "ggplot2", "seaborn", "simple_white", "plotly_dark"]

VIS = {"template": "plotly_white", "palette": PALETTES["Set2"], "height": 450, "opacity": 0.75}
_chart_counter = {"n": 0}


# --------------------------------------------------------------------------- #
# Utilidades de interfaz
# --------------------------------------------------------------------------- #
def show_plot(fig: go.Figure, title: str | None = None) -> None:
    fig.update_layout(template=VIS["template"], height=VIS["height"],
                      margin=dict(l=20, r=20, t=60 if title else 30, b=20))
    if title:
        fig.update_layout(title=title)
    _chart_counter["n"] += 1
    key = f"pc_{_chart_counter['n']}"
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except (TypeError, ValueError):
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_df(df: pd.DataFrame, **kw) -> None:
    try:
        st.dataframe(df, width="stretch", **kw)
    except (TypeError, ValueError):
        st.dataframe(df, use_container_width=True, **kw)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


# --------------------------------------------------------------------------- #
# Carga y detección de tipos
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_file(file_bytes: bytes, name: str):
    """Lee CSV/TSV/TXT/XLSX detectando codificación y separador. Elimina el BOM."""
    if name.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(file_bytes))
        enc, sep = "excel", ""
    else:
        text, enc = None, None
        for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
            try:
                text = file_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        try:
            sep = csv.Sniffer().sniff(text[:5000], delimiters=",;\t|").delimiter
        except csv.Error:
            sep = ","
        df = pd.read_csv(io.StringIO(text), sep=sep)
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    return df, enc, sep


_WORDS = {"cero": 0, "uno": 1, "un": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4,
          "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10}


def parse_number(value):
    """Convierte '4,5', ' 3.2 ', 'Cuatro punto cinco', 'Tres' -> float. Si no puede: NaN."""
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value)
    s = strip_accents(str(value)).strip().lower()
    if s in NULL_TOKENS:
        return np.nan
    try:
        return float(s.replace(",", ".").replace("%", ""))
    except ValueError:
        pass
    tokens = [t for t in re.split(r"\s+", s) if t not in ("y", "con")]
    sep_idx = next((i for i, t in enumerate(tokens) if t in ("punto", "coma")), None)
    if sep_idx is not None:
        left, right = tokens[:sep_idx], tokens[sep_idx + 1:]
        if len(left) == 1 and left[0] in _WORDS and right and all(t in _WORDS and _WORDS[t] < 10 for t in right):
            return float(f"{_WORDS[left[0]]}." + "".join(str(_WORDS[t]) for t in right))
        return np.nan
    if len(tokens) == 1 and tokens[0] in _WORDS:
        return float(_WORDS[tokens[0]])
    return np.nan


def looks_numeric(s: pd.Series, thr: float = 0.6) -> bool:
    nn = s.dropna()
    return len(nn) > 0 and nn.map(parse_number).notna().mean() >= thr


def detect_roles(df: pd.DataFrame) -> dict:
    roles, n = {}, len(df)
    for c in df.columns:
        s = df[c]
        name = c.lower()
        if re.search(r"(^id($|_))|(_id$)|codigo|código", name):
            roles[c] = "id"
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            roles[c] = "numérica"
        elif looks_numeric(s):
            roles[c] = "numérica"
        else:
            nn = s.dropna().astype(str)
            uniq = nn.nunique()
            avg_len = nn.str.len().mean() if len(nn) else 0
            if len(nn) and uniq == len(nn) and uniq > 0.9 * n and avg_len <= 12:
                roles[c] = "id"
            elif avg_len > 30 or (n > 0 and uniq > 0.5 * n):
                roles[c] = "texto"
            else:
                roles[c] = "categórica"
    return roles


# --------------------------------------------------------------------------- #
# Atípicos
# --------------------------------------------------------------------------- #
def _bounds(x: pd.Series, method: str, thr: float):
    x = x.dropna()
    if len(x) < 4:
        return -np.inf, np.inf
    if method == "IQR (Tukey)":
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        return q1 - thr * iqr, q3 + thr * iqr
    if method == "Z-score":
        sd = x.std()
        return (x.mean() - thr * sd, x.mean() + thr * sd) if sd > 0 else (-np.inf, np.inf)
    if method == "Z robusto (MAD)":
        med = x.median()
        mad = np.median(np.abs(x - med))
        scale = mad / 0.6745 if mad > 0 else x.std()
        return (med - thr * scale, med + thr * scale) if scale > 0 else (-np.inf, np.inf)
    if method == "Percentiles":
        return x.quantile(thr / 100), x.quantile(1 - thr / 100)
    return -np.inf, np.inf


def outlier_bounds(s: pd.Series, method: str, thr: float, groups: pd.Series | None = None):
    lo0, hi0 = _bounds(s, method, thr)
    lo = pd.Series(lo0, index=s.index, dtype=float)
    hi = pd.Series(hi0, index=s.index, dtype=float)
    if groups is not None:
        for _, sub in s.groupby(groups, observed=True):
            l, h = _bounds(sub, method, thr)
            lo.loc[sub.index], hi.loc[sub.index] = l, h
    return lo, hi


# --------------------------------------------------------------------------- #
# Pipeline principal
# --------------------------------------------------------------------------- #
def run_pipeline(df_raw: pd.DataFrame, roles: dict, target: str, cfg: dict) -> dict:
    log = []

    def add(paso, var, detalle, n):
        log.append({"Paso": paso, "Variable": var, "Detalle": detalle, "Afectados": int(n)})

    roles = {c: r for c, r in roles.items() if r != "ignorar"}
    df = df_raw[list(roles)].copy()

    # ---- 1. Limpieza y tipado -------------------------------------------- #
    for c, r in roles.items():
        if r in ("categórica", "texto", "id"):
            s = df[c].astype("object").where(df[c].notna(), None)
            if cfg["strip_text"]:
                new = s.map(lambda v: re.sub(r"\s+", " ", v).strip() if isinstance(v, str) else v)
                new = new.map(lambda v: None if isinstance(v, str) and v.lower() in NULL_TOKENS else v)
                n = int((new.fillna("§") != s.fillna("§")).sum())
                if n:
                    add("Limpieza de texto", c, "Espacios sobrantes / vacíos -> nulo", n)
                s = new
            if r == "categórica":
                case = cfg["case"]
                if case != "Mantener":
                    fn = {"Título": str.title, "minúsculas": str.lower, "MAYÚSCULAS": str.upper}[case]
                    new = s.map(lambda v: fn(v) if isinstance(v, str) else v)
                    n = int((new.fillna("§") != s.fillna("§")).sum())
                    if n:
                        add("Normalización de mayúsculas", c, f"Formato '{case}'", n)
                    s = new
                if cfg["harmonize"]:
                    keys = s.map(lambda v: strip_accents(v).lower() if isinstance(v, str) else None)
                    best = {}
                    for k in keys.dropna().unique():
                        best[k] = Counter(s[keys == k]).most_common(1)[0][0]
                    new = keys.map(lambda k: best.get(k) if k is not None else None)
                    n = int((new.fillna("§") != s.fillna("§")).sum())
                    if n:
                        add("Unificar categorías", c, "Variantes de tildes/mayúsculas unificadas", n)
                    s = new
            df[c] = s
        elif r == "numérica":
            orig = df[c]
            num = pd.to_numeric(orig, errors="coerce")
            parsed = orig.map(parse_number).astype(float)
            conv = int((parsed.notna() & num.isna()).sum())
            bad = int((orig.notna() & parsed.isna()).sum())
            if conv:
                add("Conversión a número", c, "Texto convertido (p. ej. 'Cuatro punto cinco' -> 4.5)", conv)
            if bad:
                add("Valores inválidos", c, "No convertibles -> nulo", bad)
            df[c] = parsed

    if cfg["drop_dups"]:
        subset = [c for c in cfg["dup_subset"] if c in df.columns] or None
        n = int(df.duplicated(subset=subset).sum())
        if n:
            df = df.drop_duplicates(subset=subset)
            add("Duplicados", ", ".join(subset) if subset else "todas", "Filas duplicadas eliminadas", n)

    if cfg["drop_missing_target"] and target in df.columns:
        n = int(df[target].isna().sum())
        if n:
            df = df[df[target].notna()]
            add("Objetivo nulo", target, "Filas sin nota final eliminadas", n)

    # ---- 2. Rangos válidos ------------------------------------------------ #
    for c, (lo, hi) in cfg["ranges"].items():
        if c not in df.columns or roles.get(c) != "numérica":
            continue
        mask = pd.Series(False, index=df.index)
        if lo is not None:
            mask |= df[c] < lo
        if hi is not None:
            mask |= df[c] > hi
        n = int(mask.sum())
        if not n:
            continue
        if cfg["range_action"] == "Convertir a nulo":
            df.loc[mask, c] = np.nan
        elif cfg["range_action"] == "Recortar al límite":
            df[c] = df[c].clip(lower=lo, upper=hi)
        add("Rango válido", c, f"Fuera de [{lo}, {hi}] -> {cfg['range_action'].lower()}", n)

    df_typed = df.copy()
    num_cols = [c for c, r in roles.items() if r == "numérica" and c in df.columns]
    cat_cols = [c for c, r in roles.items() if r == "categórica" and c in df.columns]

    # ---- 3. Atípicos ------------------------------------------------------ #
    flags = pd.DataFrame(False, index=df.index, columns=num_cols)
    bounds_rows = []
    drop_rows = pd.Series(False, index=df.index)
    if cfg["out_method"] != "Ninguno":
        grp = df[cfg["out_group"]] if cfg["out_group"] in df.columns else None
        for c in cfg["out_cols"]:
            if c not in num_cols:
                continue
            s = df[c]
            lo, hi = outlier_bounds(s, cfg["out_method"], cfg["out_thr"], grp)
            fl = ((s < lo) | (s > hi)) & s.notna()
            flags[c] = fl
            bounds_rows.append({"Variable": c, "Límite inferior": float(lo.min()), "Límite superior": float(hi.max()),
                                "Atípicos": int(fl.sum()), "% atípicos": round(100 * fl.mean(), 2)})
            if not fl.any():
                continue
            t = cfg["out_treat"]
            if t.startswith("Winsorizar"):
                df[c] = s.clip(lower=lo, upper=hi)
            elif t.startswith("Reemplazar por nulo"):
                df.loc[fl, c] = np.nan
            elif t.startswith("Reemplazar por la mediana"):
                df.loc[fl, c] = s[~fl].median()
            elif t.startswith("Eliminar"):
                drop_rows |= fl
            add("Atípicos", c, f"{cfg['out_method']} (umbral {cfg['out_thr']}) -> {t}", fl.sum())
        if drop_rows.any():
            df = df[~drop_rows]
    bounds = pd.DataFrame(bounds_rows)

    # ---- 4. Imputación ---------------------------------------------------- #
    df_pre_imp = df.copy()
    drop_rows = pd.Series(False, index=df.index)
    model_cols = [c for c in num_cols if c != target or cfg["use_target_model"]]
    model_cache = {}

    def model_impute(kind: str) -> pd.DataFrame:
        if kind not in model_cache:
            M = df[model_cols].astype(float)
            M = M.loc[:, M.notna().any()]
            sc = StandardScaler()
            Ms = sc.fit_transform(M)
            if kind.startswith("KNN"):
                imp = KNNImputer(n_neighbors=int(max(1, min(cfg["knn_k"], len(M) - 1))))
            else:
                imp = IterativeImputer(random_state=0, max_iter=20)
            out = sc.inverse_transform(imp.fit_transform(Ms))
            model_cache[kind] = pd.DataFrame(out, index=M.index, columns=M.columns)
        return model_cache[kind]

    for c in num_cols:
        miss = df[c].isna()
        n = int(miss.sum())
        if not n:
            continue
        method = cfg["imp_overrides"].get(c, cfg["imp_num"])
        lo_obs, hi_obs = df[c].min(), df[c].max()
        gcol = cfg["imp_group"] if cfg["imp_group"] in df.columns else None
        if cfg["add_flags"] and method != "No imputar":
            df[f"{c}_imputado"] = miss.astype(int)
        if method in ("Media", "Mediana"):
            fn = "mean" if method == "Media" else "median"
            fill = getattr(df[c], fn)()
            if gcol:
                gfill = df.groupby(gcol)[c].transform(fn)
                df[c] = df[c].fillna(gfill).fillna(fill)
            else:
                df[c] = df[c].fillna(fill)
        elif method == "Moda":
            m = df[c].mode()
            df[c] = df[c].fillna(m.iloc[0] if len(m) else df[c].median())
        elif method.startswith(("KNN", "Iterativo")):
            M = model_impute(method)
            if c in M.columns:
                df[c] = df[c].fillna(M[c]).clip(lower=lo_obs, upper=hi_obs)
            else:
                df[c] = df[c].fillna(df[c].median())
                method += " (objetivo fuera del modelo -> mediana)"
        elif method == "Constante":
            df[c] = df[c].fillna(cfg["imp_const"])
        elif method == "Eliminar filas":
            drop_rows |= miss
        add("Imputación", c, method, n)

    for c in cat_cols:
        miss = df[c].isna()
        n = int(miss.sum())
        if not n:
            continue
        method = cfg["imp_cat"]
        if method == "Moda":
            m = df[c].mode()
            df[c] = df[c].fillna(m.iloc[0] if len(m) else "Desconocido")
        elif method.startswith("Constante"):
            df[c] = df[c].fillna("Desconocido")
        elif method == "Eliminar filas":
            drop_rows |= miss
        add("Imputación", c, method, n)
    if drop_rows.any():
        df = df[~drop_rows]

    # ---- 5. Variables derivadas ------------------------------------------ #
    roles_out = dict(roles)
    for c in df.columns:
        if c not in roles_out:
            roles_out[c] = "indicador"
    seq = [c for c in cfg["derived_seq"] if c in df.columns]
    if cfg["add_derived"] and len(seq) >= 2:
        for a, b in zip(seq[:-1], seq[1:]):
            name = f"delta_{b}_vs_{a}"
            df[name] = df[b] - df[a]
            roles_out[name] = "numérica"
            add("Variable derivada", name, f"{b} - {a}", len(df))
        if len(seq) > 2:
            name = f"mejora_total_{seq[0]}_a_{seq[-1]}"
            df[name] = df[seq[-1]] - df[seq[0]]
            roles_out[name] = "numérica"
            add("Variable derivada", name, f"{seq[-1]} - {seq[0]}", len(df))

    return {
        "df": df, "df_typed": df_typed, "df_pre_imp": df_pre_imp, "log": pd.DataFrame(log),
        "flags": flags, "bounds": bounds, "roles": roles_out,
    }


# --------------------------------------------------------------------------- #
# Codificación y estadística
# --------------------------------------------------------------------------- #
def default_order(cats: list) -> list:
    low = {strip_accents(str(c)).lower(): c for c in cats}
    for order in KNOWN_ORDERS:
        if set(low) <= set(order):
            return [low[k] for k in order if k in low]
    if len(cats) == 2:
        pos = [c for c in cats if strip_accents(str(c)).lower() in ("si", "yes", "true", "1")]
        if pos:
            return [c for c in cats if c not in pos] + pos
    return sorted(cats, key=str)


def encode_categoricals(df, cat_cols, modes, orders):
    parts, info = [], {}
    for c in cat_cols:
        mode = modes.get(c, "Auto")
        cats = list(df[c].dropna().unique())
        order = orders.get(c) or default_order(cats)
        auto_ordinal = (len(cats) == 2) or set(strip_accents(str(x)).lower() for x in cats) <= set(sum(KNOWN_ORDERS, []))
        if mode == "Ordinal" or (mode == "Auto" and auto_ordinal):
            mp = {v: i for i, v in enumerate(order)}
            parts.append(df[c].map(mp).astype(float).rename(f"{c} (ordinal)"))
            info[c] = " < ".join(map(str, order))
        else:
            d = pd.get_dummies(df[c], prefix=c, drop_first=True, dtype=float)
            d[df[c].isna()] = np.nan
            parts.append(d)
            info[c] = f"one-hot (referencia: {sorted(cats, key=str)[0]})"
    out = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)
    return out, info


def strength(r: float) -> str:
    a = abs(r)
    return ("Despreciable" if a < 0.1 else "Débil" if a < 0.3 else "Moderada" if a < 0.5
            else "Fuerte" if a < 0.7 else "Muy fuerte")


def corr_with_target(X: pd.DataFrame, y: pd.Series, method: str) -> pd.DataFrame:
    rows = []
    fn = {"Pearson": stats.pearsonr, "Spearman": stats.spearmanr, "Kendall": stats.kendalltau}[method]
    for c in X.columns:
        d = pd.concat([X[c], y], axis=1).dropna()
        if len(d) < 4 or d.iloc[:, 0].nunique() < 2:
            continue
        r, p = fn(d.iloc[:, 0], d.iloc[:, 1])
        rows.append({"Variable": c, "r": r, "p-valor": p, "n": len(d), "Fuerza": strength(r),
                     "Dirección": "Positiva" if r > 0 else "Negativa"})
    return pd.DataFrame(rows).sort_values("r", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def categorical_effects(df, cat_cols, target, alpha):
    rows = []
    for c in cat_cols:
        sub = df[[c, target]].dropna()
        groups = [g[target].values for _, g in sub.groupby(c) if len(g) >= 2]
        if len(groups) < 2:
            continue
        if len(groups) == 2:
            a, b = groups
            t, p = stats.ttest_ind(a, b, equal_var=False)
            try:
                pn = stats.mannwhitneyu(a, b).pvalue
            except ValueError:
                pn = np.nan
            sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
            eff, eff_name = (a.mean() - b.mean()) / sp if sp > 0 else np.nan, "d de Cohen"
            test = "t de Welch"
        else:
            t, p = stats.f_oneway(*groups)
            try:
                pn = stats.kruskal(*groups).pvalue
            except ValueError:
                pn = np.nan
            allv = np.concatenate(groups)
            ssb = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups)
            sst = ((allv - allv.mean()) ** 2).sum()
            eff, eff_name = (ssb / sst if sst > 0 else np.nan), "eta²"
            test = "ANOVA"
        rows.append({"Variable": c, "Prueba": test, "Estadístico": t, "p-valor": p, "p no paramétrico": pn,
                     "Medida de efecto": eff_name, "Tamaño del efecto": eff, "Significativo": "Sí" if p < alpha else "No"})
    return pd.DataFrame(rows)


def ols_standardized(X: pd.DataFrame, y: pd.Series):
    d = pd.concat([X, y.rename("__y__")], axis=1).dropna()
    Xv = d.drop(columns="__y__")
    Xv = Xv.loc[:, Xv.std(ddof=0) > 0]
    n, p = Xv.shape
    if n <= p + 2 or p == 0:
        return None
    Z = (Xv - Xv.mean()) / Xv.std(ddof=0)
    yz = (d["__y__"] - d["__y__"].mean()) / d["__y__"].std(ddof=0)
    A = np.column_stack([np.ones(n), Z.values])
    beta, *_ = np.linalg.lstsq(A, yz.values, rcond=None)
    resid = yz.values - A @ beta
    dfr = n - p - 1
    sigma2 = resid @ resid / dfr
    se = np.sqrt(np.diag(sigma2 * np.linalg.pinv(A.T @ A)))
    t = beta / se
    pv = 2 * stats.t.sf(np.abs(t), dfr)
    r2 = 1 - (resid @ resid) / ((yz - yz.mean()) ** 2).sum()
    r2a = 1 - (1 - r2) * (n - 1) / dfr
    crit = stats.t.ppf(0.975, dfr)
    try:
        vif = np.diag(np.linalg.inv(np.corrcoef(Z.values, rowvar=False))) if p > 1 else np.array([1.0])
    except np.linalg.LinAlgError:
        vif = np.full(p, np.nan)
    res = pd.DataFrame({
        "Variable": Xv.columns, "Beta estandarizado": beta[1:], "IC95 inf": beta[1:] - crit * se[1:],
        "IC95 sup": beta[1:] + crit * se[1:], "p-valor": pv[1:], "VIF": vif,
    }).sort_values("Beta estandarizado", key=lambda s: s.abs(), ascending=False)
    return {"coefs": res, "r2": r2, "r2_adj": r2a, "n": n}


# --------------------------------------------------------------------------- #
# Pestañas
# --------------------------------------------------------------------------- #
def tab_quality(raw, res, roles_user, target, enc, sep):
    df, typed, log = res["df"], res["df_typed"], res["log"]
    miss_before = int(typed.isna().sum().sum())
    miss_after = int(df.drop(columns=[c for c in df.columns if c.endswith("_imputado")]).isna().sum().sum())
    c = st.columns(5)
    c[0].metric("Filas originales", len(raw))
    c[1].metric("Filas finales", len(df), delta=len(df) - len(raw))
    c[2].metric("Columnas finales", df.shape[1])
    c[3].metric("Nulos (antes → después)", f"{miss_before} → {miss_after}")
    c[4].metric("Atípicos marcados", int(res["flags"].values.sum()))
    st.caption(f"Codificación detectada: **{enc}** · Separador: **{sep or 'n/a'}** (el BOM del encabezado se elimina automáticamente)")

    st.subheader("Bitácora de transformaciones")
    if len(log):
        show_df(log)
    else:
        st.success("No se requirió ninguna transformación con la configuración actual.")

    left, right = st.columns(2)
    with left:
        st.subheader("Nulos por variable")
        mb = typed.isna().sum().rename("Antes")
        ma = df[[c for c in typed.columns if c in df.columns]].isna().sum().rename("Después")
        m = pd.concat([mb, ma], axis=1).reset_index().rename(columns={"index": "Variable"})
        m = m.melt("Variable", var_name="Etapa", value_name="Nulos")
        fig = px.bar(m, x="Variable", y="Nulos", color="Etapa", barmode="group", color_discrete_sequence=VIS["palette"])
        show_plot(fig)
    with right:
        st.subheader("Perfil de variables")
        prof = pd.DataFrame({
            "Rol": pd.Series(roles_user), "Tipo final": df.dtypes.astype(str),
            "Nulos finales": df.isna().sum(), "Únicos": df.nunique(),
        }).loc[lambda d: d.index.isin(df.columns)]
        show_df(prof)

    a, b = st.columns(2)
    with a:
        st.subheader("Datos originales")
        show_df(raw.head(30))
    with b:
        st.subheader("Datos preparados")
        show_df(df.head(30))


def tab_eda(res, roles, target, num_cols, cat_cols, text_cols):
    df, typed = res["df"], res["df_typed"]
    t1, t2, t3, t4, t5 = st.tabs(["Resumen", "Distribuciones", "Categóricas", "Atípicos", "Texto libre"])

    with t1:
        st.subheader("Estadísticos numéricos")
        d = df[num_cols].describe().T
        d["asimetría"] = df[num_cols].skew()
        d["curtosis"] = df[num_cols].kurt()
        d["CV %"] = 100 * df[num_cols].std() / df[num_cols].mean().replace(0, np.nan)
        show_df(d.round(3))
        if cat_cols:
            st.subheader("Frecuencias categóricas")
            cols = st.columns(min(4, len(cat_cols)))
            for i, c in enumerate(cat_cols):
                vc = df[c].value_counts(dropna=False).rename_axis(c).reset_index(name="n")
                vc["%"] = (100 * vc["n"] / vc["n"].sum()).round(1)
                with cols[i % len(cols)]:
                    show_df(vc)

    with t2:
        c1, c2, c3, c4 = st.columns(4)
        var = c1.selectbox("Variable", num_cols, index=num_cols.index(target) if target in num_cols else 0, key="eda_var")
        kind = c2.selectbox("Gráfico", ["Histograma", "Caja", "Violín", "ECDF"], key="eda_kind")
        color = c3.selectbox("Color por", ["(ninguno)"] + cat_cols, key="eda_color")
        bins = c4.slider("Bins", 5, 60, 20, key="eda_bins")
        col = None if color == "(ninguno)" else color
        kw = dict(color=col, color_discrete_sequence=VIS["palette"])
        if kind == "Histograma":
            marg = st.radio("Marginal", ["box", "violin", "rug", "ninguno"], horizontal=True, key="eda_marg")
            fig = px.histogram(df, x=var, nbins=bins, marginal=None if marg == "ninguno" else marg,
                               opacity=VIS["opacity"], barmode="overlay", **kw)
        elif kind == "Caja":
            fig = px.box(df, y=var, x=col, points="all", **kw)
        elif kind == "Violín":
            fig = px.violin(df, y=var, x=col, box=True, points="all", **kw)
        else:
            fig = px.ecdf(df, x=var, **kw)
        show_plot(fig, f"Distribución de {var}")
        s = df[var].dropna()
        if len(s) >= 8:
            sw = stats.shapiro(s)
            st.caption(f"Shapiro-Wilk: W={sw.statistic:.3f}, p={sw.pvalue:.4f} → "
                       f"{'compatible con normalidad' if sw.pvalue > 0.05 else 'se aparta de la normalidad'} (α=0.05).")

    with t3:
        if not cat_cols:
            st.info("No hay variables categóricas.")
        else:
            c1, c2, c3 = st.columns(3)
            cv = c1.selectbox("Variable", cat_cols, key="cat_var")
            cross = c2.selectbox("Cruzar con", ["(ninguna)"] + [c for c in cat_cols if c != cv], key="cat_cross")
            norm = c3.selectbox("Mostrar", ["Conteo", "Porcentaje"], key="cat_norm")
            if cross == "(ninguna)":
                vc = df[cv].value_counts().rename_axis(cv).reset_index(name="n")
                vc["Porcentaje"] = 100 * vc["n"] / vc["n"].sum()
                fig = px.bar(vc, x=cv, y="n" if norm == "Conteo" else "Porcentaje", color=cv,
                             color_discrete_sequence=VIS["palette"], text_auto=".1f" if norm != "Conteo" else True)
            else:
                ct = pd.crosstab(df[cv], df[cross])
                if norm == "Porcentaje":
                    ct = ct.div(ct.sum(axis=1), axis=0) * 100
                fig = px.bar(ct.reset_index().melt(cv, var_name=cross, value_name="valor"), x=cv, y="valor",
                             color=cross, barmode="stack", color_discrete_sequence=VIS["palette"])
                chi = stats.chi2_contingency(pd.crosstab(df[cv], df[cross]))
                st.caption(f"Chi² = {chi[0]:.2f}, p = {chi[1]:.4f}")
            show_plot(fig)

    with t4:
        flags, bounds = res["flags"], res["bounds"]
        if bounds.empty:
            st.info("Activa un método de detección en la barra lateral (sección *Atípicos*).")
        else:
            show_df(bounds.round(3))
            c1, c2 = st.columns(2)
            ov = c1.selectbox("Variable", list(bounds["Variable"]), key="out_var")
            view = c2.selectbox("Vista", ["Caja con puntos marcados", "Antes vs. después", "Dispersión vs. objetivo"],
                                key="out_view")
            pre = typed[ov]
            fl = flags[ov].reindex(typed.index).fillna(False)
            if view.startswith("Caja"):
                dd = pd.DataFrame({ov: pre, "Atípico": np.where(fl, "Sí", "No")})
                fig = px.strip(dd, y=ov, color="Atípico", color_discrete_map={"Sí": "#e4572e", "No": "#4c78a8"})
                fig.add_trace(go.Box(y=pre, name="Caja", boxpoints=False, marker_color="gray", opacity=0.4))
            elif view.startswith("Antes"):
                after = df[ov] if ov in df.columns else pre
                fig = go.Figure()
                fig.add_trace(go.Histogram(x=pre, name="Antes", opacity=VIS["opacity"]))
                fig.add_trace(go.Histogram(x=after, name="Después", opacity=VIS["opacity"]))
                fig.update_layout(barmode="overlay")
            else:
                dd = pd.DataFrame({ov: pre, target: typed[target], "Atípico": np.where(fl, "Sí", "No")})
                fig = px.scatter(dd, x=ov, y=target, color="Atípico", color_discrete_map={"Sí": "#e4572e", "No": "#4c78a8"},
                                 opacity=VIS["opacity"])
            show_plot(fig, f"Atípicos en {ov}")
            rows = typed.loc[flags[ov].reindex(typed.index).fillna(False)]
            if len(rows):
                st.write("Registros marcados:")
                show_df(rows)

    with t5:
        if not text_cols:
            st.info("No hay columnas de texto libre.")
        else:
            tc = st.selectbox("Columna de texto", text_cols, key="txt_col")
            topn = st.slider("Palabras a mostrar", 5, 40, 15, key="txt_n")
            words = Counter(w for t in df[tc].dropna().astype(str)
                            for w in re.findall(r"\w+", t.lower()) if len(w) > 3 and w not in STOPWORDS)
            wd = pd.DataFrame(words.most_common(topn), columns=["Palabra", "Frecuencia"])
            a, b = st.columns(2)
            with a:
                show_plot(px.bar(wd[::-1], x="Frecuencia", y="Palabra", orientation="h",
                                 color_discrete_sequence=VIS["palette"]), "Palabras más frecuentes")
            with b:
                g = df.groupby(tc)[target].agg(["count", "mean"]).reset_index().rename(
                    columns={"count": "n", "mean": f"{target} promedio"}).sort_values(f"{target} promedio")
                show_plot(px.bar(g, x=f"{target} promedio", y=tc, orientation="h", hover_data=["n"],
                                 color_discrete_sequence=VIS["palette"]), f"{target} promedio por comentario")
            st.caption("Los comentarios repetidos indican plantillas; la diferencia entre ellos puede ser ruido si n es pequeño.")


def tab_trends(df, target, num_cols, cat_cols):
    st.subheader("Evolución entre cortes")
    grade_like = [c for c in num_cols if "nota" in c.lower() and not c.startswith(("delta_", "mejora_"))]
    c1, c2, c3 = st.columns(3)
    seq = c1.multiselect("Columnas en orden temporal", num_cols, default=grade_like, key="tr_seq")
    group = c2.selectbox("Segmentar por", ["(ninguno)"] + cat_cols, key="tr_group")
    stat = c3.selectbox("Estadístico", ["Media", "Mediana"], key="tr_stat")
    if len(seq) >= 2:
        gcol = None if group == "(ninguno)" else group
        long = df[seq + ([gcol] if gcol else [])].melt(id_vars=[gcol] if gcol else None, var_name="Etapa", value_name="Nota")
        keys = ([gcol] if gcol else []) + ["Etapa"]
        agg = long.groupby(keys, observed=True)["Nota"].agg(
            valor="mean" if stat == "Media" else "median", sem="sem").reset_index()
        agg["Etapa"] = pd.Categorical(agg["Etapa"], categories=seq, ordered=True)
        agg = agg.sort_values(keys)
        show_traj = st.checkbox("Superponer trayectorias individuales (muestra)", False, key="tr_traj")
        fig = px.line(agg, x="Etapa", y="valor", color=gcol, markers=True, error_y="sem",
                      color_discrete_sequence=VIS["palette"], category_orders={"Etapa": seq})
        if show_traj:
            nmax = st.slider("Estudiantes a mostrar", 5, min(100, len(df)), min(30, len(df)), key="tr_traj_n")
            for _, row in df[seq].dropna().sample(min(nmax, len(df)), random_state=1).iterrows():
                fig.add_trace(go.Scatter(x=seq, y=row.values, mode="lines", line=dict(width=1, color="rgba(120,120,120,.25)"),
                                         showlegend=False, hoverinfo="skip"))
        show_plot(fig, "Trayectoria de notas (barras = error estándar)")

        a, b = seq[0], seq[-1]
        dlt = (df[b] - df[a]).dropna()
        m = st.columns(4)
        m[0].metric(f"Cambio medio {a}→{b}", f"{dlt.mean():+.2f}")
        m[1].metric("% que mejoran", f"{100 * (dlt > 0).mean():.0f}%")
        m[2].metric("% que empeoran", f"{100 * (dlt < 0).mean():.0f}%")
        if len(dlt) > 2:
            m[3].metric("t pareada (p)", f"{stats.ttest_rel(df[b], df[a], nan_policy='omit').pvalue:.4f}")
        dd = pd.DataFrame({"cambio": df[b] - df[a], gcol or "_": df[gcol] if gcol else "Todos"})
        show_plot(px.histogram(dd, x="cambio", color=gcol or "_", nbins=25, barmode="overlay", opacity=VIS["opacity"],
                                color_discrete_sequence=VIS["palette"]), f"Distribución del cambio {a} → {b}")
    else:
        st.info("Selecciona al menos dos columnas.")

    st.divider()
    st.subheader("Relación entre dos variables")
    c1, c2, c3, c4 = st.columns(4)
    x = c1.selectbox("Eje X", [c for c in num_cols if c != target] or num_cols, key="tr_x")
    y = c2.selectbox("Eje Y", num_cols, index=num_cols.index(target) if target in num_cols else 0, key="tr_y")
    color = c3.selectbox("Color por", ["(ninguno)"] + cat_cols, key="tr_color")
    deg = c4.selectbox("Tendencia", ["Ninguna", "Lineal", "Polinomial grado 2", "Polinomial grado 3"], key="tr_deg")
    d = df[[x, y] + ([color] if color != "(ninguno)" else [])].dropna()
    fig = px.scatter(d, x=x, y=y, color=None if color == "(ninguno)" else color, opacity=VIS["opacity"],
                     color_discrete_sequence=VIS["palette"])
    if deg != "Ninguna" and len(d) > 5 and d[x].nunique() > 3:
        k = {"Lineal": 1, "Polinomial grado 2": 2, "Polinomial grado 3": 3}[deg]
        coef = np.polyfit(d[x], d[y], k)
        xs = np.linspace(d[x].min(), d[x].max(), 100)
        fig.add_trace(go.Scatter(x=xs, y=np.polyval(coef, xs), mode="lines", name=f"Tendencia ({deg})",
                                 line=dict(color="black", dash="dash")))
        r, p = stats.pearsonr(d[x], d[y])
        st.caption(f"Pearson r = {r:.3f} (p = {p:.4g}) · Spearman ρ = {stats.spearmanr(d[x], d[y]).statistic:.3f}")
    show_plot(fig, f"{y} vs {x}")

    st.subheader("Promedio de Y por intervalos de X")
    c1, c2 = st.columns(2)
    nb = c1.slider("Número de intervalos", 3, 15, 6, key="tr_nb")
    bm = c2.selectbox("Tipo de intervalos", ["Cuantiles (mismo n)", "Anchos iguales"], key="tr_bm")
    try:
        bins = pd.qcut(d[x], nb, duplicates="drop") if bm.startswith("Cuantiles") else pd.cut(d[x], nb)
        g = d.groupby(bins, observed=True)[y].agg(["mean", "sem", "count"]).reset_index()
        g[x] = g[x].astype(str)
        fig = px.line(g, x=x, y="mean", error_y="sem", markers=True, hover_data=["count"],
                      color_discrete_sequence=VIS["palette"])
        show_plot(fig, f"{y} promedio por intervalos de {x}")
    except ValueError:
        st.warning("No se pudieron formar intervalos con esta variable.")


def tab_corr(df, roles, target, num_cols, cat_cols):
    st.subheader("Matriz de correlación")
    c1, c2, c3 = st.columns(3)
    method = c1.selectbox("Método", ["Pearson", "Spearman", "Kendall"], key="co_m")
    cols = c2.multiselect("Variables", num_cols, default=[c for c in num_cols if not c.startswith(("delta_", "mejora_"))],
                          key="co_cols")
    tri = c3.checkbox("Mostrar solo triángulo inferior", True, key="co_tri")
    if len(cols) >= 2:
        corr = df[cols].corr(method=method.lower())
        if tri:
            corr = corr.where(np.tril(np.ones(corr.shape, dtype=bool)))
        fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto")
        show_plot(fig, f"Correlación de {method}")

    st.divider()
    st.subheader(f"Efecto de las variables sobre **{target}**")
    c1, c2, c3 = st.columns(3)
    alpha = c1.select_slider("Nivel de significancia α", [0.01, 0.05, 0.10], value=0.05, key="co_a")
    rmin = c2.slider("|r| mínimo considerado relevante", 0.0, 0.8, 0.3, 0.05, key="co_rmin")
    excl = c3.checkbox("Excluir otras notas del análisis", True, key="co_excl",
                       help="nota_corte1/2 están mecánicamente ligadas a la nota final; excluirlas permite ver el efecto de hábitos y contexto.")

    with st.expander("Codificación de variables categóricas", expanded=False):
        modes, orders = {}, {}
        for c in cat_cols:
            cats = list(df[c].dropna().unique())
            cc1, cc2 = st.columns([1, 2])
            modes[c] = cc1.selectbox(c, ["Auto", "Ordinal", "One-hot"], key=f"enc_{c}")
            if modes[c] == "Ordinal":
                orders[c] = cc2.multiselect(f"Orden de {c} (menor → mayor)", cats, default=default_order(cats), key=f"ord_{c}")
    enc, info = encode_categoricals(df, cat_cols, modes, orders)
    base = [c for c in num_cols if c != target and not c.startswith(("delta_", "mejora_"))]
    feats_all = pd.concat([df[base], enc], axis=1)
    if excl:
        keep = [c for c in feats_all.columns if "nota" not in c.lower()]
    else:
        keep = list(feats_all.columns)
    feats = st.multiselect("Variables explicativas", list(feats_all.columns), default=keep, key=f"co_feats_{excl}")
    if not feats:
        st.info("Selecciona variables explicativas.")
        return
    X, y = feats_all[feats], df[target]

    ct = corr_with_target(X, y, method)
    ct["Relevante"] = np.where((ct["r"].abs() >= rmin) & (ct["p-valor"] < alpha), "Sí", "No")
    a, b = st.columns([3, 2])
    with a:
        fig = px.bar(ct.sort_values("r"), x="r", y="Variable", orientation="h", color="r",
                     color_continuous_scale="RdBu_r", range_color=[-1, 1], hover_data=["p-valor", "n", "Fuerza"])
        fig.add_vline(x=rmin, line_dash="dot")
        fig.add_vline(x=-rmin, line_dash="dot")
        show_plot(fig, f"Correlación ({method}) con {target}")
    with b:
        show_df(ct.round(4))
    rel = ct[ct["Relevante"] == "Sí"]
    if len(rel):
        st.success("Efectos relevantes: " + "; ".join(f"**{r.Variable}** ({r.Dirección.lower()}, r={r.r:.2f})" for r in rel.itertuples()))
    else:
        st.warning("Ninguna variable supera el umbral de relevancia y significancia elegido.")

    st.subheader("Diferencias de la nota por categoría")
    eff = categorical_effects(df, cat_cols, target, alpha)
    if len(eff):
        show_df(eff.round(4))
        c1, c2 = st.columns(2)
        cv = c1.selectbox("Variable categórica", cat_cols, key="co_catv")
        pk = c2.selectbox("Gráfico", ["Caja", "Violín", "Barras de promedio ± IC95"], key="co_catp")
        if pk == "Caja":
            fig = px.box(df, x=cv, y=target, color=cv, points="all", color_discrete_sequence=VIS["palette"])
        elif pk == "Violín":
            fig = px.violin(df, x=cv, y=target, color=cv, box=True, points="all", color_discrete_sequence=VIS["palette"])
        else:
            g = df.groupby(cv)[target].agg(["mean", "sem"]).reset_index()
            g["ic"] = 1.96 * g["sem"]
            fig = px.bar(g, x=cv, y="mean", error_y="ic", color=cv, color_discrete_sequence=VIS["palette"])
        show_plot(fig, f"{target} por {cv}")
        st.caption("Codificación usada → " + " | ".join(f"{k}: {v}" for k, v in info.items()))

    st.divider()
    st.subheader("Modelo explicativo (regresión múltiple estandarizada)")
    m = ols_standardized(X, y)
    if m is None:
        st.warning("No hay datos suficientes para ajustar el modelo con estas variables.")
    else:
        k = st.columns(3)
        k[0].metric("R²", f"{m['r2']:.3f}")
        k[1].metric("R² ajustado", f"{m['r2_adj']:.3f}")
        k[2].metric("n", m["n"])
        co = m["coefs"]
        fig = go.Figure(go.Bar(
            x=co["Beta estandarizado"], y=co["Variable"], orientation="h",
            error_x=dict(type="data", symmetric=False, array=co["IC95 sup"] - co["Beta estandarizado"],
                         arrayminus=co["Beta estandarizado"] - co["IC95 inf"]),
            marker_color=np.where(co["p-valor"] < alpha, VIS["palette"][0], "lightgray")))
        fig.update_yaxes(autorange="reversed")
        show_plot(fig, "Beta estandarizado ± IC95% (gris = no significativo)")
        show_df(co.round(4))
        st.caption("VIF > 5 sugiere multicolinealidad: interpreta con cautela los coeficientes de esas variables.")

    if st.checkbox("Calcular importancia con Random Forest (no lineal)", False, key="co_rf"):
        n_est = st.select_slider("Árboles", [50, 100, 200, 400], value=200, key="co_rf_n")
        d = pd.concat([X, y], axis=1).dropna()
        if len(d) > 20:
            rf = RandomForestRegressor(n_estimators=n_est, random_state=0, min_samples_leaf=2).fit(d[feats], d[target])
            pi = permutation_importance(rf, d[feats], d[target], n_repeats=10, random_state=0)
            imp = pd.DataFrame({"Variable": feats, "Importancia": pi.importances_mean, "sd": pi.importances_std}) \
                .sort_values("Importancia")
            show_plot(px.bar(imp, x="Importancia", y="Variable", orientation="h", error_x="sd",
                             color_discrete_sequence=VIS["palette"]), "Importancia por permutación")


def tab_export(res, cfg, target):
    df = res["df"]
    st.subheader("Descargar resultados")
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("⬇️ Datos preparados (CSV)", csv_bytes, "datos_preparados.csv", "text/csv")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.to_excel(xw, "datos_preparados", index=False)
        res["log"].to_excel(xw, "bitacora", index=False)
        if not res["bounds"].empty:
            res["bounds"].to_excel(xw, "limites_atipicos", index=False)
        res["flags"].astype(int).to_excel(xw, "marcas_atipicos")
        pd.DataFrame({"parametro": list(cfg), "valor": [json.dumps(v, default=str, ensure_ascii=False) for v in cfg.values()]}) \
            .to_excel(xw, "configuracion", index=False)
    st.download_button("⬇️ Reporte completo (Excel)", buf.getvalue(), "reporte_preparacion.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.download_button("⬇️ Configuración (JSON)", json.dumps(cfg, default=str, ensure_ascii=False, indent=2).encode("utf-8"),
                       "configuracion.json", "application/json")


# --------------------------------------------------------------------------- #
# Aplicación
# --------------------------------------------------------------------------- #
def default_range(col: str):
    n = col.lower()
    if "nota" in n:
        return 0.0, 5.0
    if "pct" in n or "%" in n or "porcentaje" in n:
        return 0.0, 100.0
    if any(k in n for k in ("hora", "clic", "click")):
        return 0.0, np.nan
    return np.nan, np.nan


def main():
    _chart_counter["n"] = 0
    st.title("🎓 Preparación y análisis de factores sobre la nota final")

    up = st.file_uploader("Arrastra aquí tu archivo o haz clic para buscarlo (CSV, TSV o XLSX con la misma estructura)",
                          type=["csv", "tsv", "txt", "xlsx", "xls"])
    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experto.csv")
    use_local = False
    if up is None and os.path.exists(local):
        use_local = st.checkbox("Usar el archivo local de ejemplo (experto.csv)", value=False)
    if up is None and not use_local:
        st.info("Carga un archivo para comenzar. Columnas esperadas: " + ", ".join(EXPECTED_COLUMNS))
        return
    if up is not None:
        raw, enc, sep = load_file(up.getvalue(), up.name)
        sig = f"{up.name}_{len(raw)}"
    else:
        with open(local, "rb") as f:
            raw, enc, sep = load_file(f.read(), "experto.csv")
        sig = f"local_{len(raw)}"

    missing = [c for c in EXPECTED_COLUMNS if c not in raw.columns]
    extra = [c for c in raw.columns if c not in EXPECTED_COLUMNS]
    if missing:
        st.warning(f"Faltan columnas esperadas: {missing}. La app seguirá funcionando con lo disponible.")
    if extra:
        st.info(f"Columnas adicionales detectadas: {extra}")

    # ------------------------- barra lateral -------------------------------- #
    sb = st.sidebar
    sb.title("⚙️ Configuración")
    auto = detect_roles(raw)

    with sb.expander("1️⃣ Variables y roles", expanded=True):
        roles = {c: st.selectbox(c, ROLES, index=ROLES.index(auto[c]), key=f"role_{c}_{sig}") for c in raw.columns}
        num_opts = [c for c, r in roles.items() if r == "numérica"]
        if not num_opts:
            st.error("Debe haber al menos una variable numérica.")
            return
        tdef = "nota_final" if "nota_final" in num_opts else num_opts[-1]
        target = st.selectbox("🎯 Variable objetivo", num_opts, index=num_opts.index(tdef), key=f"target_{sig}")

    cfg = {}
    with sb.expander("2️⃣ Limpieza"):
        cfg["strip_text"] = st.checkbox("Quitar espacios y vacíos en texto", True)
        cfg["harmonize"] = st.checkbox("Unificar categorías (tildes/mayúsculas)", True)
        cfg["case"] = st.selectbox("Formato de categorías", ["Mantener", "Título", "minúsculas", "MAYÚSCULAS"])
        cfg["drop_dups"] = st.checkbox("Eliminar duplicados", True)
        id_cols = [c for c, r in roles.items() if r == "id"]
        cfg["dup_subset"] = st.multiselect("Duplicados según (vacío = todas las columnas)", list(raw.columns), default=id_cols[:1])
        cfg["drop_missing_target"] = st.checkbox("Eliminar filas sin variable objetivo", True)

    with sb.expander("3️⃣ Rangos válidos"):
        cfg["range_action"] = st.selectbox("Si un valor está fuera de rango", RANGE_ACTIONS)
        rd = pd.DataFrame([default_range(c) for c in num_opts], index=num_opts, columns=["mín", "máx"])
        try:
            red = st.data_editor(rd, key=f"rng_{sig}", width="stretch")
        except (TypeError, ValueError):
            red = st.data_editor(rd, key=f"rng_{sig}", use_container_width=True)
        cfg["ranges"] = {c: (None if pd.isna(red.loc[c, "mín"]) else float(red.loc[c, "mín"]),
                             None if pd.isna(red.loc[c, "máx"]) else float(red.loc[c, "máx"])) for c in red.index}

    cat_opts = [c for c, r in roles.items() if r == "categórica"]
    with sb.expander("4️⃣ Valores atípicos"):
        cfg["out_method"] = st.selectbox("Método de detección", OUT_METHODS, index=1)
        thr_cfg = {"IQR (Tukey)": (0.5, 4.0, 1.5, 0.1), "Z-score": (1.5, 5.0, 3.0, 0.1),
                   "Z robusto (MAD)": (1.5, 6.0, 3.5, 0.1), "Percentiles": (0.5, 10.0, 1.0, 0.5)}
        if cfg["out_method"] in thr_cfg:
            lo, hi, dv, stp = thr_cfg[cfg["out_method"]]
            lab = "Percentil de corte (%) en cada cola" if cfg["out_method"] == "Percentiles" else "Umbral (k / z)"
            cfg["out_thr"] = st.slider(lab, lo, hi, dv, stp)
        else:
            cfg["out_thr"] = 0.0
        cfg["out_cols"] = st.multiselect("Aplicar a", num_opts, default=[c for c in num_opts if c != target])
        cfg["out_group"] = st.selectbox("Calcular límites por grupo", ["(global)"] + cat_opts)
        cfg["out_treat"] = st.selectbox("Tratamiento", OUT_TREAT, index=1)

    with sb.expander("5️⃣ Imputación"):
        cfg["imp_num"] = st.selectbox("Método numérico por defecto", NUM_IMP)
        cfg["knn_k"] = st.slider("Vecinos (KNN)", 1, 15, 5) if cfg["imp_num"].startswith("KNN") else 5
        cfg["imp_const"] = st.number_input("Valor constante", value=0.0)
        cfg["imp_group"] = st.selectbox("Imputar media/mediana por grupo", ["(global)"] + cat_opts)
        cfg["use_target_model"] = st.checkbox("Usar la variable objetivo como predictora (KNN/iterativo)", False,
                                              help="Si se activa, se puede inflar artificialmente la relación con la nota final.")
        over = st.multiselect("Columnas con método distinto", num_opts)
        cfg["imp_overrides"] = {c: st.selectbox(f"Método para {c}", NUM_IMP, key=f"ov_{c}") for c in over}
        cfg["imp_cat"] = st.selectbox("Método categórico", CAT_IMP)
        cfg["add_flags"] = st.checkbox("Agregar columnas indicadoras '_imputado'", False)

    with sb.expander("6️⃣ Variables derivadas"):
        cfg["add_derived"] = st.checkbox("Crear cambios entre cortes", True)
        gl = [c for c in num_opts if "nota" in c.lower()]
        cfg["derived_seq"] = st.multiselect("Secuencia (orden temporal)", num_opts, default=gl)

    with sb.expander("🎨 Visualización"):
        VIS["template"] = st.selectbox("Tema", TEMPLATES)
        VIS["palette"] = PALETTES[st.selectbox("Paleta", list(PALETTES))]
        VIS["height"] = st.slider("Alto de gráficos (px)", 300, 800, 450, 50)
        VIS["opacity"] = st.slider("Opacidad", 0.2, 1.0, 0.75, 0.05)

    if cfg["out_group"] == "(global)":
        cfg["out_group"] = None
    if cfg["imp_group"] == "(global)":
        cfg["imp_group"] = None

    # ------------------------- ejecución ------------------------------------ #
    res = run_pipeline(raw, roles, target, cfg)
    df = res["df"]
    if df.empty:
        st.error("Con esta configuración no quedan filas. Ajusta los parámetros de limpieza.")
        return
    r_out = res["roles"]
    num_cols = [c for c in df.columns if r_out.get(c) == "numérica"]
    cat_cols = [c for c in df.columns if r_out.get(c) == "categórica"]
    text_cols = [c for c in df.columns if r_out.get(c) == "texto"]

    tabs = st.tabs(["📋 Datos y calidad", "🔎 EDA", "📈 Tendencias", "🔗 Correlaciones y efectos", "💾 Exportar"])
    with tabs[0]:
        tab_quality(raw, res, roles, target, enc, sep)
    with tabs[1]:
        tab_eda(res, r_out, target, num_cols, cat_cols, text_cols)
    with tabs[2]:
        tab_trends(df, target, num_cols, cat_cols)
    with tabs[3]:
        tab_corr(df, r_out, target, num_cols, cat_cols)
    with tabs[4]:
        tab_export(res, {**cfg, "target": target, "roles": roles}, target)


if __name__ == "__main__":
    main()
