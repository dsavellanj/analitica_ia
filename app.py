import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# -----------------------------------------------------------------------------
# CONFIGURACIÓN DE PÁGINA
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Preprocesamiento y EDA Pluviométrico",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🌧️ Plataforma de Preprocesamiento, Limpieza y EDA Hidrometeorológico")
st.markdown(
    "Cargue un archivo CSV de estación pluviométrica (arrastrando o mediante el botón) para "
    "realizar validación de calidad, reconstrucción temporal, imputación, tratamiento de atípicos y análisis exploratorio."
)

# -----------------------------------------------------------------------------
# CARGA DE ARCHIVO (DRAG & DROP O BOTÓN)
# -----------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Arrastre y suelte su archivo CSV aquí o haga clic para seleccionarlo",
    type=["csv"],
    help="Estructura esperada: codigo, fecha_hora, p1, p2, calidad"
)

if uploaded_file is None:
    st.info("👆 Por favor, cargue un archivo CSV (ej. `Estacion_pluviometrica_58_2024_06.csv`) para comenzar.")
    st.stop()

# Lectura con caché para optimizar rendimiento
@st.cache_data
def load_data(file, sep, encoding):
    return pd.read_csv(file, sep=sep, encoding=encoding)

with st.sidebar:
    st.header("⚙️ 1. Configuración de Lectura y Columnas")
    sep_opt = st.selectbox("Separador CSV", [",", ";", "\t"], index=0)
    enc_opt = st.selectbox("Codificación", ["utf-8", "latin-1", "cp1252"], index=0)

try:
    df_raw = load_data(uploaded_file, sep_opt, enc_opt)
except Exception as e:
    st.error(f"Error al leer el archivo: {e}")
    st.stop()

all_cols = df_raw.columns.tolist()

# Detección automática inteligente de columnas por defecto
def get_default_index(cols, target, fallback=0):
    return cols.index(target) if target in cols else min(fallback, len(cols) - 1)

with st.sidebar:
    st.subheader("Mapeo de Columnas")
    col_fecha = st.selectbox("Columna Fecha/Hora", all_cols, index=get_default_index(all_cols, "fecha_hora", 1))
    col_calidad = st.selectbox("Columna Calidad (Opcional)", ["Ninguna"] + all_cols,
                               index=(all_cols.index("calidad") + 1) if "calidad" in all_cols else 0)
    
    default_vars = [c for c in ["p1", "p2"] if c in all_cols]
    if not default_vars:
        default_vars = [c for c in all_cols if c not in [col_fecha, col_calidad, "codigo"]][:2]
        
    vars_analisis = st.multiselect(
        "Variables numéricas a procesar (Sensores)",
        options=[c for c in all_cols if c != col_fecha],
        default=default_vars
    )

if not vars_analisis:
    st.warning("⚠️ Seleccione al menos una variable numérica en el menú lateral para continuar.")
    st.stop()

# -----------------------------------------------------------------------------
# PIPELINE DE PREPROCESAMIENTO (SIDEBAR CONTROLS)
# -----------------------------------------------------------------------------
df = df_raw.copy()

# Conversión temporal
df[col_fecha] = pd.to_datetime(df[col_fecha], errors="coerce")
df = df.dropna(subset=[col_fecha]).sort_values(col_fecha).reset_index(drop=True)

with st.sidebar:
    st.header("🧹 2. Limpieza y Serie Temporal")
    
    # Reconstrucción de rejilla temporal
    reconstruir_tiempo = st.checkbox("Reconstruir frecuencia temporal continua", value=True,
                                     help="Detecta saltos de tiempo (gaps) y genera los registros faltantes como NaN para imputarlos.")
    freq_tiempo = st.selectbox("Frecuencia esperada", ["1min", "5min", "10min", "15min", "1h", "1D"], index=0)
    
    # Filtrado por códigos de calidad
    codigos_invalidos = []
    accion_calidad = "Mantener"
    if col_calidad != "Ninguna":
        codigos_unicos = sorted(df[col_calidad].dropna().unique().tolist())
        # Por defecto selecciona códigos distintos de 1 si existen
        default_bad = [c for c in codigos_unicos if c != 1]
        codigos_invalidos = st.multiselect(
            "Códigos de calidad a marcar como inválidos",
            options=codigos_unicos,
            default=default_bad,
            help="Ej. Códigos 1511 o 1512 indican fallos o alertas en uno de los pluviómetros."
        )
        accion_calidad = st.selectbox(
            "Acción sobre registros inválidos",
            ["Convertir a NaN (para imputar)", "Eliminar filas", "Mantener sin cambios"],
            index=0
        )

    # Valores físicamente imposibles / negativos
    limpiar_negativos = st.checkbox("Convertir valores negativos (< 0) a NaN", value=True)
    valores_centinela = st.text_input("Valores centinela a NaN (separados por coma)", value="-999, -99.9, 9999")

    st.header("🩹 3. Imputación de Faltantes")
    metodo_imputacion = st.selectbox(
        "Método de imputación",
        [
            "No imputar (dejar NaN)",
            "Ceros (0.0 - típico en lluvia)",
            "Interpolación Lineal",
            "Interpolación Temporal (Time)",
            "Forward Fill (Último valor válido)",
            "Backward Fill (Siguiente valor válido)",
            "Media de la variable",
            "Mediana de la variable",
            "Promedio entre sensores seleccionados"
        ],
        index=2
    )

    st.header("📉 4. Detección y Ajuste de Atípicos")
    metodo_outliers = st.selectbox(
        "Método de detección de atípicos",
        [
            "Ninguno (Sin ajuste)",
            "Umbral Físico Fijo (Máximo/Mínimo)",
            "Rango Intercuartílico (IQR - sobre valores > 0)",
            "Z-Score (Desviación Estándar)",
            "Percentil Superior (Quantile)"
        ],
        index=0
    )

    # Parámetros dinámicos según método de atípicos
    umbral_min, umbral_max = 0.0, 5.0
    iqr_mult = 3.0
    z_thresh = 3.5
    perc_val = 99.9

    if metodo_outliers == "Umbral Físico Fijo (Máximo/Mínimo)":
        umbral_min = st.number_input("Umbral mínimo permitido", value=0.0, step=0.1)
        umbral_max = st.number_input("Umbral máximo permitido (mm/intervalo)", value=1.5, step=0.1)
    elif metodo_outliers == "Rango Intercuartílico (IQR - sobre valores > 0)":
        iqr_mult = st.slider("Multiplicador IQR", 1.5, 10.0, 3.0, 0.5)
    elif metodo_outliers == "Z-Score (Desviación Estándar)":
        z_thresh = st.slider("Umbral Z-Score", 2.0, 8.0, 3.5, 0.1)
    elif metodo_outliers == "Percentil Superior (Quantile)":
        perc_val = st.slider("Percentil límite (%)", 95.0, 99.99, 99.9, 0.05)

    accion_outliers = st.selectbox(
        "Tratamiento de atípicos detectados",
        ["Recortar al umbral (Winsorizing / Clip)", "Reemplazar por NaN e imputar", "Reemplazar por Mediana"],
        index=0
    )

# -----------------------------------------------------------------------------
# EJECUCIÓN DEL PREPROCESAMIENTO
# -----------------------------------------------------------------------------
log_procesos = []

# 1. Eliminar duplicados exactos en fecha_hora
duplicados = df.duplicated(subset=[col_fecha]).sum()
if duplicados > 0:
    df = df.drop_duplicates(subset=[col_fecha], keep="first")
    log_procesos.append(f"Se eliminaron {duplicados} marcas de tiempo duplicadas.")

# 2. Reconstruir serie temporal continua
gaps_detectados = 0
if reconstruir_tiempo:
    rango_completo = pd.date_range(start=df[col_fecha].min(), end=df[col_fecha].max(), freq=freq_tiempo)
    gaps_detectados = len(rango_completo) - len(df)
    df = df.set_index(col_fecha).reindex(rango_completo).rename_axis(col_fecha).reset_index()
    if "codigo" in df.columns:
        df["codigo"] = df["codigo"].ffill().bfill()
    if gaps_detectados > 0:
        log_procesos.append(f"Se reconstruyeron {gaps_detectados} registros temporales faltantes con frecuencia `{freq_tiempo}`.")

# Asegurar tipo numérico en variables
for v in vars_analisis:
    df[v] = pd.to_numeric(df[v], errors="coerce")

# 3. Filtrado por calidad
registros_calidad_afectados = 0
if col_calidad != "Ninguna" and codigos_invalidos:
    mask_calidad = df[col_calidad].isin(codigos_invalidos)
    registros_calidad_afectados = int(mask_calidad.sum())
    if accion_calidad == "Convertir a NaN (para imputar)":
        df.loc[mask_calidad, vars_analisis] = np.nan
        log_procesos.append(f"Se marcaron como NaN {registros_calidad_afectados} registros con códigos de calidad {codigos_invalidos}.")
    elif accion_calidad == "Eliminar filas":
        df = df[~mask_calidad].reset_index(drop=True)
        log_procesos.append(f"Se eliminaron {registros_calidad_afectados} filas por códigos de calidad {codigos_invalidos}.")

# 4. Limpieza de negativos y valores centinela
centinelas = []
for item in valores_centinela.split(","):
    try:
        centinelas.append(float(item.strip()))
    except ValueError:
        pass

for v in vars_analisis:
    if limpiar_negativos:
        df.loc[df[v] < 0, v] = np.nan
    if centinelas:
        df.loc[df[v].isin(centinelas), v] = np.nan

nulos_antes_imputacion = df[vars_analisis].isna().sum().to_dict()

# 5. Función auxiliar de imputación
def aplicar_imputacion(dataframe, cols, metodo, fecha_col):
    df_out = dataframe.copy()
    if metodo == "Ceros (0.0 - típico en lluvia)":
        df_out[cols] = df_out[cols].fillna(0.0)
    elif metodo == "Interpolación Lineal":
        df_out[cols] = df_out[cols].interpolate(method="linear").bfill().ffill()
    elif metodo == "Interpolación Temporal (Time)":
        df_temp = df_out.set_index(fecha_col)
        df_temp[cols] = df_temp[cols].interpolate(method="time").bfill().ffill()
        df_out[cols] = df_temp[cols].values
    elif metodo == "Forward Fill (Último valor válido)":
        df_out[cols] = df_out[cols].ffill().bfill()
    elif metodo == "Backward Fill (Siguiente valor válido)":
        df_out[cols] = df_out[cols].bfill().ffill()
    elif metodo == "Media de la variable":
        for c in cols:
            df_out[c] = df_out[c].fillna(df_out[c].mean())
    elif metodo == "Mediana de la variable":
        for c in cols:
            df_out[c] = df_out[c].fillna(df_out[c].median())
    elif metodo == "Promedio entre sensores seleccionados":
        row_mean = df_out[cols].mean(axis=1)
        for c in cols:
            df_out[c] = df_out[c].fillna(row_mean)
        df_out[cols] = df_out[cols].fillna(0.0)
    return df_out

df = aplicar_imputacion(df, vars_analisis, metodo_imputacion, col_fecha)

# 6. Detección y ajuste de valores atípicos
outliers_count = {v: 0 for v in vars_analisis}
limites_aplicados = {}

if metodo_outliers != "Ninguno (Sin ajuste)":
    for v in vars_analisis:
        serie = df[v]
        low_b, high_b = serie.min(), serie.max()

        if metodo_outliers == "Umbral Físico Fijo (Máximo/Mínimo)":
            low_b, high_b = umbral_min, umbral_max
        elif metodo_outliers == "Rango Intercuartílico (IQR - sobre valores > 0)":
            positivos = serie[serie > 0]
            if len(positivos) > 0:
                q1, q3 = positivos.quantile(0.25), positivos.quantile(0.75)
                iqr = q3 - q1
                low_b = 0.0
                high_b = q3 + iqr_mult * iqr
        elif metodo_outliers == "Z-Score (Desviación Estándar)":
            mean_v, std_v = serie.mean(), serie.std()
            low_b = max(0.0, mean_v - z_thresh * std_v)
            high_b = mean_v + z_thresh * std_v
        elif metodo_outliers == "Percentil Superior (Quantile)":
            low_b = 0.0
            high_b = serie.quantile(perc_val / 100.0)

        limites_aplicados[v] = (round(float(low_b), 4), round(float(high_b), 4))
        mask_out = (serie < low_b) | (serie > high_b)
        outliers_count[v] = int(mask_out.sum())

        if outliers_count[v] > 0:
            if accion_outliers == "Recortar al umbral (Winsorizing / Clip)":
                df[v] = df[v].clip(lower=low_b, upper=high_b)
            elif accion_outliers == "Reemplazar por NaN e imputar":
                df.loc[mask_out, v] = np.nan
                metodo_fallback = "Interpolación Lineal" if metodo_imputacion == "No imputar (dejar NaN)" else metodo_imputacion
                df = aplicar_imputacion(df, [v], metodo_fallback, col_fecha)
            elif accion_outliers == "Reemplazar por Mediana":
                med_val = serie[~mask_out].median()
                df.loc[mask_out, v] = med_val

# -----------------------------------------------------------------------------
# MÉTRICAS RESUMEN SUPERIORES
# -----------------------------------------------------------------------------
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Registros Originales", f"{len(df_raw):,}")
m2.metric("Registros Procesados", f"{len(df):,}", delta=f"{len(df) - len(df_raw):+d}" if len(df) != len(df_raw) else "Sin cambio")
m3.metric("Saltos Temporales (Gaps)", f"{gaps_detectados:,}")
m4.metric("Alertas Calidad Filtradas", f"{registros_calidad_afectados:,}")
m5.metric("Atípicos Ajustados", f"{sum(outliers_count.values()):,}")

# -----------------------------------------------------------------------------
# PESTAÑAS PRINCIPALES DE NAVEGACIÓN
# -----------------------------------------------------------------------------
tab_prep, tab_eda, tab_tendencias, tab_corr, tab_export = st.tabs([
    "🛠️ Preprocesamiento y Calidad",
    "📊 EDA y Distribuciones",
    "📈 Series Temporales y Tendencias",
    "🔗 Correlaciones entre Sensores",
    "💾 Datos Procesados y Descarga"
])

# =============================================================================
# TAB 1: PREPROCESAMIENTO Y AUDITORÍA
# =============================================================================
with tab_prep:
    st.subheader("Bitácora de Transformaciones Aplicadas")
    if log_procesos:
        for item in log_procesos:
            st.success(f"✔️ {item}")
    else:
        st.info("No se realizaron modificaciones estructurales; se muestran los datos validados.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Resumen de Valores Faltantes e Imputación**")
        df_audit = pd.DataFrame({
            "Variable": vars_analisis,
            "Nulos Originales": [df_raw[v].isna().sum() if v in df_raw else 0 for v in vars_analisis],
            "Nulos Tras Limpieza/Gaps": [nulos_antes_imputacion[v] for v in vars_analisis],
            "Nulos Finales": [df[v].isna().sum() for v in vars_analisis],
            "Atípicos Ajustados": [outliers_count[v] for v in vars_analisis],
            "Límites Atípicos (Min, Max)": [str(limites_aplicados.get(v, "N/A")) for v in vars_analisis]
        })
        st.dataframe(df_audit, use_container_width=True, hide_index=True)

    with col_b:
        if col_calidad != "Ninguna":
            st.markdown(f"**Distribución de Códigos en `{col_calidad}`**")
            cal_counts = df_raw[col_calidad].value_counts().reset_index()
            cal_counts.columns = ["Código Calidad", "Cantidad Registros"]
            cal_counts["Porcentaje (%)"] = (cal_counts["Cantidad Registros"] / len(df_raw) * 100).round(3)
            st.dataframe(cal_counts, use_container_width=True, hide_index=True)
        else:
            st.info("No se seleccionó columna de calidad.")

    # Comparativa Crudo vs Procesado
    st.subheader("Comparativa Visual: Datos Crudos vs. Datos Procesados")
    var_comp = st.selectbox("Seleccione variable para comparar antes y después", vars_analisis, key="comp_var")
    
    # Muestreo si hay demasiados puntos para fluidez visual
    df_raw_plot = df_raw.copy()
    df_raw_plot[col_fecha] = pd.to_datetime(df_raw_plot[col_fecha], errors="coerce")
    
    fig_comp = go.Figure()
    fig_comp.add_trace(go.Scattergl(
        x=df_raw_plot[col_fecha], y=df_raw_plot[var_comp],
        mode="lines", name="Original (Crudo)", line=dict(color="rgba(239, 85, 59, 0.55)", width=1.2)
    ))
    fig_comp.add_trace(go.Scattergl(
        x=df[col_fecha], y=df[var_comp],
        mode="lines", name="Procesado / Limpio", line=dict(color="#00CC96", width=1.5)
    ))
    fig_comp.update_layout(
        title=f"Comparativa Temporal: {var_comp}",
        xaxis_title="Fecha y Hora",
        yaxis_title=var_comp,
        hovermode="x unified",
        height=400
    )
    st.plotly_chart(fig_comp, use_container_width=True)

# =============================================================================
# TAB 2: EDA Y DISTRIBUCIONES
# =============================================================================
with tab_eda:
    st.subheader("Estadísticas Descriptivas")
    
    c_eda1, c_eda2 = st.columns([1, 3])
    with c_eda1:
        filtrar_ceros = st.checkbox(
            "Excluir valores iguales a 0 en gráficos de distribución",
            value=True,
            help="En datos pluviométricos, más del 90% de los minutos son 0.0 mm. Excluirlos permite ver la distribución real de los eventos de lluvia."
        )
        var_eda = st.selectbox("Variable principal para distribución", vars_analisis, key="eda_var")
        bins_hist = st.slider("Número de intervalos (Bins) en histograma", 10, 100, 35)
        escala_log = st.checkbox("Escala logarítmica en eje Y", value=False)

    with c_eda2:
        desc_df = df[vars_analisis].describe(percentiles=[0.25, 0.5, 0.75, 0.90, 0.95, 0.99]).T
        desc_df["suma_acumulada"] = df[vars_analisis].sum()
        desc_df["eventos_lluvia (>0)"] = (df[vars_analisis] > 0).sum()
        st.dataframe(desc_df.style.format("{:.4f}"), use_container_width=True)

    st.markdown("---")
    g1, g2 = st.columns(2)

    df_dist = df[df[var_eda] > 0] if filtrar_ceros else df

    with g1:
        fig_hist = px.histogram(
            df_dist, x=var_eda, nbins=bins_hist,
            marginal="box",
            title=f"Histograma y Boxplot de {var_eda} {'(Solo eventos > 0)' if filtrar_ceros else '(Todos los datos)'}",
            color_discrete_sequence=["#3366CC"],
            log_y=escala_log
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with g2:
        df_melt = df[vars_analisis].melt(var_name="Sensor", value_name="Valor")
        if filtrar_ceros:
            df_melt = df_melt[df_melt["Valor"] > 0]
        fig_box = px.violin(
            df_melt, x="Sensor", y="Valor", color="Sensor",
            box=True, points="outliers",
            title="Comparación de Dispersión entre Variables (Violín + Boxplot)"
        )
        st.plotly_chart(fig_box, use_container_width=True)

# =============================================================================
# TAB 3: SERIES TEMPORALES Y TENDENCIAS
# =============================================================================
with tab_tendencias:
    st.subheader("Análisis Temporal, Agregación y Tendencias")
    
    t_col1, t_col2, t_col3, t_col4 = st.columns(4)
    with t_col1:
        agregacion_temp = st.selectbox(
            "Resolución de agregación",
            ["Original (Sin agrupar)", "Horaria (1H)", "Diaria (1D)", "Semanal (1W)"],
            index=1
        )
    with t_col2:
        func_agg = st.selectbox(
            "Función de agregación",
            ["Suma (Acumulado)", "Promedio (Intensidad media)", "Máximo (Pico)"],
            index=0
        )
    with t_col3:
        tipo_grafico = st.selectbox(
            "Tipo de visualización",
            ["Líneas", "Barras (Hietograma)", "Área apilada", "Acumulado continuo (Curva de masa)"],
            index=0
        )
    with t_col4:
        ventana_movil = st.slider("Ventana media móvil (tendencia)", 1, 72, 12,
                                  help="Número de periodos para suavizar la tendencia.")

    df_time = df.set_index(col_fecha)[vars_analisis].copy()

    map_freq = {"Horaria (1H)": "1h", "Diaria (1D)": "1D", "Semanal (1W)": "1W"}
    if agregacion_temp != "Original (Sin agrupar)":
        freq_code = map_freq[agregacion_temp]
        if func_agg == "Suma (Acumulado)":
            df_time = df_time.resample(freq_code).sum()
        elif func_agg == "Promedio (Intensidad media)":
            df_time = df_time.resample(freq_code).mean()
        elif func_agg == "Máximo (Pico)":
            df_time = df_time.resample(freq_code).max()

    if tipo_grafico == "Acumulado continuo (Curva de masa)":
        df_plot_time = df_time.cumsum().reset_index()
    else:
        df_plot_time = df_time.reset_index()

    fig_ts = go.Figure()
    colores = px.colors.qualitative.Plotly

    for idx, v in enumerate(vars_analisis):
        color = colores[idx % len(colores)]
        if tipo_grafico == "Barras (Hietograma)":
            fig_ts.add_trace(go.Bar(x=df_plot_time[col_fecha], y=df_plot_time[v], name=v, marker_color=color))
        elif tipo_grafico == "Área apilada":
            fig_ts.add_trace(go.Scatter(x=df_plot_time[col_fecha], y=df_plot_time[v], name=v, stackgroup="one", line=dict(color=color)))
        else:
            fig_ts.add_trace(go.Scattergl(x=df_plot_time[col_fecha], y=df_plot_time[v], mode="lines", name=v, line=dict(color=color, width=1.5)))

        # Añadir línea de tendencia (media móvil)
        if ventana_movil > 1 and tipo_grafico != "Acumulado continuo (Curva de masa)":
            tendencia = df_plot_time[v].rolling(window=ventana_movil, min_periods=1).mean()
            fig_ts.add_trace(go.Scattergl(
                x=df_plot_time[col_fecha], y=tendencia,
                mode="lines", name=f"Tendencia {v} (MA-{ventana_movil})",
                line=dict(color=color, width=2.5, dash="dash")
            ))

    fig_ts.update_layout(
        title=f"Evolución Temporal ({agregacion_temp} - {func_agg})",
        xaxis_title="Fecha y Hora",
        yaxis_title="Magnitud",
        hovermode="x unified",
        height=480
    )
    st.plotly_chart(fig_ts, use_container_width=True)

    # Ciclo diario (Patrón horario promedio)
    st.subheader("Patrón Horario del Día (Ciclo Diurno)")
    df_hora = df.copy()
    df_hora["Hora"] = df_hora[col_fecha].dt.hour
    ciclo_diurno = df_hora.groupby("Hora")[vars_analisis].mean().reset_index()
    fig_diurno = px.line(
        ciclo_diurno, x="Hora", y=vars_analisis, markers=True,
        title="Comportamiento Promedio por Hora del Día (00h - 23h)",
        labels={"value": "Promedio por registro", "variable": "Sensor"}
    )
    fig_diurno.update_xaxes(dtick=1)
    st.plotly_chart(fig_diurno, use_container_width=True)

# =============================================================================
# TAB 4: CORRELACIONES ENTRE SENSORES
# =============================================================================
with tab_corr:
    st.subheader("Análisis de Correlación y Consistencia entre Sensores")
    
    if len(vars_analisis) < 2:
        st.warning("Seleccione al menos 2 variables numéricas en el panel izquierdo para analizar correlaciones.")
    else:
        c_corr1, c_corr2, c_corr3 = st.columns(3)
        with c_corr1:
            metodo_corr = st.selectbox("Método de correlación", ["pearson", "spearman", "kendall"], index=0)
        with c_corr2:
            var_x = st.selectbox("Variable Eje X (Dispersión)", vars_analisis, index=0)
        with c_corr3:
            var_y = st.selectbox("Variable Eje Y (Dispersión)", vars_analisis, index=min(1, len(vars_analisis) - 1))

        col_m1, col_m2 = st.columns([1, 1.3])
        
        with col_m1:
            corr_matrix = df[vars_analisis].corr(method=metodo_corr)
            fig_heat = px.imshow(
                corr_matrix,
                text_auto=".4f",
                color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1,
                title=f"Matriz de Correlación ({metodo_corr.capitalize()})"
            )
            st.plotly_chart(fig_heat, use_container_width=True)

        with col_m2:
            fig_scatter = px.scatter(
                df, x=var_x, y=var_y,
                opacity=0.6,
                title=f"Dispersión y Ajuste Lineal: {var_x} vs {var_y}",
                color_discrete_sequence=["#636EFA"]
            )
            # Línea de identidad 1:1 (fundamental para comparar dos pluviómetros paralelos p1 y p2)
            max_axis = max(df[var_x].max(), df[var_y].max())
            fig_scatter.add_trace(go.Scatter(
                x=[0, max_axis], y=[0, max_axis],
                mode="lines", name="Línea Ideal 1:1 (p1 = p2)",
                line=dict(color="red", dash="dash")
            ))
            st.plotly_chart(fig_scatter, use_container_width=True)

        # Análisis de diferencia (sesgo) entre dos sensores
        st.markdown(f"**Análisis de Diferencia / Sesgo ({var_x} - {var_y})**")
        df["diferencia_sensores"] = df[var_x] - df[var_y]
        fig_diff = px.line(
            df, x=col_fecha, y="diferencia_sensores",
            title=f"Diferencia Temporal ({var_x} - {var_y}) para detección de deriva o taponamiento",
            labels={"diferencia_sensores": f"Diferencia ({var_x} - {var_y})"}
        )
        fig_diff.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig_diff, use_container_width=True)
        df.drop(columns=["diferencia_sensores"], inplace=True)

# =============================================================================
# TAB 5: EXPORTACIÓN
# =============================================================================
with tab_export:
    st.subheader("Vista Previa y Descarga de Dataset Procesado")
    st.dataframe(df.head(100), use_container_width=True)

    csv_export = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Descargar CSV Preprocesado y Limpio",
        data=csv_export,
        file_name=f"procesado_{uploaded_file.name}",
        mime="text/csv",
        type="primary"
    )