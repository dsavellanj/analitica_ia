import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="EDA geoquímica de rocas",
    page_icon="🪨",
    layout="wide"
)

st.title("🪨 Dashboard de geoquímica de rocas")
st.write(
    "Generador de datos geoquímicos sintéticos y análisis exploratorio "
    "(EDA) de óxidos mayores y elementos traza."
)

# -------------------------------------------------------------------
# Generación de datos sintéticos
# -------------------------------------------------------------------
@st.cache_data
def generar_datos(n_muestras: int, semilla: int) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)

    # Ocho óxidos mayores. Se generan mediante una distribución
    # Dirichlet para que sus concentraciones sumen aproximadamente 100 %.
    # Los parámetros producen una composición ilustrativa de roca
    # intermedia-félsica; no representan un conjunto geológico real.
    nombres_oxidos = [
        "SiO2", "TiO2", "Al2O3", "FeOt",
        "MgO", "CaO", "Na2O", "K2O"
    ]
    parametros = np.array([68, 0.8, 15, 4.5, 1.5, 3.5, 3.5, 3.2])
    composiciones = rng.dirichlet(parametros, size=n_muestras) * 100

    # Dos elementos traza en ppm, con distribuciones lognormales.
    # Se incluyen variaciones aleatorias independientes para el ejemplo.
    rb = rng.lognormal(mean=np.log(95), sigma=0.45, size=n_muestras)
    sr = rng.lognormal(mean=np.log(280), sigma=0.40, size=n_muestras)

    df = pd.DataFrame(composiciones, columns=nombres_oxidos)
    df["Rb_ppm"] = rb
    df["Sr_ppm"] = sr
    return df.round(3)


def cambiar_semilla():
    st.session_state["semilla_input"] = int(
        np.random.default_rng().integers(0, 1_000_000)
    )


with st.sidebar:
    st.header("Parámetros")
    n_muestras = st.number_input(
        "Número de muestras", min_value=100, max_value=10000,
        value=1000, step=100
    )
    semilla = st.number_input(
        "Semilla aleatoria", min_value=0, max_value=999999,
        value=42, step=1, key="semilla_input"
    )
    st.caption("El conjunto inicial contiene 1000 muestras y 10 variables.")
    st.button(
        "Generar nuevos datos",
        use_container_width=True,
        on_click=cambiar_semilla
    )

df = generar_datos(int(n_muestras), int(semilla))

# -------------------------------------------------------------------
# Indicadores generales
# -------------------------------------------------------------------
c1, c2, c3 = st.columns(3)
c1.metric("Número de muestras", f"{len(df):,}")
c2.metric("Variables geoquímicas", f"{df.shape[1]}")
c3.metric("Datos faltantes", f"{int(df.isna().sum().sum())}")

st.divider()

# -------------------------------------------------------------------
# Datos
# -------------------------------------------------------------------
st.subheader("1. Conjunto de datos")
st.caption(
    "Los ocho óxidos mayores están expresados en porcentaje en peso (wt. %); "
    "Rb y Sr están expresados en ppm. Los datos son sintéticos."
)
st.dataframe(df, use_container_width=True, height=300)

csv = df.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Descargar datos en CSV",
    data=csv,
    file_name="datos_geoquimicos_sinteticos.csv",
    mime="text/csv"
)

# -------------------------------------------------------------------
# Estadística descriptiva
# -------------------------------------------------------------------
st.subheader("2. Estadística descriptiva")
st.dataframe(df.describe().T, use_container_width=True)

# -------------------------------------------------------------------
# Distribuciones
# -------------------------------------------------------------------
st.subheader("3. Distribución de las variables")
variable = st.selectbox("Selecciona una variable", df.columns)
fig, ax = plt.subplots(figsize=(9, 4))
sns.histplot(df[variable], kde=True, ax=ax, color="steelblue")
ax.set_title(f"Distribución de {variable}")
ax.set_xlabel(variable)
ax.set_ylabel("Frecuencia")
st.pyplot(fig)
plt.close(fig)

# -------------------------------------------------------------------
# Diagramas de caja
# -------------------------------------------------------------------
st.subheader("4. Diagramas de caja")
grupo = st.radio(
    "Tipo de variable",
    ["Óxidos mayores (wt. %)", "Elementos traza (ppm)"],
    horizontal=True
)
if grupo.startswith("Óxidos"):
    variables_grupo = ["SiO2", "TiO2", "Al2O3", "FeOt", "MgO", "CaO", "Na2O", "K2O"]
else:
    variables_grupo = ["Rb_ppm", "Sr_ppm"]

fig, ax = plt.subplots(figsize=(11, 4))
sns.boxplot(data=df[variables_grupo], ax=ax)
ax.set_ylabel("Concentración")
ax.tick_params(axis="x", rotation=0)
st.pyplot(fig)
plt.close(fig)

# -------------------------------------------------------------------
# Correlaciones
# -------------------------------------------------------------------
st.subheader("5. Matriz de correlación")
st.write(
    "Se calcula la correlación de Pearson entre las diez variables. "
    "Ten en cuenta que las correlaciones entre óxidos pueden estar "
    "condicionadas por el cierre composicional (suma cercana a 100 %)."
)
corr = df.corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(
    corr, annot=True, fmt=".2f", cmap="coolwarm",
    center=0, square=True, ax=ax, linewidths=0.5
)
ax.set_title("Correlación de Pearson")
st.pyplot(fig)
plt.close(fig)

# -------------------------------------------------------------------
# Diagrama de dispersión
# -------------------------------------------------------------------
st.subheader("6. Diagrama de dispersión")
col_x, col_y = st.columns(2)
with col_x:
    x_var = st.selectbox("Variable eje X", df.columns, index=0)
with col_y:
    y_var = st.selectbox("Variable eje Y", df.columns, index=8)

fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=df, x=x_var, y=y_var, alpha=0.65, s=35, ax=ax)
ax.set_title(f"{y_var} vs. {x_var}")
st.pyplot(fig)
plt.close(fig)

st.divider()
st.caption(
    "Nota: este dashboard es una plantilla didáctica. Las distribuciones "
    "y relaciones no deben interpretarse como patrones de una provincia "
    "ígnea o de un sistema geológico real."
)
