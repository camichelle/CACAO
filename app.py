# -*- coding: utf-8 -*-
"""
Aplicativo RSM - Optimización del tostado de cacao Nacional (Ecuador)
Curso de Optimización Estadística - Universidad Central del Ecuador

Implementa de forma integrada:
  - Generación de diseños experimentales de segundo orden (CCD, Box-Behnken)
  - Ajuste de modelos de primer/segundo orden, ANOVA, falta de ajuste,
    R2/R2 ajustado/R2 predicho, diagnóstico de residuos
  - Optimización: ascenso más pronunciado, análisis canónico, análisis de
    cresta, optimización numérica
  - Optimización multirespuesta (deseabilidad de Derringer-Suich)
  - Visualización: contornos, superficies 3D, Pareto, perturbación
  - Exportación de reporte y memorándum gerencial en lenguaje natural
"""

import io
import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st

from src.design import build_design
from src.modeling import (build_design_matrix, anova_with_lof,
                           residual_diagnostics, predict)
from src.optimization import (coefficients_to_vector_matrix, steepest_path,
                               canonical_analysis, ridge_analysis,
                               numerical_optimize)
from src.desirability import build_desirability_table
from src.plotting import (contour_plot, surface_plot, pareto_chart,
                           perturbation_plot, residual_diagnostic_plots)

st.set_page_config(page_title="RSM Cacao Nacional", page_icon="🍫", layout="wide")

# ------------------------------------------------------------------ #
# Estado de sesión
# ------------------------------------------------------------------ #
if "df" not in st.session_state:
    st.session_state.df = None
if "coding" not in st.session_state:
    st.session_state.coding = {}
if "models" not in st.session_state:
    st.session_state.models = {}
if "factor_cols" not in st.session_state:
    st.session_state.factor_cols = []
if "response_cols" not in st.session_state:
    st.session_state.response_cols = []


def code_column(series, low, high):
    mid = (low + high) / 2.0
    half = (high - low) / 2.0
    return (series - mid) / half


def get_coded_df(df, factor_cols, coding):
    coded = pd.DataFrame(index=df.index)
    for f in factor_cols:
        low, high = coding[f]
        coded[f] = code_column(df[f], low, high)
    return coded


# ==================================================================== #
st.title("🍫 Aplicativo RSM — Optimización del tostado de cacao Nacional")
st.caption("Metodología de Superficie de Respuesta (RSM) aplicada a un caso agroindustrial "
           "ecuatoriano simulado · Curso de Optimización Estadística UCE")

tabs = st.tabs([
    "🎓 Portada", "1. Datos", "2. Diseño experimental", "3. Ajuste del modelo",
    "4. Optimización", "5. Multirespuesta", "6. Visualización", "7. Reporte",
])

# ==================================================================== #
# TAB 0: PORTADA
# ==================================================================== #
with tabs[0]:
    st.markdown(
        """
        <div style="text-align:center; line-height:1.9; padding-top:10px;">
            <h2 style="margin-bottom:0;">UNIVERSIDAD CENTRAL DEL ECUADOR</h2>
            <h4 style="margin-top:4px; color:#7B3F00;">Facultad de Ciencias Económicas</h4>
            <h4 style="margin-top:0;">Carrera de Ingeniería Estadística</h4>
            <hr style="width:60%; margin:18px auto;">
            <h3>🍫 Aplicativo de Optimización RSM</h3>
            <h4>Optimización del proceso de tostado de cacao Nacional (Ecuador)</h4>
            <p style="font-size:16px; margin-top:6px;">Asignatura: <b>Optimización Estadística</b></p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    c_left, c_mid, c_right = st.columns([1, 2, 1])
    with c_mid:
        st.markdown(
            """
            <div style="background-color:#FFF7EE; border-radius:14px; padding:20px 30px; border:1px solid #E6C9A8;">
                <p style="text-align:center; font-size:15px; margin-bottom:10px;"><b>👥 Integrantes</b></p>
                <ul style="font-size:15px; line-height:1.9;">
                    <li>Borja Jennyfer</li>
                    <li>Mayra Gavilanes</li>
                    <li>Esteban Garzón</li>
                    <li>Camila Sánchez</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.write("")
    st.info(
        "📌 Este aplicativo implementa de manera integrada la **Metodología de Superficie de "
        "Respuesta (RSM)**: diseño experimental, ajuste de modelos, optimización uni- y "
        "multirespuesta, visualización gráfica y generación de reportes, aplicada a un caso "
        "**simulado** del proceso de tostado de cacao Nacional ecuatoriano."
    )
    st.caption(f"Quito, Ecuador · {dt.date.today():%Y}")

# ==================================================================== #
# TAB 1: DATOS
# ==================================================================== #
with tabs[1]:
    st.header("1. Carga de datos")
    st.markdown(
        "🔎 **¿Qué se hace en esta pestaña?** Aquí se carga la matriz de datos experimentales "
        "sobre la cual se construirá todo el análisis RSM: se define cuáles columnas son "
        "**factores** (variables controlables por el experimentador, X) y cuáles son "
        "**respuestas** (variables de interés que se desean optimizar, Y), y se establecen los "
        "niveles codificados (-1, +1) que la RSM utiliza para estabilizar el ajuste del modelo."
    )
    st.markdown(
        "Cargue su propio archivo CSV o utilice el **dataset simulado** de "
        "tostado de cacao Nacional (diseño CCD, 3 factores, 3 respuestas) "
        "incluido en `data/cacao_tostado_simulado.csv`."
    )

    with st.expander("📖 Descripción de las variables simuladas (dataset de cacao)", expanded=True):
        st.markdown(
            """
**Factores (X) — condiciones del proceso de tostado:**
- **Temperatura_C**: temperatura del tostador, en grados Celsius (rango simulado 120–160 °C).
- **Tiempo_min**: tiempo de tostado, en minutos (rango simulado 10–30 min).
- **Humedad_pct**: humedad residual del grano antes/durante el tostado, en porcentaje (rango simulado 5–8 %).

**Respuestas (Y) — indicadores de calidad del cacao tostado:**
- **Sabor_puntaje**: puntaje sensorial de sabor otorgado por un panel catador (escala simulada, mayor es mejor).
- **Polifenoles_mgGAE_g**: contenido de compuestos fenólicos (antioxidantes), en mg equivalentes de ácido gálico por gramo.
- **Acidez_titulable_pct**: acidez titulable del cacao tostado, en porcentaje.

Estos datos son **simulados** con fines académicos y buscan imitar el comportamiento típico de un
proceso real de tostado de cacao Nacional, donde temperatura y tiempo suelen mejorar el sabor y los
polifenoles hasta un punto óptimo, más allá del cual el sobretostado degrada la calidad.
            """
        )

    col1, col2 = st.columns([1, 1])
    with col1:
        uploaded = st.file_uploader("Sube tu archivo CSV", type=["csv"])
    with col2:
        use_sample = st.button("📂 Usar dataset simulado de cacao", use_container_width=True)

    if uploaded is not None:
        st.session_state.df = pd.read_csv(uploaded)
        st.success(f"Archivo cargado: {uploaded.name} ({len(st.session_state.df)} filas)")
    elif use_sample:
        st.session_state.df = pd.read_csv("data/cacao_tostado_simulado.csv")
        st.success("Dataset simulado de cacao cargado correctamente.")

    if st.session_state.df is not None:
        df = st.session_state.df
        st.dataframe(df, use_container_width=True, height=300)

        st.subheader("Selección de variables")
        all_cols = list(df.columns)
        default_factors = [c for c in ["Temperatura_C", "Tiempo_min", "Humedad_pct"] if c in all_cols]
        default_resp = [c for c in ["Sabor_puntaje", "Polifenoles_mgGAE_g", "Acidez_titulable_pct"] if c in all_cols]

        factor_cols = st.multiselect("Factores (variables independientes, X)", all_cols,
                                      default=default_factors or all_cols[:3])
        response_cols = st.multiselect("Respuestas (variables dependientes, Y)", all_cols,
                                        default=default_resp or [])
        st.session_state.factor_cols = factor_cols
        st.session_state.response_cols = response_cols

        st.subheader("Niveles de codificación (-1 / +1) por factor")
        st.caption(
            "Definen el nivel factorial bajo/alto de su diseño (NO el axial). "
            "Por defecto se usan los valores presentes en el propio dataset simulado."
        )
        default_bounds = {
            "Temperatura_C": (120, 160),
            "Tiempo_min": (10, 30),
            "Humedad_pct": (5, 8),
        }
        coding = {}
        cols = st.columns(min(3, max(1, len(factor_cols))) or 1)
        for i, f in enumerate(factor_cols):
            with cols[i % len(cols)]:
                lo_def, hi_def = default_bounds.get(f, (float(df[f].min()), float(df[f].max())))
                lo = st.number_input(f"{f} — bajo (-1)", value=float(lo_def), key=f"lo_{f}")
                hi = st.number_input(f"{f} — alto (+1)", value=float(hi_def), key=f"hi_{f}")
                coding[f] = (lo, hi)
        st.session_state.coding = coding
    else:
        st.info("Cargue un archivo o use el dataset simulado para continuar.")

# ==================================================================== #
# TAB 2: DISEÑO EXPERIMENTAL
# ==================================================================== #
with tabs[2]:
    st.header("2. Generación de diseños de segundo orden")
    st.markdown(
        "🔎 **¿Qué se hace en esta pestaña?** Se construyen diseños experimentales de "
        "**segundo orden**, necesarios porque un diseño de primer orden (factorial 2^k) no "
        "permite estimar curvatura. El **Diseño Central Compuesto (CCD)** añade puntos axiales "
        "y centrales a un factorial; el **Box-Behnken (BBD)** evita las combinaciones extremas "
        "usando puntos en el punto medio de las aristas del cubo. Ambos permiten ajustar un "
        "modelo cuadrático completo y estimar el punto óptimo de la superficie de respuesta."
    )
    st.markdown("Genere un nuevo diseño **Central Compuesto (CCD)** o **Box-Behnken (BBD)** "
                "para planificar experimentos futuros (por ejemplo, una ronda confirmatoria "
                "tras el ascenso más pronunciado).")

    c1, c2, c3 = st.columns(3)
    with c1:
        design_type = st.selectbox("Tipo de diseño", ["CCD", "BBD"])
        k = st.number_input("Número de factores (k)", min_value=2, max_value=6, value=3)
    with c2:
        if design_type == "CCD":
            alpha_kind = st.selectbox("Tipo de alpha", ["rotatable", "face", "orthogonal"])
        n_center = st.number_input("Puntos centrales", min_value=2, max_value=12, value=6)
    with c3:
        randomize = st.checkbox("Aleatorizar orden de corrida", value=True)
        seed = st.number_input("Semilla aleatoria", value=42)

    st.subheader("Límites reales de cada factor")
    bounds = []
    names = []
    bcols = st.columns(int(k))
    for i in range(int(k)):
        with bcols[i]:
            nm = st.text_input(f"Nombre factor {i+1}", value=f"X{i+1}", key=f"dname_{i}")
            lo = st.number_input(f"Bajo (-1) {i+1}", value=0.0, key=f"dlo_{i}")
            hi = st.number_input(f"Alto (+1) {i+1}", value=1.0, key=f"dhi_{i}")
            names.append(nm)
            bounds.append((lo, hi))

    if st.button("🧪 Generar diseño"):
        kwargs = dict(design_type=design_type, k=int(k), factor_bounds=bounds,
                      factor_names=names, n_center=int(n_center),
                      randomize=randomize, seed=int(seed))
        if design_type == "CCD":
            kwargs["alpha"] = alpha_kind
        design = build_design(**kwargs)
        st.dataframe(design, use_container_width=True)
        st.download_button("⬇️ Descargar diseño (CSV)", design.to_csv(index=False),
                            file_name=f"diseno_{design_type}_{int(k)}factores.csv")
        if design_type == "CCD":
            st.info(f"Puntos: {len(design)} — Factorial: {(design.PtType=='Factorial').sum()}, "
                    f"Axial: {(design.PtType=='Axial').sum()}, Centrales: {(design.PtType=='Center').sum()}, "
                    f"alpha = {design.alpha_used.iloc[0]:.4f}")
        else:
            st.info(f"Puntos: {len(design)} — Vértices/aristas: {(design.PtType=='Edge').sum()}, "
                    f"Centrales: {(design.PtType=='Center').sum()}")

        st.caption(
            "💡 **Interpretación:** los puntos centrales replicados permiten estimar el error "
            "puro y evaluar la falta de ajuste; los puntos axiales (CCD) o de arista (BBD) "
            "aportan la información necesaria para estimar los términos cuadráticos de cada "
            "factor. A mayor número de puntos centrales, mejor precisión en la estimación del "
            "error experimental, a costa de más corridas."
        )

# ==================================================================== #
# TAB 3: AJUSTE DEL MODELO
# ==================================================================== #
with tabs[3]:
    st.header("3. Ajuste del modelo de segundo orden")
    st.markdown(
        "🔎 **¿Qué se hace en esta pestaña?** Se ajusta, por mínimos cuadrados, un modelo "
        "polinómico (primer orden, primer orden con interacciones, o segundo orden completo) "
        "que relaciona los factores codificados con la respuesta seleccionada. Se evalúa la "
        "calidad del ajuste mediante el **coeficiente de determinación (R²)**, la **tabla ANOVA** "
        "y la prueba de **falta de ajuste**, y se revisan los **residuos** para verificar los "
        "supuestos de normalidad, independencia y varianza constante."
    )
    df = st.session_state.df
    factor_cols = st.session_state.factor_cols
    response_cols = st.session_state.response_cols
    coding = st.session_state.coding

    if df is None or not factor_cols or not response_cols:
        st.warning("Vaya a la pestaña **1. Datos**, cargue el dataset y seleccione factores/respuestas.")
    else:
        resp_sel = st.selectbox("Seleccione la respuesta a modelar", response_cols)
        order = st.selectbox("Orden del modelo", ["second", "first_int", "first"],
                              format_func=lambda o: {"second": "Segundo orden (completo)",
                                                      "first_int": "Primer orden + interacciones",
                                                      "first": "Primer orden"}[o])

        if st.button("📈 Ajustar modelo"):
            Xcoded = get_coded_df(df, factor_cols, coding)
            dm = build_design_matrix(Xcoded, order=order)
            y = df[resp_sel].values
            rep_group = Xcoded.round(4).apply(tuple, axis=1)
            result = anova_with_lof(y, dm, rep_group)
            st.session_state.models[resp_sel] = {
                "result": result, "factor_cols": factor_cols, "order": order,
            }
            st.success(f"Modelo ajustado para **{resp_sel}**.")

        if resp_sel in st.session_state.models:
            result = st.session_state.models[resp_sel]["result"]
            m1, m2, m3 = st.columns(3)
            m1.metric("R²", f"{result['r2']:.4f}")
            m2.metric("R² ajustado", f"{result['r2_adj']:.4f}")
            m3.metric("R² predicho", f"{result['r2_pred']:.4f}")
            brecha = result['r2_adj'] - result['r2_pred']
            st.caption(
                f"💡 **Interpretación:** el modelo explica el {result['r2']*100:.1f}% de la "
                f"variabilidad de **{resp_sel}**. Una brecha pequeña entre R² ajustado y R² "
                f"predicho (aquí {brecha:.4f}) indica que el modelo generaliza bien a datos "
                "nuevos; una brecha grande (> 0.20 aprox.) sugeriría sobreajuste o términos "
                "innecesarios en el modelo."
            )

            st.subheader("Tabla ANOVA")
            st.dataframe(result["anova"].style.format(precision=4), use_container_width=True)
            lof_p = result["anova"].loc[result["anova"]["Fuente"].str.contains("Falta"), "p-valor"].values[0]
            if pd.notna(lof_p):
                if lof_p > 0.05:
                    st.success(f"Falta de ajuste NO significativa (p = {lof_p:.4f} > 0.05): "
                               "el modelo cuadrático describe adecuadamente los datos.")
                else:
                    st.error(f"Falta de ajuste SIGNIFICATIVA (p = {lof_p:.4f} ≤ 0.05): "
                             "considere un modelo de mayor orden o revisar el diseño.")

            st.subheader("Coeficientes del modelo")
            st.dataframe(result["coefficients"].style.format(precision=5), use_container_width=True)
            st.caption(
                "💡 **Interpretación:** los coeficientes lineales indican la dirección y "
                "magnitud del efecto de cada factor sobre la respuesta; los coeficientes "
                "cuadráticos (negativos) sugieren curvatura tipo máximo dentro de la región "
                "experimental, mientras que los términos de interacción indican que el efecto "
                "de un factor depende del nivel del otro. Revise la columna de p-valor: "
                "términos con p ≤ 0.05 son estadísticamente significativos."
            )

            st.subheader("Diagnóstico de residuos")
            diag = residual_diagnostics(result)
            fig = residual_diagnostic_plots(diag)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "💡 **Interpretación:** en un modelo adecuado, los residuos deben distribuirse "
                "aproximadamente normales (puntos alineados en el gráfico de probabilidad "
                "normal), sin patrones ni tendencias frente a los valores ajustados (varianza "
                "constante) y sin estructura frente al orden de corrida (independencia). "
                "Patrones sistemáticos indican que el modelo actual no captura toda la "
                "estructura de los datos."
            )

# ==================================================================== #
# TAB 4: OPTIMIZACIÓN
# ==================================================================== #
with tabs[4]:
    st.header("4. Optimización de la superficie de respuesta")
    st.markdown(
        "🔎 **¿Qué se hace en esta pestaña?** A partir del modelo ajustado se exploran "
        "distintas rutas de optimización: el **ascenso más pronunciado** (útil en modelos de "
        "primer orden, para moverse rápidamente hacia la región óptima), el **análisis "
        "canónico** (clasifica el punto estacionario del modelo cuadrático como máximo, mínimo "
        "o punto de silla), el **análisis de cresta** (busca el mejor valor en cada radio, útil "
        "cuando el punto estacionario cae fuera de la región experimental) y la **optimización "
        "numérica restringida** (maximiza o minimiza directamente dentro de una región "
        "factible)."
    )
    models = st.session_state.models
    if not models:
        st.warning("Ajuste al menos un modelo en la pestaña **3. Ajuste del modelo** primero.")
    else:
        resp_sel = st.selectbox("Respuesta a optimizar", list(models.keys()), key="opt_resp")
        entry = models[resp_sel]
        result = entry["result"]
        factor_cols = entry["factor_cols"]
        coef_table = result["coefficients"]
        b0, b, B = coefficients_to_vector_matrix(coef_table, factor_cols)
        maximize = st.radio("Meta de optimización", ["Maximizar", "Minimizar"], horizontal=True) == "Maximizar"

        st.subheader("🚀 Ascenso / descenso más pronunciado")
        st.caption("Válido cuando el modelo de primer orden domina (útil como paso previo, antes de "
                   "llegar a la región de curvatura donde aplica el análisis canónico).")
        step = st.slider("Tamaño de paso (unidades codificadas)", 0.1, 1.0, 0.3)
        n_steps = st.slider("Número de pasos", 3, 15, 6)
        path = steepest_path(b0, b, step=step, n_steps=n_steps, maximize=maximize)
        st.dataframe(path.style.format(precision=4), use_container_width=True)
        st.caption(
            "💡 **Interpretación:** cada fila representa un paso sucesivo en la dirección de "
            "mayor incremento (o decremento) predicho de la respuesta. Si la respuesta predicha "
            "deja de mejorar o comienza a oscilar, es señal de que ya se alcanzó la zona de "
            "curvatura, y conviene pasar al análisis canónico/de cresta en lugar de seguir "
            "avanzando en línea recta."
        )

        st.subheader("🎯 Análisis canónico")
        canon = canonical_analysis(b0, b, B, factor_cols)
        cc1, cc2 = st.columns(2)
        with cc1:
            st.write("**Punto estacionario (unidades codificadas):**")
            st.json({k_: round(v_, 4) for k_, v_ in canon["x_stationary"].items()})
            st.metric("Valor de respuesta en el punto estacionario", f"{canon['y_stationary']:.4f}")
        with cc2:
            st.write("**Autovalores (naturaleza del punto):**")
            st.write(np.round(canon["eigenvalues"], 4))
            if canon["nature"] == "Máximo":
                st.success(f"Naturaleza: **{canon['nature']}**")
            elif canon["nature"] == "Mínimo":
                st.info(f"Naturaleza: **{canon['nature']}**")
            else:
                st.warning(f"Naturaleza: **{canon['nature']}** — considere análisis de cresta.")
        st.caption(
            "💡 **Interpretación:** los autovalores indican la curvatura de la superficie en "
            "las direcciones principales. Si todos son negativos (al maximizar) el punto "
            "estacionario es un máximo genuino; si tienen signos mixtos, es un **punto de "
            "silla** y el verdadero óptimo está fuera de la región estudiada, por lo que el "
            "análisis de cresta es la herramienta adecuada para continuar."
        )

        st.subheader("🪢 Análisis de cresta (ridge analysis)")
        max_r = st.slider("Radio máximo a explorar (unidades codificadas)", 0.5, 3.0, 1.7)
        radii = np.linspace(0.1, max_r, 10)
        ridge = ridge_analysis(b0, b, B, radii, maximize=maximize)
        st.dataframe(ridge.style.format(precision=4), use_container_width=True)
        st.line_chart(ridge.set_index("radio")["y_pred"])
        st.caption(
            "💡 **Interpretación:** la curva muestra la mejor respuesta predicha alcanzable a "
            "cada radio (distancia al centro del diseño, en unidades codificadas). El radio "
            "donde la curva se estabiliza o alcanza su mejor valor sugiere el punto operativo "
            "recomendado; alejarse demasiado del centro (radio > 1.68 aprox. en un CCD) implica "
            "extrapolar fuera de la región experimentada."
        )

        st.subheader("🔢 Optimización numérica restringida")
        bound_choice = st.selectbox("Región de búsqueda", ["Cubo [-1,1]", "Región del CCD [-alpha,alpha]", "Personalizada"])
        if bound_choice == "Cubo [-1,1]":
            bnds = [(-1.0, 1.0)] * len(factor_cols)
        elif bound_choice == "Región del CCD [-alpha,alpha]":
            a = (2 ** len(factor_cols)) ** 0.25
            bnds = [(-a, a)] * len(factor_cols)
        else:
            bnds = []
            bc = st.columns(len(factor_cols))
            for i, f in enumerate(factor_cols):
                with bc[i]:
                    lo = st.number_input(f"{f} min", value=-1.68, key=f"nlo_{f}")
                    hi = st.number_input(f"{f} max", value=1.68, key=f"nhi_{f}")
                    bnds.append((lo, hi))

        if st.button("Optimizar numéricamente"):
            def pfn(x, names=coef_table["Término"].tolist(), beta=result["fit"]["beta"], fc=factor_cols):
                point = dict(zip(fc, x))
                return predict(beta, names, point)
            opt = numerical_optimize(pfn, len(factor_cols), bounds=bnds, maximize=maximize)
            if opt:
                st.success(f"Óptimo encontrado: y = {opt['y_opt']:.4f}")
                st.json({f: round(v, 4) for f, v in zip(factor_cols, opt["x_opt"])})
                coding = st.session_state.coding
                if coding:
                    real = {}
                    for f, xc in zip(factor_cols, opt["x_opt"]):
                        if f in coding:
                            lo, hi = coding[f]
                            mid, half = (lo + hi) / 2, (hi - lo) / 2
                            real[f] = round(mid + xc * half, 3)
                    st.write("**En unidades reales:**")
                    st.json(real)
                st.caption(
                    "💡 **Interpretación:** este es el óptimo puntual dentro de la región de "
                    "búsqueda seleccionada; conviene contrastarlo con el punto estacionario del "
                    "análisis canónico y validarlo mediante corridas confirmatorias antes de "
                    "implementarlo a nivel industrial."
                )

# ==================================================================== #
# TAB 5: MULTIRRESPUESTA (DESEABILIDAD)
# ==================================================================== #
with tabs[5]:
    st.header("5. Optimización multirespuesta — Deseabilidad de Derringer-Suich")
    st.markdown(
        "🔎 **¿Qué se hace en esta pestaña?** Cuando se busca optimizar varias respuestas a la "
        "vez (por ejemplo, maximizar sabor y polifenoles mientras se controla la acidez), cada "
        "una se transforma a una **función de deseabilidad individual (dᵢ)** entre 0 (inaceptable) "
        "y 1 (ideal), según su meta (maximizar, minimizar o alcanzar un valor objetivo). Estas se "
        "combinan en una **deseabilidad global (D)**, la media geométrica ponderada de las "
        "deseabilidades individuales, que se evalúa sobre una malla de combinaciones candidatas "
        "de los factores para encontrar el mejor compromiso conjunto."
    )
    models = st.session_state.models
    if len(models) < 2:
        st.warning("Ajuste al menos DOS modelos (una respuesta por pestaña 3) para combinarlos aquí.")
    else:
        st.markdown("Defina la meta y los límites de aceptación para cada respuesta modelada:")
        specs = {}
        for r in models.keys():
            with st.expander(f"Especificación para: {r}", expanded=True):
                goal = st.selectbox(f"Meta para {r}", ["max", "min", "target"], key=f"goal_{r}")
                lo = st.number_input(f"Límite inferior aceptable — {r}", key=f"dlo_{r}")
                hi = st.number_input(f"Límite superior aceptable — {r}", key=f"dhi_{r}", value=1.0)
                target = None
                if goal == "target":
                    target = st.number_input(f"Valor objetivo — {r}", key=f"dtar_{r}")
                imp = st.slider(f"Importancia relativa — {r}", 1, 5, 1, key=f"imp_{r}")
                specs[r] = {"goal": goal, "low": lo, "high": hi, "target": target, "importance": imp}

        factor_cols = st.session_state.factor_cols
        n_grid = st.slider("Densidad de la malla de búsqueda por factor", 5, 25, 12)

        if st.button("⚖️ Calcular deseabilidad global sobre malla candidata"):
            grids = [np.linspace(-1.68, 1.68, n_grid) for _ in factor_cols]
            mesh = np.array(np.meshgrid(*grids)).reshape(len(factor_cols), -1).T
            cand = pd.DataFrame(mesh, columns=factor_cols)

            preds = {}
            for r, entry in models.items():
                result = entry["result"]
                beta = result["fit"]["beta"]
                names = result["coefficients"]["Término"].tolist()
                preds[r] = [predict(beta, names, row) for _, row in cand.iterrows()]
            preds_df = pd.DataFrame(preds)

            table = build_desirability_table(preds_df, specs)
            full = pd.concat([cand.reset_index(drop=True), table], axis=1)
            st.subheader("Top 10 combinaciones (mayor deseabilidad global D)")
            st.dataframe(full.head(10).style.format(precision=4), use_container_width=True)

            best = full.iloc[0]
            st.success(f"Mejor combinación: D = {best['D_global']:.4f}")
            coding = st.session_state.coding
            if coding:
                real = {}
                for f in factor_cols:
                    if f in coding:
                        lo, hi = coding[f]
                        mid, half = (lo + hi) / 2, (hi - lo) / 2
                        real[f] = round(mid + best[f] * half, 3)
                st.write("**Punto recomendado en unidades reales:**")
                st.json(real)
            st.caption(
                "💡 **Interpretación:** una D global cercana a 1 indica que la combinación "
                "satisface simultáneamente y de forma balanceada todas las metas definidas; "
                "valores bajos (< 0.5 aprox.) sugieren que las respuestas están en conflicto "
                "(mejorar una implica sacrificar otra) y podría convenir revisar la importancia "
                "relativa asignada a cada respuesta."
            )

# ==================================================================== #
# TAB 6: VISUALIZACIÓN
# ==================================================================== #
with tabs[6]:
    st.header("6. Visualización de la superficie de respuesta")
    st.markdown(
        "🔎 **¿Qué se hace en esta pestaña?** Se representa gráficamente el modelo ajustado: "
        "el **gráfico de contorno** y la **superficie 3D** muestran cómo varía la respuesta al "
        "mover dos factores a la vez (con los demás fijos en su punto central); el **diagrama "
        "de Pareto** compara la magnitud estandarizada del efecto de cada término del modelo; y "
        "el **gráfico de perturbación** muestra la sensibilidad de la respuesta ante cambios en "
        "cada factor individual, manteniendo los demás en el centro del diseño."
    )
    models = st.session_state.models
    if not models:
        st.warning("Ajuste al menos un modelo en la pestaña **3. Ajuste del modelo** primero.")
    else:
        resp_sel = st.selectbox("Respuesta a visualizar", list(models.keys()), key="viz_resp")
        entry = models[resp_sel]
        result = entry["result"]
        factor_cols = entry["factor_cols"]
        beta = result["fit"]["beta"]
        names = result["coefficients"]["Término"].tolist()

        c1, c2 = st.columns(2)
        with c1:
            fx = st.selectbox("Factor eje X", factor_cols, index=0)
        with c2:
            fy = st.selectbox("Factor eje Y", factor_cols, index=min(1, len(factor_cols) - 1))

        vc1, vc2 = st.columns(2)
        with vc1:
            st.plotly_chart(contour_plot(beta, names, factor_cols, fx, fy, response_name=resp_sel),
                             use_container_width=True)
        with vc2:
            st.plotly_chart(surface_plot(beta, names, factor_cols, fx, fy, response_name=resp_sel),
                             use_container_width=True)
        st.caption(
            f"💡 **Interpretación:** las curvas de nivel (contorno) más cerradas indican una "
            f"región de óptimo bien definida para **{resp_sel}**; curvas muy abiertas o "
            "paralelas sugieren que ese par de factores tiene poco efecto conjunto o que el "
            "óptimo está fuera de la región graficada. En la superficie 3D, una forma de "
            "'domo' indica máximo; una forma de 'silla de montar' confirma un punto de silla."
        )

        st.plotly_chart(pareto_chart(result["coefficients"]), use_container_width=True)
        st.caption(
            "💡 **Interpretación:** las barras que superan la línea de significancia "
            "corresponden a los términos con mayor influencia estadística sobre la respuesta; "
            "los términos por debajo de dicha línea aportan poco y podrían simplificarse del "
            "modelo."
        )
        st.plotly_chart(perturbation_plot(beta, names, factor_cols, response_name=resp_sel),
                         use_container_width=True)
        st.caption(
            "💡 **Interpretación:** las curvas con mayor pendiente corresponden a los factores "
            "más influyentes cerca del punto central del diseño; curvas casi planas indican "
            "factores con poco efecto local sobre la respuesta en esa zona."
        )

# ==================================================================== #
# TAB 7: REPORTE
# ==================================================================== #
with tabs[7]:
    st.header("7. Exportación de reporte y memorándum gerencial")
    st.markdown(
        "🔎 **¿Qué se hace en esta pestaña?** Se consolidan los resultados de los modelos "
        "ajustados en un **reporte técnico** (formato Markdown, con estadísticos y "
        "coeficientes) y en un **memorándum gerencial** redactado en lenguaje sencillo, "
        "orientado a comunicar las conclusiones y recomendaciones operativas a un público no "
        "técnico."
    )
    models = st.session_state.models
    if not models:
        st.warning("Ajuste al menos un modelo para poder generar el reporte.")
    else:
        if st.button("📄 Generar reporte técnico (Markdown)"):
            lines = []
            lines.append("# Reporte técnico — Optimización RSM del tostado de cacao Nacional")
            lines.append(f"*Generado automáticamente el {dt.datetime.now():%Y-%m-%d %H:%M}*\n")
            lines.append("## 1. Resumen de modelos ajustados\n")
            for r, entry in models.items():
                res = entry["result"]
                lines.append(f"### Respuesta: {r}")
                lines.append(f"- R² = {res['r2']:.4f} | R² ajustado = {res['r2_adj']:.4f} | "
                              f"R² predicho = {res['r2_pred']:.4f}")
                lof_row = res["anova"][res["anova"]["Fuente"].str.contains("Falta")]
                lof_p = lof_row["p-valor"].values[0]
                veredicto = "no significativa (modelo adecuado)" if (pd.notna(lof_p) and lof_p > 0.05) else "significativa (revisar modelo)"
                lines.append(f"- Falta de ajuste: p = {lof_p:.4f} → {veredicto}")
                lines.append("\n**Coeficientes:**\n")
                lines.append(res["coefficients"].to_markdown(index=False, floatfmt=".4f"))
                lines.append("")
            report_md = "\n".join(lines)
            st.download_button("⬇️ Descargar reporte (Markdown)", report_md,
                                file_name="reporte_tecnico_rsm_cacao.md")
            st.markdown(report_md)

        st.divider()
        st.subheader("📝 Memorándum gerencial (lenguaje natural)")
        if st.button("Generar memorándum"):
            memo = ["**MEMORÁNDUM TÉCNICO — RECOMENDACIÓN OPERATIVA**\n"]
            memo.append(f"Fecha: {dt.date.today():%d de %B de %Y}\n")
            memo.append(
                "Con base en el análisis de superficie de respuesta aplicado al proceso de "
                "tostado de cacao Nacional, se ajustaron modelos cuadráticos para las variables "
                "de calidad evaluadas. A continuación se resumen los hallazgos y recomendaciones "
                "operativas para la planta:\n"
            )
            for r, entry in models.items():
                res = entry["result"]
                memo.append(f"- Para **{r}**, el modelo explica el {res['r2']*100:.1f}% de la "
                            f"variabilidad observada (R² ajustado = {res['r2_adj']*100:.1f}%), "
                            "lo que indica un ajuste adecuado para fines de toma de decisiones.")
            memo.append(
                "\nSe recomienda validar experimentalmente el punto óptimo identificado en la "
                "pestaña de Optimización/Multirespuesta antes de escalar el proceso a nivel "
                "industrial, mediante corridas confirmatorias por triplicado."
            )
            memo_text = "\n".join(memo)
            st.markdown(memo_text)
            st.download_button("⬇️ Descargar memorándum", memo_text, file_name="memo_gerencial.md")

st.divider()
st.caption("Aplicativo desarrollado para la asignación final del curso de Optimización Estadística — "
           "Universidad Central del Ecuador. Dataset de cacao SIMULADO con fines académicos.")
