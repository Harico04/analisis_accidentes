import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="medium",
    app_title="01 · EDA lesión y muerte del conductor",
)


@app.cell
def _():
    import os
    from pathlib import Path

    import marimo as mo
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy.stats import chi2_contingency
    from sklearn.metrics import mutual_info_score

    return (
        Path,
        chi2_contingency,
        mcolors,
        mo,
        mutual_info_score,
        np,
        os,
        pd,
        plt,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 01 · Análisis exploratorio: lesión y muerte del conductor

    **Objetivo del proyecto:** identificar los principales factores asociados a que el
    **conductor** resulte herido o muerto en un accidente de tránsito de automóvil
    (INEGI ATUS 2023). Este cuaderno explora los datos para definir la variable objetivo,
    la población de estudio y las variables candidatas para el modelo.

    > Toda la evidencia aquí es **asociativa**, no causal.
    """)


@app.cell
def _(Path, mcolors, mo, os, pd, plt):
    # La raíz del proyecto se ubica a partir del archivo del cuaderno, no del directorio de trabajo.
    _root = Path(mo.notebook_dir())
    _root = _root if (_root / "config.yaml").exists() else _root.parent
    os.environ["CINTURON_ROOT"] = str(_root)

    from cinturon.config import load_config
    from cinturon.features import ESTADOS_BUEN_REGISTRO
    from cinturon.stats import or_crudo, sensibilidad_cinturon

    cfg = load_config(_root / "config.yaml")
    IMG = _root / "images"
    IMG.mkdir(exist_ok=True)

    # Paleta: azul como serie única, naranja como segunda serie; texto/grid neutros.
    AZUL, NARANJA = "#257de0", "#f47230"
    TXT, TXT2, GRID, EJE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    SEQ = mcolors.LinearSegmentedColormap.from_list(
        "azules", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
    )
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.edgecolor": EJE, "axes.labelcolor": TXT2, "axes.titlecolor": TXT,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.color": TXT2, "ytick.color": TXT2, "legend.frameon": False,
    })
    pd.set_option("display.max_columns", 60)
    return (
        AZUL,
        ESTADOS_BUEN_REGISTRO,
        IMG,
        NARANJA,
        SEQ,
        TXT,
        TXT2,
        cfg,
        or_crudo,
        sensibilidad_cinturon,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Carga y panorama general
    """)


@app.cell
def _(cfg, mo, pd):
    datos = pd.read_parquet(cfg.processed_path)
    mo.vstack([mo.md(f"**Dimensiones:** {datos.shape[0]:,} filas × {datos.shape[1]} columnas"),
               datos.head()])
    return (datos,)


@app.cell
def _(datos):
    _faltantes = datos.isna().mean().loc[lambda s: s > 0].sort_values(ascending=False)
    _faltantes.to_frame("proporción_faltante")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Además de los `NaN`, varias columnas categóricas tienen **"Se ignora"** como valor:
    es información faltante disfrazada de categoría (ver sección 4).
    """)


@app.cell
def _(datos, mo):
    # Una pestaña por variable en lugar de imprimir todas seguidas.
    _categoricas = ["TIPACCID", "CAUSAACCI", "CAPAROD", "URBANA", "SUBURBANA", "SEXO",
                    "ALIENTO", "CINTURON", "DIASEMANA", "CLASACC"]
    mo.ui.tabs({c: datos[c].value_counts(dropna=False).to_frame() for c in _categoricas})


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `DIASEMANA` mezcla mayúsculas y acentos (`lunes`, `Sabado`, `Miercoles`) y tiene 5 registros
    "No especificado"; se normaliza abajo.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Variable objetivo

    Cada fila es un **accidente**, no una persona. Se definen dos objetivos a nivel accidente:

    * `lesion_conductor`: al menos un conductor herido **o** muerto (`CONDHERIDO + CONDMUERTO > 0`).
    * `muerte_conductor`: al menos un conductor muerto en el lugar (`CONDMUERTO > 0`).

    **Fuga de información (leakage):** el resto de columnas de víctimas (`PASA*`, `PEAT*`, `CICL*`,
    `OTRO*`, `NE*`) y `CLASACC` son **consecuencias** del accidente, medidas al mismo tiempo que el
    objetivo. No pueden usarse como predictores.
    """)


@app.cell
def _(datos):
    VICTIMAS = ["CONDMUERTO", "CONDHERIDO", "PASAMUERTO", "PASAHERIDO", "PEATMUERTO", "PEATHERIDO",
                "CICLMUERTO", "CICLHERIDO", "OTROMUERTO", "OTROHERIDO", "NEMUERTO", "NEHERIDO"]
    FUGA = VICTIMAS + ["CLASACC"]

    df = datos.assign(
        lesion_conductor=((datos["CONDHERIDO"] + datos["CONDMUERTO"]) > 0).astype(int),
        muerte_conductor=(datos["CONDMUERTO"] > 0).astype(int),
    )
    df[["lesion_conductor", "muerte_conductor"]].agg(["mean", "sum"]).T
    return (df,)


@app.cell
def _(df, pd):
    pd.crosstab(df["CLASACC"], [df["lesion_conductor"], df["muerte_conductor"]], margins=True)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    El objetivo es coherente con `CLASACC` (no hay lesiones en "Sólo daños"). Las clases están
    **muy desbalanceadas**, sobre todo para muerte (≈0.6 %).

    **Advertencia:** `SEXO`, `ID_EDAD`, `ALIENTO` y `CINTURON` describen al conductor **presunto
    responsable**, mientras que `CONDHERIDO`/`CONDMUERTO` cuentan a **cualquier** conductor
    involucrado. En choques de varios vehículos el conductor lesionado puede no ser el descrito.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Población de estudio: ¿qué es un "accidente de automóvil"?
    """)


@app.cell
def _(df, np):
    VEHICULOS = ["AUTOMOVIL", "CAMPASAJ", "MICROBUS", "PASCAMION", "OMNIBUS", "TRANVIA", "CAMIONETA",
                 "CAMION", "TRACTOR", "FERROCARRI", "MOTOCICLET", "BICICLETA", "OTROVEHIC"]
    _hay_moto = (df["MOTOCICLET"] > 0).astype(int)
    _hay_bici = (df["BICICLETA"] > 0).astype(int)
    df_veh = df.assign(
        n_vehiculos=df[VEHICULOS].sum(axis=1),
        hay_moto=_hay_moto,
        hay_bici=_hay_bici,
        grupo_vehiculo=np.select([_hay_moto == 1, _hay_bici == 1],
                                 ["Con motocicleta", "Con bicicleta"], "Sin moto ni bici"),
    )
    (df_veh.groupby("grupo_vehiculo")[["lesion_conductor", "muerte_conductor"]]
       .agg(["mean", "size"]).round(4))
    return VEHICULOS, df_veh


@app.cell
def _(AZUL, IMG, TXT, TXT2, mo, np, plt):
    def tasa(data, col, y="lesion_conductor", z=1.96, min_n=0):
        """Tasa del objetivo por categoría con intervalo de Wilson al 95 %."""
        g = data.groupby(col, observed=True)[y].agg(["sum", "size"]).rename(columns={"size": "n"})
        g = g[g["n"] >= min_n]
        p = g["sum"] / g["n"]
        den = 1 + z**2 / g["n"]
        centro = (p + z**2 / (2 * g["n"])) / den
        medio = z * np.sqrt(p * (1 - p) / g["n"] + z**2 / (4 * g["n"] ** 2)) / den
        return g.assign(tasa=p, li=centro - medio, ls=centro + medio).sort_values("tasa")


    def barras_tasa(t, titulo, ax=None, color=AZUL, etiqueta_n=True, archivo=None):
        """Barras horizontales de tasa (%) con IC 95 %; n anotado a la derecha."""
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 1.2))
        y = np.arange(len(t))
        ax.barh(y, t["tasa"] * 100, color=color, height=0.6)
        ax.errorbar(t["tasa"] * 100, y,
                    xerr=[((t["tasa"] - t["li"]) * 100).clip(lower=0),
                          ((t["ls"] - t["tasa"]) * 100).clip(lower=0)],
                    fmt="none", ecolor=TXT, elinewidth=1, capsize=2)
        ax.set_yticks(y, [str(i) for i in t.index])
        ax.set_xlabel("% de accidentes con el conductor afectado")
        ax.set_title(titulo, loc="left")
        ax.grid(axis="y", visible=False)
        if etiqueta_n:
            xmax = (t["ls"].max() * 100) * 1.02
            for yi, (r, n) in enumerate(zip(t["tasa"], t["n"])):
                dec = 2 if t["tasa"].max() < 0.02 else 1
                ax.text(xmax, yi, f"{r*100:.{dec}f} %  (n={n:,})", va="center", fontsize=8, color=TXT2)
        if archivo:
            ax.figure.savefig(IMG / archivo)
        return ax


    def a_html(fig):
        """Convierte una figura a HTML y la cierra (para mostrar varias en un mismo cuaderno)."""
        html = mo.as_html(fig)
        plt.close(fig)
        return html

    return a_html, barras_tasa, tasa


@app.cell
def _(barras_tasa, df_veh, tasa):
    barras_tasa(tasa(df_veh, "grupo_vehiculo"), "Lesión del conductor según vehículos involucrados",
                archivo="eda_grupo_vehiculo.png")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Cuando hay motocicleta, el conductor resulta lesionado en ~40 % de los casos frente a ~6 % sin ella:
    es otra población, con otro mecanismo de lesión y **sin cinturón de seguridad posible**. Como la
    pregunta es sobre accidentes de **automóvil**, se define la población de estudio:

    > **`auto` = accidentes sin motocicleta ni bicicleta.**

    Se conserva el atropellamiento (el conductor casi nunca se lesiona, pero es un accidente de auto)
    y se analizan todos los tipos de vehículo de motor de cuatro o más ruedas.
    """)


@app.cell
def _(df_veh, mo):
    auto = df_veh[df_veh["grupo_vehiculo"] == "Sin moto ni bici"].copy()
    mo.vstack([
        mo.md(f"Población de estudio: **{len(auto):,}** accidentes "
              f"({len(auto)/len(df_veh):.1%} del total)"),
        auto[["lesion_conductor", "muerte_conductor"]].agg(["mean", "sum"]).T,
    ])
    return (auto,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Cinturón de seguridad (`CINTURON`)

    ### 4.1 Tasas por categoría
    """)


@app.cell
def _(IMG, auto, barras_tasa, df, plt, tasa):
    _fig, _axes = plt.subplots(2, 2, figsize=(13, 6))
    for _fila, (_data, _nombre) in enumerate([(df, "Todos los accidentes"), (auto, "Población auto")]):
        for _colm, _y in enumerate(["lesion_conductor", "muerte_conductor"]):
            _ax = _axes[_fila, _colm]
            barras_tasa(tasa(_data, "CINTURON", _y), f"{_nombre} · {_y}", ax=_ax)
            _ax.set_xlabel("%")
    _fig.tight_layout()
    _fig.savefig(IMG / "eda_cinturon.png")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    En **todos** los accidentes, no usar cinturón parece duplicar la lesión del conductor (20.9 % vs
    9.6 %), pero casi toda esa diferencia viene de las motocicletas (los motociclistas se registran como
    "No" usa cinturón). En la población auto la brecha cruda es de **7.3 % vs 6.2 %** en lesión y
    **0.58 % vs 0.44 %** en muerte.

    Esta brecha pequeña **no** significa que el cinturón sea un factor débil: tres cuartas partes de
    los registros dicen "Se ignora", y quién queda registrado depende del estado y del desenlace
    (secciones 4.2 y 4.3). Al juntar estados con prácticas de registro distintas, el efecto se
    diluye. En el subconjunto con cinturón registrado, comparando **dentro de cada estado** y
    ajustando por tipo de accidente, zona y alcohol, no usar cinturón se asocia con más lesión y más
    muerte del conductor (sección 4.3).

    ### 4.2 "Se ignora" depende del estado (sesgo de registro)
    """)


@app.cell
def _(AZUL, IMG, auto, plt):
    ENTIDADES = {
        "01": "Aguascalientes", "02": "Baja California", "03": "Baja California Sur", "04": "Campeche",
        "05": "Coahuila", "06": "Colima", "07": "Chiapas", "08": "Chihuahua", "09": "Ciudad de México",
        "10": "Durango", "11": "Guanajuato", "12": "Guerrero", "13": "Hidalgo", "14": "Jalisco",
        "15": "México", "16": "Michoacán", "17": "Morelos", "18": "Nayarit", "19": "Nuevo León",
        "20": "Oaxaca", "21": "Puebla", "22": "Querétaro", "23": "Quintana Roo", "24": "San Luis Potosí",
        "25": "Sinaloa", "26": "Sonora", "27": "Tabasco", "28": "Tamaulipas", "29": "Tlaxcala",
        "30": "Veracruz", "31": "Yucatán", "32": "Zacatecas",
    }

    _ignora = (auto.assign(entidad=auto["ID_ENTIDAD"].map(ENTIDADES),
                           ignora=auto["CINTURON"].eq("Se ignora"))
                   .groupby("entidad")["ignora"].mean().sort_values())
    _fig, _ax = plt.subplots(figsize=(8, 8))
    _ax.barh(_ignora.index, _ignora * 100, color=AZUL, height=0.6)
    _ax.set_xlabel("% de accidentes con CINTURON = 'Se ignora'")
    _ax.set_title("Registro del cinturón por entidad (población auto)", loc="left")
    _ax.grid(axis="y", visible=False)
    _fig.savefig(IMG / "eda_cinturon_se_ignora_entidad.png")
    _fig
    return (ENTIDADES,)


@app.cell
def _(auto, np, tasa):
    # ¿El faltante es aleatorio? Tasa de lesión según si el cinturón se registró o no.
    _registro = auto.assign(cinturon_registrado=np.where(auto["CINTURON"].eq("Se ignora"),
                                                         "Se ignora", "Registrado"))
    tasa(_registro, "cinturon_registrado")[["n", "tasa", "li", "ls"]]


@app.cell
def _(auto, pd):
    pd.crosstab(auto["ALIENTO"], auto["CINTURON"], normalize="index").round(3)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    "Se ignora" **no es un faltante aleatorio**: depende mucho de la entidad (de un tercio a casi todos
    los registros) y está ligado a `ALIENTO = Se ignora`, porque las autoridades que no registran uno
    tampoco registran el otro. Consecuencias para el modelo:

    * Mantener "Se ignora" como **categoría propia**; no imputarla ni eliminarla sin más.
    * Incluir la entidad (o un indicador de calidad de registro) para que el efecto del cinturón no
      absorba diferencias entre fuentes informantes.
    * Como análisis de sensibilidad, estimar el efecto del cinturón solo con registros "Sí"/"No".

    ### 4.3 El faltante no es aleatorio; el efecto dentro de cada estado

    Primero: ¿el registro del cinturón depende del **desenlace**? Si así fuera, el subconjunto
    registrado no es una muestra aleatoria y las probabilidades estimadas con él están sesgadas.
    """)


@app.cell
def _(auto, np):
    _desenlace = np.select([auto["muerte_conductor"] == 1, auto["lesion_conductor"] == 1],
                           ["Muerto", "Herido (no muerto)"], "Ileso")
    (auto.assign(desenlace=_desenlace, se_ignora=auto["CINTURON"].eq("Se ignora"))
         .groupby("desenlace")["se_ignora"].agg(pct_se_ignora="mean", n="size")
         .sort_values("pct_se_ignora").round(3))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Sí depende: al conductor muerto o herido se le registra el cinturón más a menudo (66 % y 71 %
    "Se ignora") que al ileso (75 %). Por eso no se imputa "Se ignora". Si la selección depende solo
    del desenlace, las **razones de momios** (OR) estimadas con los registros Sí/No siguen siendo
    válidas, igual que en un estudio de casos y controles; las probabilidades, no.

    Como el registro también cambia mucho entre estados, el efecto se mide **dentro** de cada estado:
    """)


@app.cell
def _(ENTIDADES, auto, or_crudo, pd):
    _filas = []
    for _clave, _sub in auto.groupby("ID_ENTIDAD"):
        _reg = _sub[_sub["CINTURON"].isin(["Sí", "No"])]
        _no, _si = _reg[_reg["CINTURON"] == "No"], _reg[_reg["CINTURON"] == "Sí"]
        _or = (or_crudo(_reg, _reg["CINTURON"].eq("No"), "lesion_conductor")
               if len(_no) and len(_si) else {"or": float("nan"), "li": float("nan"),
                                               "ls": float("nan")})
        _filas.append({
            "entidad": ENTIDADES[_clave],
            "pct_registrado": 1 - _sub["CINTURON"].eq("Se ignora").mean(),
            "n_registrado": len(_reg),
            "pct_no_usa": len(_no) / max(len(_reg), 1),
            "lesion_no": _no["lesion_conductor"].mean(),
            "lesion_si": _si["lesion_conductor"].mean(),
            "OR_lesion": _or["or"], "OR_li": _or["li"], "OR_ls": _or["ls"],
        })
    cinturon_entidad = (pd.DataFrame(_filas).set_index("entidad")
                          .sort_values("pct_registrado", ascending=False))
    cinturon_entidad.round(3)
    return (cinturon_entidad,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    El OR por estado varía mucho, incluso entre los que mejor registran: en Ciudad de México la lesión
    es 16.7 % sin cinturón vs 1.8 % con él, en Yucatán 35.6 % vs 20.0 %, en Veracruz no hay diferencia
    y en **Puebla la relación se invierte** (2.3 % vs 6.7 %). Esa heterogeneidad sugiere que, además
    de cuánto se registra, cambia **qué** se registra como "No" en cada fuente.

    Tabla de sensibilidad del OR de "No usa cinturón" frente a "Sí":

    * **Registrado (crudo):** solo filas Sí/No, todos los estados juntos.
    * **Registrado (MH por entidad):** OR de Mantel-Haenszel, compara solo dentro de cada estado.
    * **Estados con buen registro (MH):** CDMX, Puebla, Veracruz y Yucatán.
    * **Cotas:** todo "Se ignora" pasa a "Sí" o todo pasa a "No". Son los extremos posibles si
      no se supone nada sobre el faltante.
    """)


@app.cell
def _(ESTADOS_BUEN_REGISTRO, IMG, NARANJA, AZUL, TXT2, auto, np, pd, plt,
      sensibilidad_cinturon):
    sensibilidad = pd.concat(
        {_y: sensibilidad_cinturon(auto, _y, buen_registro=ESTADOS_BUEN_REGISTRO)
         for _y in ["lesion_conductor", "muerte_conductor"]},
        names=["objetivo", "estimacion"],
    )
    _fig, _axes = plt.subplots(1, 2, figsize=(13, 3.6), sharey=True)
    for _ax, (_y, _color) in zip(_axes, [("lesion_conductor", AZUL), ("muerte_conductor", NARANJA)]):
        _t = sensibilidad.loc[_y].iloc[::-1]
        _pos = np.arange(len(_t))
        _ax.errorbar(_t["or"], _pos, xerr=[_t["or"] - _t["li"], _t["ls"] - _t["or"]],
                     fmt="o", color=_color, ecolor=_color, capsize=3)
        _ax.axvline(1, color=TXT2, lw=1, ls="--")
        _ax.set_xscale("log")
        _ticks = [t for t in [0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20]
                  if _t["li"].min() * 0.9 <= t <= _t["ls"].max() * 1.1]
        _ax.set_xticks(_ticks, [f"{t:g}" for t in _ticks])
        _ax.xaxis.set_minor_formatter(plt.NullFormatter())
        _ax.set_yticks(_pos, _t.index)
        _ax.set_xlabel("OR de no usar cinturón (escala log, IC 95 %)")
        _ax.set_title(_y, loc="left")
        _ax.grid(axis="y", visible=False)
        for _p, (_o, _e) in enumerate(zip(_t["or"], _t["eventos"])):
            _ax.annotate(f"{_o:.2f}  ({int(_e):,} ev.)", (_o, _p), textcoords="offset points",
                         xytext=(0, 7), ha="center", fontsize=8, color=TXT2)
    _fig.tight_layout()
    _fig.savefig(IMG / "eda_sensibilidad_cinturon.png")
    _fig
    return (sensibilidad,)


@app.cell
def _(sensibilidad):
    sensibilidad.round(3)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Lectura.**

    * **Lesión:** con el cinturón registrado, no usarlo se asocia con más lesión. El OR crudo es
      1.19 y dentro de cada estado (MH) es 1.17 (1.09–1.25). En los cuatro estados con buen
      registro sube a 1.57 (1.34–1.83). El modelo B, que además ajusta por tipo de accidente, zona,
      alcohol, edad, sexo, hora y vehículos, da **OR ≈ 1.34 (1.24–1.45)**.
      Comparar 17.6 % frente a 6.8 % juntando esos cuatro estados exagera el efecto (OR crudo ≈ 2.9),
      porque mezcla estados con tasas base y proporciones de "No" muy distintas.
    * **Muerte:** solo 346 muertes con cinturón registrado. El OR dentro de cada estado, sin ajustar,
      es ≈ 1.0. Ajustado en el modelo B es **≈ 1.6 (1.27–2.07)**. En los estados con buen registro
      hay solo 31 muertes (OR 5.0, IC muy amplio).
    * **Cotas:** según cómo se asigne "Se ignora", el OR va de 0.93 a 1.32 (lesión) y de 0.83 a 1.68
      (muerte). Sin supuestos sobre el faltante, los datos nacionales **no** determinan el signo. La
      conclusión depende del supuesto (selección por desenlace dentro de cada estado) que justifica
      el modelo B.

    ### 4.4 Subconjunto con cinturón registrado vs datos completos

    ¿Se parecen los accidentes con cinturón registrado al total? Diferencia estandarizada (DE) de la
    proporción de cada categoría; |DE| > 0.1 se considera un desbalance relevante.
    """)


@app.cell
def _(auto_f, np, pd):
    _reg = auto_f[auto_f["CINTURON"].isin(["Sí", "No"])]
    _filas = []
    for _var in ["TIPACCID", "zona", "ALIENTO", "n_vehiculos_cat", "franja_horaria", "entidad"]:
        _p_tot = auto_f[_var].astype("string").value_counts(normalize=True)
        _p_reg = _reg[_var].astype("string").value_counts(normalize=True)
        for _nivel in _p_tot.index:
            _a, _b = _p_reg.get(_nivel, 0.0), _p_tot[_nivel]
            _de = (_a - _b) / np.sqrt((_a * (1 - _a) + _b * (1 - _b)) / 2)
            _filas.append({"variable": _var, "nivel": _nivel, "pct_completo": _b,
                           "pct_registrado": _a, "DE": _de})
    comparacion_registro = pd.DataFrame(_filas)
    _resumen = pd.DataFrame({
        "n": [len(auto_f), len(_reg)],
        "pct_lesion": [auto_f["lesion_conductor"].mean(), _reg["lesion_conductor"].mean()],
        "pct_muerte": [auto_f["muerte_conductor"].mean(), _reg["muerte_conductor"].mean()],
    }, index=["Datos completos", "Cinturón registrado"])
    _resumen.round(4)
    return (comparacion_registro,)


@app.cell
def _(comparacion_registro):
    (comparacion_registro[comparacion_registro["DE"].abs() > 0.1]
        .sort_values("DE", key=abs, ascending=False).round(3))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    El subconjunto registrado (68,681 accidentes; 4,601 lesionados y 346 muertos) **no** representa
    a todo el país: Nuevo León aporta el 31 % de las filas, y la mezcla de estados, zonas y aliento
    cambia. Por eso el modelo B incluye efectos fijos por estado, y sus probabilidades se recalibran
    a la tasa base de los datos completos. El modelo A (todos los datos, "Se ignora" como categoría)
    estima los demás factores.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Otros factores de riesgo (población auto)
    """)


@app.cell
def _(ENTIDADES, auto, np, pd):
    DIAS = {"lunes": "Lunes", "Martes": "Martes", "Miercoles": "Miércoles", "Jueves": "Jueves",
            "Viernes": "Viernes", "Sabado": "Sábado", "Domingo": "Domingo"}
    _dia = auto["DIASEMANA"].map(DIAS)
    _edad = pd.cut(auto["ID_EDAD"].astype(float), [11, 17, 24, 34, 44, 54, 64, 98],
                   labels=["12-17", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"])

    # `auto_f` = población auto + variables derivadas (en marimo no se modifica `auto` en otra celda).
    auto_f = auto.assign(
        dia=_dia,
        fin_de_semana=np.where(_dia.isin(["Sábado", "Domingo"]), "Fin de semana",
                               np.where(_dia.isna(), pd.NA, "Entre semana")),
        franja_horaria=pd.cut(auto["ID_HORA"].astype(float), [-1, 5, 11, 17, 23],
                              labels=["Madrugada (0-5)", "Mañana (6-11)",
                                      "Tarde (12-17)", "Noche (18-23)"]),
        grupo_edad=_edad.cat.add_categories("Sin dato").fillna("Sin dato"),
        n_vehiculos_cat=auto["n_vehiculos"].clip(upper=4).map(
            {0: "0", 1: "1 (solo)", 2: "2", 3: "3", 4: "4+"}),
        zona=np.where(auto["URBANA"] != "Sin accidente en esta zona", "Urbana: " + auto["URBANA"],
                      "Suburbana: " + auto["SUBURBANA"]),
        MES=auto["MES"].astype(int),
        entidad=auto["ID_ENTIDAD"].map(ENTIDADES),
    )
    return (auto_f,)


@app.cell
def _(a_html, auto_f, barras_tasa, mo, tasa):
    factores = {
        "TIPACCID": "Tipo de accidente", "CAUSAACCI": "Causa presunta", "CAPAROD": "Superficie",
        "zona": "Zona", "SEXO": "Sexo del conductor", "ALIENTO": "Aliento alcohólico",
        "grupo_edad": "Edad del conductor", "franja_horaria": "Franja horaria",
        "fin_de_semana": "Día", "n_vehiculos_cat": "Número de vehículos",
    }
    _figs = []
    for _col, _titulo in factores.items():
        _ax = barras_tasa(tasa(auto_f, _col, min_n=30), f"{_titulo} · lesión del conductor",
                          archivo=f"eda_factor_{_col.lower()}.png")
        _figs.append(a_html(_ax.figure))
    mo.vstack(_figs)
    return (factores,)


@app.cell
def _(a_html, auto_f, barras_tasa, factores, mo, tasa):
    # Mismo análisis para muerte del conductor (escala mucho menor)
    _figs = []
    for _col in ["TIPACCID", "ALIENTO", "zona", "franja_horaria", "CAPAROD"]:
        _ax = barras_tasa(tasa(auto_f, _col, y="muerte_conductor", min_n=30),
                          f"{factores[_col]} · muerte del conductor",
                          archivo=f"eda_muerte_{_col.lower()}.png")
        _ax.set_xlabel("% de accidentes con conductor muerto")
        _figs.append(a_html(_ax.figure))
    mo.vstack(_figs)


@app.cell(hide_code=True)
def _(factores, mo):
    # Extra respecto al .ipynb: ejemplo de interactividad de marimo.
    sel_factor = mo.ui.dropdown(options={v: k for k, v in factores.items()},
                                value="Tipo de accidente", label="Factor")
    sel_objetivo = mo.ui.radio(options={"Lesión": "lesion_conductor", "Muerte": "muerte_conductor"},
                               value="Lesión", label="Objetivo", inline=True)
    sel_min_n = mo.ui.slider(10, 2000, step=10, value=30, label="n mínimo por categoría",
                             show_value=True)
    mo.vstack([
        mo.md("### Explorador interactivo"),
        mo.hstack([sel_factor, sel_objetivo, sel_min_n], justify="start", gap=2),
    ])
    return sel_factor, sel_min_n, sel_objetivo


@app.cell
def _(
    auto_f,
    barras_tasa,
    factores,
    sel_factor,
    sel_min_n,
    sel_objetivo,
    tasa,
):
    barras_tasa(tasa(auto_f, sel_factor.value, y=sel_objetivo.value, min_n=sel_min_n.value),
                f"{factores[sel_factor.value]} · {'lesión' if sel_objetivo.value == 'lesion_conductor' else 'muerte'} del conductor")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.1 Tipo de vehículo involucrado
    """)


@app.cell
def _(VEHICULOS, auto_f, barras_tasa, np, pd):
    _filas = []
    for _v in [v for v in VEHICULOS if v not in ("MOTOCICLET", "BICICLETA")]:
        _sub = auto_f[auto_f[_v] > 0]
        if len(_sub) >= 30:
            _filas.append({"vehiculo": _v, "n": len(_sub), "sum": _sub["lesion_conductor"].sum()})
    _veh = pd.DataFrame(_filas).set_index("vehiculo")
    # Intervalo de Wilson a partir de los conteos (cada accidente puede tener varios tipos).
    _z = 1.96
    _p, _n = _veh["sum"] / _veh["n"], _veh["n"]
    _den = 1 + _z**2 / _n
    _centro = (_p + _z**2 / (2 * _n)) / _den
    _medio = _z * np.sqrt(_p * (1 - _p) / _n + _z**2 / (4 * _n**2)) / _den
    _veh = _veh.assign(tasa=_p, li=_centro - _medio, ls=_centro + _medio).sort_values("tasa")
    barras_tasa(_veh, "Accidentes que involucran cada tipo de vehículo · lesión del conductor",
                archivo="eda_tipo_vehiculo.png")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.2 Mes y entidad
    """)


@app.cell
def _(AZUL, IMG, auto_f, barras_tasa, plt, tasa):
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1, 1.3]})
    _tm = tasa(auto_f, "MES").sort_index()
    _axes[0].plot(_tm.index, _tm["tasa"] * 100, color=AZUL, lw=2, marker="o", ms=5)
    _axes[0].fill_between(_tm.index, _tm["li"] * 100, _tm["ls"] * 100, color=AZUL, alpha=0.15, lw=0)
    _axes[0].set_xticks(range(1, 13))
    _axes[0].set_ylim(0, None)
    _axes[0].set_xlabel("Mes")
    _axes[0].set_ylabel("% lesión del conductor")
    _axes[0].set_title("Lesión del conductor por mes", loc="left")
    barras_tasa(tasa(auto_f, "entidad"), "Lesión del conductor por entidad", ax=_axes[1],
                etiqueta_n=False)
    _fig.tight_layout()
    _fig.savefig(IMG / "eda_mes_entidad.png")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La variación entre entidades es grande y en parte refleja **cómo registra cada fuente** (qué
    accidentes llegan a la estadística), no solo un riesgo real. Es otra razón para controlar por
    entidad en el modelo.

    ## 6. Interacciones
    """)


@app.cell
def _(IMG, SEQ, TXT, a_html, auto_f, mo, np, plt):
    def heatmap_tasa(data, fila, col, y="lesion_conductor", min_n=100, titulo="", archivo=None):
        g = data.groupby([fila, col], observed=True)[y].agg(["mean", "size"])
        m = g["mean"].unstack() * 100
        n = g["size"].unstack()
        m = m.where(n >= min_n)
        fig, ax = plt.subplots(figsize=(1.6 * m.shape[1] + 3, 0.5 * m.shape[0] + 1.5))
        im = ax.imshow(m.values, cmap=SEQ, aspect="auto")
        ax.set_xticks(range(m.shape[1]), m.columns, rotation=20, ha="right")
        ax.set_yticks(range(m.shape[0]), m.index)
        ax.grid(False)
        vmax = np.nanmax(m.values)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.values[i, j]
                txt = "n<%d" % min_n if np.isnan(v) else f"{v:.1f} %"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                        color="#ffffff" if (not np.isnan(v) and v > 0.55 * vmax) else TXT)
        fig.colorbar(im, ax=ax, label=f"% {y}")
        ax.set_title(titulo, loc="left")
        if archivo:
            fig.savefig(IMG / archivo)
        return a_html(fig)


    mo.vstack([
        heatmap_tasa(auto_f, "ALIENTO", "CINTURON", titulo="Aliento × cinturón · lesión del conductor",
                     archivo="eda_int_aliento_cinturon.png"),
        heatmap_tasa(auto_f, "TIPACCID", "CINTURON",
                     titulo="Tipo de accidente × cinturón · lesión del conductor",
                     archivo="eda_int_tipo_cinturon.png"),
        heatmap_tasa(auto_f, "franja_horaria", "ALIENTO",
                     titulo="Franja horaria × aliento · lesión del conductor",
                     archivo="eda_int_hora_aliento.png"),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Resumen de asociaciones univariadas

    V de Cramér e información mutua de cada variable candidata contra el objetivo (población auto).
    Sirven para **ordenar** variables, no miden efectos causales ni controlan confusores.
    """)


@app.cell
def _(auto_f, chi2_contingency, mutual_info_score, np, pd):
    def cramers_v(x, y):
        ct = pd.crosstab(x, y)
        chi2 = chi2_contingency(ct, correction=False)[0]
        n = ct.values.sum()
        return np.sqrt(chi2 / (n * (min(ct.shape) - 1)))


    _candidatas = ["TIPACCID", "CAUSAACCI", "CAPAROD", "zona", "SEXO", "ALIENTO", "CINTURON",
                   "grupo_edad", "franja_horaria", "fin_de_semana", "n_vehiculos_cat", "MES", "entidad"]
    _hay = {}
    for _v in ["AUTOMOVIL", "CAMPASAJ", "CAMIONETA", "CAMION", "TRACTOR", "PASCAMION"]:
        _hay[f"hay_{_v.lower()}"] = (auto_f[_v] > 0).astype(int)
        _candidatas.append(f"hay_{_v.lower()}")
    _datos_asoc = auto_f.assign(**_hay)

    _filas = []
    for _c in _candidatas:
        _x = _datos_asoc[_c].astype("string").fillna("NA")
        _filas.append({
            "variable": _c,
            "V_lesion": cramers_v(_x, _datos_asoc["lesion_conductor"]),
            "V_muerte": cramers_v(_x, _datos_asoc["muerte_conductor"]),
            "IM_lesion_x1000": 1000 * mutual_info_score(_x, _datos_asoc["lesion_conductor"]),
        })
    asoc = pd.DataFrame(_filas).set_index("variable").sort_values("V_lesion", ascending=False)
    asoc.round(3)
    return (asoc,)


@app.cell
def _(AZUL, IMG, NARANJA, asoc, np, plt):
    _fig, _ax = plt.subplots(figsize=(8, 7))
    _a = asoc.sort_values("V_lesion")
    _y = np.arange(len(_a))
    _ax.barh(_y + 0.2, _a["V_lesion"], height=0.38, color=AZUL, label="Lesión del conductor")
    _ax.barh(_y - 0.2, _a["V_muerte"], height=0.38, color=NARANJA, label="Muerte del conductor")
    _ax.set_yticks(_y, _a.index)
    _ax.set_xlabel("V de Cramér")
    _ax.set_title("Fuerza de asociación univariada (población auto)", loc="left")
    _ax.grid(axis="y", visible=False)
    _ax.legend(loc="lower right")
    _fig.savefig(IMG / "eda_asociaciones.png")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Conclusiones para el modelado

    **Población.** Accidentes sin motocicleta ni bicicleta: 273,523 registros (79 %). Con motocicleta,
    el conductor se lesiona en 40 % de los casos; mezclar ambas poblaciones confunde el efecto del
    cinturón.

    **Objetivo.** `lesion_conductor` (5.8 % en la población auto) como objetivo principal;
    `muerte_conductor` (0.37 %, 1,020 casos) como análisis secundario. Es un problema desbalanceado:
    evaluar con PR-AUC, calibración y validación estratificada, no con accuracy.

    **Factores con mayor asociación (univariada, población auto):**

    | Factor | Hallazgo |
    |---|---|
    | Tipo de accidente | Volcadura 28 % lesión / 4.1 % muerte; salida del camino 13 % / 1.6 %; colisión entre vehículos solo 4.7 % / 0.18 % |
    | Zona | Carreteras y caminos suburbanos 13–18 % / 1.9–3.1 %, frente a 4.7 % / 0.17 % en intersecciones urbanas |
    | Número de vehículos | Accidente de un solo vehículo 10 % / 1.1 % vs 4.5 % / 0.18 % con dos |
    | Alcohol | Aliento alcohólico "Sí" 13 % lesión vs 4.8 % "No" |
    | Hora | Madrugada (0–5 h) 9.8 % / 0.84 %, el doble que por la tarde |
    | Entidad | Muy alta asociación, pero en buena parte refleja diferencias de registro |
    | Cinturón | Brecha cruda nacional pequeña (7.3 % vs 6.2 %) porque el faltante la diluye. Con el cinturón registrado y comparando dentro de cada estado, no usarlo se asocia con más lesión (OR MH 1.17; ajustado 1.34) y más muerte (ajustado ≈ 1.6). El efecto varía mucho entre estados (§4.3) |
    | Sexo, edad, superficie | Asociación débil a nivel univariado |

    **Precauciones (posible fuga o causalidad inversa):**

    * `ALIENTO = "Se ignora"` tiene **mayor** mortalidad (0.80 %) que "Sí" (0.69 %): probablemente
      porque a un conductor muerto o herido grave no se le hace la prueba. En ese caso el valor de
      la variable es en parte **consecuencia** del desenlace.
    * Con `CINTURON` pasa lo mismo: "Se ignora" (75 % en la población auto) depende de la entidad
      (32 %–96 %) **y** del desenlace (§4.3). No se imputa. Por eso hay **dos modelos**:
      * **Modelo A**, con todos los datos: "Se ignora" es una categoría más en `CINTURON` y
        `ALIENTO`, y la entidad entra como efecto fijo. Estima los demás factores.
      * **Modelo B**, solo con el cinturón registrado (Sí/No) y efectos fijos por entidad. Estima
        el efecto del cinturón. Sus OR son válidos si la selección depende del desenlace; sus
        probabilidades se recalibran a la tasa base.
      * Comprobaciones: comparar los coeficientes comunes de A y B, repetir B en los estados con
        buen registro, OR de Mantel-Haenszel por estado y cotas Sí/No.
    * `CINTURON`, `SEXO`, `ID_EDAD` y `ALIENTO` describen al conductor *presunto responsable*, no
      necesariamente al lesionado.

    **Variables propuestas:** `TIPACCID`, `zona` (URBANA/SUBURBANA), `n_vehiculos`, indicadores por
    tipo de vehículo, `CAUSAACCI`, `CAPAROD`, `SEXO`, `ALIENTO`, `CINTURON`, edad (+ indicador de
    faltante), `franja_horaria`/hora, fin de semana, mes y entidad.
    Excluir: columnas de víctimas, `CLASACC`, `ESTATUS`/`ANIO`/`COBERTURA` (constantes) y `ID_MINUTO`.
    """)


if __name__ == "__main__":
    app.run()
