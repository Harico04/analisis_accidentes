"""Dashboard de lesiones y muertes de conductores (INEGI ATUS).

Desarrollo: ``uv run python -m cinturon.tablero`` → http://localhost:2718
Producción: ``gunicorn cinturon.tablero.app:server``
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dash import Dash, Input, Output, State, dcc, html, no_update

from cinturon.features import ENTIDADES, ESTADOS_BUEN_REGISTRO
from cinturon.tablero import agregados as ag
from cinturon.tablero import graficas as gr
from cinturon.tablero import simulador as sim

ANIOS = ag.anios_disponibles()
ANIO_DEFECTO = ANIOS[-1] if ANIOS else None
GRAFICA = {"displayModeBar": False, "responsive": True}
NOMBRES_VARIABLES = {
    "TIPACCID": "Tipo de accidente",
    "zona": "Zona",
    "CAUSAACCI": "Causa",
    "CAPAROD": "Superficie",
    "SEXO": "Sexo",
    "ALIENTO": "Aliento alcohólico",
    "CINTURON": "Cinturón",
    "grupo_edad": "Grupo de edad",
    "edad_grupo": "Grupo de edad",
    "franja_horaria": "Franja horaria",
    "fin_de_semana": "Fin de semana",
    "n_vehiculos_cat": "Número de vehículos",
    "n_vehiculos_grupo": "Número de vehículos",
    "tipo_grupo": "Tipo de accidente",
    "zona_grupo": "Zona",
    "entidad": "Entidad",
    "mes": "Mes",
    "hay_pesado": "Vehículo pesado",
    **{k: f"Participa: {v}" for k, v in ag.VEHICULOS.items()},
}


# --- Piezas de layout ------------------------------------------------------------------------
def tarjeta(
    titulo: str,
    cuerpo,
    subtitulo: str | None = None,
    tabla_id: str | None = None,
    clase: str = "",
    extra=None,
):
    hijos = [
        html.Div(
            [html.H3(titulo), extra] if extra is not None else [html.H3(titulo)],
            className="tarjeta-cabeza",
        )
    ]
    if subtitulo is not None and subtitulo != "":
        hijos.append(html.P(subtitulo, className="subtitulo"))
    hijos.append(cuerpo)
    if tabla_id:
        hijos.append(
            html.Details([html.Summary("Ver tabla"), html.Div(id=tabla_id)], className="ver-tabla")
        )
    return html.Section(hijos, className=f"tarjeta {clase}".strip())


def grafica(id_: str):
    return dcc.Loading(dcc.Graph(id=id_, config=GRAFICA), type="dot", color="#257de0")


def tabla(
    df: pd.DataFrame,
    columnas: dict[str, str],
    pct: tuple[str, ...] = ("tasa", "li", "ls"),
    decimales: int = 2,
):
    """Tabla HTML sencilla (vista accesible de cada gráfica)."""
    if df is None or df.empty:
        return html.P("Sin datos.", className="subtitulo")

    def fmt(c, v):
        if isinstance(v, float) and np.isnan(v):
            return "—"
        if c in pct:
            return f"{v:.{decimales}%}"
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        if isinstance(v, (float, np.floating)):
            return f"{v:.2f}"
        return str(v)

    cab = html.Tr([html.Th(n) for n in columnas.values()])
    filas = [html.Tr([html.Td(fmt(c, r[c])) for c in columnas]) for _, r in df.iterrows()]
    return html.Table([html.Thead(cab), html.Tbody(filas)], className="tabla")


COLS_TASA = {
    "n": "Accidentes",
    "eventos": "Eventos",
    "tasa": "Tasa",
    "li": "IC inf.",
    "ls": "IC sup.",
}


def kpi(etiqueta: str, valor: str, detalle: str = ""):
    return html.Div(
        [
            html.Span(etiqueta, className="kpi-etiqueta"),
            html.Span(valor, className="kpi-valor"),
            html.Span(detalle, className="kpi-detalle"),
        ],
        className="kpi",
    )


def filtros():
    return html.Div(
        className="filtros",
        children=[
            html.Div(
                [
                    html.Label("Año", htmlFor="f-anio"),
                    dcc.Dropdown(
                        id="f-anio",
                        options=[{"label": str(a), "value": a} for a in ANIOS],
                        value=ANIO_DEFECTO,
                        clearable=False,
                    ),
                ],
                className="filtro corto",
            ),
            html.Div(
                [
                    html.Label("Desenlace"),
                    dcc.RadioItems(
                        id="f-y",
                        className="segmentado",
                        inline=True,
                        options=[
                            {"label": "Lesión o muerte", "value": "lesion_conductor"},
                            {"label": "Muerte", "value": "muerte_conductor"},
                        ],
                        value="lesion_conductor",
                    ),
                ],
                className="filtro",
            ),
            html.Div(
                [
                    html.Label("Entidad", htmlFor="f-entidad"),
                    dcc.Dropdown(
                        id="f-entidad",
                        multi=True,
                        placeholder="Todo el país",
                        options=[{"label": v, "value": k} for k, v in ENTIDADES.items()],
                    ),
                ],
                className="filtro ancho",
            ),
            html.Div(
                [
                    html.Label("Zona", htmlFor="f-zona"),
                    dcc.Dropdown(id="f-zona", placeholder="Todas", options=ag.ORDEN["zona_grupo"]),
                ],
                className="filtro",
            ),
            html.Div(
                [
                    html.Label("Sexo del conductor", htmlFor="f-sexo"),
                    dcc.Dropdown(id="f-sexo", placeholder="Ambos", options=["Hombre", "Mujer"]),
                ],
                className="filtro corto",
            ),
        ],
    )


def pestana_panorama():
    return html.Div(
        className="rejilla",
        children=[
            html.Div(id="kpis", className="kpis ancho-completo"),
            tarjeta(
                "Tasa por tipo de accidente",
                grafica("g-tipo"),
                "Proporción de accidentes en que el conductor resultó afectado. Barras: IC 95 % "
                "(Wilson). Los tipos con menos de 200 accidentes aparecen en gris.",
                tabla_id="t-tipo",
                clase="ancho-completo",
            ),
            tarjeta(
                "Mapa por entidad",
                grafica("g-mapa"),
                "Haz clic en una entidad para filtrar todo el dashboard (otro clic la quita). "
                "El mapa siempre muestra las 32 entidades.",
                clase="dos-tercios",
                extra=dcc.RadioItems(
                    id="f-metrica-mapa",
                    className="segmentado chico",
                    inline=True,
                    options=[
                        {"label": "Tasa", "value": "tasa"},
                        {"label": "% cinturón «Se ignora»", "value": "pct_ignora"},
                    ],
                    value="tasa",
                ),
            ),
            tarjeta(
                "Ranking de entidades",
                grafica("g-ranking"),
                "Con IC 95 %; las entidades pequeñas tienen intervalos más amplios.",
                tabla_id="t-entidad",
                clase="un-tercio",
            ),
        ],
    )


def pestana_factores():
    return html.Div(
        className="rejilla",
        children=[
            html.Div(
                className="aviso ancho-completo",
                children=[
                    html.Strong("Crudo vs ajustado. "),
                    (
                        "Las tasas crudas mezclan factores: los accidentes con alcohol también ocurren más "
                        "de noche y son más a menudo volcaduras. El modelo (regresión logística, 2023) "
                        "estima el efecto de cada factor manteniendo fijos los demás y la entidad. Si el "
                        "cuadro ajustado queda mucho más cerca de 1 que el círculo crudo, buena parte del "
                        "efecto crudo se debía a otros factores."
                    ),
                ],
            ),
            tarjeta(
                "¿Qué pesa por sí solo?",
                grafica("g-clave"),
                "Los niveles con efecto ajustado más claro (IC 95 % sin cruzar 1) frente a su "
                "categoría de referencia. Sin «Se ignora» ni «Sin dato», que describen el registro.",
                tabla_id="t-clave",
                clase="un-medio",
            ),
            tarjeta(
                "Crudo vs ajustado por factor",
                grafica("g-crudo-ajustado"),
                html.Span(id="sub-crudo-ajustado"),
                tabla_id="t-crudo-ajustado",
                clase="un-medio",
                extra=dcc.Dropdown(id="f-variable-or", clearable=False, className="selector-chico"),
            ),
            tarjeta(
                "Aliento alcohólico",
                grafica("g-aliento"),
                "Conductor presunto responsable. «Se ignora» es en parte consecuencia del "
                "desenlace: a los conductores muertos no se les hace la prueba.",
                tabla_id="t-aliento",
                clase="un-tercio",
            ),
            tarjeta(
                "Edad del conductor",
                grafica("g-edad"),
                "Por grupo de edad y sexo del conductor presunto responsable (no necesariamente "
                "el lesionado).",
                tabla_id="t-edad",
                clase="dos-tercios",
            ),
            tarjeta(
                "Uso de cinturón",
                grafica("g-cinturon"),
                "",
                tabla_id="t-cinturon",
                clase="un-tercio",
                extra=dcc.RadioItems(
                    id="f-alcance-cinturon",
                    className="segmentado chico",
                    inline=True,
                    options=[
                        {"label": "Todas", "value": "todas"},
                        {"label": "Buen registro", "value": "buen"},
                    ],
                    value="todas",
                ),
            ),
            tarjeta(
                "Aliento × cinturón",
                grafica("g-aliento-cinturon"),
                "Tasa por combinación; celdas con menos de 30 accidentes en blanco.",
                clase="un-tercio",
            ),
            tarjeta(
                "Número de vehículos",
                grafica("g-nveh"),
                "Vehículos involucrados (sin motos ni bicicletas).",
                tabla_id="t-nveh",
                clase="un-tercio",
            ),
            tarjeta(
                "Hora del día × día de la semana",
                grafica("g-hora-dia"),
                "Tasa por hora del accidente; celdas con menos de 30 accidentes en blanco.",
                clase="dos-tercios",
            ),
            tarjeta(
                "Tipo de vehículo involucrado",
                grafica("g-vehiculo"),
                "Accidentes en los que participa al menos un vehículo de ese tipo (no excluyentes).",
                tabla_id="t-vehiculo",
                clase="un-tercio",
            ),
        ],
    )


def pestana_cinturon():
    return html.Div(
        className="rejilla",
        children=[
            html.Div(
                className="aviso ancho-completo",
                children=[
                    html.Strong("Por qué el efecto del cinturón es difícil de medir. "),
                    (
                        "En la mayoría de los registros el uso del cinturón es «Se ignora». El faltante depende "
                        "de la entidad y del desenlace: a los conductores lesionados o muertos se les registra "
                        "más a menudo. No se imputa; se compara dentro de cada entidad y se acota."
                    ),
                ],
            ),
            tarjeta(
                "«Se ignora» por entidad",
                grafica("g-ignora-entidad"),
                "Porcentaje de accidentes sin registro del cinturón.",
                tabla_id="t-ignora-entidad",
                clase="un-medio filas-3",
            ),
            tarjeta(
                "«Se ignora» según el desenlace",
                grafica("g-ignora-desenlace"),
                "Si el faltante fuera aleatorio, las tres barras serían iguales.",
                tabla_id="t-ignora-desenlace",
                clase="un-medio",
            ),
            tarjeta(
                "Razón de momios del año seleccionado: No vs Sí",
                grafica("g-or-anio"),
                "Calculada en vivo con los registros Sí/No y los filtros activos. Los estados con "
                "buen registro se muestran por separado: no coinciden entre sí.",
                tabla_id="t-or-anio",
                clase="un-medio",
            ),
            tarjeta(
                "Sensibilidad del modelo publicado (2023)",
                grafica("g-sensibilidad"),
                "Crudo, dentro de entidad (Mantel-Haenszel), modelo B ajustado y las cotas al "
                "asignar todos los «Se ignora» a Sí o a No. Si las cotas cruzan 1, el signo depende "
                "del supuesto de selección por desenlace.",
                tabla_id="t-sensibilidad",
                clase="un-medio",
            ),
        ],
    )


def pestana_tendencias():
    primero, ultimo = (ANIOS[0], ANIOS[-1]) if ANIOS else ("", "")
    return html.Div(
        className="rejilla",
        children=[
            tarjeta(
                f"Tasa por año, {primero}–{ultimo}",
                grafica("g-tend-total"),
                "Con las entidades seleccionadas, comparadas con el total nacional. La línea "
                "vertical marca el año seleccionado.",
                tabla_id="t-tend-total",
                clase="dos-tercios",
            ),
            tarjeta(
                "Cinturón «Se ignora» por año",
                grafica("g-tend-ignora"),
                "Un cambio en el registro también cambia las tasas por cinturón.",
                clase="un-tercio",
            ),
            tarjeta(
                "Por tipo de accidente",
                grafica("g-tend-tipo"),
                "Elige hasta tres tipos.",
                clase="un-medio",
                extra=dcc.Dropdown(
                    id="f-tipos",
                    multi=True,
                    className="selector-chico",
                    value=["Colisión con vehículo automotor", "Volcadura", "Salida del camino"],
                ),
            ),
            tarjeta("Por uso de cinturón", grafica("g-tend-cinturon"), clase="un-medio"),
            tarjeta("Por aliento alcohólico", grafica("g-tend-aliento"), clase="un-medio"),
            tarjeta(
                "Por grupo de edad",
                grafica("g-tend-edad"),
                "Jóvenes (18-24), adultos (35-44) y mayores (65+).",
                clase="un-medio",
            ),
        ],
    )


def _campo(etiqueta: str, control, clase: str = ""):
    return html.Div([html.Label(etiqueta), control], className=f"campo {clase}".strip())


def _opciones(valores) -> list[dict]:
    return [{"label": v, "value": v} for v in valores]


def pestana_simulador():
    d = sim.DEFECTO
    formulario = html.Div(
        className="formulario",
        children=[
            _campo(
                "Tipo de accidente",
                dcc.Dropdown(
                    id="s-tipo", options=_opciones(sim.TIPOS), value=d["TIPACCID"], clearable=False
                ),
            ),
            _campo(
                "Zona",
                dcc.Dropdown(
                    id="s-zona", options=_opciones(sim.ZONAS), value=d["zona"], clearable=False
                ),
            ),
            _campo(
                "Entidad",
                dcc.Dropdown(
                    id="s-entidad",
                    value=d["ID_ENTIDAD"],
                    clearable=False,
                    options=[{"label": v, "value": k} for k, v in ENTIDADES.items()],
                ),
            ),
            _campo(
                "Hora del accidente",
                dcc.Slider(
                    id="s-hora",
                    min=0,
                    max=23,
                    step=1,
                    value=d["ID_HORA"],
                    marks={h: f"{h} h" for h in (0, 6, 12, 18, 23)},
                    tooltip={"placement": "bottom", "always_visible": False},
                ),
            ),
            html.Div(
                className="campos-par",
                children=[
                    _campo(
                        "Día",
                        dcc.Dropdown(
                            id="s-dia",
                            options=_opciones(sim.DIAS),
                            value=d["DIASEMANA"],
                            clearable=False,
                        ),
                    ),
                    _campo(
                        "Mes",
                        dcc.Dropdown(
                            id="s-mes",
                            value=d["MES"],
                            clearable=False,
                            options=[
                                {"label": m, "value": i + 1}
                                for i, m in enumerate(
                                    [
                                        "Ene",
                                        "Feb",
                                        "Mar",
                                        "Abr",
                                        "May",
                                        "Jun",
                                        "Jul",
                                        "Ago",
                                        "Sep",
                                        "Oct",
                                        "Nov",
                                        "Dic",
                                    ]
                                )
                            ],
                        ),
                    ),
                ],
            ),
            _campo(
                "Edad del conductor",
                dcc.Slider(
                    id="s-edad",
                    min=16,
                    max=90,
                    step=1,
                    value=d["ID_EDAD"],
                    marks={a: str(a) for a in (16, 25, 40, 55, 70, 90)},
                    tooltip={"placement": "bottom", "always_visible": False},
                ),
            ),
            html.Div(
                className="campos-par",
                children=[
                    _campo(
                        "Sexo",
                        dcc.RadioItems(
                            id="s-sexo",
                            className="segmentado chico",
                            inline=True,
                            options=_opciones(["Hombre", "Mujer"]),
                            value=d["SEXO"],
                        ),
                    ),
                    _campo(
                        "Alcohol (prueba de aliento)",
                        dcc.RadioItems(
                            id="s-aliento",
                            className="segmentado chico",
                            inline=True,
                            options=_opciones(["No", "Sí", "Se ignora"]),
                            value=d["ALIENTO"],
                        ),
                    ),
                ],
            ),
            _campo(
                "Cinturón",
                dcc.RadioItems(
                    id="s-cinturon",
                    className="segmentado chico",
                    inline=True,
                    options=_opciones(["Sí", "No", "Se ignora"]),
                    value=d["CINTURON"],
                ),
            ),
            html.Div(
                className="campos-par",
                children=[
                    _campo(
                        "Vehículo del conductor",
                        dcc.Dropdown(
                            id="s-vehiculo",
                            options=_opciones(sim.VEHICULOS),
                            value=d["vehiculo"],
                            clearable=False,
                        ),
                    ),
                    _campo(
                        "Otro vehículo",
                        dcc.Dropdown(
                            id="s-otro",
                            options=_opciones([sim.NINGUNO, *sim.VEHICULOS]),
                            value=d["otro"],
                            clearable=False,
                        ),
                    ),
                ],
            ),
            html.Details(
                className="mas-opciones",
                children=[
                    html.Summary("Más opciones"),
                    html.Div(
                        className="campos-par",
                        children=[
                            _campo(
                                "Causa",
                                dcc.Dropdown(
                                    id="s-causa",
                                    clearable=False,
                                    value=d["CAUSAACCI"],
                                    options=_opciones(
                                        [
                                            "Conductor",
                                            "Peatón o pasajero",
                                            "Falla del vehículo",
                                            "Mala condición del camino",
                                            "Otra",
                                        ]
                                    ),
                                ),
                            ),
                            _campo(
                                "Superficie",
                                dcc.Dropdown(
                                    id="s-superficie",
                                    clearable=False,
                                    value=d["CAPAROD"],
                                    options=_opciones(["Pavimentada", "No pavimentada"]),
                                ),
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )
    return html.Div(
        className="rejilla",
        children=[
            html.Div(
                className="aviso ancho-completo",
                children=[
                    html.Strong("Simulador de riesgo. "),
                    (
                        "Describe un accidente: cada cambio se envía a la API del proyecto "
                        "(POST /predict/lote), cuyos modelos estiman la probabilidad de que el "
                        "conductor resulte lesionado o muerto (lesión: gradient boosting; "
                        "muerte: regresión logística; ambos entrenados con 2023). Es una asociación, no "
                        "una causa: muestra qué tan frecuente fue ese desenlace en accidentes parecidos."
                    ),
                ],
            ),
            html.Section(
                className="tarjeta un-tercio",
                children=[
                    html.Div(html.H3("El accidente"), className="tarjeta-cabeza"),
                    formulario,
                ],
            ),
            html.Div(
                className="dos-tercios columna",
                children=[
                    html.Div(id="s-resultado", className="kpis"),
                    html.P(id="s-fuente", className="fuente-inferencia"),
                    tarjeta(
                        "¿Y si cambia una sola cosa?",
                        grafica("g-variantes"),
                        "Mismo accidente, cambiando un factor a la vez. La línea punteada es el "
                        "promedio nacional de 2023.",
                        extra=dcc.RadioItems(
                            id="s-desenlace",
                            className="segmentado chico",
                            inline=True,
                            options=[
                                {"label": "Lesión o muerte", "value": "lesion_conductor"},
                                {"label": "Muerte", "value": "muerte_conductor"},
                            ],
                            value="lesion_conductor",
                        ),
                    ),
                    html.P(
                        "Los modelos de lesión y de muerte son independientes: en escenarios extremos "
                        "P(muerte) puede acercarse a P(lesión). El efecto del cinturón varía mucho "
                        "entre entidades porque su registro también varía.",
                        className="subtitulo nota",
                    ),
                ],
            ),
            html.Div(
                className="seccion ancho-completo",
                children=[
                    html.H2("Qué tan bien predice el modelo"),
                    html.P(
                        "Versión publicada, entrenada y evaluada con 2023 (20 % de prueba "
                        "estratificado); no cambia con el año seleccionado. El PR-AUC se compara con "
                        "la tasa base: un modelo al azar obtendría ese valor.",
                        className="subtitulo",
                    ),
                ],
            ),
            html.Div(id="kpis-modelo", className="kpis ancho-completo"),
            tarjeta(
                "Importancia por permutación (gradient boosting)",
                grafica("g-importancia"),
                "Cuánto empeora el PR-AUC al desordenar cada variable.",
                clase="ancho-completo",
            ),
        ],
    )


def layout():
    if not ANIOS:
        return html.Main(
            className="pagina",
            children=[
                html.H1("Sin datos"),
                html.P("Construye los datos con: uv run python -m cinturon.tablero.datos"),
            ],
        )
    return html.Div(
        id="raiz",
        className="raiz",
        children=[
            html.Main(
                className="pagina",
                children=[
                    html.Header(
                        className="cabecera",
                        children=[
                            html.Div(
                                [
                                    html.H1("¿Qué hace que el conductor se lesione o muera?"),
                                    html.P(
                                        "Accidentes de tránsito en zonas urbanas y suburbanas de México sin "
                                        "motocicletas ni bicicletas · INEGI ATUS",
                                        className="subtitulo",
                                    ),
                                ]
                            ),
                            html.P(id="resumen-filtro", className="resumen"),
                        ],
                    ),
                    filtros(),
                    dcc.Tabs(
                        id="pestanas",
                        value="panorama",
                        className="pestanas",
                        parent_className="pestanas-padre",
                        children=[
                            dcc.Tab(
                                label="Panorama", value="panorama", children=pestana_panorama()
                            ),
                            dcc.Tab(
                                label="Factores", value="factores", children=pestana_factores()
                            ),
                            dcc.Tab(
                                label="Cinturón y datos faltantes",
                                value="cinturon",
                                children=pestana_cinturon(),
                            ),
                            dcc.Tab(
                                label="Tendencias",
                                value="tendencias",
                                children=pestana_tendencias(),
                            ),
                            dcc.Tab(
                                label="Simulador", value="simulador", children=pestana_simulador()
                            ),
                        ],
                    ),
                    html.Footer(
                        className="pie",
                        children=[
                            (
                                "Fuente: INEGI, Accidentes de Tránsito Terrestre en Zonas Urbanas y Suburbanas "
                                "(datos abiertos). Tasas crudas con IC 95 % de Wilson. Mapa: Natural Earth "
                                "(dominio público). «Conductor» = presunto responsable para cinturón, aliento, "
                                "sexo y edad."
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )


app = Dash(
    __name__,
    title="Lesiones de conductores · ATUS",
    update_title=None,
    suppress_callback_exceptions=True,
)
app.layout = layout
server = app.server

FILTROS = [
    Input("f-anio", "value"),
    Input("f-y", "value"),
    Input("f-entidad", "value"),
    Input("f-zona", "value"),
    Input("f-sexo", "value"),
]


def _datos(anio, entidades, zona, sexo):
    return ag.filtrar(ag.cargar_anio(int(anio)), entidades, zona, sexo)


# --- Panorama --------------------------------------------------------------------------------
@app.callback(
    Output("kpis", "children"),
    Output("resumen-filtro", "children"),
    Output("g-tipo", "figure"),
    Output("t-tipo", "children"),
    *FILTROS,
)
def cb_panorama(anio, y, entidades, zona, sexo):
    t = gr.TEMA
    df = _datos(anio, entidades, zona, sexo)
    k = ag.kpis(df)
    lugar = ", ".join(ENTIDADES[e] for e in entidades) if entidades else "Todo el país"
    partes = [str(anio), lugar] + [x for x in (zona, sexo) if x]
    resumen = f"{' · '.join(partes)} · {k['n']:,} accidentes"

    def ic(d):
        if not d["n"]:
            return ""
        f = ".1%" if d["tasa"] >= 0.01 else ".2%"
        return f"IC 95 %: {d['li']:{f}}–{d['ls']:{f}} · {d['eventos']:,} conductores"

    def pct(d):
        if not d["n"]:
            return "—"
        return f"{d['tasa']:.1%}" if d["tasa"] >= 0.01 else f"{d['tasa']:.2%}"

    tarjetas = [
        kpi("Accidentes analizados", f"{k['n']:,}", "sin motocicletas ni bicicletas"),
        kpi("Conductor lesionado o muerto", pct(k["lesion"]), ic(k["lesion"])),
        kpi("Conductor muerto", pct(k["muerte"]), ic(k["muerte"])),
        kpi(
            "Cinturón registrado (Sí/No)",
            f"{k['pct_cinturon_registrado']:.0%}" if k["n"] else "—",
            f"{k['n_cinturon_registrado']:,} accidentes; el resto «Se ignora»",
        ),
    ]
    g = ag.tasas(df, "TIPACCID", y)
    prom = ag.tasa_global(df, y)["tasa"]
    return (
        tarjetas,
        resumen,
        gr.barras_h(g, "TIPACCID", t, y, prom),
        tabla(g, {"TIPACCID": "Tipo"} | COLS_TASA),
    )


@app.callback(
    Output("g-mapa", "figure"),
    Output("g-ranking", "figure"),
    Output("t-entidad", "children"),
    *FILTROS,
    Input("f-metrica-mapa", "value"),
)
def cb_mapa(anio, y, entidades, zona, sexo, metrica):
    t = gr.TEMA
    df = _datos(anio, None, zona, sexo)  # el mapa muestra siempre las 32 entidades
    ent = ag.por_entidad(df, y)
    prom = ag.tasa_global(df, y)["tasa"]
    sel = entidades or []
    return (
        gr.mapa(ent, t, y, metrica, sel),
        gr.ranking(ent, t, y, sel, prom),
        tabla(
            ent.sort_values("tasa", ascending=False),
            {"entidad": "Entidad"} | COLS_TASA | {"pct_ignora": "Cinturón «Se ignora»"},
            pct=("tasa", "li", "ls", "pct_ignora"),
        ),
    )


@app.callback(
    Output("f-entidad", "value"),
    Input("g-mapa", "clickData"),
    State("f-entidad", "value"),
    prevent_initial_call=True,
)
def cb_clic_mapa(click, actuales):
    if not click or not click.get("points"):
        return no_update
    clave = click["points"][0].get("location")
    if clave not in ENTIDADES:
        return no_update
    actuales = list(actuales or [])
    return [e for e in actuales if e != clave] if clave in actuales else actuales + [clave]


# --- Factores --------------------------------------------------------------------------------
@app.callback(
    Output("g-aliento", "figure"),
    Output("t-aliento", "children"),
    Output("g-edad", "figure"),
    Output("t-edad", "children"),
    Output("g-cinturon", "figure"),
    Output("t-cinturon", "children"),
    Output("g-aliento-cinturon", "figure"),
    Output("g-nveh", "figure"),
    Output("t-nveh", "children"),
    Output("g-hora-dia", "figure"),
    Output("g-vehiculo", "figure"),
    Output("t-vehiculo", "children"),
    *FILTROS,
    Input("f-alcance-cinturon", "value"),
)
def cb_factores(anio, y, entidades, zona, sexo, alcance):
    t = gr.TEMA
    df = _datos(anio, entidades, zona, sexo)
    prom = ag.tasa_global(df, y)["tasa"]

    g_al = ag.tasas(df, "ALIENTO", y)
    f_al = gr.columnas_categoria(g_al, "ALIENTO", t, prom, gr.colores_categoria(t, "ALIENTO"), y)

    g_ed = ag.tasas(df[df["grupo_edad"] != "Sin dato"], ["grupo_edad", "SEXO"], y, orden=False)
    orden_edad = {v: i for i, v in enumerate(ag.ORDEN["grupo_edad"])}
    g_ed = g_ed.sort_values(
        ["SEXO", "grupo_edad"], key=lambda s: s.map(orden_edad) if s.name == "grupo_edad" else s
    )
    f_ed = gr.lineas_ic(
        g_ed,
        "grupo_edad",
        t,
        y,
        serie="SEXO",
        colores=gr.colores_categoria(t, "SEXO"),
        promedio=prom,
    )

    dc = df[df["ID_ENTIDAD"].isin(ESTADOS_BUEN_REGISTRO)] if alcance == "buen" else df
    g_ci = ag.tasas(dc, "CINTURON", y)
    if ag.cinturon_registrado_suficiente(dc):
        f_ci = gr.columnas_categoria(
            g_ci,
            "CINTURON",
            t,
            ag.tasa_global(dc, y)["tasa"],
            gr.colores_categoria(t, "CINTURON"),
            y,
        )
    else:
        f_ci = gr.vacia(t, f"Sin registros suficientes de cinturón en {anio}")

    g_ac = ag.tasas(df, ["ALIENTO", "CINTURON"], y, orden=False)
    f_ac = gr.calor(
        g_ac, "ALIENTO", "CINTURON", t, y, ag.ORDEN["ALIENTO"], ag.ORDEN["CINTURON"], alto=280
    )
    f_ac.update_xaxes(title={"text": "Cinturón"})
    f_ac.update_yaxes(title={"text": "Aliento alcohólico"})

    g_nv = ag.tasas(df, "n_vehiculos_cat", y)
    f_nv = gr.columnas_categoria(g_nv, "n_vehiculos_cat", t, prom, None, y)

    dh = df.dropna(subset=["ID_HORA"]).assign(hora=lambda d: d["ID_HORA"].astype(int))
    dh = dh[dh["dia"].isin(ag.ORDEN["dia"])]
    g_hd = ag.tasas(dh, ["dia", "hora"], y, orden=False)
    f_hd = gr.calor(
        g_hd, "dia", "hora", t, y, ag.ORDEN["dia"], [str(h) for h in range(24)], alto=380
    )
    f_hd.update_xaxes(title={"text": "Hora del accidente"})

    g_ve = ag.tasas_vehiculo(df, y)
    f_ve = gr.barras_h(g_ve, "vehiculo", t, y, prom)

    return (
        f_al,
        tabla(g_al, {"ALIENTO": "Aliento"} | COLS_TASA),
        f_ed,
        tabla(g_ed, {"grupo_edad": "Edad", "SEXO": "Sexo"} | COLS_TASA),
        f_ci,
        tabla(g_ci, {"CINTURON": "Cinturón"} | COLS_TASA),
        f_ac,
        f_nv,
        tabla(g_nv, {"n_vehiculos_cat": "Vehículos"} | COLS_TASA),
        f_hd,
        f_ve,
        tabla(g_ve, {"vehiculo": "Vehículo"} | COLS_TASA),
    )


# --- Cinturón --------------------------------------------------------------------------------
@app.callback(
    Output("g-ignora-entidad", "figure"),
    Output("t-ignora-entidad", "children"),
    Output("g-ignora-desenlace", "figure"),
    Output("t-ignora-desenlace", "children"),
    Output("g-or-anio", "figure"),
    Output("t-or-anio", "children"),
    Output("g-sensibilidad", "figure"),
    Output("t-sensibilidad", "children"),
    *FILTROS,
)
def cb_cinturon(anio, y, entidades, zona, sexo):
    t = gr.TEMA
    df_todas = _datos(anio, None, zona, sexo)
    df = _datos(anio, entidades, zona, sexo)

    ign = (
        df_todas.assign(eventos=df_todas["CINTURON"] == "Se ignora")
        .groupby("ID_ENTIDAD", observed=True)["eventos"]
        .agg(n="size", eventos="sum")
        .reset_index()
    )
    ign["ID_ENTIDAD"] = ign["ID_ENTIDAD"].astype(str)
    ign["entidad"] = ign["ID_ENTIDAD"].map(ENTIDADES)
    ign = ag._con_ic(ign)
    f_ie = gr.barras_h(
        ign.assign(pocos=False),
        "entidad",
        t,
        "lesion_conductor",
        float(ign["eventos"].sum() / max(ign["n"].sum(), 1)),
    )
    f_ie.update_traces(
        hovertemplate=(
            "<b>%{y}</b><br>«Se ignora»: %{customdata[0]:.1%}<br>"
            "%{customdata[3]:,} de %{customdata[4]:,} accidentes<extra></extra>"
        )
    )
    f_ie.update_layout(height=1040)
    f_ie.data[0].marker.color = [
        t["tinta"] if k in (entidades or []) else t["neutro"]
        for k in ign.sort_values("tasa")["ID_ENTIDAD"]
    ]

    g_des = ag.ignora_por_desenlace(df)
    f_des = gr.columnas_categoria(g_des, "desenlace", t, float("nan"), None, "lesion_conductor")
    f_des.data[0].marker.color = [t["neutro"]] * len(g_des)
    f_des.update_traces(
        hovertemplate=(
            "<b>%{x}</b><br>«Se ignora»: %{customdata[0]:.1%} "
            "(%{customdata[1]:.1%}–%{customdata[2]:.1%})<br>n = %{customdata[4]:,}<extra></extra>"
        )
    )
    f_des.update_yaxes(tickformat=".0%", range=[0, 1])

    ors = ag.or_cinturon(df, y)
    if ors.empty or not ag.cinturon_registrado_suficiente(df):
        f_or = gr.vacia(t, "Sin registros suficientes de cinturón con estos filtros")
    else:
        colores = [t["serie"][1] if g == "Nacional" else t["neutro"] for g in ors["grupo"]]
        f_or = gr.forest(ors, "estimacion", t, colores)
    t_or = tabla(
        ors,
        {
            "estimacion": "Estimación",
            "or": "OR",
            "li": "IC inf.",
            "ls": "IC sup.",
            "n": "Accidentes",
            "eventos": "Eventos",
        },
        pct=(),
    )

    rep = ag.cargar_reportes()
    sens = rep.get("sensibilidad_cinturon")
    if sens is None:
        f_s, t_s = gr.vacia(t, "Sin reportes del modelo publicado"), html.P("—")
    else:
        s = sens[sens["objetivo"] == y][["estimacion", "or", "li", "ls"]].copy()
        ors_m = rep.get("odds_ratios")
        if ors_m is not None:
            b = ors_m[
                (ors_m["objetivo"] == y)
                & (ors_m["termino"] == "CINTURON[No]")
                & ors_m["modelo"].isin(["B", "B buen registro"])
            ]
            b = b.assign(
                estimacion=b["modelo"].map(
                    {
                        "B": "Modelo B ajustado",
                        "B buen registro": "Modelo B, estados con buen registro",
                    }
                )
            )
            s = pd.concat([s, b[["estimacion", "or", "li", "ls"]]], ignore_index=True)
        cotas = s["estimacion"].str.startswith("Cota")
        colores = [t["neutro"] if c else t["serie"][1] for c in cotas]
        f_s = gr.forest(s, "estimacion", t, colores)
        t_s = tabla(
            s, {"estimacion": "Estimación", "or": "OR", "li": "IC inf.", "ls": "IC sup."}, pct=()
        )

    return (
        f_ie,
        tabla(
            ign.sort_values("tasa", ascending=False),
            {"entidad": "Entidad", "n": "Accidentes", "tasa": "% Se ignora"},
        ),
        f_des,
        tabla(g_des, {"desenlace": "Desenlace", "n": "Accidentes", "tasa": "% Se ignora"}),
        f_or,
        t_or,
        f_s,
        t_s,
    )


# --- Tendencias ------------------------------------------------------------------------------
@app.callback(Output("f-tipos", "options"), Input("f-anio", "value"))
def cb_opciones_tipos(_):
    cubo = ag.cargar_tendencias()
    return sorted(cubo["TIPACCID"].astype(str).unique())


@app.callback(Output("f-tipos", "value"), Input("f-tipos", "value"), prevent_initial_call=True)
def cb_limite_tipos(valor):
    if valor and len(valor) > 3:
        return valor[-3:]
    return no_update


@app.callback(
    Output("g-tend-total", "figure"),
    Output("t-tend-total", "children"),
    Output("g-tend-ignora", "figure"),
    Output("g-tend-tipo", "figure"),
    Output("g-tend-cinturon", "figure"),
    Output("g-tend-aliento", "figure"),
    Output("g-tend-edad", "figure"),
    *FILTROS,
    Input("f-tipos", "value"),
)
def cb_tendencias(anio, y, entidades, zona, sexo, tipos):
    t = gr.TEMA
    cubo = ag.cargar_tendencias()
    nac = ag.tendencia(cubo, y, zona=zona, sexo=sexo).assign(serie="Nacional")
    kw = {"x_categorica": False, "marca_x": anio}
    if entidades:
        nombre = ", ".join(ENTIDADES[e] for e in entidades)
        nombre = nombre if len(nombre) < 40 else f"{len(entidades)} entidades"
        sel = ag.tendencia(cubo, y, entidades=entidades, zona=zona, sexo=sexo).assign(serie=nombre)
        g_tot = pd.concat([sel, nac], ignore_index=True)
        colores = {nombre: gr.color_principal(t, y), "Nacional": t["neutro"]}
        f_tot = gr.lineas_ic(g_tot, "anio", t, y, serie="serie", colores=colores, **kw)
    else:
        g_tot = nac
        f_tot = gr.lineas_ic(nac, "anio", t, y, **kw)

    filtros_kw = {"entidades": entidades, "zona": zona, "sexo": sexo}
    g_ign = ag.tendencia_ignora(cubo, **filtros_kw)
    f_ign = gr.lineas_ic(g_ign, "anio", t, y, colores=None, **kw)
    f_ign.data[1].line.color = t["neutro"]
    f_ign.data[1].marker.color = t["neutro"]
    f_ign.data[0].fillcolor = "rgba(128,128,128,0.12)"
    f_ign.update_yaxes(tickformat=".0%", range=[0, 1])

    g_tip = ag.tendencia(cubo, y, "TIPACCID", **filtros_kw)
    g_tip = g_tip[g_tip["TIPACCID"].isin(tipos or [])]
    f_tip = (
        gr.lineas_ic(g_tip, "anio", t, y, serie="TIPACCID", **kw)
        if len(g_tip)
        else gr.vacia(t, "Elige al menos un tipo de accidente")
    )

    g_ci = ag.tendencia(cubo, y, "CINTURON", **filtros_kw)
    f_ci = gr.lineas_ic(
        g_ci, "anio", t, y, serie="CINTURON", colores=gr.colores_categoria(t, "CINTURON"), **kw
    )
    g_al = ag.tendencia(cubo, y, "ALIENTO", **filtros_kw)
    f_al = gr.lineas_ic(
        g_al, "anio", t, y, serie="ALIENTO", colores=gr.colores_categoria(t, "ALIENTO"), **kw
    )
    g_ed = ag.tendencia(cubo, y, "grupo_edad", **filtros_kw)
    g_ed = g_ed[g_ed["grupo_edad"].isin(["18-24", "35-44", "65+"])]
    f_ed = gr.lineas_ic(g_ed, "anio", t, y, serie="grupo_edad", **kw)

    return (
        f_tot,
        tabla(g_tot, {"serie": "Serie", "anio": "Año"} | COLS_TASA),
        f_ign,
        f_tip,
        f_ci,
        f_al,
        f_ed,
    )


# --- Modelo ----------------------------------------------------------------------------------
@app.callback(
    Output("f-variable-or", "options"),
    Output("f-variable-or", "value"),
    Input("f-y", "value"),
    State("f-variable-or", "value"),
)
def cb_variables_or(y, actual):
    ors = ag.cargar_reportes().get("odds_ratios")
    if ors is None:
        return [], None
    vs = ors[(ors["objetivo"] == y) & (ors["modelo"] == "A")]["variable"].unique()
    vs = [v for v in vs if v not in ag.NO_COMPARABLES]
    opciones = [
        {"label": NOMBRES_VARIABLES.get(v, v), "value": v} for v in vs if v in set(ors["variable"])
    ]
    valores = [o["value"] for o in opciones]
    if actual in valores:
        return opciones, actual
    defecto = "ALIENTO"
    return opciones, defecto if defecto in valores else (valores[0] if valores else None)


@app.callback(
    Output("kpis-modelo", "children"),
    Output("g-importancia", "figure"),
    Input("f-y", "value"),
)
def cb_modelo(y):
    t = gr.TEMA
    rep = ag.cargar_reportes()
    if not rep:
        v = gr.vacia(t, "Sin reportes del modelo publicado")
        return [], v
    met = rep.get("metricas", {})
    claves = {f"A_{y}_logistica": "Regresión logística", f"A_{y}_hgb": "Gradient boosting"}
    tiles = []
    for clave, nombre in claves.items():
        m = met.get(clave)
        if m:
            tiles.append(
                kpi(
                    f"{nombre}: PR-AUC",
                    f"{m['pr_auc']:.3f}",
                    f"tasa base {m['tasa_base']:.2%} · ROC-AUC {m['roc_auc']:.2f} · "
                    f"Brier {m['brier']:.4f}",
                )
            )

    imp = rep.get("importancia_permutacion")
    f_imp = gr.importancia(
        imp[imp["objetivo"] == y].assign(
            variable=lambda d: d["variable"].map(lambda v: NOMBRES_VARIABLES.get(v, v))
        )
        if imp is not None
        else pd.DataFrame(),
        t,
        y,
    )
    return tiles, f_imp


# --- Crudo vs ajustado ------------------------------------------------------------------------
@app.callback(
    Output("g-clave", "figure"),
    Output("t-clave", "children"),
    Output("g-crudo-ajustado", "figure"),
    Output("t-crudo-ajustado", "children"),
    Output("sub-crudo-ajustado", "children"),
    Input("f-y", "value"),
    Input("f-variable-or", "value"),
)
def cb_ajustado(y, variable):
    t = gr.TEMA
    ors = ag.cargar_reportes().get("odds_ratios")
    if ors is None:
        v = gr.vacia(t, "Sin reportes del modelo publicado")
        return v, None, v, None, ""
    df = ag.cargar_anio(ag.ANIO_MODELO)
    cols = {
        "nivel": "Nivel",
        "or_crudo": "OR crudo",
        "or_aj": "OR ajustado",
        "li_aj": "IC inf.",
        "ls_aj": "IC sup.",
        "n": "Accidentes",
    }

    clave = ag.factores_clave(df, ors, y)
    if clave.empty:
        f_clave = gr.vacia(t, "Sin factores con efecto claro")
    else:
        clave = clave.assign(
            etiqueta=[
                f"{NOMBRES_VARIABLES.get(v, v)}: {n}"
                if not v.startswith("hay_")
                else NOMBRES_VARIABLES.get(v, v)
                for v, n in zip(clave["variable"], clave["nivel"])
            ]
        )
        f_clave = gr.forest_pareado(clave, "etiqueta", t)

    cva = ag.crudo_vs_ajustado(df, ors, variable, y) if variable else pd.DataFrame()
    if cva.empty:
        return (
            f_clave,
            tabla(clave, {"etiqueta": "Factor"} | cols, pct=()),
            gr.vacia(t, "Elige una variable"),
            None,
            "",
        )
    cva = cva.sort_values("or_aj")
    if variable.startswith("hay_"):
        cva = cva.assign(nivel=NOMBRES_VARIABLES.get(variable, variable))
        sub = "Accidentes en que participa ese vehículo frente a los que no."
    else:
        sub = (
            f"Cada nivel frente a la referencia «{cva['referencia'].iloc[0]}» (OR = 1). "
            "Crudo calculado con los accidentes de 2023, el año del modelo."
        )
    return (
        f_clave,
        tabla(clave, {"etiqueta": "Factor"} | cols, pct=()),
        gr.forest_pareado(cva, "nivel", t),
        tabla(cva, cols, pct=()),
        sub,
    )


# --- Simulador -------------------------------------------------------------------------------
ENTRADAS_SIM = {
    "TIPACCID": "s-tipo",
    "zona": "s-zona",
    "ID_ENTIDAD": "s-entidad",
    "ID_HORA": "s-hora",
    "DIASEMANA": "s-dia",
    "MES": "s-mes",
    "ID_EDAD": "s-edad",
    "SEXO": "s-sexo",
    "ALIENTO": "s-aliento",
    "CINTURON": "s-cinturon",
    "vehiculo": "s-vehiculo",
    "otro": "s-otro",
    "CAUSAACCI": "s-causa",
    "CAPAROD": "s-superficie",
}


@app.callback(
    Output("s-resultado", "children"),
    Output("g-variantes", "figure"),
    Output("s-fuente", "children"),
    Input("s-desenlace", "value"),
    *[Input(i, "value") for i in ENTRADAS_SIM.values()],
)
def cb_simulador(desenlace, *valores):
    t = gr.TEMA
    if not sim.disponible():
        return (
            [kpi("Simulador", "—", "No hay modelos publicados")],
            gr.vacia(t, "Sin modelos"),
            "",
        )
    form = dict(zip(ENTRADAS_SIM, valores))
    try:
        var = sim.variantes(form)
    except ValueError as e:
        return (
            [kpi("Escenario no válido", "—", str(e)[:120])],
            gr.vacia(t, "Escenario no válido"),
            "",
        )
    base = sim.tasas_base()
    esc = var.iloc[0]

    def tile(etiqueta, p, y):
        b = base[y]
        veces = p / b if b and np.isfinite(b) else np.nan
        detalle = (
            f"{veces:.1f}× el promedio nacional ({b:.1%})"
            if y == "lesion_conductor"
            else f"{veces:.1f}× el promedio nacional ({b:.2%})"
        )
        return kpi(etiqueta, f"{p:.1%}" if p >= 0.01 else f"{p:.2%}", detalle)

    tiles = [
        tile("Probabilidad de lesión o muerte", esc["p_lesion"], "lesion_conductor"),
        tile("Probabilidad de muerte", esc["p_muerte"], "muerte_conductor"),
    ]
    col = "p_lesion" if desenlace == "lesion_conductor" else "p_muerte"
    return tiles, gr.variantes(var, col, t, desenlace, base[desenlace]), _fuente(var)


def _fuente(var) -> list:
    """Línea de estado: de dónde salió la predicción."""
    n = len(var)
    if var.attrs.get("fuente") == "API":
        info = sim.info_api()
        version = f" · modelo {info['version']}" if info.get("version") else ""
        return [
            html.Span("●", className="punto ok"),
            f" Inferencia: API {sim.api_url()}{version} · {n} escenarios en una petición",
        ]
    if sim.api_url():
        return [
            html.Span("●", className="punto aviso-punto"),
            f" Inferencia local: la API ({sim.api_url()}) no respondió",
        ]
    return [html.Span("●", className="punto"), " Inferencia local (CINTURON_API_URL no definida)"]


def main() -> None:
    import os

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PUERTO", "2718")),
        debug=os.environ.get("DASH_DEBUG", "0") == "1",
    )


if __name__ == "__main__":
    main()
