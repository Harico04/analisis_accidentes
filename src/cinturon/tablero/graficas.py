"""Figuras de Plotly del dashboard, con un solo tema sobrio (café, gris y blanco).

Paleta categórica café óxido / azul acero / oliva (validada para daltonismo sobre la superficie
#fbfaf7), gris para "Se ignora", rampa secuencial de un solo tono para magnitudes
(café: lesión, óxido rojizo: muerte).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

FUENTE = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'

TEMA = {
    "superficie": "#fbfaf7",
    "tinta": "#2e2a26",
    "tinta2": "#6f675e",
    "rejilla": "#ebe6df",
    "eje": "#c9c0b4",
    # 0: protector (azul acero), 1: riesgo (café óxido), 2: tercera serie (oliva)
    "serie": ["#3a7fb5", "#9c5428", "#7a9a3c"],
    "neutro": "#a39e97",
    "apagado": "#ddd6cc",
    "principal": {"lesion_conductor": "#8a5a3b", "muerte_conductor": "#7c3424"},
    "rampa": {
        "lesion_conductor": [
            "#f1e9df",
            "#e2cfb9",
            "#cfae8d",
            "#b88a63",
            "#9c6a43",
            "#7a4f30",
            "#4f3320",
        ],
        "muerte_conductor": [
            "#f4e4dc",
            "#e8c2b0",
            "#d69a80",
            "#bf7053",
            "#a04c33",
            "#7c3424",
            "#521f16",
        ],
    },
}

ETIQUETA = {"lesion_conductor": "lesión", "muerte_conductor": "muerte"}


def tema(_nombre: str | None = None) -> dict:
    return TEMA


def rampa(t: dict, y: str) -> list[list]:
    """Escala secuencial de un solo tono: café para lesión, óxido rojizo para muerte."""
    tonos = t["rampa"][y]
    return [[i / (len(tonos) - 1), c] for i, c in enumerate(tonos)]


def color_principal(t: dict, y: str) -> str:
    return t["principal"][y]


def colores_categoria(t: dict, variable: str) -> dict[str, str]:
    """El valor de riesgo siempre en café óxido, el protector en azul acero, el desconocido en gris."""
    azul, naranja, aqua = t["serie"]
    if variable == "CINTURON":
        return {"Sí": azul, "No": naranja, "Se ignora": t["neutro"]}
    if variable == "ALIENTO":
        return {"No": azul, "Sí": naranja, "Se ignora": t["neutro"]}
    if variable == "SEXO":
        return {"Hombre": azul, "Mujer": aqua}
    return {}


def base(t: dict, alto: int = 360, **kw) -> go.Layout:
    """Layout común: superficie, tinta, rejilla fina, sin barra de herramientas ruidosa."""
    eje = {
        "gridcolor": t["rejilla"],
        "linecolor": t["eje"],
        "zerolinecolor": t["eje"],
        "tickfont": {"color": t["tinta2"], "size": 12},
        "title": {"font": {"color": t["tinta2"], "size": 12}},
        "automargin": True,
    }
    lay = {
        "height": alto,
        "paper_bgcolor": t["superficie"],
        "plot_bgcolor": t["superficie"],
        "font": {"family": FUENTE, "color": t["tinta"], "size": 13},
        "margin": {"l": 8, "r": 16, "t": 12, "b": 8},
        "xaxis": eje,
        "yaxis": eje,
        "separators": ".,",
        "hoverlabel": {
            "bgcolor": t["superficie"],
            "font": {"color": t["tinta"], "family": FUENTE},
            "bordercolor": t["eje"],
        },
        "legend": {
            "orientation": "h",
            "y": 1.02,
            "yanchor": "bottom",
            "x": 0,
            "font": {"color": t["tinta2"]},
        },
        "barcornerradius": 4,
        "template": {"data": {"bar": [{"marker": {"line": {"width": 0}}}]}},
        "showlegend": False,
    }
    lay.update(kw)
    return go.Layout(**lay)


def vacia(t: dict, mensaje: str, alto: int = 300) -> go.Figure:
    fig = go.Figure(layout=base(t, alto))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(
        text=mensaje,
        showarrow=False,
        font={"color": t["tinta2"], "size": 14},
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
    )
    return fig


def _hover_tasa(etiqueta: str = "%{y}") -> str:
    return (
        f"<b>{etiqueta}</b><br>Tasa: %{{customdata[0]:.2%}} "
        "(IC 95 %: %{customdata[1]:.2%}–%{customdata[2]:.2%})<br>"
        "Eventos: %{customdata[3]:,} de %{customdata[4]:,} accidentes<extra></extra>"
    )


def _custom(g: pd.DataFrame) -> np.ndarray:
    return np.stack([g["tasa"], g["li"], g["ls"], g["eventos"], g["n"]], axis=-1)


def _linea_base(fig: go.Figure, t: dict, valor: float, horizontal: bool) -> None:
    if not np.isfinite(valor):
        return
    kw = {"line": {"color": t["tinta2"], "width": 1, "dash": "dot"}}
    texto = f"Promedio {valor:.1%}" if valor >= 0.01 else f"Promedio {valor:.2%}"
    if horizontal:
        fig.add_vline(x=valor, **kw)
        fig.add_annotation(
            x=valor,
            y=1,
            yref="paper",
            text=texto,
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            font={"size": 11, "color": t["tinta2"]},
        )
        fig.update_layout(margin_t=max(fig.layout.margin.t or 0, 26))
    else:
        fig.add_hline(y=valor, **kw)
        fig.add_annotation(
            y=valor,
            x=1,
            xref="paper",
            text=texto.replace(" ", "<br>", 1),
            showarrow=False,
            xanchor="left",
            yanchor="middle",
            xshift=4,
            align="left",
            font={"size": 11, "color": t["tinta2"]},
        )
        fig.update_layout(margin_r=max(fig.layout.margin.r or 0, 64))


def _fmt_eje(fig: go.Figure, eje: str, maximo: float) -> None:
    fmt = ".0%" if maximo >= 0.05 else ".1%" if maximo >= 0.005 else ".2%"
    getattr(fig, f"update_{eje}axes")(tickformat=fmt, rangemode="tozero")


# --- Barras con IC --------------------------------------------------------------------------
def barras_h(g: pd.DataFrame, cat: str, t: dict, y: str, promedio: float) -> go.Figure:
    """Barras horizontales ordenadas por tasa, con IC; grupos con pocos casos atenuados."""
    if g.empty:
        return vacia(t, "Sin accidentes con estos filtros")
    g = g.sort_values("tasa")
    color = color_principal(t, y)
    colores = [t["apagado"] if p else color for p in g["pocos"]]
    etiquetas = [f"{c} · pocos casos" if p else c for c, p in zip(g[cat], g["pocos"])]
    alto = max(260, 34 * len(g) + 60)
    fig = go.Figure(layout=base(t, alto, bargap=0.45))
    fig.add_bar(
        x=g["tasa"],
        y=etiquetas,
        orientation="h",
        marker={"color": colores},
        error_x={
            "type": "data",
            "symmetric": False,
            "array": g["ls"] - g["tasa"],
            "arrayminus": g["tasa"] - g["li"],
            "color": t["tinta2"],
            "thickness": 1,
            "width": 3,
        },
        customdata=_custom(g),
        hovertemplate=_hover_tasa(),
    )
    if len(g) <= 15:
        fig.update_layout(margin_r=56)
        fig.add_scatter(
            x=g["ls"],
            y=etiquetas,
            mode="text",
            textposition="middle right",
            hoverinfo="skip",
            text=[f"  {v:.1%}" if v >= 0.01 else f"  {v:.2%}" for v in g["tasa"]],
            textfont={"color": t["tinta2"], "size": 11},
            cliponaxis=False,
        )
    _linea_base(fig, t, promedio, horizontal=True)
    _fmt_eje(fig, "x", float(g["ls"].max()))
    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=False)
    return fig


def columnas_categoria(
    g: pd.DataFrame,
    cat: str,
    t: dict,
    promedio: float,
    colores: dict[str, str] | None = None,
    y: str = "lesion_conductor",
    alto: int = 320,
) -> go.Figure:
    """Columnas por categoría en su orden natural, con IC."""
    if g.empty:
        return vacia(t, "Sin accidentes con estos filtros")
    colores = colores or {}
    base_color = color_principal(t, y)
    fig = go.Figure(layout=base(t, alto, bargap=0.5))
    fig.add_bar(
        x=g[cat],
        y=g["tasa"],
        marker={
            "color": [
                t["apagado"] if p else colores.get(c, base_color)
                for c, p in zip(g[cat], g["pocos"])
            ]
        },
        error_y={
            "type": "data",
            "symmetric": False,
            "array": g["ls"] - g["tasa"],
            "arrayminus": g["tasa"] - g["li"],
            "color": t["tinta2"],
            "thickness": 1,
            "width": 4,
        },
        customdata=_custom(g),
        hovertemplate=_hover_tasa("%{x}"),
    )
    _linea_base(fig, t, promedio, horizontal=False)
    _fmt_eje(fig, "y", float(g["ls"].max()))
    fig.update_xaxes(showgrid=False, type="category")
    return fig


def lineas_ic(
    g: pd.DataFrame,
    x: str,
    t: dict,
    y: str,
    serie: str | None = None,
    colores: dict[str, str] | None = None,
    promedio: float | None = None,
    alto: int = 320,
    marca_x=None,
    x_categorica: bool = True,
) -> go.Figure:
    """Líneas de 2 px con banda de IC al 10 %; una por valor de `serie` (≤ 3)."""
    if g.empty:
        return vacia(t, "Sin accidentes con estos filtros")
    fig = go.Figure(layout=base(t, alto, showlegend=serie is not None, hovermode="x unified"))
    grupos = [(None, g)] if serie is None else list(g.groupby(serie, sort=False))
    for i, (nombre, sub) in enumerate(grupos):
        color = (colores or {}).get(nombre) or (
            color_principal(t, y) if serie is None else t["serie"][i % 3]
        )
        rgb = tuple(int(color[k : k + 2], 16) for k in (1, 3, 5))
        fig.add_scatter(
            x=list(sub[x]) + list(sub[x])[::-1],
            y=list(sub["ls"]) + list(sub["li"])[::-1],
            mode="lines",
            fill="toself",
            fillcolor=f"rgba{rgb + (0.12,)}",
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        )
        fig.add_scatter(
            x=sub[x],
            y=sub["tasa"],
            mode="lines+markers",
            name=str(nombre or ""),
            line={"color": color, "width": 2},
            marker={"size": 8, "color": color, "line": {"width": 2, "color": t["superficie"]}},
            customdata=_custom(sub),
            hovertemplate=(
                f"{nombre + ': ' if nombre else ''}%{{customdata[0]:.2%}} "
                "(%{customdata[1]:.2%}–%{customdata[2]:.2%}), "
                "n=%{customdata[4]:,}<extra></extra>"
            ),
        )
    if promedio is not None:
        _linea_base(fig, t, promedio, horizontal=False)
    if marca_x is not None:
        fig.add_vline(x=marca_x, line={"color": t["eje"], "width": 1})
    _fmt_eje(fig, "y", float(g["ls"].max()))
    fig.update_xaxes(
        showgrid=False,
        type="category" if x_categorica else "linear",
        dtick=None if x_categorica else 1,
    )
    return fig


# --- Mapa y ranking por entidad ---------------------------------------------------------------
@lru_cache(maxsize=1)
def geojson() -> dict:
    return json.loads((Path(__file__).parent / "recursos" / "mexico_estados.geojson").read_text())


def mapa(ent: pd.DataFrame, t: dict, y: str, metrica: str, seleccion: list[str]) -> go.Figure:
    """Coropleta por entidad. `metrica`: "tasa" o "pct_ignora"."""
    z = ent[metrica]
    titulo = f"Tasa de {ETIQUETA[y]}" if metrica == "tasa" else "Cinturón<br>«Se ignora»"
    grises = ["#f0ede8", "#d9d4cc", "#bdb6ac", "#9f978c", "#80786e", "#625b53", "#433e38"]
    escala = rampa(t, y) if metrica == "tasa" else [[i / 6, c] for i, c in enumerate(grises)]
    fmt = ".0%" if metrica == "pct_ignora" or y == "lesion_conductor" else ".1%"
    custom = np.stack(
        [
            ent["entidad"],
            ent["tasa"].fillna(np.nan),
            ent["li"],
            ent["ls"],
            ent["n"],
            ent["pct_ignora"],
        ],
        axis=-1,
    )
    fig = go.Figure(layout=base(t, 600, margin={"l": 0, "r": 0, "t": 0, "b": 0}))
    fig.add_choropleth(
        geojson=geojson(),
        locations=ent["ID_ENTIDAD"],
        z=z,
        featureidkey="properties.CVE_ENT",
        colorscale=escala,
        marker={"line": {"color": t["superficie"], "width": 0.8}},
        colorbar={
            "title": {"text": titulo, "font": {"color": t["tinta2"], "size": 12}},
            "tickformat": fmt,
            "tickfont": {"color": t["tinta2"]},
            "thickness": 10,
            "len": 0.6,
            "x": 0.98,
            "outlinewidth": 0,
        },
        customdata=custom,
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>Tasa: %{customdata[1]:.2%} "
            "(%{customdata[2]:.2%}–%{customdata[3]:.2%})<br>"
            "Accidentes: %{customdata[4]:,}<br>"
            "Cinturón «Se ignora»: %{customdata[5]:.0%}<extra></extra>"
        ),
    )
    if seleccion:
        sel = ent[ent["ID_ENTIDAD"].isin(seleccion)]
        fig.add_choropleth(
            geojson=geojson(),
            locations=sel["ID_ENTIDAD"],
            z=[1] * len(sel),
            featureidkey="properties.CVE_ENT",
            colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
            showscale=False,
            marker={"line": {"color": t["tinta"], "width": 2.5}},
            hoverinfo="skip",
        )
    fig.update_geos(
        fitbounds="locations", visible=False, bgcolor=t["superficie"], projection_type="mercator"
    )
    return fig


def ranking(ent: pd.DataFrame, t: dict, y: str, seleccion: list[str], promedio: float) -> go.Figure:
    """Puntos con IC por entidad, ordenados: las entidades pequeñas no se pierden como en el mapa."""
    g = ent.dropna(subset=["tasa"]).sort_values("tasa")
    color = color_principal(t, y)
    colores = [t["tinta"] if k in seleccion else color for k in g["ID_ENTIDAD"]]
    fig = go.Figure(layout=base(t, 640, margin={"l": 8, "r": 16, "t": 24, "b": 8}))
    fig.add_scatter(
        x=g["tasa"],
        y=g["entidad"],
        mode="markers",
        marker={"size": 9, "color": colores, "line": {"width": 2, "color": t["superficie"]}},
        error_x={
            "type": "data",
            "symmetric": False,
            "array": g["ls"] - g["tasa"],
            "arrayminus": g["tasa"] - g["li"],
            "color": t["eje"],
            "thickness": 1.5,
            "width": 0,
        },
        customdata=_custom(g),
        hovertemplate=_hover_tasa(),
    )
    _linea_base(fig, t, promedio, horizontal=True)
    _fmt_eje(fig, "x", float(g["ls"].max()) if len(g) else 0.1)
    fig.update_yaxes(showgrid=True, tickfont={"size": 11})
    return fig


# --- Mapas de calor ---------------------------------------------------------------------------
def calor(
    g: pd.DataFrame,
    filas: str,
    cols: str,
    t: dict,
    y: str,
    orden_filas: list[str],
    orden_cols: list[str],
    alto: int = 320,
    min_n: int = 30,
) -> go.Figure:
    if g.empty:
        return vacia(t, "Sin accidentes con estos filtros")
    tabla = g.pivot(index=filas, columns=cols, values="tasa")
    n = g.pivot(index=filas, columns=cols, values="n")
    filas_ok = [f for f in orden_filas if f in tabla.index]
    cols_ok = [c for c in orden_cols if c in tabla.columns]
    tabla = tabla.loc[filas_ok, cols_ok]
    n = n.loc[filas_ok, cols_ok].fillna(0)
    z = tabla.where(n >= min_n)
    fig = go.Figure(layout=base(t, alto))
    fig.add_heatmap(
        z=z.to_numpy(),
        x=cols_ok,
        y=filas_ok,
        colorscale=rampa(t, y),
        xgap=2,
        ygap=2,
        customdata=n.to_numpy(),
        zmin=0,
        colorbar={
            "tickformat": ".0%" if y == "lesion_conductor" else ".1%",
            "tickfont": {"color": t["tinta2"]},
            "thickness": 10,
            "outlinewidth": 0,
        },
        hovertemplate="%{y} · %{x}<br>Tasa: %{z:.2%}<br>n = %{customdata:,}<extra></extra>",
        hoverongaps=False,
    )
    fig.update_xaxes(showgrid=False, type="category", side="bottom")
    fig.update_yaxes(showgrid=False, type="category", autorange="reversed")
    return fig


# --- Razones de momios ------------------------------------------------------------------------
def forest(
    df: pd.DataFrame,
    etiqueta: str,
    t: dict,
    colores: list[str] | None = None,
    alto: int | None = None,
) -> go.Figure:
    """Gráfico de bosque en escala logarítmica con línea de referencia en OR = 1."""
    if df.empty:
        return vacia(t, "Sin estimaciones disponibles")
    df = df.iloc[::-1]
    fig = go.Figure(layout=base(t, alto or max(220, 30 * len(df) + 70)))
    fig.add_vline(x=1, line={"color": t["tinta2"], "width": 1})
    fig.add_scatter(
        x=df["or"],
        y=df[etiqueta],
        mode="markers",
        marker={
            "size": 10,
            "symbol": "square",
            "color": colores[::-1] if colores else t["serie"][0],
            "line": {"width": 2, "color": t["superficie"]},
        },
        error_x={
            "type": "data",
            "symmetric": False,
            "array": df["ls"] - df["or"],
            "arrayminus": df["or"] - df["li"],
            "color": t["tinta2"],
            "thickness": 1.5,
            "width": 0,
        },
        customdata=np.stack([df["or"], df["li"], df["ls"]], axis=-1),
        hovertemplate=(
            "<b>%{y}</b><br>OR %{customdata[0]:.2f} "
            "(IC 95 %: %{customdata[1]:.2f}–%{customdata[2]:.2f})<extra></extra>"
        ),
    )
    lo = float(np.nanmin(df["li"]))
    hi = float(np.nanmax(df["ls"]))
    lo, hi = min(lo, 0.8), max(hi, 1.25)
    lo, hi = lo * 0.9, hi * 1.1
    marcas = [m for m in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if lo <= m <= hi]
    if len(marcas) < 4:
        marcas = [m for m in (0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 3) if lo <= m <= hi]
    fig.update_xaxes(
        type="log",
        range=[np.log10(lo), np.log10(hi)],
        tickvals=marcas,
        ticktext=[f"{m:g}" for m in marcas],
        title={"text": "Razón de momios (escala log): < 1 protege, > 1 aumenta"},
    )
    fig.update_yaxes(showgrid=False, type="category")
    return fig


def forest_pareado(df: pd.DataFrame, etiqueta: str, t: dict, alto: int | None = None) -> go.Figure:
    """OR crudo (círculo hueco) y ajustado por el modelo (cuadro con IC) por nivel, en escala log."""
    if df.empty:
        return vacia(t, "Sin estimaciones para esta variable")
    df = df.iloc[::-1].reset_index(drop=True)
    fig = go.Figure(
        layout=base(
            t,
            alto or max(240, 34 * len(df) + 90),
            showlegend=True,
            legend={
                "orientation": "h",
                "y": 1.0,
                "yanchor": "bottom",
                "x": 0,
                "font": {"color": t["tinta2"]},
            },
        )
    )
    fig.add_vline(x=1, line={"color": t["tinta2"], "width": 1})
    # Conectores crudo → ajustado
    for _, r in df.iterrows():
        if np.isfinite(r["or_crudo"]):
            fig.add_shape(
                type="line",
                x0=r["or_crudo"],
                x1=r["or_aj"],
                y0=r[etiqueta],
                y1=r[etiqueta],
                line={"color": t["eje"], "width": 2},
                layer="below",
            )
    custom = np.stack(
        [
            df["or_crudo"],
            df["li_crudo"],
            df["ls_crudo"],
            df["or_aj"],
            df["li_aj"],
            df["ls_aj"],
            df["n"].fillna(0),
        ],
        axis=-1,
    )
    hover = (
        "<b>%{y}</b><br>Crudo: %{customdata[0]:.2f} (%{customdata[1]:.2f}–%{customdata[2]:.2f})"
        "<br>Ajustado: %{customdata[3]:.2f} (%{customdata[4]:.2f}–%{customdata[5]:.2f})"
        "<br>Accidentes con este nivel (2023): %{customdata[6]:,}<extra></extra>"
    )
    fig.add_scatter(
        x=df["or_crudo"],
        y=df[etiqueta],
        mode="markers",
        name="Crudo (solo este factor)",
        marker={"size": 10, "symbol": "circle-open", "color": t["neutro"], "line": {"width": 2}},
        customdata=custom,
        hovertemplate=hover,
    )
    fig.add_scatter(
        x=df["or_aj"],
        y=df[etiqueta],
        mode="markers",
        name="Ajustado por el modelo",
        marker={
            "size": 10,
            "symbol": "square",
            "color": t["serie"][1],
            "line": {"width": 2, "color": t["superficie"]},
        },
        error_x={
            "type": "data",
            "symmetric": False,
            "array": df["ls_aj"] - df["or_aj"],
            "arrayminus": df["or_aj"] - df["li_aj"],
            "color": t["serie"][1],
            "thickness": 1.5,
            "width": 0,
        },
        customdata=custom,
        hovertemplate=hover,
    )
    valores = (
        pd.concat([df["li_aj"], df["ls_aj"], df["or_crudo"]])
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    lo, hi = min(float(valores.min()), 0.8) * 0.85, max(float(valores.max()), 1.25) * 1.15
    marcas = [m for m in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if lo <= m <= hi]
    if len(marcas) < 4:
        marcas = [m for m in (0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 3) if lo <= m <= hi]
    fig.update_xaxes(
        type="log",
        range=[np.log10(lo), np.log10(hi)],
        tickvals=marcas,
        ticktext=[f"{m:g}" for m in marcas],
        title={"text": "Razón de momios (escala log): < 1 protege, > 1 aumenta"},
    )
    fig.update_yaxes(showgrid=False, type="category")
    return fig


def variantes(var: pd.DataFrame, col: str, t: dict, y: str, promedio: float) -> go.Figure:
    """Barras horizontales: el escenario resaltado y cada variante de un solo cambio."""
    g = var.sort_values(col)
    colores = [color_principal(t, y) if b else t["apagado"] for b in g["base"]]
    fmt = (lambda v: f"{v:.1%}") if g[col].max() >= 0.01 else (lambda v: f"{v:.2%}")
    fig = go.Figure(layout=base(t, max(240, 40 * len(g) + 70), bargap=0.4))
    fig.add_bar(
        x=g[col],
        y=g["escenario"],
        orientation="h",
        marker={"color": colores},
        text=[fmt(v) for v in g[col]],
        textposition="outside",
        cliponaxis=False,
        textfont={"color": t["tinta2"], "size": 12},
        hovertemplate="<b>%{y}</b><br>Probabilidad: %{x:.2%}<extra></extra>",
    )
    fig.update_layout(margin_r=56)
    _linea_base(fig, t, promedio, horizontal=True)
    _fmt_eje(fig, "x", float(g[col].max()) * 1.15)
    fig.update_yaxes(showgrid=False)
    return fig


def importancia(df: pd.DataFrame, t: dict, y: str) -> go.Figure:
    if df.empty:
        return vacia(t, "Sin reporte de importancia")
    df = df.sort_values("importancia").tail(12)
    fig = go.Figure(layout=base(t, max(260, 28 * len(df) + 60), bargap=0.45))
    fig.add_bar(
        x=df["importancia"],
        y=df["variable"],
        orientation="h",
        marker={"color": color_principal(t, y)},
        error_x={
            "type": "data",
            "array": df["de"],
            "color": t["tinta2"],
            "thickness": 1,
            "width": 3,
        },
        hovertemplate="<b>%{y}</b><br>Pérdida de PR-AUC al permutar: %{x:.4f}<extra></extra>",
    )
    fig.update_xaxes(title={"text": "Caída de PR-AUC"})
    fig.update_yaxes(showgrid=False)
    return fig
