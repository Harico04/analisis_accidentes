# Una imagen base y cuatro destinos:
#   pipeline   trabajo de entrenamiento (descarga datos de INEGI, limpia, entrena). Opcional.
#   api        sirve una versión publicada del modelo (artefactos/<MODELO_VERSION>).
#   datos      etapa intermedia: descarga y limpia los datos para el dashboard.
#   dashboard  cuaderno de EDA como aplicación interactiva (marimo).
# Ejemplo: docker build --target api --build-arg MODELO_VERSION=v1 -t cinturon-api:v1 .

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS base

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_NO_CACHE=1 \
    CINTURON_ROOT=/app \
    PATH=/app/.venv/bin:$PATH \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencias primero: esta capa queda en caché mientras no cambien pyproject.toml ni uv.lock.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md config.yaml ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# Usuario sin privilegios; es dueño de las carpetas donde se escribe.
RUN useradd --system --uid 1000 --create-home app \
    && mkdir -p data models reports \
    && chown app:app data models reports
USER app

# --- Trabajo de entrenamiento (opcional, perfil "train" en compose.yaml) -------------------------
FROM base AS pipeline
CMD ["python", "-m", "cinturon.pipeline"]

# --- API de inferencia con una versión fija del modelo ------------------------------------------
FROM base AS api
ARG MODELO_VERSION=v1
COPY --chown=app:app artefactos/${MODELO_VERSION}/ /app/artefacto/
# Falla la construcción si falta un archivo o alguno no coincide con su SHA-256.
RUN python -m cinturon.publicar --verificar /app/artefacto
USER root
RUN rm -rf models reports \
    && ln -s artefacto/modelos models \
    && ln -s artefacto/reportes reports
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"]
CMD ["uvicorn", "cinturon.api:app", "--host", "0.0.0.0", "--port", "8000"]

# --- Datos para el dashboard: se obtienen de INEGI, nunca del repositorio -----------------------
FROM base AS datos
ARG MODELO_VERSION=v1
ARG DATOS_ESTRICTO=1
ENV CINTURON_DATOS_ESTRICTO=${DATOS_ESTRICTO}
COPY artefactos/${MODELO_VERSION}/version.json /app/version.json
# Descarga, limpia y comprueba que el CSV sea el mismo con el que se entrenó la versión.
RUN python -m cinturon.data --verificar-contra /app/version.json

# --- Dashboard: cuaderno de marimo como aplicación interactiva ----------------------------------
FROM base AS dashboard
USER root
RUN uv sync --frozen --no-dev --no-editable --group dashboard
COPY notebooks/01_eda.py ./notebooks/
# El cuaderno guarda figuras en images/ y marimo escribe su estado junto al cuaderno.
RUN mkdir -p images && chown app:app images notebooks
USER app
# Solo los datos limpios; el ZIP original (131 MB) se queda en la etapa `datos`.
COPY --from=datos --chown=app:app /app/data/processed /app/data/processed
EXPOSE 2718
CMD ["marimo", "run", "notebooks/01_eda.py", "--host", "0.0.0.0", "--port", "2718", "--headless"]
