Getting started (data pipeline)

These steps download the official INEGI accident data and produce a clean dataset ready for analysis.

Prerequisites

- git
- uv, the Python package and environment manager

1. Clone the repository

git clone <repository-url>
cd analisis_cinturon

2. Create the environment

uv sync

This creates .venv/ with the exact package versions recorded in uv.lock. It includes the development tools, such as Jupyter.

3. Download and process the data

uv run python -m cinturon.data

This command:
1. Downloads INEGI's ATUS open-data ZIP into data/raw/atus_anual_csv.zip. If the ZIP is already there, the download is skipped.
2. Prints the file's SHA-256 so you can check which version of the data you used.
3. Extracts only the years set in config.yaml (2023 by default) and cleans them.
4. Writes the results to data/processed/.
