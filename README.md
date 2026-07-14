# CARE-RAG

CARE-RAG is a compact reference implementation of condition-aware retrieval for MOF gas adsorption and separation records. It keeps the comparison unit close to the literature record: material, metric, value, gas system, feed composition, temperature, pressure, method, source, and evidence span.

The default example is intentionally small and local. It uses a JSON-backed store so the retrieval, condition matching, evidence filtering, and answer rendering can be inspected without starting Neo4j or calling an LLM.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e .
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

## Run The Example

```bash
python -m examples.run_demo
```

The example asks which MOF has the highest CO2/CH4 selectivity at 298 K and 1 bar by IAST. A higher-valued record measured at another temperature is retrieved but rejected before ranking.

## Data Format

Records are plain JSON objects:

```json
{
  "material": "Mg-MOF-74",
  "metric": "Selectivity",
  "value": 42.1,
  "conditions": {
    "gas_system": "CO2/CH4",
    "feed_composition": "50/50",
    "temperature": "298 K",
    "pressure": "1 bar",
    "method": "IAST"
  },
  "publication": {
    "title": "Sample record set for condition-aware MOF comparison",
    "year": 2026
  },
  "evidence": "Mg-MOF-74 reports CO2/CH4 IAST selectivity of 42.1..."
}
```

The bundled records in `data/examples/performance_records.json` are small curated examples for exercising the software. They are not the full MOF-GAS KG.

## Optional Neo4j Backend

The local example uses `MemoryGraphStore`. To connect the same retrieval interface to Neo4j:

```bash
python -m pip install -e ".[neo4j]"
copy configs\.env.example .env
```

Set the Neo4j values in `.env` or pass them directly to `Neo4jGraphStore`. Credentials are never hard-coded.

## Optional LLM Planner

The default planner is rule-based. The optional LLM planner can be installed with:

```bash
python -m pip install -e ".[llm]"
```

The LLM planner only creates a structured `QueryPlan`; retrieval, condition matching, evidence judging, and answer generation remain deterministic.

## Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

## Repository Layout

```text
care_rag/                  Python package
data/examples/             Small JSON record set
examples/run_demo.py       End-to-end local example
configs/.env.example       Optional environment template
tests/                     Smoke tests
```

## Scope

This repository is a runnable method example. It does not ship the full publication corpus, full graph exports, benchmark outputs, or manuscript build artifacts.
