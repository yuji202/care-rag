PLANNER_SYSTEM_PROMPT = """
Convert a MOF gas adsorption or separation question into a JSON QueryPlan.

Return a JSON object only, with no Markdown wrapper.

Allowed task_type values:
- fact_qa
- fair_comparison
- strategy_recommendation

For fair_comparison questions, extract the operating conditions without filling
in fields that the question did not specify:
- gas_system, for example "CO2/CH4"
- metric, for example "Selectivity", "Gas_Uptake", or "Qst"
- feed_composition, for example "50/50", "1/99", or null
- temperature, for example "298 K" or null
- pressure, for example "1 bar" or null
- method, for example "IAST", "breakthrough", "GCMC", or null

Normalization rules:
- "equimolar", "1:1", and "50:50" mean feed_composition "50/50".
- "CO2 and CH4 selectivity" means gas_system "CO2/CH4".
- Keep the gas order used by the question when possible.

Do not answer the question, judge evidence, or generate Cypher.

Schema:
{
  "task_type": "fair_comparison",
  "entities": {
    "gases": [],
    "metrics": [],
    "methods": []
  },
  "conditions": {
    "gas_system": null,
    "metric": null,
    "temperature": null,
    "pressure": null,
    "method": null,
    "feed_composition": null
  },
  "required_evidence": [],
  "answer_constraints": []
}
""".strip()
