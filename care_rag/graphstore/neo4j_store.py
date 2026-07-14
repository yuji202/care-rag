from __future__ import annotations

import logging
import os
from typing import Any

from neo4j import GraphDatabase, Driver
from neo4j.exceptions import Neo4jError

from .base import GraphStore

logger = logging.getLogger(__name__)


DEFAULT_NEO4J_URI = "neo4j://127.0.0.1:7687"
DEFAULT_NEO4J_USER = "neo4j"
DEFAULT_NEO4J_DATABASE = "neo4j"
DEFAULT_NEO4J_TIMEOUT = 60.0

class Neo4jGraphStore(GraphStore):
    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        database: str | None = None,
        timeout: float | None = None,
    ):
        self.uri = uri or os.getenv("NEO4J_URI") or DEFAULT_NEO4J_URI
        self.user = user or os.getenv("NEO4J_USER") or DEFAULT_NEO4J_USER
        self.database = database or os.getenv("NEO4J_DATABASE") or DEFAULT_NEO4J_DATABASE
        self.timeout = timeout or float(os.getenv("NEO4J_TIMEOUT", DEFAULT_NEO4J_TIMEOUT))
        self.password = password or os.getenv("NEO4J_PASSWORD")

        if not self.password:
            raise ValueError(
                "Neo4j password is required. Pass password=... or set NEO4J_PASSWORD."
            )

        self.driver: Driver = GraphDatabase.driver(
            self.uri,
            auth=(self.user, self.password),
        )

        self._verify_connection()

    def _verify_connection(self) -> None:
        try:
            self.driver.verify_connectivity()
            logger.info("Neo4j connection verified.")
        except Exception as exc:
            raise RuntimeError(f"Failed to connect to Neo4j: {exc}") from exc

    def close(self) -> None:
        self.driver.close()

    def run_cypher(
        self,
        query: str,
        params: dict[str, Any] | None = None,
        database: str | None = None,
    ) -> list[dict[str, Any]]:
        params = params or {}
        db = database or self.database

        try:
            with self.driver.session(database=db) as session:
                result = session.run(
                    query,
                    params,
                    timeout=self.timeout,
                )
                return [self._record_to_dict(record) for record in result]

        except Neo4jError as exc:
            logger.error("Neo4j query failed: %s", exc)
            logger.error("Query:\n%s", query)
            logger.error("Params: %s", params)
            raise

    def _record_to_dict(self, record) -> dict[str, Any]:
        row = {}
        for key in record.keys():
            value = record[key]
            row[key] = self._neo4j_value_to_python(value)
        return row

    def _neo4j_value_to_python(self, value: Any) -> Any:
        if value is None:
            return None

        if isinstance(value, (str, int, float, bool)):
            return value

        if isinstance(value, list):
            return [self._neo4j_value_to_python(v) for v in value]

        if isinstance(value, dict):
            return {
                k: self._neo4j_value_to_python(v)
                for k, v in value.items()
            }

        try:
            data = dict(value)
            data["_neo4j_id"] = getattr(value, "element_id", None)

            labels = getattr(value, "labels", None)
            if labels is not None:
                data["_labels"] = list(labels)

            rel_type = getattr(value, "type", None)
            if rel_type is not None:
                data["_type"] = rel_type

            return data

        except Exception:
            return str(value)

    def get_schema(self) -> dict[str, Any]:
        node_labels = self.run_cypher(
            """
            CALL db.labels() YIELD label
            RETURN collect(label) AS labels
            """
        )

        rel_types = self.run_cypher(
            """
            CALL db.relationshipTypes() YIELD relationshipType
            RETURN collect(relationshipType) AS relationship_types
            """
        )

        property_keys = self.run_cypher(
            """
            CALL db.propertyKeys() YIELD propertyKey
            RETURN collect(propertyKey) AS property_keys
            """
        )

        return {
            "labels": node_labels[0]["labels"] if node_labels else [],
            "relationship_types": rel_types[0]["relationship_types"] if rel_types else [],
            "property_keys": property_keys[0]["property_keys"] if property_keys else [],
        }
    
    def find_fair_comparison_candidates(
        self,
        gas_system: str | None = None,
        metric: str | None = None,
        method: str | None = None,
        limit: int = 200,
        targeted: bool = False,
    ) -> list[dict[str, Any]]:
        target_gases = []

        if gas_system:
            target_gases = [
                gas.strip().lower()
                for gas in gas_system.replace("-", "/").split("/")
                if gas.strip()
            ]

        query = """
        MATCH (m:MOF_Material)-[:HAS_PERFORMANCE_RECORD]->(pr:Performance_Record)
        MATCH (pr)-[:HAS_METRIC_TYPE]->(metric_node)

        OPTIONAL MATCH (pr)-[:UNDER_GAS_SYSTEM]->(gs)
        OPTIONAL MATCH (pr)-[:MEASURED_FOR]->(gas)
        OPTIONAL MATCH (pr)-[:UNDER_TEMPERATURE]->(temp)
        OPTIONAL MATCH (pr)-[:UNDER_PRESSURE]->(press)
        OPTIONAL MATCH (pr)-[:HAS_FEED_COMPOSITION]->(feed)
        OPTIONAL MATCH (pr)-[:MEASURED_BY]->(method_node)
        OPTIONAL MATCH (pr)-[:REPORTED_IN]->(pub)

        WITH
        m,
        pr,
        elementId(pr) AS performance_record_id,
        metric_node,
        labels(metric_node) AS metric_labels,
        gs,
        collect(DISTINCT gas) AS measured_gases,
        temp,
        press,
        feed,
        method_node,
        collect(DISTINCT pub) AS publications

        WITH
        m,
        pr,
        performance_record_id,
        metric_node,
        metric_labels,
        gs,
        measured_gases,
        [g IN measured_gases | toLower(coalesce(g.name, g.text, ""))] AS measured_gas_names_lower,
        temp,
        press,
        feed,
        method_node,
        [p IN publications WHERE p IS NOT NULL] AS publications,
        toLower(coalesce(gs.name, gs.text, "")) AS gas_system_text,
        toLower(coalesce(method_node.name, method_node.text, "")) AS method_text,
        toLower(coalesce(pr.text, "")) AS record_text

        WITH
        m,
        pr,
        performance_record_id,
        metric_node,
        metric_labels,
        gs,
        measured_gases,
        measured_gas_names_lower,
        temp,
        press,
        feed,
        method_node,
        publications,
        gas_system_text,
        method_text,
        record_text,
        CASE
            WHEN $metric IS NOT NULL
                AND any(lbl IN metric_labels WHERE toLower(lbl) = toLower($metric))
            THEN 2
            WHEN $metric IS NOT NULL
                AND any(lbl IN metric_labels WHERE toLower(lbl) CONTAINS toLower($metric))
            THEN 1
            ELSE 0
        END AS metric_score,
        CASE
            WHEN $gas_system IS NOT NULL
                AND (
                gas_system_text CONTAINS toLower($gas_system)
                OR gas_system_text CONTAINS replace(toLower($gas_system), "/", "-")
                OR record_text CONTAINS toLower($gas_system)
                OR (
                        size($target_gases) > 0
                        AND all(g IN $target_gases WHERE g IN measured_gas_names_lower)
                    )
                )
            THEN 2
            WHEN $gas_system IS NOT NULL
                AND any(g IN $target_gases WHERE gas_system_text CONTAINS g OR record_text CONTAINS g)
            THEN 1
            ELSE 0
        END AS gas_score,
        CASE
            WHEN $method IS NOT NULL
                AND method_text CONTAINS toLower($method)
            THEN 1
            ELSE 0
        END AS method_score,
        CASE WHEN temp IS NOT NULL THEN 1 ELSE 0 END AS temperature_present_score,
        CASE WHEN press IS NOT NULL THEN 1 ELSE 0 END AS pressure_present_score,
        size(publications) AS publication_count

        WHERE
        (
            $metric IS NULL
            OR metric_score > 0
        )
        AND
        (
            $targeted = false
            OR gas_score > 0
            OR method_score > 0
        )

        RETURN
        performance_record_id,
        m AS material,
        pr AS performance_record,
        metric_node AS metric_node,
        metric_labels AS metric_labels,
        gs AS gas_system,
        measured_gases AS measured_gases,
        temp AS temperature,
        press AS pressure,
        feed AS feed_composition,
        method_node AS method,
        CASE
            WHEN size(publications) > 0 THEN publications[0]
            ELSE NULL
        END AS publication,
        publication_count,
        metric_score,
        gas_score,
        method_score,
        temperature_present_score,
        pressure_present_score

        ORDER BY
        gas_score DESC,
        method_score DESC,
        temperature_present_score DESC,
        pressure_present_score DESC,
        publication_count DESC,
        metric_score DESC

        LIMIT $limit
        """

        return self.run_cypher(
            query,
            {
                "gas_system": gas_system,
                "metric": metric,
                "method": method,
                "limit": limit,
                "targeted": targeted,
                "target_gases": target_gases,
            },
        )
    
    def find_publication_for_performance_record(
        self,
        performance_record_id: str,
    ) -> dict[str, Any] | None:
        query = """
        MATCH (pr:Performance_Record)
        WHERE elementId(pr) = $performance_record_id
        MATCH (pr)-[:REPORTED_IN]->(pub:Publication)
        RETURN pub AS publication
        LIMIT 1
        """

        rows = self.run_cypher(
            query,
            {
                "performance_record_id": performance_record_id,
            },
        )

        if not rows:
            return None

        return rows[0].get("publication")
