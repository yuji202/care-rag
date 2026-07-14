from abc import ABC, abstractmethod
from typing import Any


class GraphStore(ABC):
    @abstractmethod
    def get_schema(self) -> dict[str, Any]:
        """Return graph schema information."""
        raise NotImplementedError

    @abstractmethod
    def run_cypher(
        self,
        query: str,
        params: dict[str, Any] | None = None,
        database: str | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a Cypher query and return records as dictionaries."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Close database connection."""
        raise NotImplementedError
