from __future__ import annotations

import os


class OpenAIClient:
    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "The OpenAI Python SDK is required for OpenAIClient. "
                "Install it with: pip install --upgrade openai"
            ) from exc

        self.model = model or os.environ.get("OPENAI_MODEL") or os.environ.get("CARE_RAG_MODEL")
        resolved_api_key = api_key or os.environ.get("OPENAI_API_KEY")
        resolved_base_url = base_url or os.environ.get("OPENAI_BASE_URL") or None

        if not self.model:
            raise ValueError(
                "An OpenAI-compatible model name is required. Pass model=... "
                "or set OPENAI_MODEL."
            )

        if not resolved_api_key:
            raise ValueError(
                "An OpenAI API key is required. Pass api_key=... or set OPENAI_API_KEY."
            )

        self.client = OpenAI(
            api_key=resolved_api_key,
            base_url=resolved_base_url,
        )

    def generate_text(
        self,
        instructions: str,
        input_text: str,
        max_output_tokens: int = 2000,
    ) -> str:
        response = self.client.responses.create(
            model=self.model,
            instructions=instructions,
            input=input_text,
            max_output_tokens=max_output_tokens,
        )

        return response.output_text
