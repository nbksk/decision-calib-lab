"""Generate synthetic fixtures using the pinned SDK response types offline."""

from pathlib import Path

from google.genai import types
from google.genai.decisions import CreateDecisionResponse

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


def main() -> None:
    """Serialize synthetic responses through the SDK without creating a client.

    The generation includes invisible reasoning and null text and thought
    fields. Both responses contain two valid answers and usage counters.
    """
    decision = CreateDecisionResponse.model_validate(
        {
            "answers": {
                "q01": {"type": "noul", "noul": 0.8, "confidence": 0.9},
                "q02": {
                    "type": "score",
                    "score": 2.5,
                    "confidence": 0.8,
                    "legend": {str(i): str(i) for i in range(5)},
                    "probabilities": {"0": 0.0, "1": 0.0, "2": 0.5, "3": 0.5, "4": 0.0},
                },
            },
            "usage": {"total_input_tokens": 101, "total_output_tokens": 0},
        }
    )
    generation = types.GenerateContentResponse.model_validate(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "private thought", "thought": True},
                            {"text": None, "thought": None},
                            {"text": '{"q01":{"prob":0.8},', "thought": None},
                            {"text": '"q02":{"score":3}}', "thought": False},
                        ]
                    }
                }
            ],
            "usage_metadata": {
                "prompt_token_count": 25,
                "candidates_token_count": 20,
                "thoughts_token_count": 4,
            },
        }
    )
    (FIXTURES / "decision.json").write_text(
        decision.model_dump_json() + "\n", encoding="utf-8"
    )
    (FIXTURES / "generate.json").write_text(
        generation.model_dump_json() + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
