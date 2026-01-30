from llm.local_llm import generate


def plan_research(goal: str) -> str:
    """
    Uses a local LLM to break a research goal into executable steps.
    Returns a STRICT JSON list that the executor can consume.
    """

    prompt = f"""
You are an autonomous AI research planner.

Your job is to break the given research goal into clear, ordered steps.

IMPORTANT RULES:
- Return ONLY valid JSON
- Do NOT include explanations outside JSON
- Each step MUST use one of these tools ONLY:
  - analysis
  - ml|training

Research Goal:
{goal}

Output format (STRICT):
[
  {{
    "step": "short description of the action",
    "tool": "analysis | ml|training",
    "reason": "why this step is needed"
  }}
]
"""

    response = generate(prompt)

    # --- SAFETY: extract JSON only ---
    start = response.find("[")
    end = response.rfind("]") + 1

    if start == -1 or end == -1:
        raise ValueError(
            "Planner failed to return valid JSON.\nRaw output:\n" + response
        )

    return response[start:end]
