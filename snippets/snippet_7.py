# Nivel 1: juez entero
def mock_critique(marketing_text: str) -> Critique:
    return Critique(
        suggestions=["Use more specific job titles",
                     "Add a concrete pain point"],
        change_log="Replaced generic 'data scientists'.",
        improved_description="For ML engineers and AI researchers..."
    )

# Nivel 2: sub-componente (response_format)
def mock_response_format() -> type[SummaryScore]:
    return SummaryScore  # idéntico al real, pero ahora inyectable

# Nivel 3: función externa
def mock_llm_call(prompt: str) -> str:
    return CANONICAL_SCORES["good_summary"]  # '{"factuality": 5, ...}'