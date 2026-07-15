def mock_critique(text: str) -> Critique:
    return Critique(
        suggestions=[
            "Añade un ejemplo concreto de error en producción",
            "Incluye un antipatrón de RAG que el libro critica"
        ],
        overall=4,
        justification="Mock: críticas genéricas suficientes para improve()"
    )