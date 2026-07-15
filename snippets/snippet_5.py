CANONICAL_SCORES = {
    "good_summary": SummaryScore(factuality=5, completeness=5,
                                 concision=4, overall=5,
                                 justification="Cubre los puntos clave."),
    "bad_summary":  SummaryScore(factuality=2, completeness=2,
                                 concision=3, overall=2,
                                 justification="Omite el segundo argumento."),
}

def deterministic_judge(prompt: str) -> SummaryScore:
    return CANONICAL_SCORES["good_summary"]  # o "bad_summary" según el test