# Mal: mock acoplado al texto literal
def mock_critique_v1(text):
    return Critique(
        suggestions=["Reemplaza 'data scientists' por títulos específicos"]
    )

# Bien: mock anclado al canónico
def mock_critique_canonical(text):
    return CANONICAL_SCORES["bad_summary"]["critique"]