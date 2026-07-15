"""
Episodio 8 — Pattern 17: LLM-as-Judge
Mock functions: las tres familias de fallo del juez.

Recap (enlaza el cierre del episodio 7): en el episodio anterior cerramos la
calibración tratando cada score como hipótesis validada contra anclas
canónicas 1/3/5 antes de aceptarlo como verdad. Ahora vamos a stress-test
esa disciplina, porque un juez no solo puntúa mal — falla de tres maneras
muy distintas, y nuestro pipeline debe distinguir cada una para no gastar
reintentos en el sitio equivocado.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal
from unittest.mock import Mock

import openai
import pytest
from pydantic import BaseModel, Field, ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)


# ---------------------------------------------------------------------------
# Contrato del juez (retomado de los episodios 6-7, NO redefinido)
# ---------------------------------------------------------------------------

RUBRIC_VERSION = "v1.2"  # pineada en episodio 7; solo cambia con recalibración


class Critique(BaseModel):
    """Versión post-procesada de SummaryScore: añade suggestions accionables."""
    summary: str
    overall: int = Field(ge=1, le=5)
    justification: str
    suggestions: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Taxonomía de fallos: tres familias, tres manejadores
# ---------------------------------------------------------------------------

FailureReason = Literal["INFRA", "FORMAT", "JUDGMENT"]


class FormatError(Exception):
    """Familia FORMAT: el modelo respondió, pero el contrato está roto
    (JSON inválido o esquema que no pasa `Critique.model_validate_json`)."""


class JudgmentError(Exception):
    """Familia JUDGMENT: el contrato se cumple, pero el juicio contradice
    las anclas canónicas — reintentar no lo va a arreglar."""


@dataclass
class JudgeStats:
    """Telemetría mínima que el episodio de AWS explotará en CloudWatch."""
    counts_by_reason: dict[str, int] = field(
        default_factory=lambda: {"INFRA": 0, "FORMAT": 0, "JUDGMENT": 0}
    )

    def record(self, reason: FailureReason) -> None:
        self.counts_by_reason[reason] += 1


# ---------------------------------------------------------------------------
# Seam del juez — la función que mockeamos en este episodio
# ---------------------------------------------------------------------------

CritiqueFn = Callable[[openai.OpenAI, str], Critique]


def critique(_client: openai.OpenAI, _text: str) -> Critique:
    """Implementación real (cubierta en el episodio 7; aquí solo mockeamos)."""
    raise NotImplementedError


# ===========================================================================
# LAS TRES MOCKS — corazón de este episodio
# ===========================================================================

def mock_infra_failure(_client: openai.OpenAI, _text: str) -> Critique:
    """Familia 1 — INFRA: el transporte falla antes de devolver un Critique.

    Casos típicos: 429 (rate limit), timeout, red caída, 5xx del proveedor.
    El juez *nunca* llega a producir un objeto `Critique`. El pipeline debe
    reintentar con backoff exponencial y, si se agotan los intentos, contar
    el fallo como INFRA para activar la alerta de throttling del proveedor.
    """
    raise openai.APIConnectionError(request=Mock())


def mock_format_failure(_client: openai.OpenAI, _text: str) -> Critique:
    """Familia 2 — FORMAT: el modelo devuelve JSON que rompe el esquema.

    Sub-caso A — JSON sintácticamente válido pero semánticamente roto:
    `overall` es string en vez de int, falta `suggestions`, etc.
    Sub-caso B — JSON inválido (truncado, caracteres extra).
    Ambos deben surfacear como `FormatError` y NO reintentarse automáticamente:
    un retry sobre el mismo modelo con el mismo prompt reproducirá el mismo
    fallo de formato — el fix es ajustar `response_format` o el prompt.
    """
    raw = '{"summary": "...", "overall": "five", "justification": "ok"}'
    try:
        return Critique.model_validate_json(raw)
    except ValidationError as exc:
        # Surfacemos el primer error de campo concreto: máxima señal para
        # el equipo que tunea el prompt.
        first = exc.errors()[0]
        raise FormatError(
            f"schema mismatch on field '{first['loc'][0]}': {first['type']}"
        ) from exc


def mock_judgment_failure(client: openai.OpenAI, text: str) -> Critique:
    """Familia 3 — JUDGMENT: Critique válida, juicio que contradice las anclas.

    Esta es la familia más traicionera: el contrato se cumple al 100%, el
    schema pasa, los tipos son correctos — pero el `overall` contradice lo
    que dice la `justification`. Aquí NO hay nada que el retry arregle: el
    problema está río arriba (modelo desalineado o rúbrica mal calibrada).
    El anchor-check del episodio 7 lo detecta y lo cuenta como JUDGMENT.
    """
    return Critique(
        summary=text[:50],
        overall=5,                                  # afirma "excelente"...
        justification="clearly a low-quality response",  # ...pero justifica "bajo"
        suggestions=["rewrite", "shorten"],
    )


# ===========================================================================
# Pipeline: la retry policy es FAMILIA-ESPECÍFICA (no global)
# ===========================================================================

_INFRA_ERRORS: tuple[type[BaseException], ...] = (
    openai.APIError,
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.APITimeoutError,
)


class JudgePipeline:
    """Compone `critique_fn` con la política de retry + telemetría por familia.

    Nota de diseño: el `retry` de tenacity se aplica SOLO a `_call_once` y
    SOLO captura `_INFRA_ERRORS`. FORMAT y JUDGMENT atraviesan el guard sin
    ser reintentados — gastar tokens en reintentar un fallo de juicio es
    exactamente el tipo de coste que el episodio de AWS va a visibilizar.
    """

    def __init__(
        self,
        critique_fn: CritiqueFn,
        stats: JudgeStats | None = None,
        max_infra_retries: int = 3,
    ) -> None:
        self._critique = critique_fn
        self.stats = stats or JudgeStats()
        self._guarded = retry(
            retry=retry_if_exception_type(_INFRA_ERRORS),
            wait=wait_exponential(multiplier=0.1, max=1.0),
            stop=stop_after_attempt(max_infra_retries),
            reraise=True,
        )(self._call_once)

    def evaluate(self, client: openai.OpenAI, text: str) -> Critique:
        try:
            result = self._guarded(client, text)
        except _INFRA_ERRORS:
            self.stats.record("INFRA")
            raise
        except FormatError:
            self.stats.record("FORMAT")
            raise
        # Anchor-check (resumen mínimo del episodio 7): si el `overall` y
        # la `justification` se contradicen, el juicio es sospechoso.
        if self._contradicts_anchors(result):
            self.stats.record("JUDGMENT")
            raise JudgmentError(
                f"anchor mismatch: overall={result.overall} "
                f"but justification='{result.justification[:40]}...'"
            )
        return result

    def _call_once(self, client: openai.OpenAI, text: str) -> Critique:
        return self._critique(client, text)

    @staticmethod
    def _contradicts_anchors(c: Critique) -> bool:
        """Versión mínima del anchor-check del episodio 7."""
        positive = {"good", "excellent", "high", "solid", "strong"}
        negative = {"low", "poor", "bad", "weak", "lacking"}
        j = c.justification.lower()
        if c.overall >= 4 and any(w in j for w in negative):
            return True
        if c.overall <= 2 and any(w in j for w in positive):
            return True
        return False


# ===========================================================================
# Happy path: el mock "bueno" — para contrastar con las tres familias
# ===========================================================================

def mock_good_judge(_client: openai.OpenAI, text: str) -> Critique:
    """Mock de control: el juez trabaja como debería. overall == sentimiento."""
    return Critique(
        summary=text[:50],
        overall=4,
        justification="strong, focused response with good structure",
        suggestions=["trim intro", "add example"],
    )


# ===========================================================================
# Tests: cada mock, una familia, un contador
# ===========================================================================

@pytest.fixture
def fake_client() -> openai.OpenAI:
    # No hay red en tests; basta un objeto que cumpla la interfaz.
    return openai.OpenAI(api_key="sk-test-not-used")


def test_happy_path_no_failure_counted(fake_client):
    pipeline = JudgePipeline(critique_fn=mock_good_judge)
    result = pipeline.evaluate(fake_client, "a perfectly fine text")
    assert result.overall == 4
    assert pipeline.stats.counts_by_reason == {
        "INFRA": 0, "FORMAT": 0, "JUDGMENT": 0,
    }


def test_infra_failure_is_retried_then_counted(fake_client):
    pipeline = JudgePipeline(critique_fn=mock_infra_failure)
    with pytest.raises(openai.APIConnectionError):
        pipeline.evaluate(fake_client, "any text")
    # tenacity llamó al mock 3 veces (stop_after_attempt(3))
    assert pipeline._critique.call_count == 3
    assert pipeline.stats.counts_by_reason == {
        "INFRA": 1, "FORMAT": 0, "JUDGMENT": 0,
    }


def test_format_failure_is_counted_once_not_retried(fake_client):
    pipeline = JudgePipeline(critique_fn=mock_format_failure)
    with pytest.raises(FormatError, match="schema mismatch"):
        pipeline.evaluate(fake_client, "any text")
    # UNA sola llamada — sin retry sobre FORMAT.
    assert pipeline._critique.call_count == 1
    assert pipeline.stats.counts_by_reason["FORMAT"] == 1


def test_judgment_failure_is_counted_once_not_retried(fake_client):
    pipeline = JudgePipeline(critique_fn=mock_judgment_failure)
    with pytest.raises(JudgmentError, match="anchor mismatch"):
        pipeline.evaluate(fake_client, "any text")
    # Una sola llamada — reintentar un juicio desalineado es inútil.
    assert pipeline._critique.call_count == 1
    assert pipeline.stats.counts_by_reason["JUDGMENT"] == 1


def test_failure_families_are_independent(fake_client):
    """Sanity check: cada familia incrementa SOLO su propio contador."""
    for mock_fn, expected in [
        (mock_infra_failure, "INFRA"),
        (mock_format_failure, "FORMAT"),
        (mock_judgment_failure, "JUDGMENT"),
    ]:
        pipeline = JudgePipeline(critique_fn=mock_fn)
        with pytest.raises(Exception):
            pipeline.evaluate(fake_client, "x")
        assert pipeline.stats.counts_by_reason[expected] == 1
        # Las otras dos familias quedan en cero.
        for other in ("INFRA", "FORMAT", "JUDGMENT"):
            if other != expected:
                assert pipeline.stats.counts_by_reason[other] == 0