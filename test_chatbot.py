"""Paso 6 del proyecto10: el chatbot responde 5 preguntas sobre el manual del empleado.

4 preguntas tienen la respuesta en los documentos de TechSur Software y 1 no.
Se comprueba que:
  - se recupera el documento que contiene la respuesta (relevancia),
  - la respuesta cita ese documento como fuente y contiene el dato correcto,
  - la pregunta sin respuesta recibe "No tengo esa información." y ninguna fuente.

Dos formas de ejecutarlo:
    python test_chatbot.py   -> conversación legible (para la captura) que se guarda
                                también en resultados/conversacion_5_preguntas.txt
    pytest -v                -> las mismas comprobaciones como tests
"""

import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pytest

from db import conectar
from ingest import extraer_texto
from rag_service import (RESPUESTA_SIN_INFO, TOP_K, UMBRAL_SIMILITUD, RespuestaRAG,
                         nombre_archivo, responder_consulta_rag)

EMPRESA = "techsur"
DIRECTORIO_DATOS = Path(__file__).parent / "data" / EMPRESA


@dataclass
class Caso:
    pregunta: str
    archivo_esperado: str | None      # None = la respuesta NO está en los documentos
    datos_esperados: tuple[str, ...] = ()  # cadenas que deben aparecer en la respuesta


CASOS = [
    Caso("¿Cuántos días de vacaciones tengo al año y con cuánta antelación tengo que pedirlas?",
         "vacaciones_permisos.md", ("23", "20")),
    Caso("¿Cuántos días a la semana puedo teletrabajar y cuánto me paga la empresa por los gastos?",
         "teletrabajo.md", ("3", "45")),
    Caso("¿Cuánto es la dieta diaria en un viaje de trabajo nacional con pernocta?",
         "gastos_viajes.pdf", ("55",)),
    Caso("He recibido un correo que parece phishing, ¿qué tengo que hacer?",
         "seguridad_informatica.pdf", ("seguridad@techsur.example",)),
    Caso("¿La empresa ofrece plaza de aparcamiento a los empleados en la oficina?", None),
]

requiere_openai = pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"), reason="Falta OPENAI_API_KEY en .env"
)


def comprobar_caso(caso: Caso, res: RespuestaRAG) -> None:
    """Lanza AssertionError si la respuesta no cumple lo esperado."""
    recuperados = [nombre_archivo(f) for f in res.recuperacion.fragmentos]
    if caso.archivo_esperado is None:
        assert res.sin_informacion, f"Debía responder '{RESPUESTA_SIN_INFO}' y respondió: {res.respuesta}"
        assert res.respuesta == RESPUESTA_SIN_INFO
        assert not res.fuentes, f"Una respuesta sin información no debe citar fuentes: {res.fuentes}"
        return
    assert caso.archivo_esperado in recuperados, \
        f"No se recuperó {caso.archivo_esperado}; se recuperaron {recuperados}"
    assert not res.sin_informacion, "Respondió que no tiene la información, pero sí está."
    assert caso.archivo_esperado in res.fuentes, \
        f"La respuesta no cita {caso.archivo_esperado} como fuente (fuentes: {res.fuentes})"
    faltan = [d for d in caso.datos_esperados if d not in res.respuesta]
    assert not faltan, f"Faltan datos esperados en la respuesta: {faltan}"


def mostrar_turno(i: int, caso: Caso, res: RespuestaRAG, log=print) -> None:
    log(f"[{i}] Tú: {caso.pregunta}")
    log("    Asistente: " + res.texto_con_fuentes().replace("\n", "\n               "))
    log("    (fragmentos recuperados, umbral de similitud "
        f"{UMBRAL_SIMILITUD:.2f}; búsqueda en BD {res.recuperacion.ms_busqueda_bd:.1f} ms)")
    for f in res.recuperacion.fragmentos:
        marca = "usado" if f.similitud >= UMBRAL_SIMILITUD else "descartado"
        log(f"      · {nombre_archivo(f):<28} #{f.metadata.get('chunk')}  "
            f"similitud {f.similitud:.3f}  {marca}")


# ---------------------------------------------------------------------------
# Tests de pytest (fixture `conn` en conftest.py)
# ---------------------------------------------------------------------------

def test_extraer_texto_pdf():
    """La ingesta extrae el texto (con tildes) de los PDF. No usa OpenAI."""
    texto = extraer_texto(DIRECTORIO_DATOS / "gastos_viajes.pdf")
    assert "Gastos y viajes de trabajo" in texto
    assert "TS-GV-250" in texto and "55 euros" in texto
    with pytest.raises(ValueError):
        extraer_texto(Path("documento.docx"))


@requiere_openai
@pytest.mark.parametrize("caso", CASOS, ids=lambda c: c.archivo_esperado or "sin_informacion")
def test_cinco_preguntas(conn, caso):
    res = responder_consulta_rag(conn, EMPRESA, caso.pregunta, verbose=False)
    mostrar_turno(0, caso, res)
    comprobar_caso(caso, res)


# ---------------------------------------------------------------------------
# Ejecución como script (conversación para la captura)
# ---------------------------------------------------------------------------

def main() -> int:
    if not os.environ.get("OPENAI_API_KEY"):
        print("Falta OPENAI_API_KEY en .env")
        return 1
    lineas: list[str] = []

    def log(texto: str = "") -> None:
        print(texto)
        lineas.append(texto)

    log("=" * 78)
    log(f" CHATBOT RAG — Manual del empleado de TechSur Software — {datetime.now():%Y-%m-%d %H:%M}")
    log(f" 5 preguntas: 4 con respuesta en los documentos y 1 sin ella (top-{TOP_K})")
    log("=" * 78 + "\n")

    resultados = []
    with conectar() as conn:
        for i, caso in enumerate(CASOS, start=1):
            res = responder_consulta_rag(conn, EMPRESA, caso.pregunta, verbose=False)
            mostrar_turno(i, caso, res, log)
            try:
                comprobar_caso(caso, res)
                resultados.append((caso, None))
                log("    ✔ OK\n")
            except AssertionError as e:
                resultados.append((caso, str(e)))
                log(f"    ✘ FALLO: {e}\n")

    log("=" * 78 + "\n RESUMEN\n" + "=" * 78)
    for i, (caso, error) in enumerate(resultados, start=1):
        tipo = f"fuente esperada: {caso.archivo_esperado}" if caso.archivo_esperado \
            else "fuera de los documentos"
        log(f"  [{'OK' if error is None else 'FALLO':^5}] {i}. {tipo}")
    fallos = sum(error is not None for _, error in resultados)
    log("\n" + ("✅ Las 5 preguntas se responden correctamente." if not fallos
                else f"✘ {fallos} pregunta(s) con fallos."))

    salida = Path(__file__).parent / "resultados" / "conversacion_5_preguntas.txt"
    salida.parent.mkdir(exist_ok=True)
    salida.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"\n(Conversación guardada en {salida})")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
