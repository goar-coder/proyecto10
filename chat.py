"""Chat interactivo en la terminal con el asistente RAG.

Uso:
    python chat.py                       # manual del empleado de TechSur Software
    python chat.py --empresa ruta_norte  # cualquier otra empresa registrada

Escribe tu pregunta y pulsa Intro. Para terminar: "salir" o Ctrl-D.
"""

import argparse

from db import conectar
from rag_service import responder_consulta_rag, _nombre_empresa

SALIR = {"salir", "exit", "quit"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat con el asistente de documentación.")
    parser.add_argument("--empresa", default="techsur")
    parser.add_argument("--detalle", action="store_true",
                        help="muestra los fragmentos recuperados y su similitud")
    args = parser.parse_args()

    with conectar() as conn:
        nombre = _nombre_empresa(conn, args.empresa)
        print(f"Asistente de documentación de {nombre}. Escribe 'salir' para terminar.\n")
        while True:
            try:
                pregunta = input("Tú: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not pregunta:
                continue
            if pregunta.lower() in SALIR:
                break
            res = responder_consulta_rag(conn, args.empresa, pregunta, verbose=False)
            print("Asistente: " + res.texto_con_fuentes().replace("\n", "\n           "))
            if args.detalle:
                for f in res.recuperacion.fragmentos:
                    print(f"  · {f.metadata.get('archivo') or f.metadata.get('documento')} "
                          f"#{f.metadata.get('chunk')} similitud {f.similitud:.3f}")
            print()


if __name__ == "__main__":
    main()
