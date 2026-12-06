# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Práctica de máster (enunciado en `proyecto10.txt`): chatbot RAG que responde sobre el manual del empleado de la empresa ficticia TechSur Software (`data/techsur/`, 6 `.md` + 3 `.pdf`), cita el documento de cada respuesta y contesta "No tengo esa información." si no está. Se construye sobre el RAG **multitenant** del proyecto9: varias empresas guardan sus documentos en una única tabla `fragmentos` de PostgreSQL + pgvector y cada una solo puede recuperar los suyos; `techsur` es un tenant más. Embeddings con OpenAI `text-embedding-3-small` (1536 dims), respuestas con `gpt-4o`.

**Convención: todo en español** (identificadores, comentarios, datos, documentación). Mantenerla.

Referencia detallada (API de cada módulo, flujos, recetas para cambios habituales): [docs/RESUMEN_TECNICO.md](docs/RESUMEN_TECNICO.md). Si un cambio altera el comportamiento, actualizar también ese documento y `README.md`.

## Comandos

```bash
cp .env.example .env                              # poner OPENAI_API_KEY
docker compose up -d                              # PG16 + pgvector en localhost:5434 (el 5433 es del proyecto9); schema.sql SOLO con el volumen vacío
docker compose down -v && docker compose up -d    # reinicio total y reaplicación de schema.sql
docker compose exec -T db psql -U postgres -d rag < schema.sql   # reaplicar el esquema sin borrar datos (idempotente)
uv sync
uv run python seed_data.py                        # ingesta data/<empresa_id>/*.{md,txt,pdf} (idempotente; llama a OpenAI)
uv run python chat.py [--empresa techsur] [--detalle]   # chat interactivo (pantalla de la captura de entrega)
uv run python rag_service.py [--empresa techsur] "pregunta"
uv run python ingest.py --empresa techsur doc.pdf
uv run python test_chatbot.py                     # las 5 preguntas → resultados/conversacion_5_preguntas.txt
uv run python test_isolation.py                   # informe → resultados/prueba_aislamiento.txt; exit 1 si falla algo
uv run pytest -v                                  # todas (aislamiento + chatbot)
uv run pytest -v -k rls                           # una sola prueba; -k cinco = las 5 preguntas
```

Las pruebas necesitan la BD levantada y con datos (`conftest.py` hace `pytest.fail` si no). `test_rls_directa`, `test_rendimiento_busqueda` y `test_extraer_texto_pdf` no usan OpenAI; las demás se omiten sin `OPENAI_API_KEY`. No hay linter configurado.

## Arquitectura

Cadena de módulos sin ciclos: `db.py ← ingest.py ← rag_service.py ← {test_isolation.py, test_chatbot.py, chat.py}`; `seed_data.py` usa `db` + `ingest`; `conftest.py` usa `db`.

- `schema.sql`: tablas `empresas` (catálogo, sin RLS) y `fragmentos`, política RLS `aislamiento_multi_tenant` (`USING` + `WITH CHECK` sobre `app.current_empresa_id` con `NULLIF`, falla cerrada), índices B-Tree + HNSW, función `buscar_fragmentos_similares` y rol `rag_app`.
- `db.sesion_tenant(conn, empresa_id)`: context manager que abre una transacción y fija con `set_config(..., true)` el tenant, `hnsw.ef_search` y `hnsw.iterative_scan`. Todo acceso a `fragmentos` pasa por aquí; fuera de él la RLS devuelve 0 filas (diseño, no error).
- `ingest.extraer_texto`: `.md`/`.txt` directo, `.pdf` con pypdf. La metadata guarda `documento` (stem, clave del `DELETE` idempotente) y `archivo` (nombre con extensión, el que se cita).
- `ingest.ingestar_documento`: trocea por palabras (~400, máx 500, solapamiento 50), genera embeddings en lote **fuera** de la transacción y luego hace `DELETE` + `INSERT` del documento (idempotente por `metadata->>'documento'`).
- `rag_service.responder_consulta_rag`: recupera `TOP_K=4`, descarta los de similitud < `UMBRAL_SIMILITUD` (si no queda ninguno devuelve `RESPUESTA_SIN_INFO` sin llamar al LLM), pide al LLM JSON `{respuesta, fuentes}` y solo acepta fuentes que estén entre los fragmentos del contexto. Devuelve `RespuestaRAG` (no `str`) con `fuentes`, `sin_informacion`, fragmentos y latencias (`ms_busqueda_bd` debe ser < 100 ms). `texto_con_fuentes()` añade la línea `Fuente: …`.
- Las similitudes de fragmentos relevantes y no relevantes se solapan (≈0,41-0,45 en ambos), así que el umbral solo filtra lo claramente ajeno: el "sin información" de los casos dudosos lo decide el LLM. Al tocar umbral, prompt o documentos, ejecutar `test_chatbot.py` (imprime las similitudes).
- `test_isolation.py`: funciones `prueba_*(conn, log)` reutilizadas como script (informe) y como tests pytest. Detecta fugas con `CANARIOS`: cadenas normalizadas (minúsculas, sin tildes) exclusivas de los documentos de cada empresa.

## Invariantes (no romper)

1. **Tres barreras de aislamiento independientes**, no eliminar ninguna aunque parezca redundante: filtro `WHERE empresa_id = p_empresa_id` + `validar_empresa_id`; RLS con `FORCE` + rol `rag_app` sin privilegios; comprobación en Python (`FugaDeDatosError`) antes de pasar nada al LLM.
2. **`conectar()` usa `autocommit=True`**: si no, `conn.transaction()` sería un savepoint y el tenant sobreviviría al bloque.
3. **No usar `SET LOCAL x = %s`** (psycopg 3 enlaza parámetros en el servidor y `SET` no los admite): usar `SELECT set_config(nombre, %s, true)`.
4. **`DATABASE_URL` siempre con `rag_app`**, nunca `postgres` (el superusuario se salta la RLS incluso con `FORCE`).
5. **Funciones SQL que leen datos de tenant: `SECURITY INVOKER`.** `rag_app` no tiene `UPDATE` sobre `fragmentos`; añadir el `GRANT` en `schema.sql` si hace falta.
6. **Dimensión 1536** en la tabla, la firma de la función, `ingest.DIMENSIONES` y `vector_aleatorio` de las pruebas. Cambiar la firma de la función exige `DROP FUNCTION` y nuevo `GRANT EXECUTE`.
7. **El `empresa_id` lo decide la aplicación**, nunca el texto de la pregunta ni el LLM.
8. **`EMPRESAS` está duplicada** en `test_isolation.py` y `conftest.py`: mantenerlas iguales. Al añadir empresa: fila en `empresas` (y en el `INSERT` de `schema.sql`), carpeta `data/<empresa_id>/` (el nombre de carpeta ES el id), y canarios.
9. **Canarios únicos**: cada cadena de `CANARIOS[x]` solo puede aparecer (normalizada) en `data/x/` (p. ej. ningún otro documento puede decir "22 días"). Si se tocan documentos o canarios, verificar con el script de la sección 6 de `docs/RESUMEN_TECNICO.md`.
10. Ningún documento de `techsur` puede tratar el aparcamiento: es la pregunta "sin información" de `test_chatbot.CASOS`.
11. La prueba cruzada exige que Clínica Sonrisa recupere `protocolo_muela_juicio` en el top-3 y que su respuesta contenga "22" y "articaina"/"anestesia": cambios en troceado, `TOP_K` o prompt pueden romperla.
