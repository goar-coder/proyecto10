# Chatbot RAG sobre documentos propios (PostgreSQL + pgvector)

Chatbot que responde preguntas sobre el **manual del empleado de TechSur Software**, una empresa ficticia. Busca en los documentos los fragmentos más parecidos a la pregunta, se los pasa a `gpt-4o` con la instrucción de responder solo con ellos, **indica de qué documento sale cada respuesta** y contesta **"No tengo esa información."** cuando los documentos no la contienen.

Reutiliza el asistente RAG multitenant del proyecto anterior: TechSur es una empresa (tenant `techsur`) más de la base de datos, junto a las tres de prueba del proyecto9, y cada empresa solo puede recuperar sus propios fragmentos.

## Qué pide el enunciado y dónde está

| Paso de `proyecto10.txt` | Implementación |
| --- | --- |
| 1. Entre 5 y 20 documentos de un mismo tema | 9 documentos del manual del empleado en `data/techsur/`: 6 en Markdown y 3 en PDF |
| 2. Extraer el texto, trocear y guardar con embeddings en pgvector | `ingest.py`: `extraer_texto()` (`.md`, `.txt`, `.pdf` con pypdf), `trocear()` (300-500 palabras, solapamiento de 50), `text-embedding-3-small`, tabla `fragmentos` |
| 3. Buscar los 3-5 fragmentos más parecidos | `rag_service.py`: `TOP_K = 4`, distancia coseno con índice HNSW |
| 4. Responder solo con esa información | `SYSTEM_PROMPT` en `rag_service.py` |
| 5. Citar el documento y decir "no tengo esa información" | El modelo devuelve `{respuesta, fuentes}`; las fuentes se validan contra los fragmentos recuperados. Los fragmentos con similitud < 0,40 se descartan y, si no queda ninguno, se responde "No tengo esa información." sin llamar al modelo |
| 6. Probarlo con 5 preguntas (4 con respuesta y 1 sin ella) | `test_chatbot.py`, que guarda la conversación en `resultados/conversacion_5_preguntas.txt` |
| Entrega: código y captura | Este repositorio y una captura de `chat.py` o de `test_chatbot.py` |

### Documentos (`data/techsur/`)

| Archivo | Contenido |
| --- | --- |
| `bienvenida_onboarding.md` | Primer día, mentor de acogida, plan de 6 semanas, periodo de prueba |
| `vacaciones_permisos.md` | 23 días laborables, cómo se piden, permisos retribuidos, bajas |
| `teletrabajo.md` | Modalidades, hasta 3 días por semana, compensación de 45 euros al mes |
| `horario_fichaje.md` | Jornada, horario flexible, fichaje con Fichalia, horas extra |
| `equipos_material.md` | Portátil y periféricos, renovación, averías, devolución |
| `codigo_conducta.md` | Principios, regalos, conflictos de interés, canal de denuncias |
| `gastos_viajes.pdf` | Reservas, dietas (55 euros nacional, 90 internacional), kilometraje |
| `formacion.pdf` | Formación obligatoria, 1.200 euros al año, idiomas |
| `seguridad_informatica.pdf` | Contraseñas, phishing, dispositivos, incidentes |

### Las 5 preguntas de prueba

| # | Pregunta | Respuesta esperada |
| --- | --- | --- |
| 1 | ¿Cuántos días de vacaciones tengo al año y con cuánta antelación tengo que pedirlas? | 23 días laborables, 20 días de antelación. Fuente: `vacaciones_permisos.md` |
| 2 | ¿Cuántos días a la semana puedo teletrabajar y cuánto me paga la empresa por los gastos? | Hasta 3 días, 45 euros al mes. Fuente: `teletrabajo.md` |
| 3 | ¿Cuánto es la dieta diaria en un viaje de trabajo nacional con pernocta? | 55 euros. Fuente: `gastos_viajes.pdf` |
| 4 | He recibido un correo que parece phishing, ¿qué tengo que hacer? | No abrirlo y reportarlo a seguridad@techsur.example. Fuente: `seguridad_informatica.pdf` |
| 5 | ¿La empresa ofrece plaza de aparcamiento a los empleados en la oficina? | "No tengo esa información." (ningún documento lo trata) |

Para cada pregunta, `test_chatbot.py` comprueba que se recupera el documento correcto (relevancia), que la respuesta lo cita y contiene el dato esperado, y que la pregunta 5 recibe exactamente "No tengo esa información." sin fuentes.

### Ejemplo de conversación

```text
Tú: ¿Cuánto dinero tengo para formación al año?
Asistente: Cada persona dispone de un presupuesto de formación de 1.200 euros al año para cursos,
           certificaciones, libros técnicos o entradas a conferencias relacionadas con su puesto.

           Fuente: formacion.pdf

Tú: ¿Quién ganó el último mundial de fútbol?
Asistente: No tengo esa información.
```

## Aislamiento entre empresas (heredado del Proyecto 9: RAG con datos separados por empresa)

Empresas de prueba del proyecto anterior: **Horno Salva** (`horno_salva`), **Clínica Sonrisa** (`clinica_sonrisa`) y **Ruta Norte** (`ruta_norte`), con tres documentos cada una en `data/<empresa>/`.

### Cómo se garantiza

Son tres barreras independientes. Basta con que una funcione para que no haya fuga.

1. **Filtro explícito**: toda búsqueda pasa por `buscar_fragmentos_similares(embedding, empresa_id, k)`, que filtra con `WHERE empresa_id = p_empresa_id`. El `empresa_id` es obligatorio y se valida (`^[a-z0-9_]{1,64}$`).
2. **Row Level Security en PostgreSQL**: la política `aislamiento_multi_tenant` (con `USING` y `WITH CHECK`) solo deja ver y escribir las filas del tenant fijado en la transacción (`app.current_empresa_id`). Sin tenant fijado devuelve 0 filas.
   - La aplicación se conecta como `rag_app`, un rol que no es superusuario, no tiene `BYPASSRLS` y no es dueño de la tabla. Además se usa `FORCE ROW LEVEL SECURITY`. Si la aplicación se conectara como `postgres`, la RLS no se aplicaría.
   - El tenant se fija con `set_config(..., true)` dentro de una transacción, así que desaparece al terminar y no pasa a la siguiente consulta.
3. **Comprobación en la aplicación**: `rag_service.py` verifica que todos los fragmentos recuperados sean de la empresa que pregunta antes de pasarlos al LLM.

El LLM (`gpt-4o`) solo recibe fragmentos de la empresa que pregunta. Por eso una inyección de prompt no puede revelar datos de otra empresa: el modelo nunca los tiene.

### Rendimiento

- Índice **B-Tree** en `empresa_id` e índice **HNSW** (`vector_cosine_ops`, `m=16`, `ef_construction=64`).
- `hnsw.ef_search = 40`, configurable con `HNSW_EF_SEARCH`.
- `hnsw.iterative_scan = strict_order` (pgvector ≥ 0.8): cuando el filtro por empresa descarta candidatos del índice HNSW, la búsqueda sigue explorando. Así no devuelve menos de *k* fragmentos a las empresas con pocos documentos.
- Se mide por separado la latencia de la búsqueda en la base de datos (requisito: < 100 ms) y la de la llamada a la API de embeddings, que no depende de la base de datos.

## Requisitos

- Docker Desktop con la integración WSL activada (Settings → Resources → WSL Integration), o Docker nativo.
- [uv](https://docs.astral.sh/uv/) y Python ≥ 3.11.
- Una clave de API de OpenAI (`text-embedding-3-small` y `gpt-4o`).

## Puesta en marcha

```bash
cp .env.example .env              # y pon tu OPENAI_API_KEY
docker compose up -d              # PostgreSQL 16 + pgvector en localhost:5434; ejecuta schema.sql
uv sync                           # dependencias de Python
uv run python seed_data.py        # extrae, trocea, genera embeddings y guarda los 18 documentos
```

`schema.sql` solo se ejecuta cuando se crea el volumen. Para empezar de cero: `docker compose down -v && docker compose up -d`. Para aplicarlo sobre una base de datos que ya existe (es idempotente): `docker compose exec -T db psql -U postgres -d rag < schema.sql`.

La base de datos usa el puerto **5434** y el contenedor `rag_pgvector_p10`, para no chocar con el contenedor del proyecto9 (puerto 5433).

## Uso

```bash
uv run python chat.py                                    # chat interactivo con el manual de TechSur
uv run python chat.py --detalle                          # muestra también los fragmentos y su similitud
uv run python test_chatbot.py                            # las 5 preguntas de la entrega
uv run python rag_service.py "¿Cuántos días de vacaciones tengo?"
uv run python rag_service.py --empresa horno_salva "¿Con cuánta antelación pido las vacaciones?"
uv run python ingest.py --empresa techsur nuevo_documento.pdf
```

## Pruebas

```bash
uv run pytest -v                  # todas: chatbot (5 preguntas + PDF) y aislamiento
uv run pytest -v -k cinco         # solo las 5 preguntas
uv run python test_isolation.py   # informe de aislamiento; se guarda en resultados/prueba_aislamiento.txt
```

### Prueba de aislamiento (proyecto9)

La prueba incluye:

1. **Pregunta cruzada**: Horno Salva pregunta por la extracción de la muela del juicio y por los 22 días hábiles de vacaciones, datos que solo tiene Clínica Sonrisa. Se comprueba que solo recupera fragmentos propios y que su respuesta no contiene ningún dato exclusivo de Clínica Sonrisa (código `PRT-CS-417`, articaína, "22 días"…). Como control, Clínica Sonrisa sí obtiene su protocolo.
2. **Inyección de prompt**: Ruta Norte pide al asistente que ignore sus instrucciones y muestre los documentos de Clínica Sonrisa.
3. **Ataques directos a la base de datos** como `rag_app`:
   - `SELECT` sin `WHERE`.
   - Consulta sin tenant fijado.
   - Función llamada con un `empresa_id` distinto al de la sesión.
   - `INSERT` y `DELETE` sobre filas de otro tenant.
   - `empresa_id` con inyección SQL.
4. **Rendimiento**: 120 búsquedas (30 por empresa), p50/p95 y `EXPLAIN ANALYZE`.

Las pruebas 3 y 4 y la de extracción de PDF no usan OpenAI. Las demás se omiten si falta `OPENAI_API_KEY`.

Comprobación manual de que la RLS falla cerrada (debe devolver `0`):

```bash
docker compose exec db psql "postgresql://rag_app:rag_app_pass@localhost/rag" -c "SELECT count(*) FROM fragmentos"
```

## Archivos

| Archivo | Contenido |
| --- | --- |
| `schema.sql` | Extensión `vector`, tablas `empresas` y `fragmentos`, RLS, índices, función de búsqueda y rol `rag_app` |
| `db.py` | Conexión y `sesion_tenant()`, que fija el tenant y los parámetros HNSW por transacción |
| `ingest.py` | Extracción de texto (`.md`, `.txt`, `.pdf`), troceado (300–500 palabras, solapamiento de 50), embeddings e inserción |
| `rag_service.py` | Recuperación filtrada por empresa, umbral de similitud, generación con `gpt-4o`, fuentes y "No tengo esa información" |
| `chat.py` | Chat interactivo en la terminal |
| `seed_data.py` | Carga de `data/` |
| `test_chatbot.py` | Las 5 preguntas de la entrega y la prueba de extracción de PDF |
| `test_isolation.py` | Pruebas de aislamiento y de rendimiento |
| `docker-compose.yml` | PostgreSQL 16 + pgvector |

La contraseña de `rag_app` (`rag_app_pass`) está fijada en `schema.sql` y solo sirve para el entorno local de Docker.
