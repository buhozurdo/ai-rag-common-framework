# Guía de migración: de v0.18 a la línea actual (v0.27.x)

Esta guía explica qué cambió entre **v0.18.0** y la versión actual del paquete (**0.27.1**), y qué tienes que hacer en tu proyecto para adoptarlo. Está escrita para equipos que ya usan el framework en producción y quieren subir sin sorpresas.

> **Nota sobre el número de versión.** El tracker plantea esta migración como "v0.18 → v1.0", porque la épica de GA se llama `v1.0.0 Production GA & Enterprise MVP`. Todavía **no existe una release v1.0.0** en este repositorio. El paquete está en `0.27.1`. Esta guía describe los cambios reales del CHANGELOG. Cuando se publique v1.0.0, revisa la sección de "Cambios de comportamiento" contra sus notas de release.

## 1. Resumen de cambios que pueden romper tu código

| Área | Antes (v0.18) | Ahora | Acción |
|---|---|---|---|
| Aprobación de herramientas | Un `@tool(requires_approval=True)` se podía ejecutar sin aprobación si llamabas directamente a la función. | `Tool.execute()` y `ToolRegistry.execute()` lanzan `ToolApprovalRequiredError` si falta `approved=True`. | Pasa `approved=True` solo después de aprobar, o usa un hook de aprobación. |
| Intérprete de código | `CodeInterpreter` ejecutaba cualquier código Python. | `safe_mode=True` por defecto: un análisis AST bloquea `os.system`, `os.popen`, `subprocess`, `pty`, `multiprocessing`, `ctypes` y `socket`. Las variables de entorno con claves y secretos se eliminan del proceso hijo. | Si necesitas esas primitivas, evalúa `safe_mode=False` con una justificación documentada y aislamiento a nivel de contenedor. |
| Autenticación MCP | El endpoint MCP se montaba sin autenticación si no configurabas una clave. | `mount_mcp_to_fastapi(..., enforce_auth=True)` rechaza el arranque si no hay `api_key`. Los scopes WebSocket también se protegen. | Pasa `mcp_api_key` y activa `enforce_auth=True` en producción. |
| Rutas RAG | Sin autenticación ni límites de tamaño. | `rag_api_key` exige `Authorization: Bearer` o `X-API-Key`. Los modelos de request tienen `max_length`; los chunks de ingesta están limitados a 100.000 caracteres y el total a 10 millones. | Define `rag_api_key` y revisa que tus payloads respeten los límites. |
| Aprobación HITL | Un error en el hook de aprobación podía dejar pasar la herramienta. | Fail-close: un error, una respuesta mal formada o argumentos modificados no válidos bloquean la ejecución. | Asegúrate de que tu hook devuelve una decisión válida. |
| Rutas de archivos | Con `base_dir=None`, las rutas absolutas podían salir del directorio de trabajo. | Sin `base_dir`, la lectura y escritura quedan restringidas al directorio de trabajo y al temporal del sistema. | Pasa `base_dir` explícitamente en `SQLiteVectorStore` y en los stores de archivos. |
| URLs de proveedores | Cualquier `base_url` se aceptaba. | Se validan contra SSRF (rangos privados, loopback y metadata de nube bloqueados). | Usa endpoints públicos o revisa tu configuración de red. |
| CORS | Podía combinarse `*` con credenciales. | Las credenciales solo se habilitan con orígenes explícitos. | Enumera tus orígenes en `cors_origins`. |
| Checkpoints de workflows | Los números de `step` se reiniciaban al reanudar. | Los números de `step` siguen aumentando en ejecuciones reanudadas. | Si usas `step` para indexar, actualiza esa lógica. |
| Parámetros obsoletos | Sin aviso. | `@deprecated` y `warn_deprecated_parameter` emiten `FrameworkDeprecationWarning` con el reemplazo. | Revisa la salida de tus tests por `FrameworkDeprecationWarning` y actualiza los parámetros indicados. |

## 2. Cambios nuevos que conviene adoptar

- **Endpoints de RAG**: `POST /rag/query`, `POST /rag/query/stream`, `POST /rag/retrieve`, `POST /rag/ingest`, `GET /rag/collections` y `DELETE /rag/collections/{name}`. Los errores usan un formato estable: `{"error": "<código>", "message": "..."}`.
- **Límite de tasa** por clave o por IP: `rag_rate_limit_requests` y `rag_rate_limit_window_seconds`. Es local al proceso; con varias réplicas, aplícalo también en el gateway.
- **Workflows con interrupciones**: `StateGraph(interrupt_before=[...], interrupt_after=[...])` pausa la ejecución, guarda un checkpoint y devuelve `WorkflowResult` con `interrupted`.
- **Evaluación con LLM como juez**: `RAGTriadEvaluator` acepta `EvaluationMode` y `LLMJudgeVerdict`.
- **Pipeline de release**: `release.yml` es el único workflow de publicación y el CI prueba Python 3.11, 3.12 y 3.13.
- **Contenedores y Kubernetes**: `Dockerfile`, `docker-compose.yml` y `deploy/kubernetes/` (ver el README, sección Deployment).

## 3. Pasos de migración

1. **Fija la versión.** Cambia tu dependencia a `ai-rag-common-framework==0.27.1` (o la que corresponda) y reconstruye tu entorno.
2. **Ejecuta tus tests y revisa los avisos.** Busca `FrameworkDeprecationWarning` en la salida de pytest para encontrar parámetros obsoletos antes de que se eliminen.
3. **Revisa las herramientas.** Busca `@tool(..., requires_approval=True)` y confirma que el flujo de aprobación pasa `approved=True` solo tras una aprobación real.
4. **Revisa la configuración de seguridad:**
   - `create_app(rag_api_key=..., cors_origins=[...])`
   - `create_app(mcp_server=..., mcp_api_key=...)` con `enforce_auth=True` en producción
   - `base_dir` explícito en los stores de archivos
5. **Revisa los payloads.** Si tus clientes envían más de 100.000 caracteres por chunk o más de 10 millones en total, divídelos.
6. **Ejecuta el harness de estrés** (`benchmarks/stress_test.py`) con el perfil de tu carga y guarda los resultados con la versión.
7. **Despliega en staging** con las imágenes de `Dockerfile`. Verifica `/healthz`, `/readyz` y `/metrics`.
8. **Despliega en producción** con una estrategia de rollout gradual y un plan de rollback a la versión anterior.

## 4. Blueprint de adopción en producción

| Capa | Recomendación |
|---|---|
| Configuración | `FRAMEWORK_ENV=production`, `LOG_LEVEL=INFO`. Un proveedor principal y al menos uno de respaldo (`FallbackLLMClient`). |
| Secretos | Claves y DSN en un gestor de secretos o en Kubernetes Secrets. Nunca en la imagen ni en el repositorio. Las claves son `SecretStr`: usa `.get_secret_value()`. |
| Almacenamiento | `SQLiteVectorStore` para un solo nodo. `PostgresVectorStore` con pgvector para varias réplicas o escrituras concurrentes. |
| Seguridad | `rag_api_key`, `enforce_auth=True` para MCP, `cors_origins` explícitos, `PromptGuardrail` en la entrada y `PIISanitizer` para datos personales. |
| Resiliencia | `FallbackLLMClient` con circuit breaker. `SemanticCache` para reducir llamadas duplicadas. |
| Observabilidad | Endpoint `/metrics` para Prometheus, `TokenCostTracker` para costo por modelo, `/healthz` y `/readyz` en los probes. |
| Capacidad | Ejecuta `benchmarks/stress_test.py` en hardware de producción. No uses las cifras de un portátil como SLA. |
| Despliegue | Imagen con tag inmutable, rollout gradual, PodDisruptionBudget, rollback documentado. |

## 5. Caso de estudio: Infinity Lead

> **Pendiente de completar por el equipo.** El tracker pide un caso de estudio de adopción en Infinity Lead. Esta sección no tiene datos de ese proyecto, y no los inventamos. Completa con:
>
> - Versión de origen y versión destino.
> - Configuración de proveedores y de almacenamiento.
> - Problemas encontrados durante la migración y cómo se resolvieron.
> - Métricas antes y después (latencia, errores, costo).

## 6. Preguntas frecuentes

**¿Tengo que cambiar mis llamadas a `RAGEngine`?** Normalmente no. Las firmas públicas se mantienen. Revisa los avisos de `FrameworkDeprecationWarning`.

**¿Por qué mi herramienta ya no se ejecuta?** Si tiene `requires_approval=True`, necesita `approved=True` o un hook de aprobación que devuelva una decisión válida.

**¿Por qué el intérprete rechaza mi código?** El análisis AST de `safe_mode` bloquea primitivas de procesos y sockets. Reescribe el código o, si es necesario, documenta una excepción.
