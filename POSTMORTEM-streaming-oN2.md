# Post-mortem: runaway de CPU/RAM en transcripción por streaming (O(N²) en parakeet.cpp)

**Periodo:** 2026-06-23 → 2026-06-29
**Componentes:** `parakeet.cpp` (upstream, `mudler/parakeet.cpp`) · `parakeet-server` (contenedor de ASR) · `turbo-whisper` (cliente de dictado)
**Resultado:** bug de raíz arreglado (TDD), desplegado en producción y contribuido upstream — PR [#39](https://github.com/mudler/parakeet.cpp/pull/39), issue [#44](https://github.com/mudler/parakeet.cpp/issues/44).

---

## 1. Síntoma

El PC con los ventiladores a tope. Un core clavado y la RAM subiendo. El culpable
NO era la app de trabajo:

- Proceso `python3 server.py` dentro del contenedor `parakeet-server` (Podman):
  **~73-94 % de un core**, **19 h 48 m de CPU acumulada**, RAM **2 GB → 5,78 GB**
  en ~21 h.
- En los logs: **75 conexiones de streaming abiertas, 73 cerradas**. Una sesión
  abierta el **22-jun 11:47** que **nunca cerró** (su handler quedó girando ~21 h
  hasta el reinicio del 23-jun 08:52).
- El hilo caliente estaba en **espacio de usuario** (`syscall=running`, no bloqueado
  en el socket) → cómputo nativo, no espera de I/O.

## 2. Diagnóstico (cadena causal)

```
turbo-whisper (cliente)  --WS PCM-->  parakeet-server (server.py)  --ctypes-->  libparakeet.so
                                                                                 pk::StreamingSession  ← RAÍZ (upstream)
```

El motor `parakeet-cpp` (ggml + Vulkan sobre la iGPU) carga el modelo streaming
Nemotron. En cada chunk de audio, `StreamingSession::feed_mel_chunk`:

- `process_emitted()` → `detokenize(pieces, non_special_)` sobre **TODOS** los
  tokens no especiales acumulados.
- `regroup_words()` → `group_words(word_tokens_, …)` sobre **TODOS** los word-tokens
  acumulados.

Ninguno de esos buffers se poda entre frases (el reset de `<EOU>`/`<EOB>` solo
limpia el estado LSTM del decoder). → **coste por chunk crece con toda la sesión =
O(N²)**, y las asignaciones que crecen disparan el RSS. La memoria que crece (no un
bucle infinito) fue la pista clave: estaba *procesando* historial cada vez mayor.

## 3. Causa raíz

`mudler/parakeet.cpp` @ `b8012f1`, `src/streaming.cpp` — `process_emitted` (l.90) y
`regroup_words` (l.210). Es **upstream**, no código nuestro.

## 4. El arreglo — tres capas

### A. Nativo (la raíz) — `parakeet.cpp/src/streaming.{cpp,hpp}`
Hacer ambos pasos **incrementales**, con salida **byte-idéntica**:

- **Texto:** `detokenize` es *prefix-estable* (concat por token + `▁`→espacio, y el
  strip de un único espacio inicial solo toca el byte 0). Se detokeniza **solo los
  tokens nuevos** y se concatena a `text_`, en vez de reconstruir todo.
- **Palabras:** se reagrupa **solo la cola abierta** (`word_tokens_` desde el último
  inicio de palabra `▁`), conservando las ya finalizadas. `group_words` parte en
  `▁`-word-starts y sus efectos cruzados (lookahead de 1 token, puntuación que se
  pega hacia atrás) nunca cruzan ese límite, así que
  `group_words([0,c)) ++ group_words([c,end)) == group_words([0,end))`.

Sin cambio de contrato público (`text()`, `tokens()`, `take_new_text()`,
`drain_words()`, `drain_events()` idénticos). De O(N) por chunk a **O(1)
amortizado**.

**TDD:** test `tests/test_streaming_longrun_bounded.cpp` (instrumentado con un
contador `max_chunk_reprocess`): conduce un stream largo multi-utterance y asevera
(a) coste por chunk **acotado** y (b) `text()` incremental **byte-idéntico** a un
`detokenize` completo (API pública).
- **RED** (antes): `max_chunk_reprocess = 3202` sobre 1601 tokens.
- **GREEN** (después): `max_chunk_reprocess = 20`. Paridad OK.

### B. Servidor — `parakeet-server/server.py`
Defensa en profundidad para que una sesión abandonada no pueda volver a clavar la
CPU eternamente:
- `ws.receive(timeout=PARAKEET_STREAM_IDLE_TIMEOUT)` (60 s por defecto) → cierre
  por inactividad.
- Teardown robusto: captura `ConnectionClosed`/`OSError`, libera el stream, loguea
  el motivo de cierre. Mensajes inesperados no provocan busy-loop.

### C. Cliente — `turbo-whisper/src/turbo_whisper/{stream_client.py,main.py}`
- `stream_client.py`: flag `_failed` → al primer EPIPE deja de alimentar el socket
  muerto y notifica **una sola vez** (antes: una notificación por frame = el spam
  de "tubería rota" que volvía loco al usuario).
- `main.py`: ante fallo de streaming, **reconexión transparente** (re-vincula
  `recorder.frame_callback` a una sesión nueva sin parar el micro); si no reconecta,
  para limpio + 1 notificación.

## 5. Despliegue

`parakeet-server` se construye clonando `parakeet.cpp@b8012f1` y aplicando el fix
como **patch puente** hasta que entre upstream:
- `Containerfile`: `git apply parakeet-streaming-oN2-fix.patch` tras el clone.
- Imagen reconstruida; servicio recreado vía quadlet systemd (`systemctl --user
  restart parakeet.service`).
- **Prod estable días, healthy, ~0,2 % CPU en idle, RSS plano.**

## 6. Verificación

### Soak en vivo contra el contenedor desplegado
235 s de audio continuo por WS, conexión abierta:
- **Throughput plano** (~71 chunks/5 s toda la sesión) → O(N) confirmado (con el bug
  se desplomaría).
- **RSS acotado**: +~100 MB, liberado al terminar (vs runaway de 3,8 GB).

### Suite ctest de parakeet.cpp: de 5 → **61/62 verde, 0 fallos**
Para correr la suite completa hubo que reconstruir los baselines de referencia NeMo
(receta en `TEST_BASELINES_REPRODUCE.md`). Hallazgos del camino:
- **iGPU AMD Vulkan (fp16/coopmat):** 6 tests de paridad de *tensores* exceden
  tolerancia → es precisión del backend, no lógica (todos **verdes en CPU** con
  `PARAKEET_DEVICE=cpu`).
- **Versiones de NeMo:** 2.7.3 (release) sirve para 110m / EOU-120m / ctc-0.6b;
  **nemotron-3.5** exige NeMo de **git main (3.1.0)** (`rnnt_bpe_models_prompt`), y
  `rnnt-0.6b` **se cuelga al convertir con 2.7.3** (deadlock) pero convierte bien
  con 3.1.0.
- `check_convert`/`check_baseline` se ejecutaron vía un wrapper `PARAKEET_PY` que
  lanza `python` dentro del contenedor NeMo.
- **Único skip que queda (1/62):** `test_relpos_attention_local`. La prueba de W
  (64 vs 32) mostró que el `got` del C++ es idéntico mientras el `ref` de NeMo
  cambia → parity-gap real del path de atención local (no-chunked), **ajeno a este
  fix** → issue [#44](https://github.com/mudler/parakeet.cpp/issues/44).

### Agentes `/verify` (read-only, runtime)
Dos superficies independientes, ambas **PASS**:
- **CLI `--stream`**: salida `--stream` **byte-idéntica** a offline; escalado
  **lineal** (8× audio ⇒ ~9,6× tiempo, no ~64×); adversarios limpios.
- **Server WebSocket (prod)**: throughput plano en sesión de 133,8 s; RSS plano
  ~660 MB; **idle-timeout dispara a 60,1 s**; robusto a basura; contenedor healthy.

## 7. Contribución upstream

- **PR [#39](https://github.com/mudler/parakeet.cpp/pull/39)** — `fix: avoid O(N²)
  per-chunk reprocessing in long-running StreamingSession`. Commit con DCO
  `Signed-off-by` (identidad pública de GitHub) + `Assisted-by: Claude…`, sin
  `Co-Authored-By` (política del repo, estilo kernel/LocalAI).
- **Issue [#44](https://github.com/mudler/parakeet.cpp/issues/44)** — el parity-gap
  de atención local, con evidencia y pasos de repro.

## 8. Limpieza

~22 GB de temporales del experimento liberados (imágenes NeMo, caché HF, ggufs de
baseline). Config local dejada coherente (`PARAKEET_PY` reseteado → `check_*` skip
limpio). Artefactos permanentes conservados: el patch puente, el cambio del
`Containerfile`, y `TEST_BASELINES_REPRODUCE.md`.

## 9. Lecciones

- **La memoria que crece distingue O(N²)-de-procesado de un bucle infinito**: un
  bucle no asigna; el reprocesado del historial sí. Esa fue la pista que llevó a la
  raíz.
- **`created_at`/`mtime` no es tiempo de cómputo**: 19 h de reloj con 45 s de CPU =
  deadlock; 21 h de reloj con CPU acumulada = trabajo real O(N²). Mirar el estado
  del hilo (`syscall=running` vs `futex_wait`) desambigua.
- **Verificar en runtime, no por tests**: el soak en vivo (throughput plano) y los
  agentes `/verify` probaron el arreglo donde el usuario lo toca, no solo en CI.
- **iGPU ≠ CPU para paridad de tensores**: fp16/coopmat de la Radeon mete ruido que
  excede tolerancias calibradas para CPU; usar `PARAKEET_DEVICE=cpu` para paridad.
- **Reproducibilidad cara = documentar**: el set de baselines NeMo costó horas
  (versiones, ids, deadlocks); la receta quedó en `TEST_BASELINES_REPRODUCE.md`.

## 10. Cronología

| Fecha | Hito |
|---|---|
| 23-jun | Síntoma (ventiladores); diagnóstico → O(N²) en `streaming.cpp`; RED test; fix incremental (A) → GREEN + paridad |
| 23-jun | Capa B (server idle-timeout) + Capa C (cliente anti-spam + reconexión); rebuild contenedor + despliegue; soak en vivo OK |
| 24-26 jun | Reconstrucción de baselines NeMo (110m, EOU, ctc, nemotron, rnnt); suite 5 → 61/62; prueba de W → issue del local-attn |
| 26-jun | Agentes `/verify` PASS; **PR #39** abierto |
| 29-jun | **Issue #44** abierto; limpieza; este post-mortem |
