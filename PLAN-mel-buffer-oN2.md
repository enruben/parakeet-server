# Plan: arreglar el O(N²) del buffer mel en streaming

**Fecha:** 2026-09-20
**Componentes:** `parakeet.cpp` (upstream) · `parakeet-server` · `turbo-whisper`
**Antecedente:** [POSTMORTEM-streaming-oN2.md](POSTMORTEM-streaming-oN2.md) — mismo patrón, otra función.
**Estado:** implementado, verificado y desplegado el 20-sep-2026. Ver §9.

---

## 1. Síntoma

El dictado deja de escribir. Aparece el micro y no sale texto. Por debajo, el
contenedor `parakeet-server` tiene un core clavado al 99 % y el RSS en varios GB.

El watchdog lo cura, pero tarda ~2 min. Ha recaído cuatro veces: 3-ago, 26-ago,
11-sep y 19-sep.

## 2. Evidencia

### Los cuatro backtraces coinciden

Los cuatro volcados de `~/.local/state/parakeet-watchdog/` señalan el mismo hilo
y la misma pila:

```
parakeet_capi_stream_feed_json  ->  append_mel_frames(...)  ->  malloc/free/munmap
```

RSS en cada volcado: 4,1 GB · 6,2 GB · 1,4 GB · 9,0 GB. Pico `VmHWM` de 23 GB el
3-ago.

### Coste por chunk medido

Una sola sesión, llamando a `parakeet_capi_stream_feed_json` dentro del
contenedor, sin red ni colas (`bench_direct.py`, chunks de 80 ms):

| audio (s) | ms/chunk | vs. inicio | RSS (MB) |
|---|---|---|---|
| 120 | 12,64 | 1,00× | 1107 |
| 240 | 14,78 | 1,17× | 1128 |
| 360 | 17,54 | 1,39× | 1134 |
| 480 | 20,55 | 1,63× | 1140 |
| 600 | 23,23 | 1,84× | 1145 |

Recta de ajuste: `ms ≈ 10,0 + 0,0222 × audio_s`. Crecimiento **lineal por
chunk**, o sea **O(N²) por sesión**.

Lo que predice, con un chunk de 80 ms de audio:

- **1 h de sesión → 90 ms/chunk.** Cruza el tiempo real y ya no recupera.
- 2 h → 170 ms/chunk. La mitad de velocidad que el audio.
- 4 h → 330 ms/chunk.

El RSS subió 38 MB en 600 s. La predicción de `mel_buf` era 30,7 MB.

### Mediciones descartadas

Tres intentos previos no sirvieron. Se dejan anotados para no repetirlos:

- Soak por WebSocket sin contrapresión: medía el ritmo de envío del cliente, no
  el del servidor. Los búferes TCP se tragan 30 min de audio en 26 s.
- `SO_SNDBUF` pequeño: tampoco frena. La librería WS del servidor lee con avidez
  a una cola propia en Python.
- Muestreador de CPU en bash: `bc` con locale español devolvía siempre 0,0 %.

Solo la llamada directa a la librería da una medida limpia.

## 3. Causa raíz

`~/parakeet.cpp/src/parakeet_capi.cpp:79` — `append_mel_frames`:

```cpp
void append_mel_frames(parakeet_stream* s, const std::vector<float>& frames, int n_new) {
    const int new_T = old_T + n_new;
    std::vector<float> out((size_t)n_mels * new_T);   // reserva TODO el buffer otra vez
    for (int m = 0; m < n_mels; ++m) {
        for (int t = 0; t < old_T; ++t)               // y recopia todo el historial
            out[(size_t)m * new_T + t] = s->mel_buf[(size_t)m * old_T + t];
        ...
    }
    s->mel_buf.swap(out);
}
```

Dos defectos:

1. **Coste O(T) por chunk.** Cada trozo reserva y recopia el buffer entero, con
   un bucle escalar. El layout es feat-major, y el stride interno cambia al
   crecer T, así que hoy no se puede hacer un `memcpy` por fila sobre el mismo
   buffer.
2. **`mel_buf` no se poda nunca.** `mel_buffer_idx` solo avanza. Los frames ya
   decodificados se guardan para siempre: **~184 MB por hora** de sesión.

### Por qué no lo cogió el arreglo de junio

El PR #39 hizo incrementales `process_emitted` y `regroup_words`. Dejó intacto
`append_mel_frames`, que tiene el mismo patrón. El soak de verificación duró
235 s; a esa escala la pendiente son 3 ms. Invisible.

### Cómo encadena con el síntoma

El hilo de la sesión larga retiene `_INFER_LOCK` (`server.py`) mientras copia.
Las sesiones nuevas se bloquean dentro de `feed()` y nunca vuelven al
`ws.receive()`, así que el timeout de inactividad de 60 s tampoco las salva. El
cliente se cansa y cierra: en el log queda `conexión perdida`, y el usuario ve
el micro sin texto.

## 4. El arreglo — tres capas

### A. Nativo (la raíz) — `parakeet.cpp/src/parakeet_capi.cpp`

Capacidad amortizada + poda del prefijo consumido.

```cpp
struct parakeet_stream {
    std::vector<float> mel_buf;  // [n_mels, mel_cap] feat-major
    int mel_cap = 0;             // frames reservados por fila
    int mel_base = 0;            // índice absoluto del frame de la columna 0
    int mel_T = 0;               // total absoluto de frames vistos (sin cambio de significado)
    ...
};
```

La columna del frame absoluto `t` pasa a ser `t - mel_base`. El rango vivo es
`[mel_base, mel_T)`.

`append_mel_frames` queda así:

1. Calcula el frame más antiguo que aún hace falta:
   `keep_from = max(0, mel_buffer_idx - pre_cache)`.
   Es exactamente el `lo` de `feed_available` cuando no es el primer chunk. Para
   el primer chunk, `lo = mel_buffer_idx`, que es mayor. Seguro en ambos casos.
2. Si `used + n_new > mel_cap`: compacta (tira `[mel_base, keep_from)`) y, si aún
   no cabe, duplica `mel_cap`. Una sola reconstrucción, **O(1) amortizado**.
3. Si cabe: copia los `n_new` frames nuevos con un `memcpy` por fila.
   **O(n_mels · n_new)**, sin tocar el historial.

`feed_available` y su lambda `window` indexan con stride `mel_cap` y desplazamiento
`- mel_base`.

Sin cambio de contrato público. Salida **byte-idéntica**.

### B. Servidor — `parakeet-server/server.py`

Defensa en profundidad, por si vuelve a aparecer otra sesión eterna:

- Loguear `mel_T` (o los segundos de audio acumulados) al cerrar cada sesión.
  Hoy no hay forma de ver una sesión que se va de madre.
- Tope duro de duración de sesión. Al superarlo, `finalize` + `begin` nuevo, sin
  cortar el dictado.

### C. Cliente — `turbo-whisper`

El toque corto engancha la grabación (`_ptt_latched`) y la deja abierta sin
límite. Un resbalón puede dejar una sesión viva horas. Poner tope.

## 5. TDD, como en junio

Test nuevo `tests/test_streaming_mel_bounded.cpp`, con la misma receta del
`max_chunk_reprocess` del PR #39:

- Contador instrumentado de floats copiados por chunk.
- Conduce un stream largo multi-enunciado (~20 min sintéticos).
- Asevera **(a)** coste por chunk **acotado** (no crece con T) y **(b)** el texto
  emitido es **byte-idéntico** al de la implementación actual sobre el mismo
  audio.

Para (b) hay que capturar el golden con el build actual **antes** de tocar nada.

RED esperado con el código de hoy. GREEN tras el arreglo.

## 6. Despliegue

El contenedor clona `parakeet.cpp@b8012f1` y aplica un parche puente
(`Containerfile:33-44`). Hay que:

1. Regenerar `parakeet-streaming-oN2-fix.patch`, o añadir un segundo `.patch`.
2. Reconstruir la imagen. Compila ggml + Vulkan: es lento.
3. Recrear el servicio (`systemctl --user restart parakeet.service`).

## 7. Verificación

- `bench_direct.py` a 1 h de audio: `ms/chunk` **plano**. Hoy da 1,84× a los 600 s.
- RSS plano en esa misma sesión.
- Suite `ctest` de parakeet.cpp sin regresiones (61/62, el skip conocido).
- Watchdog callado varios días.

## 8. Riesgos y cabos sueltos

- **`~/parakeet.cpp` tiene cambios sin commitear** en `src/streaming.cpp`,
  `src/transcription.{cpp,hpp}`, `tests/CMakeLists.txt`, más un
  `tests/test_streaming_word_grouping.cpp` sin seguir. Rama actual
  `fix-streaming-on2-reprocessing`. Hay que revisarlos antes de ramificar.
- **Estado del PR #39 upstream** sin comprobar. Si entró, conviene rebasar sobre
  la base nueva en vez de apilar parches sobre `b8012f1`.
- **Off-by-one en el contexto izquierdo.** Es el riesgo real del arreglo. Lo cubre
  la paridad byte-idéntica del test (b).
- **El benchmark dispara el watchdog.** Clava la CPU sin conexiones activas, así
  que el guardia lo mata a los ~2 min. Pararlo mientras se mide, o abrir una
  conexión de guardia.

---

## 9. Resultado (20-sep-2026)

Arreglado en las tres capas. El bug de raíz está corregido, medido y en producción.

### A. Nativo — `parakeet.cpp/src/parakeet_capi.cpp`

`mel_buf` pasa a ser una **ventana deslizante** feat-major con stride fijo:
campos nuevos `mel_cap` (frames reservados por fila) y `mel_base` (frame
absoluto de la columna 0). El rango vivo es `[mel_base, mel_T)`; la columna del
frame absoluto `t` es `t - mel_base`.

`append_mel_frames` ya no reconstruye nada en el caso normal: un `memcpy` por
fila en la cola libre. Cuando la cola se agota, **una** reconstrucción tira el
prefijo muerto (`< mel_buffer_idx - pre_encode_cache_size`) y deja capacidad
para el doble del contenido vivo, así que siempre queda libre al menos la mitad
y el coste queda **O(1) amortizado por frame**. `feed_available` indexa con
stride `mel_cap` y desplazamiento `- mel_base`, también con `memcpy`.

El invariante que lo hace seguro: `mel_buffer_idx` nunca retrocede, así que
`lo >= mel_base` siempre (se demuestra por inducción sobre las podas y lo
confirma la paridad byte-idéntica).

### B. Servidor — `parakeet-server/server.py`

- **Log de progreso** cada `PARAKEET_STREAM_PROGRESS_S` (300 s por defecto):
  segundos de audio, reloj y número de rollovers. Antes una sesión desbocada
  solo se veía al cerrarse.
- **Rollover duro** a los `PARAKEET_STREAM_MAX_SESSION_S` (900 s por defecto):
  `finalize` + `begin` sin cortar el dictado ni el WebSocket. Espera a un `<EOU>`
  para no partir una palabra; al doble del tope corta igualmente.
- El cierre ahora registra audio, reloj, rollovers y motivo.

### C. Cliente — `turbo-whisper`

`ptt_latch_max_s` (1800 s por defecto) corta la grabación enganchada por toque
corto. Un `QTimer` de un disparo llama a `_stop_recording`; los dos caminos de
parada (`_stop_recording` y `_cancel_recording`) lo apagan.

### TDD

`tests/test_streaming_mel_bounded.cpp`: conduce el C-API público con chunks de
80 ms sobre dos sesiones (una 8× más larga) y asevera (a) coste por append
acotado, (b) mel retenido acotado y (c) transcript **byte-idéntico** al camino
de referencia sin ventana (`pk::run_stream_over_pcm` sobre el mel del clip
entero).

| | coste máx. por append | mel retenido | veredicto |
|---|---|---|---|
| RED (24 s → 193 s) | 308 352 → 2 467 968 floats (**8×**) | 2409 → 19 281 frames | FAIL |
| GREEN (24 s → 193 s) | 4992 → **4992** floats | 255 → **255** frames | PASS |

### Verificación

- **`tools/bench_direct.py`** (nuevo), 600 s de audio por el C-API, sin red:

  | audio (s) | antes ms/chunk | después ms/chunk |
  |---|---|---|
  | 120 | 12,36 (1,00×) | 12,57 (1,00×) |
  | 240 | 13,68 (1,11×) | 12,46 (0,99×) |
  | 360 | 16,31 (1,32×) | 12,26 (0,98×) |
  | 480 | 17,54 (1,42×) | 12,14 (0,97×) |
  | 600 | 19,54 (**1,58×**) | 12,12 (**0,96×**) |

  RSS plano (1163 → 1164 MB). Reloj total 120 s → 93 s.
- **Paridad golden:** el transcript de los 600 s es **byte-idéntico** antes y
  después (10 230 caracteres).
- `test_streaming_longrun_bounded`: `max_chunk_reprocess=20` sobre 1615 tokens,
  paridad OK.
- `ctest`: **64 tests, 0 fallos**. Solo 6 corren de verdad
  (`smoke`, `backend_device`, `audio_io`, `fft`, `streaming_word_grouping`,
  `transcribe_0_6b`); los otros 58 saltan porque los **baselines NeMo se
  borraron** en la limpieza de junio (~22 GB). Reconstruirlos cuesta horas: la
  receta sigue en `TEST_BASELINES_REPRODUCE.md`. **No es una verificación
  equivalente a los 61/62 de junio.**
- Despliegue: imagen reconstruida con el parche puente regenerado; servicio
  recreado; `/health` responde `healthy` con `streaming: true`.

### Contribución upstream

El PR [#39](https://github.com/mudler/parakeet.cpp/pull/39) seguía **abierto y
en conflicto** con `master`. El único comentario es del bot de mantenimiento
(14-ago): pide rebasar y, sobre la cabeza nueva, correr una regresión larga de
streaming que pruebe paridad de salida sin el camino O(N²).

Hecho en la rama local `fix-streaming-on2-rebased` (4 commits, +841/−39):

| commit | qué |
|---|---|
| `cf0cf03` | el arreglo de junio, rebasado |
| `d707929` | límite de palabra en `regroup_words` |
| `cd8eb25` | ventana deslizante del buffer mel |
| `53c835b` | job de CI `streaming-longrun` |

El rebase sobre `origin/master` (18 commits nuevos desde `b8012f1`) solo dio
conflictos triviales en `tests/CMakeLists.txt`. `append_mel_frames` seguía
intacto en upstream.

**Por qué pedían la regresión:** los dos tests acotados llevan `LABEL "model"` y
el CI corre `ctest -LE model`, así que **no se ejecutaban en ningún sitio**. El
job nuevo los corre sobre el modelo cache-aware más pequeño, con el mismo
patrón opt-in que `server-e2e`. No hace falta NeMo ni convertir nada: el GGUF ya
está publicado en `mudler/parakeet-cpp-gguf`, que es donde apunta el alias
`eou-120m` del propio servidor (`realtime_eou_120m-v1-f16.gguf`, 254 MB). Un
`curl` y un build. Los dos tests pasan en **45 s en CPU** con ese modelo.

Medido sobre `origin/master` (600 s de audio, chunks de 80 ms):

| audio (s) | master limpio | master + PR |
|---|---|---|
| 120 | 11,05 (1,00×) | 10,76 (1,00×) |
| 600 | 17,38 (**1,57×**) | 11,07 (**1,03×**) |

RSS 233 → 248 MB antes; 213 → 214 MB después. Transcript byte-idéntico (`cmp`).

Falta el **force-push** a `rubdttcom/parakeet.cpp:fix-streaming-on2-reprocessing`
(el rebase reescribe `b3773db`) y el comentario en el PR.

### Cabos que siguen abiertos

- **Baselines NeMo ausentes**, arriba.
- El parche puente del contenedor trae **tres** arreglos, no uno, y se genera del
  árbol de trabajo con `git diff b8012f1 -- src/`. Al entrar upstream, quitarlo y
  subir `PARAKEET_CPP_COMMIT`.
