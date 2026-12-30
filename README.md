# parakeet-server

> ## 🆕 Novedades
>
> - **Dic 2026 — Motor de streaming TinyASR.** Alternativa a Nemotron para el dictado en vivo: escribe al momento y corrige con retroceso si cambia una palabra. En español: 4,7 % de errores frente a 10,7 %, misma latencia (~0,6 s), en CPU y con 37 MB de modelo. Se activa con `PARAKEET_STREAM_ENGINE=tinyasr` ([cómo cambiar de motor](#cambiar-de-motor-de-streaming)). Todo es configurable por variables de entorno y por conexión.
> - **Sep 2026 —** Arreglado el streaming que se volvía lento y acaparaba CPU y RAM en sesiones largas, con watchdog de seguridad.
> - **Jun 2026 —** Motor `parakeet-cpp` en la iGPU (~0,17 s por frase) y dictado en vivo por WebSocket con Nemotron.

Servidor de transcripción de voz **100 % local** con API compatible con OpenAI
(`POST /v1/audio/transcriptions`). Es el "motor" que usa
[turbo-whisper](https://github.com/enruben/turbo-whisper) cuando se apunta a
`http://localhost:8000` — turbo-whisper solo graba y teclea; la inferencia ocurre
aquí.

Usa **Parakeet TDT 0.6b v3**. Dos motores **batch** seleccionables con
`PARAKEET_ENGINE`:

- **`parakeet-cpp`** (recomendado): GGUF q8_0 vía [parakeet.cpp](https://github.com/mudler/parakeet.cpp)
  (ggml) con aceleración **iGPU (Vulkan)**. Más preciso que el int8 (acierta dígitos y
  palabras que el int8 confunde) y ~2-3× más rápido: **~0.17 s** en un clip de 6.4 s en
  una Radeon 880M.
- **`sherpa`**: ONNX int8 vía sherpa-onnx, en **CPU** (sin GPU). ~0.22 s/clip (RTF ~0.04).

Y un modo **streaming** (dictado en vivo) opcional vía WebSocket
(`/v1/audio/stream`), con dos motores seleccionables con `PARAKEET_STREAM_ENGINE`:

- **`parakeet`** (por defecto): Nemotron cache-aware en la iGPU. Solo emite texto
  confirmado.
- **`tinyasr`**: [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)
  (Zipformer INT4, 37 MB) en CPU. Teclea las palabras estables antes de confirmarlas
  y corrige con retroceso. En FLEURS es: WER 4,7 % frente a 10,7 % de Nemotron, con
  la misma latencia media (~0,6 s) y ~4 correcciones por minuto. Detalle de la PoC
  en `~/tinyasr-poc/README.md`.

## Prerequisitos

- **Contenedor:** `podman` (o `docker`). Para `parakeet-cpp`/streaming, iGPU con
  Vulkan (`/dev/dri/renderD128`) y mesa ≥ 24 (la imagen ya lo incluye).
- **Nativo:** Python 3.10+, `ffmpeg` en el PATH.
- Disco: ~2.5 GB (los tres modelos). RAM: ~1 GB (sherpa) / ~1 GB (parakeet-cpp);
  con streaming activo se cargan dos modelos (~2.7 GB).

## Arranque rápido (contenedor, recomendado)

```bash
./download-model.sh        # baja los modelos (~2.5 GB) de HuggingFace
./container.sh up          # construye la imagen y arranca en 127.0.0.1:8000
curl http://127.0.0.1:8000/health
```

`container.sh`: `build` | `run` | `up` | `stop` | `logs`.

### Persistencia con systemd (arranque en el boot)

El repo incluye un quadlet (`parakeet.container`). Cópialo a la carpeta de
quadlets de usuario y deja que systemd gestione el contenedor:

```bash
mkdir -p ~/.config/containers/systemd
cp parakeet.container ~/.config/containers/systemd/
systemctl --user daemon-reload          # genera parakeet.service desde el quadlet
systemctl --user start parakeet.service
loginctl enable-linger "$USER"          # arrancar en el boot sin iniciar sesión
```

> El quadlet asume que la imagen `localhost/parakeet-server:latest` ya existe
> (`./container.sh build`) y que el modelo está en `~/parakeet-server/models`.

## Arranque nativo (sin contenedor)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
sudo dnf install -y ffmpeg        # decodifica el audio de entrada
./download-model.sh
python server.py                  # escucha en 127.0.0.1:8000
```

## Configuración (variables de entorno)

| Variable | Por defecto | Descripción |
|---|---|---|
| `PARAKEET_ENGINE` | `sherpa` | Motor batch: `parakeet-cpp` (GGUF+iGPU) o `sherpa` (ONNX int8 CPU). El quadlet usa `parakeet-cpp`. |
| `PARAKEET_GGUF` | `/models/parakeet-cpp/tdt-0.6b-v3-q8_0.gguf` | Modelo GGUF para `parakeet-cpp`. |
| `PARAKEET_STREAM_ENGINE` | `parakeet` | Motor del WS: `parakeet` (Nemotron, necesita `PARAKEET_STREAM_GGUF`) o `tinyasr` (CPU, `TINYASR_*`). |
| `PARAKEET_STREAM_GGUF` | *(vacío)* | Si apunta a un GGUF cache-aware (Nemotron), activa el WS `/v1/audio/stream`. Vacío = streaming off (salvo con `tinyasr`). |
| `PARAKEET_STREAM_IDLE_TIMEOUT` | `60` | Cierra la sesión si el cliente no envía nada en estos segundos. 0 = nunca. |
| `PARAKEET_STREAM_MAX_SESSION_S` | `900` | Nemotron: rollover de la sesión nativa (red de seguridad del O(N²)). 0 = off. |
| `PARAKEET_STREAM_PROGRESS_S` | `300` | Cada cuántos segundos de audio se registra el progreso de una sesión viva. |
| `PARAKEET_MODEL_DIR` | `./models/parakeet-tdt-0.6b-v3` | Carpeta del modelo ONNX (motor `sherpa`). |
| `PARAKEET_THREADS` | `8` | Hilos de inferencia. **Solo `sherpa`** (parakeet-cpp usa la iGPU). |
| `PARAKEET_LANG` | `es` | Idioma para parakeet-cpp/streaming (Nemotron). |
| `PARAKEET_HOST` | `127.0.0.1` | Interfaz (en contenedor se pone `0.0.0.0`). |
| `PARAKEET_PORT` | `8000` | Puerto. |

### TinyASR (`PARAKEET_STREAM_ENGINE=tinyasr`)

| Variable | Por defecto | Query WS | Descripción |
|---|---|---|---|
| `TINYASR_MODEL` | `/models/tinyasr/en-es-it-pt.tzf` | — | Pack de idiomas (`.tzf` sin comprimir). |
| `TINYASR_VAD` | `/models/tinyasr/silero_vad.onnx` | — | Silero VAD. |
| `TINYASR_LIB` | `libtinyasr.so` | — | Librería (en la imagen, `/usr/local/lib`). |
| `TINYASR_THREADS` | `4` | — | Hilos de CPU. Más de 4 no acelera en un Ryzen AI 9 365. |
| `TINYASR_BEAM` | `4` | — | Beam de las pasadas full-context. 1 = greedy (algo más rápido, algo peor). |
| `TINYASR_LOW_CPU` | `0` | — | Re-decodifica menos y en greedy a mitad de frase. Para equipos lentos. |
| `TINYASR_PARTIALS` | `1` | `partials=0/1` | `1`: teclea palabras estables y corrige con `backspace`. `0`: solo texto confirmado (~4 s de retraso; sirve a clientes sin `backspace`). |
| `TINYASR_HOLD` | `0.3` | `hold=` | Segundos que una palabra debe seguir igual para teclearla. Menos = antes, más correcciones. |
| `TINYASR_PUNCT_FIX` | `12` | `punct_fix=` | Si solo cambian comas/mayúsculas, corrige solo si cuesta ≤ N retrocesos. |
| `TINYASR_MAX_BACK` | `8` | `max_back=` | No corrige palabras más de N posiciones atrás (acota la cola de latencia). |
| `TINYASR_CONTEXT` | *(vacío)* | `context=` | Vocabulario propio para sesgar el reconocimiento (nombres, siglas), texto libre. |
| `TINYASR_CONTEXT_SCORE` | `1.5` | — | Peso de ese sesgo. |

### Cambiar de motor de streaming

El motor se elige al arrancar el servidor; el cliente no necesita saber cuál es
(turbo-whisper aplica `backspace` si llega). Tres formas:

**1. Servicio systemd (quadlet).** En `~/.config/containers/systemd/parakeet.container`
descomenta `Environment=PARAKEET_STREAM_ENGINE=tinyasr` (y los `TINYASR_*` que
quieras), y después:

```bash
./download-model.sh                       # baja models/tinyasr/ si no está
./container.sh build                      # la imagen incluye libtinyasr.so
systemctl --user daemon-reload && systemctl --user restart parakeet.service
curl -s http://127.0.0.1:8000/health      # "stream": {"engine": "tinyasr", ...}
```

Para volver a Nemotron, comenta esa línea y repite los dos últimos pasos.

**2. `container.sh`:** `PARAKEET_STREAM_ENGINE=tinyasr ./container.sh run`.

**3. Los dos a la vez**, para comparar sin tocar producción: una segunda instancia
en otro puerto, y en el cliente se cambia solo `stream_url`.

```bash
NAME=parakeet-tinyasr HOST_PORT=8001 PARAKEET_STREAM_ENGINE=tinyasr ./container.sh run
# turbo-whisper: "stream_url": "ws://localhost:8001/v1/audio/stream"
```

Cada instancia carga su modelo batch (~1 GB) además del de streaming.

Build: `TINYASR_REFRESH` (build-arg, por defecto `2560` = re-decodificar cada 0,16 s;
`5120` = 0,32 s como upstream, −6 % de CPU) → `TINYASR_REFRESH=5120 ./container.sh build`.

> El motor `parakeet-cpp` requiere `libparakeet.so` + backends ggml (se compilan en la
> imagen) y acceso a la iGPU (`/dev/dri/renderD128`, ya en el quadlet).

## API

### `POST /v1/audio/transcriptions`

Multipart con el campo `file` (audio en cualquier formato que lea ffmpeg:
wav/mp3/webm/...). Devuelve JSON, o texto plano si `response_format=text`.

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F "file=@audio.wav" \
  -F "response_format=json"
# -> {"text": "el texto transcrito"}
```

| Campo (form) | Efecto |
|---|---|
| `file` | **Obligatorio.** El audio a transcribir. |
| `response_format` | `text` → devuelve texto plano; cualquier otro → JSON. |
| `model`, `language`, `prompt` | **Aceptados pero ignorados** (compatibilidad con la API de OpenAI; el modelo es multilingüe y autodetecta). |

### `WS /v1/audio/stream` (streaming, dictado en vivo)

Activo si `PARAKEET_STREAM_GGUF` apunta a un modelo cache-aware (Nemotron) o si
`PARAKEET_STREAM_ENGINE=tinyasr`. El cliente envía frames **binarios** de PCM
`float32` mono 16 kHz y el texto `EOS` para finalizar; el servidor responde JSON:

```
{"type":"chunk","text":"<teclear>","backspace":<n>,"eou":bool,"t":<seg>,"audio_s":<seg>}
{"type":"final","text":"<cola final>","backspace":<n>}                # al recibir EOS
{"type":"error","msg":"<motivo>"}                                     # p.ej. un parámetro inválido
```

- **Nemotron:** el texto es confirmado y nunca trae `backspace`.
- **TinyASR con parciales:** si trae `backspace`, borrar esos caracteres **antes**
  de teclear `text`. Un carácter compuesto (á, ñ, ¿) cuenta como uno.

Parámetros de la URL: `lang` (por defecto `PARAKEET_LANG`) y, con TinyASR, los de
la columna "Query WS" de arriba. Ejemplo:
`ws://127.0.0.1:8000/v1/audio/stream?lang=es&hold=0.5&context=Kubernetes,Grafana`.
Hay clientes de prueba en `prototype/` (`mic_client.py`, `wav_feed.py`).

### `GET /health`

```bash
curl http://127.0.0.1:8000/health
# -> {"status":"healthy","engine":"parakeet-cpp","streaming":true,
#     "stream":{"engine":"tinyasr","langs":["en","es","it","pt"],"hold":0.3,...}}
```

## Los modelos

`download-model.sh` baja todos (ninguno se versiona en git; van en `.gitignore`):

- **ONNX int8** (motor `sherpa`): Parakeet TDT 0.6b v3 de
  [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) → `models/parakeet-tdt-0.6b-v3/`.
- **GGUF q8_0** (motor `parakeet-cpp`): de
  [mudler/parakeet-cpp-gguf](https://huggingface.co/mudler/parakeet-cpp-gguf) →
  `models/parakeet-cpp/tdt-0.6b-v3-q8_0.gguf`.
- **GGUF Nemotron streaming** (WS): `models/parakeet-cpp/nemotron-3.5-asr-streaming-0.6b-q8_0.gguf`.
- **TinyASR** (WS, motor `tinyasr`): pack `en-es-it-pt` + Silero VAD de
  [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) →
  `models/tinyasr/`. `TINYASR_PACK=fr-de ./download-model.sh` baja otro pack.

## Licencia

[MIT](LICENSE) © Rubén Fernández
