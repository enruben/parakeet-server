#!/usr/bin/env bash
# Construye y gestiona el servidor Parakeet en un contenedor (podman, rootless).
# El modelo NO va dentro de la imagen: se monta desde ./models como volumen.
#
#   ./container.sh build     -> construye la imagen
#   ./container.sh run       -> (re)arranca el contenedor en 127.0.0.1:8000
#   ./container.sh stop      -> lo para y borra
#   ./container.sh logs      -> sigue los logs
#   ./container.sh up        -> build + run (lo habitual)
#
# Variables (todas opcionales):
#   IMAGE, NAME, HOST_PORT      imagen, nombre y puerto en 127.0.0.1 (8000)
#   TINYASR_REFRESH             build: re-decodificación de TinyASR en muestras (2560 = 0,16 s)
#   PARAKEET_ENGINE             motor batch (parakeet-cpp)
#   PARAKEET_STREAM_ENGINE      motor del WS: parakeet (Nemotron) | tinyasr
#   PARAKEET_*, TINYASR_*       se pasan tal cual al contenedor (ver README)
#
# Una segunda instancia de prueba con TinyASR, sin tocar la de producción:
#   NAME=parakeet-tinyasr HOST_PORT=8001 PARAKEET_STREAM_ENGINE=tinyasr ./container.sh run
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-parakeet-server:latest}"
NAME="${NAME:-parakeet-server}"
HOST_PORT="${HOST_PORT:-8000}"
MODEL_DIR="$DIR/models"

build() {
    # --format docker: necesario para que se respete el HEALTHCHECK del Containerfile.
    local args=()
    [[ -n "${TINYASR_REFRESH:-}" ]] && args=(--build-arg "TINYASR_REFRESH=$TINYASR_REFRESH")
    podman build --format docker "${args[@]}" -t "$IMAGE" "$DIR"
}

run() {
    # Motor por defecto: parakeet-cpp (GGUF q8_0 + iGPU). "sherpa" para ONNX int8 CPU.
    local engine="${PARAKEET_ENGINE:-parakeet-cpp}"
    if [[ "$engine" == "sherpa" && ! -d "$MODEL_DIR/parakeet-tdt-0.6b-v3" ]]; then
        echo "ERROR: falta el modelo ONNX en $MODEL_DIR/parakeet-tdt-0.6b-v3" >&2
        echo "       Descárgalo con: ./download-model.sh" >&2
        exit 1
    fi
    if [[ "$engine" == "parakeet-cpp" && ! -f "$MODEL_DIR/parakeet-cpp/tdt-0.6b-v3-q8_0.gguf" ]]; then
        echo "ERROR: falta el GGUF en $MODEL_DIR/parakeet-cpp/tdt-0.6b-v3-q8_0.gguf" >&2
        echo "       Descárgalo con: ./download-model.sh" >&2
        exit 1
    fi
    # --replace: idempotente (re-crea si ya existía).
    # -p 127.0.0.1:8000:8000  exposición SOLO a localhost (no a la red).
    # :z  reetiqueta SELinux para que el contenedor pueda leer el volumen (Fedora).
    # ro  el modelo es de solo lectura.
    # --device renderD128: iGPU para el backend Vulkan (solo lo usa parakeet-cpp).
    local gpu=()
    [[ "$engine" == "parakeet-cpp" && -e /dev/dri/renderD128 ]] && gpu=(--device /dev/dri/renderD128)
    # Streaming opcional: Nemotron si está su GGUF, o TinyASR si se pide.
    local stream_env=()
    local stream_engine="${PARAKEET_STREAM_ENGINE:-parakeet}"
    if [[ "$stream_engine" == "tinyasr" ]]; then
        if [[ ! -f "$MODEL_DIR/tinyasr/silero_vad.onnx" ]]; then
            echo "ERROR: faltan los modelos TinyASR en $MODEL_DIR/tinyasr (./download-model.sh)" >&2
            exit 1
        fi
    else
        local nem="$MODEL_DIR/parakeet-cpp/nemotron-3.5-asr-streaming-0.6b-q8_0.gguf"
        [[ -f "$nem" ]] && stream_env=(-e "PARAKEET_STREAM_GGUF=/models/parakeet-cpp/nemotron-3.5-asr-streaming-0.6b-q8_0.gguf")
    fi
    # Resto de PARAKEET_* y TINYASR_* del entorno, tal cual (los de build no).
    local v
    while IFS= read -r v; do
        case "$v" in PARAKEET_ENGINE|TINYASR_REFRESH) continue ;; esac
        stream_env+=(-e "$v=${!v}")
    done < <(compgen -e | grep -E '^(PARAKEET|TINYASR)_' || true)
    podman run -d --replace --name "$NAME" \
        -p "127.0.0.1:$HOST_PORT:8000" \
        -v "$MODEL_DIR:/models:z,ro" \
        -e "PARAKEET_ENGINE=$engine" \
        "${stream_env[@]}" \
        "${gpu[@]}" \
        --restart unless-stopped \
        "$IMAGE"
    echo "Arrancado. Comprobando salud..."
    sleep 4
    curl -fsS "http://127.0.0.1:$HOST_PORT/health" && echo " <- OK" || echo " <- aún arrancando, mira ./container.sh logs"
}

case "${1:-up}" in
    build) build ;;
    run)   run ;;
    up)    build && run ;;
    stop)  podman rm -f "$NAME" ;;
    logs)  podman logs -f "$NAME" ;;
    *) echo "uso: $0 {build|run|up|stop|logs}" >&2; exit 1 ;;
esac
