#!/usr/bin/env python3
"""Mide el coste por chunk del streaming llamando a libparakeet.so directamente.

Sin red, sin colas, sin WebSocket: solo parakeet_capi_stream_feed sobre una
sesion larga. Es la unica medida limpia del O(N^2) del buffer mel (ver
PLAN-mel-buffer-oN2.md, seccion "Mediciones descartadas").

Uso:
    python3 tools/bench_direct.py --lib /ruta/libparakeet.so \
        --gguf modelo-streaming.gguf --wav clip.wav --minutes 10

Imprime una tabla ms/chunk por tramo y, con --golden FICHERO, vuelca el
transcript completo para comparar byte a byte entre dos builds.
"""
import argparse
import array
import ctypes
import sys
import time
import wave


def load_wav_16k_mono(path):
    """Devuelve el clip como array('f'), no como lista de Python.

    Son 4 bytes por muestra en vez de un objeto float por muestra. Importa
    porque este script informa del RSS: con listas, diez minutos de audio
    añaden cientos de MB de overhead propio, justo encima del crecimiento de
    memoria que el script busca. Solo stdlib, para que corra tal cual en el
    host y dentro del contenedor.
    """
    with wave.open(path, "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit(
                f"{path}: se espera WAV PCM16 mono 16 kHz, no "
                f"{w.getframerate()} Hz / {w.getnchannels()} ch / {w.getsampwidth()*8} bit")
        raw = w.readframes(w.getnframes())
    ints = array.array("h")
    ints.frombytes(raw)
    if sys.byteorder == "big":
        ints.byteswap()
    return array.array("f", [v / 32768.0 for v in ints])


def bind(lib):
    lib.parakeet_capi_load.restype = ctypes.c_void_p
    lib.parakeet_capi_load.argtypes = [ctypes.c_char_p]
    lib.parakeet_capi_free.argtypes = [ctypes.c_void_p]
    lib.parakeet_capi_stream_begin_lang.restype = ctypes.c_void_p
    lib.parakeet_capi_stream_begin_lang.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.parakeet_capi_stream_feed.restype = ctypes.POINTER(ctypes.c_char)
    lib.parakeet_capi_stream_feed.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int)]
    lib.parakeet_capi_stream_finalize.restype = ctypes.POINTER(ctypes.c_char)
    lib.parakeet_capi_stream_finalize.argtypes = [ctypes.c_void_p]
    lib.parakeet_capi_stream_free.argtypes = [ctypes.c_void_p]
    lib.parakeet_capi_free_string.argtypes = [ctypes.c_void_p]
    lib.parakeet_capi_last_error.restype = ctypes.c_char_p
    lib.parakeet_capi_last_error.argtypes = [ctypes.c_void_p]


def take_string(lib, ptr):
    """Copia a str y libera el char* malloc'd del C-API."""
    if not ptr:
        return ""
    s = ctypes.cast(ptr, ctypes.c_char_p).value or b""
    lib.parakeet_capi_free_string(ctypes.cast(ptr, ctypes.c_void_p))
    return s.decode("utf-8", "replace")


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--chunk-ms", type=int, default=80)
    ap.add_argument("--lang", default="")
    ap.add_argument("--report-every", type=float, default=120.0,
                    help="segundos de audio entre filas de la tabla")
    ap.add_argument("--golden", default=None,
                    help="fichero donde volcar el transcript completo")
    args = ap.parse_args()

    clip = load_wav_16k_mono(args.wav)
    if not clip:
        raise SystemExit("clip vacio")
    # Sesion continua: el clip repetido con 0,6 s de silencio entre pasadas,
    # para que salte un <EOU> entre enunciados (como en produccion).
    unit = clip + array.array("f", bytes(4 * int(0.6 * 16000)))
    total_samples = int(args.minutes * 60 * 16000)
    reps = max(1, -(-total_samples // len(unit)))
    pcm = array.array("f")
    for _ in range(reps):
        pcm.extend(unit)
    del pcm[total_samples:]

    lib = ctypes.CDLL(args.lib)
    bind(lib)
    ctx = lib.parakeet_capi_load(args.gguf.encode())
    if not ctx:
        raise SystemExit(f"no se pudo cargar {args.gguf}")
    st = lib.parakeet_capi_stream_begin_lang(ctx, args.lang.encode() or None)
    if not st:
        raise SystemExit(f"stream_begin fallo: {lib.parakeet_capi_last_error(ctx)}")

    chunk = int(16000 * args.chunk_ms / 1000)
    eou = ctypes.c_int(0)
    text = []

    print(f"{'audio (s)':>10} {'ms/chunk':>9} {'vs inicio':>10} {'RSS (MB)':>9}")
    base_ms = None
    window_time = 0.0
    window_chunks = 0
    next_report = args.report_every
    t_wall0 = time.perf_counter()

    CBuf = ctypes.c_float * chunk
    for off in range(0, len(pcm) - chunk + 1, chunk):
        # Vista sobre el buffer del array, no una copia: el C-API lee de ahi.
        buf = CBuf.from_buffer(pcm, off * 4)
        t0 = time.perf_counter()
        ptr = lib.parakeet_capi_stream_feed(st, buf, chunk, ctypes.byref(eou))
        window_time += time.perf_counter() - t0
        window_chunks += 1
        text.append(take_string(lib, ptr))

        audio_s = (off + chunk) / 16000.0
        if audio_s >= next_report:
            ms = 1000.0 * window_time / max(1, window_chunks)
            if base_ms is None:
                base_ms = ms
            print(f"{audio_s:10.0f} {ms:9.2f} {ms/base_ms:9.2f}x {rss_mb():9.0f}",
                  flush=True)
            window_time = 0.0
            window_chunks = 0
            next_report += args.report_every

    text.append(take_string(lib, lib.parakeet_capi_stream_finalize(st)))
    lib.parakeet_capi_stream_free(st)
    lib.parakeet_capi_free(ctx)

    transcript = "".join(text)
    print(f"\naudio={len(pcm)/16000.0:.0f}s  reloj={time.perf_counter()-t_wall0:.0f}s  "
          f"caracteres={len(transcript)}", file=sys.stderr)
    if args.golden:
        with open(args.golden, "w", encoding="utf-8") as f:
            f.write(transcript)
        print(f"golden -> {args.golden}", file=sys.stderr)


if __name__ == "__main__":
    main()
