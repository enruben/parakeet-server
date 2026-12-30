#!/usr/bin/env python3
"""Servidor de transcripción Parakeet con API compatible con OpenAI.

Expone:
  - POST /v1/audio/transcriptions  (batch, igual que faster-whisper-server)
  - WS   /v1/audio/stream          (streaming cache-aware, opcional)

Motor batch seleccionable con PARAKEET_ENGINE:
  - "none": sin batch (no carga modelo; el endpoint responde 503).
  - "sherpa"        (por defecto): ONNX int8 vía sherpa-onnx, en CPU.
  - "parakeet-cpp": GGUF q8_0 vía libparakeet.so (parakeet.cpp/ggml), con
                    aceleración por iGPU (Vulkan). Más preciso y más rápido.

El endpoint de streaming tiene dos motores (PARAKEET_STREAM_ENGINE):
  - "parakeet" (por defecto): Nemotron cache-aware, si PARAKEET_STREAM_GGUF apunta
    a su GGUF. Solo emite texto confirmado.
  - "tinyasr": TinyASR en CPU (TINYASR_*). Emite antes las palabras estables y
    corrige con "backspace"; TINYASR_PARTIALS=0 lo deja en solo-confirmado.
Sin motor, /v1/audio/stream responde con un error. El batch y el streaming conviven: cada uno
carga su modelo (residente) y comparten libparakeet.so + iGPU.
"""
import ctypes
import json
import os
import re
import subprocess
import threading
import time

from urllib.parse import parse_qs

import numpy as np
from flask import Flask, jsonify, request

ENGINE = os.environ.get("PARAKEET_ENGINE", "sherpa").lower()
STREAM_GGUF = os.environ.get("PARAKEET_STREAM_GGUF", "")
# Motor del WS /v1/audio/stream: "parakeet" (Nemotron, PARAKEET_STREAM_GGUF) o
# "tinyasr" (TINYASR_*; teclea parciales estables y corrige con "backspace").
STREAM_ENGINE = os.environ.get("PARAKEET_STREAM_ENGINE", "parakeet").lower()
# Solo lo usa el motor sherpa (ONNX int8 en CPU). El motor parakeet-cpp corre en
# la iGPU (Vulkan) y no depende de esto. 8 es buen punto para transducer ASR;
# subible por env si se quiere tirar de más núcleos.
NUM_THREADS = int(os.environ.get("PARAKEET_THREADS", "8"))
LANG = os.environ.get("PARAKEET_LANG", "es")
SAMPLE_RATE = 16000
# Cierra una sesión de streaming si el cliente no envía nada en este tiempo.
# Evita que una conexión abandonada (cliente colgado / pipe medio muerto) deje un
# handler vivo consumiendo CPU indefinidamente. 0 lo desactiva.
STREAM_IDLE_TIMEOUT = float(os.environ.get("PARAKEET_STREAM_IDLE_TIMEOUT", "60"))
# Tope duro de audio por sesión nativa de streaming. Al superarlo el servidor
# finaliza la sesión y abre otra SIN cortar el dictado (rollover): el WebSocket
# sigue abierto y el cliente no se entera. Así ningún buffer acumulado río
# arriba (parakeet.cpp) puede crecer sin límite aunque reaparezca un O(N^2);
# es la red de seguridad de POSTMORTEM-streaming-oN2.md y PLAN-mel-buffer-oN2.md,
# donde una sola sesión eterna clavó un core y varios GB de RSS. El corte espera
# a un <EOU> para no partir una palabra; si no llega ninguno, fuerza al doble
# del tope. 0 desactiva el rollover.
STREAM_MAX_SESSION_S = float(os.environ.get("PARAKEET_STREAM_MAX_SESSION_S", "900"))
# Cada cuántos segundos de audio se registra el progreso de una sesión viva. Sin
# esto una sesión que se va de madre solo se ve al cerrarse, o sea nunca.
STREAM_PROGRESS_S = float(os.environ.get("PARAKEET_STREAM_PROGRESS_S", "300"))

# ggml no es seguro para cómputo concurrente sobre el mismo backend: serializamos
# toda inferencia (batch + cada feed de streaming) con un lock global. Para un
# único usuario (turbo-whisper) no hay contención apreciable.
_INFER_LOCK = threading.Lock()

# Nemotron (multilingüe prompt-conditioned) emite la etiqueta de idioma inline,
# p.ej. "<es-US>", al cerrar cada enunciado. La quitamos del texto que se
# teclearía y la usamos como señal de fin de segmento (EOU de facto).
_TAG = re.compile(r"\s*<[a-z]{2}-[A-Z]{2}>\s*")

app = Flask(__name__)


def _decode_to_samples(raw_bytes: bytes) -> np.ndarray:
    """Decodifica cualquier audio (wav/mp3/webm/...) a float32 mono 16 kHz."""
    proc = subprocess.run(
        ["ffmpeg", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"],
        input=raw_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


# --- libparakeet.so (compartida por el motor batch y el de streaming) -------
_FPTR = ctypes.POINTER(ctypes.c_float)
_LIB = None


def _parakeet_lib():
    """Carga y enlaza libparakeet.so una sola vez (batch + streaming)."""
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL(os.environ.get("PARAKEET_LIB", "libparakeet.so"))
    lib.parakeet_capi_load.restype = ctypes.c_void_p
    lib.parakeet_capi_load.argtypes = [ctypes.c_char_p]
    lib.parakeet_capi_transcribe_pcm_lang.restype = ctypes.c_void_p
    lib.parakeet_capi_transcribe_pcm_lang.argtypes = [
        ctypes.c_void_p, _FPTR, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
    ]
    lib.parakeet_capi_stream_begin_lang.restype = ctypes.c_void_p
    lib.parakeet_capi_stream_begin_lang.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.parakeet_capi_stream_feed_json.restype = ctypes.c_void_p
    lib.parakeet_capi_stream_feed_json.argtypes = [ctypes.c_void_p, _FPTR, ctypes.c_int]
    lib.parakeet_capi_stream_finalize_json.restype = ctypes.c_void_p
    lib.parakeet_capi_stream_finalize_json.argtypes = [ctypes.c_void_p]
    lib.parakeet_capi_stream_free.argtypes = [ctypes.c_void_p]
    lib.parakeet_capi_free_string.argtypes = [ctypes.c_void_p]
    lib.parakeet_capi_last_error.restype = ctypes.c_char_p
    lib.parakeet_capi_last_error.argtypes = [ctypes.c_void_p]
    _LIB = lib
    return lib


def _take_json(lib, ptr) -> dict:
    """Convierte el char* (malloc'd) del capi a dict y libera la memoria C."""
    if not ptr:
        return {}
    s = ctypes.cast(ptr, ctypes.c_char_p).value.decode()
    lib.parakeet_capi_free_string(ptr)
    return json.loads(s) if s else {}


# --- Motor batch: sherpa-onnx (ONNX int8, CPU) ------------------------------
class SherpaEngine:
    def __init__(self):
        import sherpa_onnx  # import perezoso: solo si se usa este motor.

        model_dir = os.environ.get(
            "PARAKEET_MODEL_DIR",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "parakeet-tdt-0.6b-v3"),
        )
        print(f"[sherpa] cargando ONNX int8 desde {model_dir} ({NUM_THREADS} hilos)...", flush=True)
        self._r = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=f"{model_dir}/encoder.int8.onnx",
            decoder=f"{model_dir}/decoder.int8.onnx",
            joiner=f"{model_dir}/joiner.int8.onnx",
            tokens=f"{model_dir}/tokens.txt",
            num_threads=NUM_THREADS,
            model_type="nemo_transducer",
            debug=False,
        )

    def transcribe(self, samples: np.ndarray) -> str:
        stream = self._r.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self._r.decode_stream(stream)
        return stream.result.text.strip()


# --- Motor batch: parakeet.cpp (GGUF q8_0, ggml + Vulkan/iGPU) --------------
class ParakeetCppEngine:
    def __init__(self):
        gguf = os.environ.get("PARAKEET_GGUF", "/models/parakeet-cpp/tdt-0.6b-v3-q8_0.gguf")
        print(f"[parakeet-cpp] cargando {gguf} (lang={LANG})...", flush=True)
        self._lib = _parakeet_lib()
        self._ctx = self._lib.parakeet_capi_load(gguf.encode())
        if not self._ctx:
            raise RuntimeError(f"parakeet_capi_load falló para {gguf}")
        self._lang = LANG.encode()

    def transcribe(self, samples: np.ndarray) -> str:
        arr = np.ascontiguousarray(samples, dtype=np.float32)
        ptr = arr.ctypes.data_as(_FPTR)
        p = self._lib.parakeet_capi_transcribe_pcm_lang(
            self._ctx, ptr, len(arr), SAMPLE_RATE, 0, self._lang
        )
        if not p:
            err = self._lib.parakeet_capi_last_error(self._ctx)
            raise RuntimeError("parakeet.cpp transcribe falló: " + (err.decode() if err else "?"))
        s = ctypes.cast(p, ctypes.c_char_p).value.decode()
        self._lib.parakeet_capi_free_string(p)
        return s.strip()


# --- Motor streaming: parakeet.cpp cache-aware (Nemotron) -------------------
class StreamingModel:
    """Modelo streaming residente. Cada conexión abre su propia sesión (stream)."""

    def __init__(self, gguf: str):
        print(f"[stream] cargando modelo streaming {gguf} (lang={LANG})...", flush=True)
        self._lib = _parakeet_lib()
        self._ctx = self._lib.parakeet_capi_load(gguf.encode())
        if not self._ctx:
            raise RuntimeError(f"parakeet_capi_load (streaming) falló para {gguf}")

    def begin(self, lang: str, query: dict | None = None) -> "StreamingSession":
        """Abre una sesión de dictado. Es lo único que usa el WebSocket. Nemotron no
        tiene opciones por sesión: los parámetros de query (salvo lang) se ignoran."""
        return StreamingSession(self, lang)

    def public_config(self) -> dict:
        return {"engine": "parakeet", "gguf": os.path.basename(STREAM_GGUF)}

    # --- capa nativa: solo la usa StreamingSession -------------------------
    def _begin(self, lang: str):
        s = self._lib.parakeet_capi_stream_begin_lang(self._ctx, lang.encode())
        if not s:
            err = self._lib.parakeet_capi_last_error(self._ctx)
            raise RuntimeError("stream_begin falló: " + (err.decode() if err else "?"))
        return s

    def _feed(self, stream, samples: np.ndarray) -> dict:
        arr = np.ascontiguousarray(samples, dtype=np.float32)
        ptr = arr.ctypes.data_as(_FPTR)
        with _INFER_LOCK:
            return _take_json(self._lib, self._lib.parakeet_capi_stream_feed_json(stream, ptr, len(arr)))

    def _finalize(self, stream) -> dict:
        with _INFER_LOCK:
            return _take_json(self._lib, self._lib.parakeet_capi_stream_finalize_json(stream))

    def _free(self, stream):
        self._lib.parakeet_capi_stream_free(stream)


class StreamingSession:
    """Una sesión de dictado: dueña del stream nativo y del rollover.

    El rollover corta la sesión nativa al superar PARAKEET_STREAM_MAX_SESSION_S y
    abre otra, sin que el cliente se entere: el texto pendiente de la sesión
    vieja se concatena al delta de este chunk, así que quien llame a feed() no
    tiene que hacer nada. Vive aquí, y no en el handler del WebSocket, porque es
    política de ciclo de vida del recurso nativo, no del transporte.
    """

    def __init__(self, model: "StreamingModel", lang: str):
        self._model = model
        self._lang = lang
        self._stream = model._begin(lang)
        self.fed = 0          # muestras de toda la sesión
        self.rollovers = 0
        self._sess_fed = 0    # muestras de la sesión nativa en curso

    @property
    def audio_s(self) -> float:
        return self.fed / SAMPLE_RATE

    def feed(self, samples: np.ndarray) -> dict:
        """Alimenta PCM y devuelve el doc del C-API, más dos claves propias:

        audio_s   segundos de audio de toda la sesión
        rollover  True si esta llamada cortó y reabrió la sesión nativa
        """
        self.fed += len(samples)
        self._sess_fed += len(samples)
        doc = self._model._feed(self._stream, samples)
        doc["audio_s"] = round(self.audio_s, 2)
        doc["rollover"] = False
        if self._must_roll(doc):
            sess_s = self._sess_fed / SAMPLE_RATE
            tail = self._model._finalize(self._stream).get("text", "")
            self._model._free(self._stream)
            self._stream = self._model._begin(self._lang)
            self._sess_fed = 0
            self.rollovers += 1
            doc["text"] = doc.get("text", "") + tail
            doc["rollover"] = True
            print(f"[stream] rollover #{self.rollovers} tras {sess_s:.0f}s de sesión "
                  f"({self.audio_s:.0f}s de conexión)", flush=True)
        return doc

    def _must_roll(self, doc: dict) -> bool:
        if STREAM_MAX_SESSION_S <= 0:
            return False
        sess_s = self._sess_fed / SAMPLE_RATE
        if sess_s < STREAM_MAX_SESSION_S:
            return False
        # Espera a un <EOU> para no partir una palabra; al doble del tope corta
        # igualmente (un dictado sin pausas no debe librarse).
        eou = bool(doc.get("eou", 0)) or bool(_TAG.search(doc.get("text", "")))
        return eou or sess_s >= 2 * STREAM_MAX_SESSION_S

    def finalize(self) -> dict:
        return self._model._finalize(self._stream)

    def close(self):
        self._model._free(self._stream)


# --- Motor streaming alternativo: TinyASR (Zipformer INT4, CPU) -------------
# PARAKEET_STREAM_ENGINE=tinyasr. TinyASR re-decodifica la frase abierta con
# contexto completo cada 0,16-0,32 s, pero solo la confirma al acabarla (~4 s).
# Con parciales (TINYASR_PARTIALS=1), StableTyper teclea antes las palabras que
# llevan TINYASR_HOLD s sin cambiar y, si cambian después, manda "backspace" para
# corregir: eso exige un cliente que entienda "backspace". Con TINYASR_PARTIALS=0
# solo emite texto confirmado, como Nemotron (sirve a cualquier cliente).
def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name, "").strip().lower()
    if not v:
        return default
    if v in ("1", "true", "yes", "on", "si", "sí"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise SystemExit(f"{name}={v!r}: se espera 1/0, true/false, on/off")


def _num(name: str, raw, cast, lo, hi):
    try:
        v = cast(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name}={raw!r}: no es un número")
    if not lo <= v <= hi:
        raise ValueError(f"{name}={v}: fuera de rango [{lo}, {hi}]")
    return v


# (nombre de env, parámetro de query, tipo, defecto, mínimo, máximo)
_TINY_TUNABLES = [
    ("TINYASR_HOLD", "hold", float, 0.3, 0.0, 5.0),
    ("TINYASR_PUNCT_FIX", "punct_fix", int, 12, 0, 10**6),
    ("TINYASR_MAX_BACK", "max_back", int, 8, 1, 10**6),
]


class TinyAsrStreamingModel:
    def __init__(self):
        from stable_typer import StableTyper, parse  # noqa: F401 (comprobación temprana)

        lib = ctypes.CDLL(os.environ.get("TINYASR_LIB", "libtinyasr.so"))
        lib.tinyasr_load_file.restype = ctypes.c_void_p
        lib.tinyasr_load_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_lang_count.restype = ctypes.c_uint32
        lib.tinyasr_lang_count.argtypes = [ctypes.c_void_p]
        lib.tinyasr_lang.restype = ctypes.c_char_p
        lib.tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_session_new.restype = ctypes.c_void_p
        lib.tinyasr_session_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32,
                                            ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_session_set_context.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
                                                    ctypes.c_char_p, ctypes.c_float]
        lib.tinyasr_session_push.restype = ctypes.c_char_p
        lib.tinyasr_session_push.argtypes = [ctypes.c_void_p, _FPTR, ctypes.c_size_t]
        lib.tinyasr_session_finish.restype = ctypes.c_char_p
        lib.tinyasr_session_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_session_free.argtypes = [ctypes.c_void_p]
        self.lib = lib

        model = os.environ.get("TINYASR_MODEL", "/models/tinyasr/en-es-it-pt.tzf")
        vad = os.environ.get("TINYASR_VAD", "/models/tinyasr/silero_vad.onnx")
        try:
            threads = _num("TINYASR_THREADS", os.environ.get("TINYASR_THREADS", "4"), int, 1, 64)
            self.beam = _num("TINYASR_BEAM", os.environ.get("TINYASR_BEAM", "4"), int, 1, 16)
            self.defaults = {q: _num(env, os.environ.get(env, str(d)), t, lo, hi)
                             for env, q, t, d, lo, hi in _TINY_TUNABLES}
            self.context_score = _num("TINYASR_CONTEXT_SCORE", os.environ.get("TINYASR_CONTEXT_SCORE", "1.5"),
                                      float, 0.0, 10.0)
        except ValueError as e:
            raise SystemExit(str(e))
        self.low_cpu = _env_bool("TINYASR_LOW_CPU", False)
        self.defaults["partials"] = _env_bool("TINYASR_PARTIALS", True)
        self.defaults["context"] = os.environ.get("TINYASR_CONTEXT", "")

        print(f"[stream] cargando TinyASR {model} (lang={LANG}, hilos={threads}, beam={self.beam}, "
              f"low_cpu={self.low_cpu})...", flush=True)
        err = ctypes.create_string_buffer(512)
        self.m = lib.tinyasr_load_file(model.encode(), vad.encode(), err, len(err))
        if not self.m:
            raise RuntimeError(f"tinyasr_load_file falló: {err.value.decode()}")
        lib.tinyasr_set_threads(self.m, threads)
        self.langs = [lib.tinyasr_lang(self.m, i).decode() for i in range(lib.tinyasr_lang_count(self.m))]
        if LANG.lower() not in [x.lower() for x in self.langs] and LANG.split("-")[0].lower() not in \
                [x.split("-")[0].lower() for x in self.langs]:
            raise RuntimeError(f"PARAKEET_LANG={LANG} no está en el modelo TinyASR ({', '.join(self.langs)})")
        print(f"[stream] TinyASR: idiomas {self.langs}; por defecto {self.public_config()}", flush=True)

    def public_config(self) -> dict:
        return {"engine": "tinyasr", "langs": self.langs, "beam": self.beam, "low_cpu": self.low_cpu,
                **{k: v for k, v in self.defaults.items() if k != "context"},
                "context": bool(self.defaults["context"])}

    def options(self, query: dict) -> dict:
        """Opciones de una sesión: los defectos del entorno, con lo que pida la query
        (?partials=0&hold=0.5&punct_fix=12&max_back=8&context=Kubernetes,Lernmi).
        ValueError con un mensaje claro si un valor no vale."""
        opt = dict(self.defaults)
        for _env, q, t, _d, lo, hi in _TINY_TUNABLES:
            if q in query:
                opt[q] = _num(q, query[q], t, lo, hi)
        if "partials" in query:
            v = query["partials"].strip().lower()
            if v not in ("0", "1", "true", "false", "on", "off"):
                raise ValueError(f"partials={v!r}: se espera 1/0")
            opt["partials"] = v in ("1", "true", "on")
        if "context" in query:
            opt["context"] = query["context"][:2000]
        return opt

    def begin(self, lang: str, query: dict | None = None) -> "TinyAsrStreamingSession":
        return TinyAsrStreamingSession(self, lang, self.options(query or {}))


class TinyAsrStreamingSession:
    """Misma interfaz que StreamingSession: feed/finalize/close, audio_s, rollovers.

    El doc lleva "text" (teclear) y "backspace" (borrar antes de teclear). Sin
    rollover: TinyASR solo guarda el audio de la frase abierta + 4 s de contexto."""

    def __init__(self, model: TinyAsrStreamingModel, lang: str, opt: dict):
        from stable_typer import StableTyper

        self._m = model
        err = ctypes.create_string_buffer(512)
        self._s = model.lib.tinyasr_session_new(model.m, lang.encode(), None, model.beam, int(model.low_cpu),
                                                err, len(err))
        if not self._s:
            raise ValueError("idioma no válido para TinyASR: " + err.value.decode())
        if opt["context"]:
            # Sesgo hacia vocabulario propio (nombres, siglas): la "description" del C-API.
            model.lib.tinyasr_session_set_context(self._s, None, opt["context"].encode(), None,
                                                  model.context_score)
        # Sin parciales: hold infinito = solo se teclea lo confirmado, nunca hay backspace.
        hold = opt["hold"] if opt["partials"] else float("inf")
        self._typer = StableTyper(hold=hold, punct_fix=opt["punct_fix"], max_back=opt["max_back"])
        self.opt = opt
        self.fed = 0
        self.rollovers = 0

    @property
    def audio_s(self) -> float:
        return self.fed / SAMPLE_RATE

    def _doc(self, raw, final: bool) -> dict:
        from stable_typer import parse

        events = parse(raw)
        ops = (self._typer.finish if final else self._typer.push)(events, self.audio_s)
        # Varias ops en una llamada se funden: borrar lo de la primera y teclear el resto.
        bs, text = 0, ""
        for b, t in ops:
            if b > len(text):
                bs += b - len(text)
                text = ""
            else:
                text = text[: len(text) - b]
            text += t
        eou = any(e.get("type") == "eou" and e.get("p", 0) > 0.5 for e in events)
        return {"text": text, "backspace": bs, "eou": eou,
                "audio_s": round(self.audio_s, 2), "rollover": False}

    def feed(self, samples: np.ndarray) -> dict:
        arr = np.ascontiguousarray(samples, dtype=np.float32)
        self.fed += len(arr)
        raw = self._m.lib.tinyasr_session_push(self._s, arr.ctypes.data_as(_FPTR), len(arr))
        return self._doc(raw, final=False)

    def finalize(self) -> dict:
        return self._doc(self._m.lib.tinyasr_session_finish(self._s), final=True)

    def close(self):
        if self._s:
            self._m.lib.tinyasr_session_free(self._s)
            self._s = None


_ENGINES = {"sherpa": SherpaEngine, "parakeet-cpp": ParakeetCppEngine}

print(f"Motor batch: PARAKEET_ENGINE={ENGINE}", flush=True)
# "none": sin motor batch. No carga el TDT (~1 GB) y /v1/audio/transcriptions da 503.
if ENGINE != "none" and ENGINE not in _ENGINES:
    raise SystemExit(f"PARAKEET_ENGINE inválido: {ENGINE!r} (opciones: none, {', '.join(_ENGINES)})")
engine = None
if ENGINE != "none":
    _t0 = time.time()
    engine = _ENGINES[ENGINE]()
    print(f"Modelo batch cargado en {time.time() - _t0:.2f}s.", flush=True)
else:
    print("Batch desactivado: /v1/audio/transcriptions responde 503.", flush=True)

if STREAM_ENGINE not in ("parakeet", "tinyasr"):
    raise SystemExit(f"PARAKEET_STREAM_ENGINE inválido: {STREAM_ENGINE!r} (opciones: parakeet, tinyasr)")
stream_model = None
if STREAM_ENGINE == "tinyasr" or STREAM_GGUF:
    try:
        _t0 = time.time()
        stream_model = TinyAsrStreamingModel() if STREAM_ENGINE == "tinyasr" else StreamingModel(STREAM_GGUF)
        print(f"Modelo streaming cargado en {time.time() - _t0:.2f}s. WS /v1/audio/stream activo.", flush=True)
    except Exception as e:
        # No fatal: el batch sigue sirviendo aunque el streaming no cargue.
        print(f"AVISO: no se pudo cargar el modelo streaming ({e}); WS deshabilitado.", flush=True)
        stream_model = None
else:
    print("Streaming desactivado (define PARAKEET_STREAM_GGUF, o PARAKEET_STREAM_ENGINE=tinyasr).", flush=True)


@app.post("/v1/audio/transcriptions")
def transcriptions():
    if engine is None:
        return jsonify({"error": "batch desactivado (PARAKEET_ENGINE=none)"}), 503
    f = request.files.get("file")
    if f is None:
        return jsonify({"error": "missing 'file'"}), 400

    t0 = time.time()
    samples = _decode_to_samples(f.read())
    with _INFER_LOCK:
        text = engine.transcribe(samples)
    dur = len(samples) / SAMPLE_RATE
    print(f"[{ENGINE}] transcrito {dur:.1f}s audio en {(time.time()-t0)*1000:.0f}ms -> {text[:60]!r}", flush=True)

    if request.form.get("response_format") == "text":
        return text, 200, {"Content-Type": "text/plain; charset=utf-8"}
    return jsonify({"text": text})


@app.get("/health")
def health():
    return jsonify({"status": "healthy", "engine": ENGINE, "streaming": bool(stream_model),
                    "stream": stream_model.public_config() if stream_model else None})


# --- WebSocket de streaming (flask-sock) ------------------------------------
# Registrado siempre; si no hay modelo streaming, cierra con un aviso.
try:
    from flask_sock import Sock

    # simple-websocket señala el cierre del peer con ConnectionClosed (no es
    # ConnectionError); lo tratamos como cierre normal. Tupla vacía si no existe.
    try:
        from simple_websocket import ConnectionClosed as _WSClosed
        _WS_CLOSED = (ConnectionError, OSError, _WSClosed)
    except Exception:
        _WS_CLOSED = (ConnectionError, OSError)

    sock = Sock(app)

    @sock.route("/v1/audio/stream")
    def audio_stream(ws):
        """Recibe PCM float32 16k mono (frames binarios); responde JSON por chunk.

        Mensajes del cliente:  binario = PCM;  texto "EOS" = finalizar.
        Mensajes del servidor:
          {"type":"chunk","text":"<recién confirmado>","eou":bool,"t":<seg>}
          {"type":"final","text":"<cola final>"}
        """
        if stream_model is None:
            ws.send(json.dumps({"type": "error", "msg": "streaming no habilitado en el servidor"}))
            return
        # lang por query (?lang=es)
        # Query: lang y, con TinyASR, opciones de sesión (ver TinyAsrStreamingModel.options).
        query = {k: v[-1] for k, v in parse_qs(request.query_string.decode(), keep_blank_values=False).items()}
        lang = query.pop("lang", "") or LANG
        try:
            session = stream_model.begin(lang, query)
        except ValueError as e:
            ws.send(json.dumps({"type": "error", "msg": str(e)}))
            return
        print(f"[stream] conexión nueva (lang={lang})", flush=True)
        t_start = time.time()
        next_progress = STREAM_PROGRESS_S
        # ws.receive(timeout=...) devuelve None tanto al cerrar el cliente como al
        # agotarse el timeout: en ambos casos cerramos la sesión (un cliente vivo
        # que dicta envía frames de forma continua, así que un silencio largo
        # significa que se fue o se colgó). timeout=None => bloqueante (sin idle).
        recv_timeout = STREAM_IDLE_TIMEOUT if STREAM_IDLE_TIMEOUT > 0 else None
        reason = "cliente cerró"
        try:
            while True:
                # receive y send levantan la misma excepción al caerse el peer, así
                # que una sola guarda cubre toda la iteración.
                try:
                    msg = ws.receive(timeout=recv_timeout)
                    if msg is None:
                        reason = "cliente cerró" if recv_timeout is None else f"inactividad >{STREAM_IDLE_TIMEOUT:g}s"
                        break
                    if isinstance(msg, (bytes, bytearray)):
                        doc = session.feed(np.frombuffer(msg, dtype=np.float32))
                        text = _TAG.sub(" ", doc.get("text", ""))
                        eou = bool(doc.get("eou", 0)) or bool(_TAG.search(doc.get("text", "")))
                        bs = int(doc.get("backspace", 0))
                        if text or eou or bs:
                            msg = {
                                "type": "chunk", "text": text, "eou": eou,
                                "t": round(time.time() - t_start, 3),
                                "audio_s": doc["audio_s"],
                            }
                            if bs:  # borrar bs caracteres antes de teclear text
                                msg["backspace"] = bs
                            ws.send(json.dumps(msg))
                        if STREAM_PROGRESS_S > 0 and session.audio_s >= next_progress:
                            print(f"[stream] sesión viva: {session.audio_s:.0f}s de audio "
                                  f"en {time.time()-t_start:.0f}s de reloj "
                                  f"({session.rollovers} rollovers)", flush=True)
                            while next_progress <= session.audio_s:
                                next_progress += STREAM_PROGRESS_S
                    elif msg == "EOS":
                        doc = session.finalize()
                        msg = {"type": "final", "text": _TAG.sub(" ", doc.get("text", ""))}
                        if doc.get("backspace"):
                            msg["backspace"] = int(doc["backspace"])
                        ws.send(json.dumps(msg))
                        reason = "EOS"
                        break
                    # Cualquier otro mensaje se ignora (sin busy-loop: el receive
                    # de arriba bloquea hasta el siguiente frame o el timeout).
                except _WS_CLOSED:
                    reason = "conexión perdida"
                    break
        finally:
            session.close()
            print(f"[stream] conexión cerrada ({session.audio_s:.1f}s de audio en "
                  f"{time.time()-t_start:.0f}s de reloj; {session.rollovers} rollovers; {reason})",
                  flush=True)

except ImportError:
    print("flask-sock no instalado: WS /v1/audio/stream no disponible.", flush=True)


if __name__ == "__main__":
    # threaded=True: necesario para WS de larga duración + peticiones batch.
    app.run(
        host=os.environ.get("PARAKEET_HOST", "127.0.0.1"),
        port=int(os.environ.get("PARAKEET_PORT", "8000")),
        threaded=True,
    )
