"""Convierte los eventos de una sesión de TinyASR en tecleo con corrección.

TinyASR re-decodifica la frase abierta ("open") con contexto completo cada
0,32 s, pero solo la confirma ("commit") al acabar la frase: ~4 s de media.
Esta clase teclea antes las palabras de "open" que llevan `hold` segundos de
audio sin cambiar, y si después cambian, borra con retroceso lo justo y
reescribe. Al final el texto en pantalla es exactamente el confirmado.

Cada llamada devuelve operaciones (backspace, texto): primero borrar
`backspace` caracteres, después teclear `texto`.

Sin dependencias: la usan el simulador (sim_typing.py) y parakeet-server.
"""
import json


def _join(base: str, words) -> str:
    for w in words:
        t = w["text"]
        if not t:
            continue
        if base and not w.get("join") and not base.endswith((" ", "\n")):
            base += " "
        base += t
    return base


def _key(w: str) -> str:
    """Palabra sin puntuación ni mayúsculas, para comparar versiones."""
    return "".join(c for c in w.lower() if c.isalnum())


def _common(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class StableTyper:
    TOL = 0.15  # s de tolerancia en el inicio de una palabra entre re-decodificaciones

    def __init__(self, hold: float = 0.3, hold_last: bool = True, prefix: str = "",
                 punct_fix: int = 12, max_back: int = 10**9):
        """hold: segundos de audio que una palabra de "open" debe seguir igual.
        hold_last: no teclear la última palabra de "open" mientras no haya nada
        detrás (suele cambiar de puntuación o crecer).
        prefix: texto ya en pantalla antes de la sesión (decide el espacio inicial).
        punct_fix: si lo tecleado solo difiere en puntuación/mayúsculas, corrige
        únicamente cuando cuesta <= punct_fix retrocesos; si no, lo deja (una coma
        de más o de menos frente a reescribir media frase).
        max_back: no corrige un cambio de palabra más de max_back palabras atrás."""
        self.punct_fix = punct_fix
        self.max_back = max_back
        self.hold = hold
        self.hold_last = hold_last
        self.base = prefix
        self.certain = prefix   # texto confirmado (no cambia)
        self.typed = prefix     # texto en pantalla
        self.n_committed = 0
        self.open = []
        self.tail = []
        self.seen = []          # por palabra de open: (texto, start, pos en que apareció)
        self.committed_words = []  # (palabra, start, end) para métricas

    # -- eventos ----------------------------------------------------------
    def _ingest(self, events, pos):
        for ev in events:
            if ev["type"] == "commit":
                ws = [w for w in ev["words"] if w["text"]]
                self.certain = _join(self.certain, ws)
                self.committed_words += [(w["text"], w["start"], w["end"]) for w in ws]
                self.n_committed += len(ws)
                self.open = self.open[len(ws):]
            elif ev["type"] == "partial":
                self.open = [w for w in ev.get("open", []) if w["text"]]
                self.tail = [w for w in ev.get("tail", []) if w["text"]]
        # Identidad de una palabra = texto + inicio (±TOL s), no su índice: una
        # re-decodificación que inserta o quita una palabra no debe hacer "nuevas"
        # a todas las que vienen detrás.
        prev, seen = self.seen, []
        for w in self.open:
            since = pos
            for t, st, sp in prev:
                if t == w["text"] and abs(st - w["start"]) <= self.TOL:
                    since = sp
                    break
            seen.append((w["text"], w["start"], since))
        self.seen = seen

    def _stable_words(self, pos):
        out = []
        n = len(self.open)
        for i, w in enumerate(self.open):
            if i == n - 1 and self.hold_last and not self.tail:
                break
            since = self.seen[i][2]
            if pos - since < self.hold:
                break
            out.append(w)
        return out

    def _to(self, desired: str, force: bool):
        """Lleva la pantalla hacia `desired`. Sin force, solo corrige cuando una
        versión distinta ya es estable (`desired` contradice lo tecleado); si
        `desired` solo es más corto, espera: la re-decodificación a veces duda un
        instante ("ropa. La" / "ropa, la") y vuelve atrás en la siguiente."""
        if desired.startswith(self.typed):
            add = desired[len(self.typed):]
            self.typed = desired
            return [(0, add)] if add else []
        p = _common(self.typed, desired)
        if not force and p >= len(desired):
            return []
        tw, dw = self.typed.split(" "), desired.split(" ")
        j = next((i for i in range(min(len(tw), len(dw))) if _key(tw[i]) != _key(dw[i])),
                 min(len(tw), len(dw)))
        if j >= len(tw):
            # mismas palabras: solo cambian puntuación/mayúsculas
            lazy = len(self.typed) - p > self.punct_fix
        else:
            # cambia una palabra (o sobran palabras tecleadas, si j >= len(dw))
            lazy = j < len(dw) and len(tw) - j > self.max_back
        if lazy:
            extra = dw[len(tw):]
            if not extra:
                return []
            add = " " + " ".join(extra)
            self.typed += add
            return [(0, add)]
        bs = len(self.typed) - p
        add = desired[p:]
        self.typed = desired
        return [(bs, add)]

    def push(self, events, pos):
        self._ingest(events, pos)
        return self._to(_join(self.certain, self._stable_words(pos)), force=False)

    def finish(self, events, pos):
        self._ingest(events, pos)
        self.open, self.tail = [], []
        return self._to(self.certain, force=True)

    def text(self) -> str:
        """Texto final en pantalla (con punct_fix/max_back puede diferir del confirmado)."""
        return self.typed[len(self.base):].strip()


def parse(raw):
    """JSON de tinyasr_session_push/finish (bytes, str o None) -> lista de eventos."""
    if not raw:
        return []
    if isinstance(raw, bytes):
        raw = raw.decode()
    return json.loads(raw)
