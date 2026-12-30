"""Pruebas de StableTyper con eventos sintéticos de TinyASR.

    python3 -m unittest test_stable_typer -v
"""
import unittest

from stable_typer import StableTyper


def W(text, start):
    return {"text": text, "start": start, "end": start + 0.3, "join": False}


def partial(*words, tail=()):
    return [{"type": "partial", "open": list(words), "tail": list(tail)}]


def commit(*words):
    return [{"type": "commit", "words": list(words)}]


def screen_after(st, steps):
    """Aplica las ops a una pantalla, como hace turbo-whisper."""
    scr = ""
    for pos, events, *fin in steps:
        ops = st.finish(events, pos) if fin else st.push(events, pos)
        for bs, add in ops:
            scr = scr[: len(scr) - bs] + add
    return scr


class StableTyperTest(unittest.TestCase):
    def test_teclea_tras_hold(self):
        st = StableTyper(hold=0.3)
        hola, que = W("Hola", 0.0), W("qué", 0.4)
        self.assertEqual(st.push(partial(hola, que), 1.0), [])         # recién visto
        self.assertEqual(st.push(partial(hola, que), 1.32), [(0, "Hola")])  # estable; "qué" es la última

    def test_duda_un_instante_no_corrige(self):
        st = StableTyper(hold=0.3)
        a, b, c = W("ropa.", 0.0), W("La", 0.4), W("mayoría", 0.7)
        steps = [
            (1.0, partial(a, b, c)),
            (1.32, partial(a, b, c, tail=[W("de", 1.0)])),
            (1.64, partial(W("ropa,", 0.0), W("la", 0.4), c)),   # duda...
            (1.96, partial(a, b, c, tail=[W("de", 1.0)])),        # ...y vuelve
        ]
        bs_total = 0
        for pos, ev in steps:
            bs_total += sum(b for b, _ in st.push(ev, pos))
        self.assertEqual(bs_total, 0)

    def test_cambio_estable_corrige_con_backspace(self):
        st = StableTyper(hold=0.3)
        steps = [
            (1.0, partial(W("macho", 0.0), W("Pichu", 0.4), W("y", 0.8))),
            (1.32, partial(W("macho", 0.0), W("Pichu", 0.4), W("y", 0.8))),
            (1.64, partial(W("Machu", 0.0), W("Picchu", 0.4), W("y", 0.8))),
            (1.96, partial(W("Machu", 0.0), W("Picchu", 0.4), W("y", 0.8))),
            (2.5, commit(W("Machu", 0.0), W("Picchu", 0.4), W("y", 0.8)), "fin"),
        ]
        self.assertEqual(screen_after(st, steps), "Machu Picchu y")

    def test_sin_parciales_nunca_borra(self):
        st = StableTyper(hold=float("inf"))
        ops = st.push(partial(W("Hola", 0.0), W("mundo", 0.4)), 5.0)
        self.assertEqual(ops, [])
        ops = st.finish(commit(W("Hola", 0.0), W("mundo.", 0.4)), 6.0)
        self.assertEqual(ops, [(0, "Hola mundo.")])

    def test_coma_cara_se_queda(self):
        st = StableTyper(hold=0.3, punct_fix=3)
        ws = [W(t, i * 0.4) for i, t in enumerate("uno dos tres cuatro cinco seis".split())]
        st.push(partial(*ws), 0.0)
        st.push(partial(*ws), 1.0)                     # teclea las cinco primeras
        ws2 = [W("uno,", 0.0)] + ws[1:]
        st.push(partial(*ws2), 1.5)
        ops = st.push(partial(*ws2), 2.0)              # coma estable al principio: cara
        self.assertTrue(all(b == 0 for b, _ in ops))
        self.assertEqual(_words(st.typed), "uno dos tres cuatro cinco")


def _words(s):
    return " ".join(s.split())


if __name__ == "__main__":
    unittest.main()
