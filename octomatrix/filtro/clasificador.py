"""La IA que distingue: mira cada valor de la petición y dice qué ataque parece y su categoría OWASP 2025.

Solo escala. Quien bloquea son las reglas; lo que esta clase marca llega a revisión.
Mira valores sueltos (un parámetro, un campo, un tramo de la ruta) y no la petición entera: así aprende
cómo es un ataque y no cómo son las rutas de una aplicación, que era por lo que el modelo anterior
marcaba tráfico normal de cualquier sitio nuevo.
"""
import hashlib
import json
import pickle
import random
import re
from pathlib import Path
from urllib.parse import quote, unquote

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler

from ..data.adversarial import ATTACKS, BENIGN_VALUES, split_payloads
from ..features import extract_one

# idor es un número cualquiera: solo se nota sabiendo de quién es el dato. Entrenarlo daría falsos positivos.
# buffer_overflow es solo un texto larguísimo o repetido: para la IA se parecía a una línea de guiones.
SIN_TEXTO_PROPIO = {"idor", "buffer_overflow"}


def cabe_ataque(texto: str) -> bool:
    """En uno o dos caracteres no cabe un ataque (next=/), salvo la comilla suelta con la que se tantea una consulta.
    Tampoco en una línea de puro adorno (+-----+)."""
    if len(texto) <= 2:
        return "'" in texto or '"' in texto
    return not re.fullmatch(r"[-=_*+|~#\s]+", texto)


def preparar(texto: str) -> str:
    for _ in range(3):
        nuevo = unquote(texto)
        if nuevo == texto:
            break
        texto = nuevo
    texto = re.sub(r"([-=_*+~|#])\1{3,}", r"\1\1\1", texto)  # las líneas de adorno (-----) no son un ataque
    return re.sub(r"\d", "0", texto[:2000])


def rasgos(textos):
    # Sin los dos conteos de codificación (el texto ya llega decodificado) ni la longitud cruda
    return np.array([[min(f[0], 2000) / 2000, *f[1:6], *(min(x, 5) for x in f[6:17])]
                     for f in map(extract_one, textos)])


def variantes(carga: str, azar: random.Random, n: int = 40):
    """El mismo ataque escrito de otras formas, para que no se aprenda la frase exacta."""
    nombres = ["users", "usuarios", "clientes", "orders", "cuentas", "pagos"]
    for _ in range(n):
        v = carga
        if azar.random() < .5:
            v = re.sub(r"\b(users|username|password)\b", lambda _: azar.choice(nombres), v)
        if azar.random() < .4:
            v = "".join(c.upper() if azar.random() < .5 else c.lower() for c in v)
        if azar.random() < .4:
            v = azar.choice(["1", "x", "hola", "informe", "juan", "abc "]) + v
        if azar.random() < .3:
            v += azar.choice([" ", "#", "&x=1", " fin", "1"])
        if azar.random() < .2:
            v = quote(v, safe="")
        yield v


class Clasificador:
    def __init__(self, modelo, umbral):
        self.modelo, self.umbral = modelo, umbral

    @classmethod
    def entrenar(cls, normales, validacion, fpr=0.001, semilla=42, parte="all"):
        """normales y validacion: textos normales de fuentes distintas a las de la prueba final.
        parte="train" deja por fuera el 30 % de las cargas, para ajustar midiendo con ellas."""
        azar = random.Random(semilla)
        x, y = [], []
        for tipo, cargas in ATTACKS.items():
            if tipo in SIN_TEXTO_PROPIO:
                continue
            for carga in split_payloads(cargas, parte):
                for v in {carga, *variantes(carga, azar)}:
                    x.append(v)
                    y.append(tipo)
        normales = [*BENIGN_VALUES, *normales]
        x, y = [preparar(t) for t in x + normales], y + ["normal"] * len(normales)
        modelo = Pipeline([
            ("rasgos", FeatureUnion([
                ("trozos", TfidfVectorizer(analyzer="char", ngram_range=(1, 4), max_features=30_000,
                                           sublinear_tf=True)),
                ("seguridad", Pipeline([("f", FunctionTransformer(rasgos)), ("e", MaxAbsScaler())])),
            ])),
            ("clase", LogisticRegression(C=20, class_weight="balanced", max_iter=400)),
        ]).fit(x, y)
        c = cls(modelo, 0.5)
        puntos = np.sort(c.puntajes([t for t in validacion if cabe_ataque(t)])[0])
        k = int(np.ceil((1 - fpr) * len(puntos))) - 1
        c.umbral = float(max(0.5, np.nextafter(puntos[k], 1)))
        return c

    def puntajes(self, textos):
        """(probabilidad de que NO sea normal, tipo de ataque más parecido)."""
        p = self.modelo.predict_proba([preparar(t) for t in textos])
        clases = list(self.modelo.classes_)
        n = clases.index("normal")
        ataque = np.delete(p, n, axis=1)
        nombres = np.delete(np.array(clases, dtype=object), n)
        return 1 - p[:, n], nombres[ataque.argmax(axis=1)]

    def mirar(self, valores):
        """valores: [(campo, texto)]. Devuelve (campo, texto, tipo, puntaje) del más sospechoso, o None."""
        valores = [(c, t) for c, t in valores if cabe_ataque(t)]
        if not valores:
            return None
        p, tipos = self.puntajes([t for _, t in valores])
        i = int(p.argmax())
        return (*valores[i], tipos[i], float(p[i])) if p[i] >= self.umbral else None

    def guardar(self, ruta):
        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_bytes(pickle.dumps({"modelo": self.modelo, "umbral": self.umbral}, protocol=5))
        ruta.with_suffix(".sha256").write_text(hashlib.sha256(ruta.read_bytes()).hexdigest())

    @classmethod
    def cargar(cls, ruta):
        ruta = Path(ruta)
        datos = ruta.read_bytes()
        # Un .pkl ejecuta código al abrirse: solo se abre si es exactamente el que se entrenó
        if hashlib.sha256(datos).hexdigest() != ruta.with_suffix(".sha256").read_text().split()[0]:
            raise ValueError(f"{ruta} cambió desde que se entrenó")
        d = pickle.loads(datos)
        return cls(d["modelo"], d["umbral"])


def cargar_json(ruta):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))
