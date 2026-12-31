"""Entrena el clasificador OWASP sin datos externos.

  python scripts/entrenar_clasificador.py --ajuste   # deja por fuera el 30 % de las cargas y mide con ellas
  python scripts/entrenar_clasificador.py            # modelo definitivo: models/clasificador.pkl

Textos normales: nombres de archivo y documentación de Python y de los paquetes instalados. Se guardan en
models/corpus.json.gz: con ese archivo y las mismas versiones sale el mismo modelo en cualquier equipo.
La prueba final va aparte, en scripts/medir_modelo.py, con fuentes que aquí no se usan.
"""
import argparse
import ast
import collections
import gzip
import json
import random
import sys
import sysconfig
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from octomatrix.data.adversarial import ATTACKS, split_payloads  # noqa: E402
from octomatrix.filtro.clasificador import Clasificador  # noqa: E402
from octomatrix.filtro.revisar import OWASP, revisar  # noqa: E402

LIB = Path(sysconfig.get_paths()["stdlib"])
PAQUETES = Path(sysconfig.get_paths()["purelib"])
BUSCADOR = {"rutas": {"/buscar": {"metodos": ["GET", "POST"]}}}


def prosa(archivos):
    """Frases de la documentación (docstrings), una por línea."""
    v = set()
    for f in archivos:
        try:
            arbol = ast.parse(f.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for nodo in ast.walk(arbol):
            if isinstance(nodo, (ast.FunctionDef, ast.ClassDef, ast.Module)):
                v |= {x.strip() for x in (ast.get_docstring(nodo) or "").splitlines() if len(x.strip()) > 8}
    return v


def de(*paquetes):
    return sorted(p for x in paquetes for p in (PAQUETES / x).rglob("*.py"))


def corpus():
    """Cada parte sale de paquetes distintos: así el umbral y las medidas no usan textos parecidos a los vistos."""
    azar = random.Random(7)
    lib = sorted(p for p in LIB.rglob("*.py") if not {"site-packages", "test"} & set(p.parts))
    temas = (LIB / "pydoc_data" / "topics.py").read_text(encoding="utf-8")
    manual = {s.strip() for n in ast.walk(ast.parse(temas)) if isinstance(n, ast.Constant) and isinstance(n.value, str)
              for s in n.value.splitlines() if len(s.strip()) > 8}
    archivos = sorted({p.name for r in (PAQUETES, LIB) for p in r.rglob("*") if p.suffix != ".pyc"})
    azar.shuffle(archivos)
    n = len(archivos)
    partes = {"entrenar": (prosa(de("flask", "werkzeug", "jinja2", "click", "joblib", "pandas", "sklearn")) | prosa(lib[::2]),
                           archivos[:n // 2]),
              "umbral": (prosa(de("scipy", "numpy")), archivos[n // 2:n * 3 // 4]),
              "ajuste": (prosa(lib[1::2]) | manual | prosa(de("pyarrow", "pygments", "_pytest")), archivos[n * 3 // 4:])}
    vistos, salida = set(), {}
    for nombre, (textos, nombres) in partes.items():
        textos = sorted(textos - vistos)
        azar.shuffle(textos)
        salida[nombre] = textos[:9000] + [x for x in nombres if x not in vistos][:3000]
        vistos |= set(salida[nombre])
    return salida


def recorrer(clas, campo, texto):
    d = revisar(BUSCADOR, "POST", "/buscar", "10.0.0.5", "", [(campo, texto)])
    if d.hallazgo.accion in ("ataque", "raro"):
        return {"ataque": "corta", "raro": "revisa_regla"}[d.hallazgo.accion], d.hallazgo.regla
    m = clas.mirar([(campo, texto)])
    return ("revisa_ia", m[2]) if m else ("pasa", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ajuste", action="store_true")
    ap.add_argument("--salida", type=Path, default=RAIZ / "models" / "clasificador.pkl")
    a = ap.parse_args()
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    guardado = a.salida.with_name("corpus.json.gz")
    if guardado.exists():
        textos = json.loads(gzip.decompress(guardado.read_bytes()))
    else:
        textos = corpus()
        guardado.write_bytes(gzip.compress(json.dumps(textos, ensure_ascii=False).encode(), mtime=0))
    clas = Clasificador.entrenar(textos["entrenar"], textos["umbral"], parte="train" if a.ajuste else "all")
    print(f"entrenado con {len(textos['entrenar'])} textos normales; umbral {clas.umbral:.3f} con {len(textos['umbral'])}")
    if not a.ajuste:
        clas.guardar(a.salida)
        return print(a.salida, a.salida.with_suffix(".sha256").read_text())
    r = [(t, *recorrer(clas, "q", t)) for t in textos["ajuste"]]
    c = collections.Counter(x[1] for x in r)
    print(f"normales de ajuste: {len(r)} {dict(c)}")
    for x in [x for x in r if x[1] == "revisa_ia"][:25]:
        print("   ", x[2], repr(x[0][:90]))
    c, pasan = collections.Counter(), []
    for tipo, cargas in ATTACKS.items():
        for carga in split_payloads(cargas, "holdout"):
            que, dicho = recorrer(clas, "url" if "://" in carga else "q", carga)
            c[que] += 1
            c["categoría correcta"] += que != "pasa" and OWASP.get(dicho, "")[:1] == OWASP.get(tipo, "")[:1]
            if que == "pasa":
                pasan.append((tipo, carga[:50]))
    print("ataques de ajuste:", dict(c), "\n  pasan:", pasan)


if __name__ == "__main__":
    main()
