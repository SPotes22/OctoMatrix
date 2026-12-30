"""Entrena el clasificador OWASP sin datos externos y lo mide con textos que no vio.

  python scripts/entrenar_clasificador.py [--reales peticiones.txt]

Normales de entrenamiento: nombres y documentación de los paquetes instalados. Normales de prueba: otras
fuentes (biblioteca estándar de Python). --reales: líneas "GET /ruta HTTP/1.1" 200 de un registro propio;
solo se usan para medir, nunca para entrenar.
"""
import argparse
import ast
import collections
import random
import re
import sys
import sysconfig
from pathlib import Path
from urllib.parse import parse_qsl, unquote

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from octomatrix.data.adversarial import ATTACKS, split_payloads  # noqa: E402
from octomatrix.filtro.casos import cargar_json  # noqa: E402
from octomatrix.filtro.clasificador import SIN_TEXTO_PROPIO, Clasificador  # noqa: E402
from octomatrix.filtro.revisar import OWASP, revisar  # noqa: E402

LIB = Path(sysconfig.get_paths()["stdlib"])
PAQUETES = Path(sysconfig.get_paths()["purelib"])


def nombres(raiz, n, azar, salvo=()):
    v = sorted({p.name for p in raiz.rglob("*") if not set(salvo) & set(p.parts)})
    azar.shuffle(v)
    return v[:n]


def prosa(archivos, n, azar):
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
    v = sorted(v)
    azar.shuffle(v)
    return v[:n]


BUSCADOR = {"rutas": {"/buscar": {"metodos": ["GET", "POST"]}}}


def recorrer(clas, campo, texto):
    d = revisar(BUSCADOR, "POST", "/buscar", "10.0.0.5", "", [(campo, texto)])
    if d.hallazgo.accion in ("ataque", "raro"):
        return {"ataque": "corta", "raro": "revisa_regla"}[d.hallazgo.accion], d.hallazgo.regla
    m = clas.mirar([(campo, texto)])
    return ("revisa_ia", m[2]) if m else ("pasa", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reales", type=Path)
    ap.add_argument("--final", action="store_true", help="mide además con otra fuente nunca usada para ajustar")
    ap.add_argument("--salida", type=Path, default=RAIZ / "models" / "clasificador.joblib")
    a = ap.parse_args()
    azar = random.Random(7)
    archivos = sorted(p for x in ("flask", "werkzeug", "jinja2", "waitress", "click", "joblib", "pandas")
                      for p in (PAQUETES / x).rglob("*.py"))
    base = nombres(PAQUETES, 6000, azar) + prosa(archivos, 6000, azar)
    azar.shuffle(base)
    corte = len(base) * 2 // 3
    clas = Clasificador.entrenar(base[:corte], base[corte:])
    clas.guardar(a.salida)
    vistos = set(base)
    print(f"entrenado con {corte} textos normales; umbral {clas.umbral:.3f}")

    pruebas = {
        "nombres de archivo": nombres(LIB, 3500, azar, ("site-packages", "__pycache__")),
        "frases": prosa(sorted(p for p in LIB.rglob("*.py") if "site-packages" not in p.parts
                               and "test" not in p.parts)[:900], 3500, azar),
    }
    print("\nNORMALES que no vio (cada una distinta)")
    for nombre, textos in pruebas.items():
        textos = [t for t in textos if t not in vistos]
        r = [(t, *recorrer(clas, "q", t)) for t in textos]
        c = collections.Counter(x[1] for x in r)
        print(f"  {nombre}: {len(r)} | cortadas {c['corta']} | a revisión por regla {c['revisa_regla']}"
              f" | a revisión por IA {c['revisa_ia']}")
        for x in [x for x in r if x[1] != "pasa"][:12]:
            print("     ", x[1], x[2], repr(x[0][:80]))
    if a.final:
        temas = (LIB / "pydoc_data" / "topics.py").read_text(encoding="utf-8")
        partes = [s for n in ast.walk(ast.parse(temas)) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                  for s in n.value.splitlines()]
        pruebas_py = prosa(sorted(LIB.glob("test/**/*.py")), 6000, azar)
        for nombre, textos in (("manual de Python", partes), ("pruebas de Python", pruebas_py)):
            textos = sorted({t.strip() for t in textos if len(t.strip()) > 8} - vistos)
            azar.shuffle(textos)
            r = [(t, *recorrer(clas, "q", t)) for t in textos[:4000]]
            c = collections.Counter(x[1] for x in r)
            print(f"  FINAL, {nombre}: {len(r)} | cortadas {c['corta']} | a revisión por regla {c['revisa_regla']}"
                  f" | a revisión por IA {c['revisa_ia']}")
            for x in [x for x in r if x[1] == "corta"]:
                print("     ", x[2], repr(x[0][:90]))
    if a.reales:
        malas, total = [], set()
        for linea in a.reales.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r'"\S+ (\S+) HTTP', linea)
            if not m:
                continue
            ruta, _, q = m[1].partition("?")
            total.add((ruta, q))
        for ruta, q in sorted(total):
            valores = [("ruta", unquote(s)) for s in ruta.split("/")] + parse_qsl(q)
            v = clas.mirar(valores)
            if v:
                malas.append((v[0], v[2], round(v[3], 2)))
        print(f"  peticiones reales: {len(total)} distintas | a revisión por IA {len(malas)} {malas[:8]}")

    print("\nATAQUES con cargas que no vio")
    cat = collections.defaultdict(collections.Counter)
    fallos = []
    for tipo, cargas in ATTACKS.items():
        for carga in split_payloads(cargas, "holdout"):
            que, tipo_dicho = recorrer(clas, "url" if "://" in carga else "q", carga)
            k = OWASP.get(tipo, ("fuera del Top 10", ""))[0]
            cat[k][que] += 1
            if que != "pasa":
                cat[k]["bien"] += OWASP.get(tipo_dicho, ("fuera del Top 10", ""))[0] == k
            if que == "pasa":
                fallos.append((tipo, carga[:60]))
    for k, c in sorted(cat.items()):
        n = c["corta"] + c["revisa_regla"] + c["revisa_ia"] + c["pasa"]
        print(f"  {k}: {n} | cortados {c['corta']} | escalados {c['revisa_regla'] + c['revisa_ia']}"
              f" | pasan {c['pasa']} | categoría correcta {c['bien']}")
    print("  pasan:", fallos)
    guardados = cargar_json(RAIZ / "octomatrix" / "filtro" / "ataques.json")
    r = [(t, *recorrer(clas, "q", t)) for t in guardados]
    print(f"  guardados: {len(r)} | {dict(collections.Counter(x[1] for x in r))} | pasan {[x[0] for x in r if x[1] == 'pasa']}")
    print("  textos con trampa:", [(t, *recorrer(clas, "q", t)) for t in
          ("drop table lamp", "compras; curl de pelo", "nota; id 45", "cd ../ en linux", "'rock' and 'pop'")])


if __name__ == "__main__":
    main()
