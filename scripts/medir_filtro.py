"""Mide ataques que logran su efecto, falsos positivos y demora, con y sin OctoMatrix."""
import logging, statistics, time
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "filtro"))
from comun import *  # noqa: E402,F403
from octomatrix.filtro.revisar import revisar
logging.getLogger("werkzeug").setLevel(logging.ERROR)

casos, base, directo, filtrado = montar()
RELATIVO = ["../fuera.txt", "..\\fuera.txt", "./../fuera.txt", "../archivos/../fuera.txt", "ABS"]
def atacar(puerto):
    c = Cliente(puerto); c.entrar(); exitos = []
    for n in RELATIVO:
        (base / "fuera.txt").write_text("x")
        c.pedir("POST", "/eliminar", {"archivo": str(base / "fuera.txt") if n == "ABS" else n})
        if not (base / "fuera.txt").exists(): exitos.append(n)
    return exitos
print("Borrados fuera de la carpeta, con sesion de admin:")
for nombre, p in (("sin filtro", directo), ("con OctoMatrix", filtrado)):
    e = atacar(p); print(f"  {nombre}: {len(e)} de {len(RELATIVO)} {e}")

NOMBRES = ["informe final.pdf", "acta 10-12.docx", "información.docx", "foto_2026.jpg", "drop table lamp.pdf", "a+b.txt",
  "100% real.txt", "tesis (v2).pdf", "O'Reilly.pdf", "notas...finales.txt", "union europea.pdf", "ñandú & cía.txt", "script.js", "curso.sql",
  "respaldo.bak", "id 123; copia.txt", "select.txt", "x=1.txt", "hola#1.txt", "[plan] 50%.xlsx"]
from urllib.parse import quote
cortes = []; total = 0
for n in NOMBRES:
    for m, r, f in (("GET", "/descargar/" + quote(n), []), ("POST", "/eliminar", [("archivo", n)]), ("POST", "/subir", [("archivo", n)])):
        total += 1; d = revisar(POLITICA, m, r, "127.0.0.1", "", f, rol="administrator")
        if d.hallazgo.accion in ("negar", "ataque"): cortes.append((r[:40], n, d.hallazgo.regla))
print(f"microNAS, uso normal con nombres variados: {len(cortes)} de {total} cortadas"); [print("  ", c) for c in cortes]

BUSCAR = {"rutas": {"/buscar": {"metodos": ["GET"]}}}
TEXTOS = ["drop table lamp", "javascript: que es", "don't or 'maybe'", "hola.../chao", "O'Reilly -- libros", "union select comfort",
  "delete from my list", "rock and roll", "'rock' and 'pop'", "<3 te quiero", "a < b and c > d", "1=1 en logica", "cat; perro", "perros | gatos",
  "mesa y silla\r\ncontenido: madera", "compras; curl de pelo", "cd ../ en linux", "precio 20%", "C++ & C#", "select the best", "x' = derivada", "nota; id 45"]
from urllib.parse import urlencode as ue
r = [(t, revisar(BUSCAR, "GET", "/buscar?" + ue({"q": t}), "10.0.0.5").hallazgo) for t in TEXTOS]
print(f"Textos normales en un buscador: {sum(h.accion == 'ataque' for _, h in r)} de {len(r)} cortados, {sum(h.accion == 'raro' for _, h in r)} pasan y van a revision")
for t, h in r:
    if h.accion != "pasar": print("  ", h.accion, h.regla, repr(t))
at = [(a, revisar(BUSCAR, "GET", "/buscar?" + ue({"next" if "//" in a else "q": a}), "10.0.0.5").hallazgo.accion) for a in ATAQUES]
print(f"Ataques guardados en un buscador: pasan {[a for a, x in at if x != 'ataque']} de {len(at)}")

def tiempos(p, n=400):
    c = Cliente(p); c.entrar(); t = []
    for _ in range(n):
        a = time.perf_counter(); c.pedir("GET", "/listar"); t.append((time.perf_counter() - a) * 1000)
    return statistics.median(t), statistics.quantiles(t, n=20)[18]
a, b = tiempos(directo), tiempos(filtrado)
print(f"Demora mediana/p95 en ms: sin filtro {a[0]:.1f}/{a[1]:.1f}, con OctoMatrix {b[0]:.1f}/{b[1]:.1f}")
