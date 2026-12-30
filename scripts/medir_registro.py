"""Mide falsos positivos con un registro propio de Nginx. Solo lee; no imprime IP ni valores.

  python scripts/medir_registro.py access.log

Da por normal todo el registro: revisa a mano lo que salga marcado. Los formularios no están en el registro.
"""
import collections
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from octomatrix.filtro.revisar import SECRETOS, RutaMala, firmas, normalizar, revisar_valor  # noqa: E402
from octomatrix.filtro.revisar import FIRMAS_RUTA, FIRMAS_VALOR  # noqa: E402


def limite95(fallos, n):
    """Tope de la tasa real con 95 % de confianza (Clopper-Pearson de un lado)."""
    from scipy.stats import beta
    return 1.0 if fallos >= n else float(beta.ppf(.95, fallos + 1, n - fallos))


def main():
    modelo = RAIZ / "models" / "clasificador.joblib"
    ia = None
    if modelo.exists():
        from octomatrix.filtro.clasificador import Clasificador
        ia = Clasificador.cargar(modelo)
    peticiones = collections.Counter()
    for linea in open(sys.argv[1], encoding="utf-8", errors="replace"):
        m = re.search(r'"([A-Z]+) (\S+) HTTP/[\d.]+"', linea)
        if m:
            peticiones[m[1], m[2]] += 1
    cortadas, revisar_ = [], []
    for (metodo, destino) in peticiones:
        try:
            ruta, consulta = normalizar(destino)
        except RutaMala as e:
            cortadas.append((e.regla, metodo, "ruta"))
            continue
        h = firmas(FIRMAS_RUTA + FIRMAS_VALOR, ruta, "", "ruta", frozenset())
        for c, v in consulta:
            h += revisar_valor(c, v, "", frozenset())
        if any(x.accion == "ataque" for x in h):
            cortadas.append((h[0].regla, metodo, h[0].campo))
        elif h:
            revisar_.append((h[0].regla, metodo, h[0].campo))
        elif ia:
            v = ia.mirar([("ruta", s) for s in ruta.split("/")] + [(c, t) for c, t in consulta if not SECRETOS.search(c)])
            if v:
                revisar_.append((f"ia_{v[2]}", metodo, v[0]))
    n = len(peticiones)
    print(f"{sum(peticiones.values())} peticiones, {n} distintas")
    for nombre, x in (("Cortes equivocados", cortadas), ("Revisiones de más", revisar_)):
        print(f"{nombre}: {len(x)}; con 95 % de confianza, máximo {1000 * limite95(len(x), n):.1f} por cada 1000"
              f" {dict(collections.Counter(x)) if x else ''}")
    print("Para afirmar 1 en 1000 sin ningún error hacen falta unas 3000 distintas.")


if __name__ == "__main__":
    main()
