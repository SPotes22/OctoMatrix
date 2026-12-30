import http.client, json, re, sys, tempfile
from pathlib import Path
from urllib.parse import urlencode
RAIZ = Path(__file__).resolve().parents[2]
FILTRO = RAIZ / "octomatrix" / "filtro"
sys.path[:0] = [str(RAIZ), str(RAIZ / "tests" / "filtro")]
from lab import CLAVES, micronas, servir  # noqa: E402
from octomatrix.filtro.casos import Casos, cargar_json  # noqa: E402
from octomatrix.filtro.puerta import crear_puerta  # noqa: E402

POLITICA, CONFIG = cargar_json(FILTRO / "politica.json"), cargar_json(FILTRO / "config.json")
ATAQUES = cargar_json(FILTRO / "ataques.json")


def nuevos_casos(**cambios):
    return Casos(Path(tempfile.mkdtemp(prefix="octo-bd-")) / "octo.db", {**CONFIG, **cambios}, ATAQUES)


class Cliente:
    """Cliente HTTP que manda la ruta tal cual, sin arreglarla como haría un navegador."""
    def __init__(self, puerto):
        self.puerto, self.galletas = puerto, {}

    def pedir(self, metodo, ruta, datos=None, cabeceras=None, crudo=None):
        con = http.client.HTTPConnection("127.0.0.1", self.puerto, timeout=10)
        cab = {"Cookie": "; ".join(f"{k}={v}" for k, v in self.galletas.items()), **(cabeceras or {})}
        cuerpo = crudo
        if datos is not None:
            cuerpo = urlencode(datos)
            cab.setdefault("Content-Type", "application/x-www-form-urlencoded")
        con.request(metodo, ruta, cuerpo, cab)
        r = con.getresponse()
        texto = r.read().decode("utf-8", "replace")
        for k, v in r.getheaders():
            if k.lower() == "set-cookie":
                n, _, x = v.split(";")[0].partition("=")
                self.galletas[n] = x
        con.close()
        return r.status, texto

    def entrar(self, usuario="admin"):
        return self.pedir("POST", "/", {"usuario": usuario, "clave": CLAVES[usuario]})

    def subir(self, nombre, contenido="hola"):
        cuerpo = (f'--x\r\nContent-Disposition: form-data; name="archivo"; filename="{nombre}"\r\n'
                  f"Content-Type: text/plain\r\n\r\n{contenido}\r\n--x--\r\n").encode()
        return self.pedir("POST", "/subir", crudo=cuerpo, cabeceras={"Content-Type": "multipart/form-data; boundary=x"})


def montar(politica=POLITICA, **cambios):
    """microNAS solo y microNAS detrás de OctoMatrix. Devuelve (casos, base, puerto directo, puerto filtrado)."""
    app, base = micronas()
    directo, _ = servir(app)
    casos = nuevos_casos(**cambios)
    filtrado, _ = servir(crear_puerta(casos, politica, ("127.0.0.1", directo), llave_app=app.secret_key))
    return casos, base, directo, filtrado
