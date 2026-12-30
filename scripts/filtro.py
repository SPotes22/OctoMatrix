"""Prende la puerta (5050) y el panel (5051), solo en 127.0.0.1.

  python scripts/filtro.py usuario NOMBRE ROL    crea o cambia un usuario; la clave se escribe en la terminal
  python scripts/filtro.py                       prende todo

ROL: chief_executive (bloquea), senior_executive (revisa) o chief_operator (aprueba reglas).
Variables: OCTO_DESTINO (servidor protegido, 127.0.0.1:8000), OCTO_NGINX_SECRETO (obligatoria detrás de Nginx)
y OCTO_LLAVE_APP (la secret_key de la aplicación; sin ella se niega todo lo que pida rol).
"""
import getpass
import json
import logging
import os
import secrets
import sys
import threading
from pathlib import Path

from waitress import serve
from werkzeug.security import generate_password_hash


AQUI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AQUI))
from octomatrix.filtro.avisos import en_segundo_plano  # noqa: E402
from octomatrix.filtro.casos import Casos, cargar_json  # noqa: E402
from octomatrix.filtro.panel import crear_panel  # noqa: E402
from octomatrix.filtro.puerta import crear_puerta  # noqa: E402
FILTRO = AQUI / "octomatrix" / "filtro"
DATOS = Path(os.environ.get("OCTO_DATOS", AQUI / "data" / "filtro"))
USUARIOS = DATOS / "usuarios.json"


def revisar_usuarios(usuarios, roles):
    """Cada persona tiene un solo rol y cada rol tiene a alguien: las tres escalaciones no se juntan."""
    for nombre, u in usuarios.items():
        if len(u["roles"]) != 1 or u["roles"][0] not in roles:
            sys.exit(f"{nombre}: debe tener un solo rol de {', '.join(roles)}")
    faltan = set(roles) - {u["roles"][0] for u in usuarios.values()}
    if faltan:
        sys.exit(f"Falta crear a alguien con rol: {', '.join(sorted(faltan))}")


def main():
    logging.basicConfig(level=logging.INFO)
    DATOS.mkdir(parents=True, exist_ok=True)
    config = cargar_json(FILTRO / "config.json")
    propio = DATOS / "config.json"  # ajustes de cada instalación (correos, IP): no se versionan
    if propio.exists():
        config.update(cargar_json(propio))
    usuarios = cargar_json(USUARIOS) if USUARIOS.exists() else {}
    if sys.argv[1:2] == ["usuario"]:
        nombre, rol = sys.argv[2:4]
        if rol not in config["roles"]:
            sys.exit(f"Roles: {', '.join(config['roles'])}")
        clave = getpass.getpass("Clave: ")
        if len(clave) < 10 or clave != getpass.getpass("Otra vez: "):
            sys.exit("Deben ser iguales y de 10 caracteres o más.")
        usuarios[nombre] = {"clave": generate_password_hash(clave), "roles": [rol]}
        USUARIOS.write_text(json.dumps(usuarios, indent=1), encoding="utf-8")
        os.chmod(USUARIOS, 0o600)
        return
    revisar_usuarios(usuarios, config["roles"])
    host, _, puerto = os.environ.get("OCTO_DESTINO", "127.0.0.1:8000").partition(":")
    casos = Casos(DATOS / "octo.db", config, cargar_json(FILTRO / "ataques.json"))
    en_segundo_plano(casos, config["correo"])
    modelo, ia = AQUI / "models" / "clasificador.joblib", None
    if modelo.exists():
        from octomatrix.filtro.clasificador import Clasificador
        ia = Clasificador.cargar(modelo)
    else:
        logging.warning("sin clasificador: solo reglas. Entrénalo con scripts/entrenar_clasificador.py")
    llave = os.environ.get("OCTO_LLAVE_APP", "")
    if not llave:
        logging.warning("sin OCTO_LLAVE_APP: no se sabe el rol de nadie y se niega lo que lo pida")
    puerta = crear_puerta(casos, cargar_json(FILTRO / "politica.json"), (host, int(puerto)),
                          os.environ.get("OCTO_NGINX_SECRETO", ""), clasificador=ia, llave_app=llave)
    panel = crear_panel(casos, usuarios, config["roles"], secrets.token_hex(32))
    threading.Thread(target=serve, args=(panel,), kwargs={"listen": "127.0.0.1:5051"}, daemon=True).start()
    serve(puerta, listen="127.0.0.1:5050", threads=16)


if __name__ == "__main__":
    main()
