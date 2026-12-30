"""Levanta microNAS (sin tocar su código) en una carpeta temporal, para atacarlo sin riesgo."""
import importlib.util
import os
import secrets
import tempfile
import threading
from pathlib import Path

from waitress import create_server

AQUI = Path(__file__).parent
MICRONAS = Path(os.environ.get("MICRONAS", AQUI / "micronas")).resolve()  # otra copia: MICRONAS=carpeta. La de aquí es la vulnerable (etiqueta vulnerable-tesis de MicroNAS-Flask)
CLAVES = {u: secrets.token_urlsafe(12) for u in ("admin", "cliente", "usuario")}


def servir(app):
    """Sirve la app en un puerto libre de 127.0.0.1 y devuelve (puerto, servidor)."""
    s = create_server(app, host="127.0.0.1", port=0, threads=8)
    threading.Thread(target=s.run, daemon=True).start()
    return s.effective_port, s


def micronas():
    """Devuelve (app, base). Los archivos publicados quedan en base/archivos."""
    base = Path(tempfile.mkdtemp(prefix="octo-lab-"))
    antes = os.getcwd()
    os.chdir(base)  # microNAS usa ./archivos
    try:
        spec = importlib.util.spec_from_file_location("servidor", MICRONAS / "servidor.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        os.chdir(antes)
    (base / "archivos").mkdir(exist_ok=True)
    m.UPLOAD_FOLDER = str(base / "archivos")
    m.app.secret_key = secrets.token_hex(32)
    for u, c in CLAVES.items():
        m.usuarios[u]["password"] = m.bcrypt.generate_password_hash(c, 4).decode()
    return m.app, base
