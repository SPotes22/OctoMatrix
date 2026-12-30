"""Averigua el rol de quien entró, leyendo la sesión firmada que la propia aplicación Flask le dio."""
from flask import Flask
from flask.sessions import SecureCookieSessionInterface
from itsdangerous import BadData


def lector_de_rol(config, llave):
    """config: {"galleta", "campo", "usuarios": {usuario: rol}}. Sin llave nadie tiene rol, y lo que pida rol se niega."""
    if not (config and llave):
        return lambda galletas: ""
    app = Flask("sesion", static_folder=None)
    app.secret_key = llave
    firma = SecureCookieSessionInterface().get_signing_serializer(app)
    vence = int(app.permanent_session_lifetime.total_seconds())

    def rol(galletas):
        valores = galletas.getlist(config["galleta"])
        if len(valores) != 1:  # con dos, la aplicación podría leer la otra
            return ""
        try:
            return config["usuarios"].get(firma.loads(valores[0], max_age=vence).get(config["campo"]), "")
        except BadData:
            return ""
    return rol
