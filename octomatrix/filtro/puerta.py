"""La puerta: recibe la petición, la revisa completa (con formulario) y reenvía la forma que revisó."""
import hmac
import http.client
import logging
import queue
import threading
from urllib.parse import urlencode

from flask import Flask, Response, render_template_string, request

from .sesion import lector_de_rol
from .revisar import SECRETOS, Decision, Hallazgo, codificar, huella, revisar

SALTO = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
         "transfer-encoding", "upgrade", "content-length", "proxy-connection", "expect"}
# Con estas un cliente podría cambiar la ruta, el método o la IP por debajo del filtro
FALSIFICABLES = {"x-original-url", "x-rewrite-url", "x-http-method-override", "x-http-method", "x-method-override",
                 "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip", "forwarded",
                 "x-octo-nginx"}
FORMULARIOS = ("application/x-www-form-urlencoded", "multipart/form-data")
CORTADA = """<!doctype html><html lang="es"><meta charset="utf-8"><title>Petición cortada</title>
<h1>OctoMatrix cortó esta petición</h1><p>Si estabas haciendo algo normal, avísanos y una persona lo revisa.</p>
<form method="post" action="/_octo/reporte"><input type="hidden" name="evento" value="{{ evento }}">
<button>Me bloquearon por error</button></form></html>"""


def segunda_mirada(casos, clasificador, cupo=500):
    """La IA mira aparte lo que las reglas dejaron pasar. No demora la petición ni puede cortarla: solo abre casos."""
    cola = queue.Queue(cupo)

    def trabajar():
        while True:
            ip, metodo, d, valores, excepciones = cola.get()
            try:
                visto = clasificador.mirar(valores)
                if visto:
                    campo, texto, tipo, _ = visto
                    h = Hallazgo("raro", f"ia_{tipo}", campo, texto[:60], huella(texto))
                    if (h.regla, d.patron, campo, h.huella) not in excepciones:
                        casos.anotar(ip, metodo, Decision(h, d.ruta, d.consulta, d.patron))
            except Exception:
                logging.getLogger("octomatrix").exception("la IA no pudo mirar una petición")
            finally:
                cola.task_done()

    def encolar(ip, metodo, d, formulario, excepciones):
        valores = [("ruta", s) for s in d.ruta.split("/") if s]
        valores += [(c, t) for c, t in [*d.consulta, *formulario] if not SECRETOS.search(c)]
        try:
            cola.put_nowait((ip, metodo, d, valores, excepciones))
        except queue.Full:
            logging.getLogger("octomatrix").warning("cola de la IA llena: una petición quedó sin segunda mirada")
    encolar.cola = cola
    threading.Thread(target=trabajar, daemon=True).start()
    return encolar


def crear_puerta(casos, politica, destino, secreto="", max_mb=16, clasificador=None, llave_app=""):
    """secreto: si hay Nginx delante, solo se atiende lo que traiga esta clave en X-Octo-Nginx.

    Sin ella, alguien que llegue directo (o un túnel mal apuntado) podría inventarse la IP.
    llave_app: la secret_key de la aplicación Flask protegida, para saber qué rol tiene quien entró."""
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = max_mb * 1024 * 1024
    host, puerto = destino
    app.mirar_despues = segunda_mirada(casos, clasificador) if clasificador else None

    rol_de = lector_de_rol(politica.get("sesion", {}), llave_app)

    def quien():
        return request.headers.get("X-Real-IP", "?") if secreto else request.remote_addr

    @app.before_request
    def todo():
        if secreto and not hmac.compare_digest(request.headers.get("X-Octo-Nginx", "").encode(), secreto.encode()):
            return Response("Aquí se entra por Nginx.\n", 403)
        ip = quien()
        bloqueada, excepciones = casos.estado(ip)
        if bloqueada:
            return Response("Tu equipo está bloqueado por un rato. Habla con quien administra la red.\n", 403)
        crudo = request.environ.get("REQUEST_URI") or request.environ.get("RAW_URI")
        if not crudo:
            return Response("Sin ruta original no se puede revisar.\n", 500)
        if crudo == "/_octo/reporte" and request.method == "POST":
            ok = casos.reportar(request.form.get("evento", ""), ip)
            return Response("Listo, una persona lo va a revisar.\n" if ok else "Ese aviso ya no es válido.\n",
                            200 if ok else 400)

        cuerpo, formulario, motivo = b"", [], ""
        if "Transfer-Encoding" in request.headers:
            motivo = "cuerpo_no_revisable"
        else:
            cuerpo = request.get_data(cache=True)
            if cuerpo and request.mimetype not in FORMULARIOS:
                motivo = "cuerpo_no_revisable"
            elif cuerpo:
                formulario = list(request.form.items(multi=True))
                formulario += [(n, a.filename or "") for n, a in request.files.items(multi=True)]
                if not formulario:
                    motivo = "cuerpo_no_revisable"
                elif request.mimetype == FORMULARIOS[0]:
                    cuerpo = urlencode(formulario).encode()
        d = revisar(politica, request.method, crudo, ip, request.headers.get("User-Agent", ""),
                    formulario, excepciones, rol_de(request.cookies))
        if motivo and d.hallazgo.accion != "ataque":
            d = Decision(Hallazgo("negar", motivo, "cuerpo"), d.ruta, d.consulta, d.patron)
        if d.hallazgo.accion != "pasar":
            evento, limitar = casos.anotar(ip, request.method, d)
            if limitar:
                return Response("Demasiadas peticiones raras seguidas. Espera un minuto.\n", 429)
            if d.hallazgo.regla == "sin_sesion":
                return Response("Primero entra con tu usuario.\n", 401)
            if d.hallazgo.accion != "raro":
                return Response(render_template_string(CORTADA, evento=evento), 403)
        elif app.mirar_despues:
            app.mirar_despues(ip, request.method, d, formulario, excepciones)
        return reenviar(d, cuerpo, ip)

    def reenviar(d, cuerpo, ip):
        url = codificar(d.ruta) + ("?" + urlencode(d.consulta) if d.consulta else "")
        en_conexion = {x.strip().lower() for x in request.headers.get("Connection", "").split(",")}
        cab = {k: v for k, v in request.headers.items()
               if k.lower() not in SALTO | FALSIFICABLES | en_conexion and "_" not in k}
        cab["X-Real-IP"] = cab["X-Forwarded-For"] = ip
        if cuerpo or request.method == "POST":
            cab["Content-Length"] = str(len(cuerpo))
        con = http.client.HTTPConnection(host, puerto, timeout=30)
        try:
            con.request(request.method, url, cuerpo or None, cab)
            r = con.getresponse()
        except (OSError, http.client.HTTPException):
            con.close()
            return Response("El servidor protegido no responde.\n", 502)

        def trozos():
            try:
                while parte := r.read(65536):
                    yield parte
            finally:
                con.close()
        cabeceras = [(k, v) for k, v in r.getheaders()
                     if k.lower() not in SALTO or (k.lower() == "content-length" and request.method == "HEAD")]
        return Response(trozos(), r.status, cabeceras)

    return app
