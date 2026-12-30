"""Página para decidir los casos. Cada persona solo ve las bandejas de sus roles."""
import secrets
import time

from flask import Flask, abort, redirect, render_template_string, request, session
from werkzeug.security import check_password_hash, generate_password_hash

from .casos import DECISIONES, NoSePuede

BANDEJAS = {"bloqueo": "Bloqueos (Chief Executive)", "revision": "Por revisar (Senior Executive)",
            "regla": "Reglas nuevas (Chief Operator)"}
HTML = """<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>OctoMatrix</title><style>body{font:16px system-ui;max-width:60rem;margin:2rem auto;padding:0 1rem}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ccc;padding:.4rem;text-align:left}
.mal{color:#a00}form{display:inline}</style>
{% macro cs() %}<input type="hidden" name="csrf" value="{{ session.csrf }}">{% endmacro %}
<h1><a href="/">OctoMatrix</a></h1>{% if error %}<p class="mal">{{ error }}</p>{% endif %}
{% if not session.usuario %}<form method="post" action="/entrar">{{ cs() }}<label>Usuario <input name="usuario"></label>
<label>Clave <input type="password" name="clave"></label> <button>Entrar</button></form>
{% elif caso %}<h2>Caso {{ caso.id }}: {{ nombres[caso.tipo] }}</h2><p>{{ caso.detalle }}</p>
<p>IP {{ caso.ip }}, {{ caso.veces }} {{ 'vez' if caso.veces == 1 else 'veces' }}.
{% if evento and evento.fragmento %}Lo que disparó la regla: <code>{{ evento.fragmento }}</code>{% endif %}</p>
{% if problema %}<p class="mal">No se puede aprobar. {{ problema }}</p>{% endif %}
{% if caso.estado == 'abierto' %}<form method="post">{{ cs() }}<label>Motivo <input name="motivo" required size="50"></label>
{% for k, v in decisiones.items() %}<button name="decision" value="{{ k }}">{{ v }}</button> {% endfor %}</form>
{% else %}<p>Cerrado por {{ caso.decidido_por }}: {{ caso.decision }}. {{ caso.motivo }}</p>{% endif %}
{% else %}<form method="post" action="/salir">{{ cs() }}{{ session.usuario }} <button>Salir</button></form>
{% for b in bandejas %}<h2>{{ nombres[b] }}</h2><table>{% for c in casos if c.tipo == b %}
<tr><td><a href="/caso/{{ c.id }}">Caso {{ c.id }}</a><td>{{ c.detalle }}<td>{{ c.ip }}<td>{{ c.veces }}</tr>
{% else %}<tr><td>Nada pendiente{% endfor %}</table>{% endfor %}
{% if 'regla' in bandejas %}<h2>Excepciones activas</h2><table>{% for x in excepciones %}<tr><td>{{ x.regla }}
<td>{{ x.patron }}, campo {{ x.campo }}: <code>{{ x.fragmento }}</code><td>{{ x.autor }}: {{ x.motivo }}
<td><form method="post" action="/excepcion/{{ x.id }}/quitar">{{ cs() }}<button>Quitar</button></form></tr>
{% else %}<tr><td>Ninguna{% endfor %}</table>{% endif %}
{% if 'bloqueo' in bandejas %}<h2>IP bloqueadas</h2><table>{% for x in bloqueos %}<tr><td>{{ x.ip }}<td>{{ x.autor }}
<td><form method="post" action="/bloqueo/{{ x.id }}/quitar">{{ cs() }}<button>Desbloquear</button></form></tr>
{% else %}<tr><td>Ninguna{% endfor %}</table>{% endif %}{% endif %}</html>"""


def crear_panel(casos, usuarios, roles, llave):
    """usuarios: {nombre: {"clave": hash, "roles": [...]}}; roles: {rol: [bandejas]}."""
    app = Flask(__name__, static_folder=None)
    app.secret_key = llave
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Strict", MAX_CONTENT_LENGTH=65536,
                      SESSION_COOKIE_NAME="octo_panel")
    fallos, relleno = {}, generate_password_hash(secrets.token_hex(8))

    def bandejas():
        mias = {b for r in usuarios.get(session.get("usuario"), {}).get("roles", []) for b in roles.get(r, [])}
        return [b for b in BANDEJAS if b in mias]

    def pagina(codigo=200, **k):
        return render_template_string(HTML, nombres=BANDEJAS, **k), codigo

    @app.before_request
    def cuidar():
        session.setdefault("csrf", secrets.token_urlsafe(24))
        if request.method == "POST" and not secrets.compare_digest(
                request.form.get("csrf", "").encode(), session["csrf"].encode()):
            abort(400)
        if request.endpoint != "entrar" and session.get("usuario") not in usuarios:
            session.pop("usuario", None)
            return pagina()

    @app.post("/entrar")
    def entrar():
        nombre, ahora = request.form.get("usuario", ""), time.time()
        previos = [t for t in fallos.get(request.remote_addr, []) if t > ahora - 300]
        if len(previos) >= 5:
            return pagina(429, error="Muchos intentos. Espera 5 minutos.")
        if not check_password_hash(usuarios.get(nombre, {}).get("clave", relleno), request.form.get("clave", "")):
            fallos[request.remote_addr] = previos + [ahora]
            return pagina(401, error="Usuario o clave incorrectos.")
        session.clear()
        session["usuario"] = nombre
        return redirect("/")

    @app.post("/salir")
    def salir():
        session.clear()
        return redirect("/")

    @app.get("/")
    def inicio():
        return pagina(
            bandejas=bandejas(), casos=casos.filas("SELECT * FROM casos WHERE estado='abierto' ORDER BY id"),
            excepciones=casos.filas("SELECT * FROM excepciones WHERE quitada IS NULL"),
            bloqueos=casos.filas("SELECT * FROM bloqueos WHERE hasta>?", time.time()))

    @app.route("/caso/<int:n>", methods=["GET", "POST"])
    def caso(n):
        fila = casos.filas("SELECT * FROM casos WHERE id=?", n)
        if not fila or fila[0]["tipo"] not in bandejas():
            abort(404)
        error, codigo = "", 200
        if request.method == "POST":
            try:
                casos.resolver(n, request.form.get("decision", ""), session["usuario"],
                               request.form.get("motivo", ""), bandejas())
                return redirect("/")
            except NoSePuede as e:
                error, codigo = str(e), 409
        c = fila[0]
        ev = casos.filas("SELECT * FROM eventos WHERE id=?", c["evento"])
        problema = ""
        if c["tipo"] == "regla" and c["estado"] == "abierto" and ev:
            problema = casos.problema(tuple(ev[0][k] for k in ("regla", "patron", "campo", "huella")))
        return pagina(codigo, caso=c, evento=ev[0] if ev else None, decisiones=DECISIONES[c["tipo"]],
                      problema=problema, error=error)

    @app.post("/excepcion/<int:n>/quitar")
    def quitar(n):
        if "regla" not in bandejas():
            abort(404)
        casos.quitar_excepcion(n, session["usuario"])
        return redirect("/")

    @app.post("/bloqueo/<int:n>/quitar")
    def desbloquear(n):
        if "bloqueo" not in bandejas():
            abort(404)
        casos.desbloquear(n)
        return redirect("/")

    return app
