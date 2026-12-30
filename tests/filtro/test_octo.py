import numpy as np
import logging, re, socketserver, threading, time, unittest
from comun import *
from octomatrix.filtro.avisos import enviar_pendientes
from octomatrix.filtro.casos import NoSePuede
from octomatrix.filtro.clasificador import Clasificador
from octomatrix.filtro.panel import crear_panel
from octomatrix.filtro.revisar import revisar
from flask import Flask
from flask.sessions import SecureCookieSessionInterface
from werkzeug.security import generate_password_hash
logging.getLogger("werkzeug").setLevel(logging.ERROR)
LIBRE = {"rutas": {"/copias/<x>": {"metodos": ["GET"]}, "/buscar": {"metodos": ["GET", "POST"]}, "/descargar/<nombre>": {"metodos": ["GET"], "archivos": ["nombre"]}}}


class Puerta(unittest.TestCase):
    def setUp(self):
        self.casos, self.base, self.directo, p = montar()
        (self.base / "fuera.txt").write_text("x")
        self.c = Cliente(p)
        self.assertEqual(self.c.entrar()[0], 302)

    def test_borrado_fuera_se_corta(self):
        for nombre in ("../fuera.txt", "..\\fuera.txt", "..%2ffuera.txt", str(self.base / "fuera.txt")):
            self.assertEqual(self.c.pedir("POST", "/eliminar", {"archivo": nombre})[0], 403, nombre)
        self.assertEqual(self.c.pedir("POST", "/eliminar", [("archivo", "a.txt"), ("archivo", "../fuera.txt")])[0], 403)
        cuerpo = b'--x\r\nContent-Disposition: form-data; name="archivo"\r\n\r\n../fuera.txt\r\n--x--\r\n'
        self.assertEqual(self.c.pedir("POST", "/eliminar", crudo=cuerpo,
                         cabeceras={"Content-Type": "multipart/form-data; boundary=x"})[0], 403)
        self.assertEqual(self.c.pedir("POST", "/eliminar", crudo=b"archivo=../fuera.txt",
                         cabeceras={"Content-Type": "text/plain"})[0], 403)
        self.assertTrue((self.base / "fuera.txt").exists())

    def test_uso_normal(self):
        self.assertEqual(self.c.subir("drop table lamp.pdf")[1], "Archivo subido")
        self.assertIn("drop_table_lamp.pdf", self.c.pedir("GET", "/listar")[1])
        self.assertEqual(self.c.pedir("GET", "/descargar/drop_table_lamp.pdf"), (200, "hola"))
        self.assertIn("eliminado", self.c.pedir("POST", "/eliminar", {"archivo": "drop_table_lamp.pdf"})[1])

    def test_metodo_ruta_y_origen(self):
        for m, r in (("DELETE", "/listar"), ("POST", "/listar"), ("GET", "/admin"), ("GET", "//eliminar"),
                     ("GET", "/x/..;/eliminar"), ("GET", "/./eliminar"), ("GET", "/%2565liminar")):
            self.assertEqual(self.c.pedir(m, r)[0], 403, (m, r))
        d = revisar(POLITICA, "GET", "/eliminar", "203.0.113.7")
        self.assertEqual(d.hallazgo.regla, "origen_no_permitido")

    def test_cabecera_no_cambia_ip_ni_ruta(self):
        self.c.pedir("GET", "/.env", cabeceras={"X-Real-IP": "9.9.9.9", "X-Original-URL": "/listar"})
        self.assertEqual(self.casos.filas("SELECT ip FROM eventos")[0]["ip"], "127.0.0.1")

    def test_no_guarda_claves(self):
        self.c.pedir("POST", "/", {"usuario": "' or 1=1 --", "clave": "MiClave' or 1=1 --"})
        self.assertNotIn("miclave", str(self.casos.filas("SELECT * FROM eventos")).lower())


    def test_solo_por_nginx(self):
        p, _ = servir(crear_puerta(self.casos, POLITICA, ("127.0.0.1", self.directo), secreto="s3"))
        c = Cliente(p)
        self.assertEqual(c.pedir("GET", "/", cabeceras={"X-Real-IP": "8.8.8.8"})[0], 403)
        self.assertEqual(c.pedir("GET", "/", cabeceras={"X-Real-IP": "8.8.8.8", "X-Octo-Nginx": "s3"})[0], 200)
        c.pedir("GET", "/.env", cabeceras={"X-Real-IP": "8.8.8.8", "X-Octo-Nginx": "s3"})
        self.assertEqual(self.casos.filas("SELECT ip FROM eventos")[0]["ip"], "8.8.8.8")


    def test_la_ia_escala_pero_no_corta(self):
        class Paranoica:  # marca todo como ataque
            def mirar(self, valores):
                return (*valores[0], "ssti", 1.0) if valores else None
        puerta = crear_puerta(self.casos, POLITICA, ("127.0.0.1", self.directo), clasificador=Paranoica())
        p, _ = servir(puerta)
        c = Cliente(p)
        for _ in range(30):
            self.assertNotIn(c.pedir("GET", "/listar")[0], (403, 429))
        puerta.mirar_despues.cola.join()
        caso, = self.casos.filas("SELECT * FROM casos")
        self.assertEqual((caso["tipo"], caso["veces"]), ("revision", 30))
        self.assertIn("A05 Inyección", caso["detalle"])
        self.assertEqual(self.casos.filas("SELECT * FROM bloqueos"), [])

    def test_rol_del_usuario(self):
        (self.base / "archivos" / "a.txt").write_text("x")
        borrar = ("POST", "/eliminar", {"archivo": "a.txt"})
        for usuario, sube, borra in (("usuario", 403, 403), ("cliente", 200, 403), ("admin", 200, 200)):
            c = Cliente(self.c.puerto); c.entrar(usuario)
            self.assertEqual(c.pedir("GET", "/listar")[0], 200)
            self.assertEqual((c.subir("b.txt")[0], c.pedir(*borrar)[0]), (sube, borra), usuario)
        reglas = [x["detalle"] for x in self.casos.filas("SELECT detalle FROM casos WHERE tipo='revision'")]
        self.assertTrue(any("su rol no permite" in x for x in reglas))

    def test_sesion_ausente_o_falsa(self):
        (self.base / "archivos" / "a.txt").write_text("x")
        buena = self.c.galletas["session"]
        otra = Flask("x"); otra.secret_key = "llave-del-atacante"
        falsa = SecureCookieSessionInterface().get_signing_serializer(otra).dumps({"_user_id": "admin"})
        for galleta in ("", "session=nada", f"session={falsa}", f"session={buena}; session={falsa}", f"session={falsa}; session={buena}"):
            e = Cliente(self.c.puerto).pedir("POST", "/eliminar", {"archivo": "a.txt"}, {"Cookie": galleta})[0]
            self.assertEqual(e, 401, galleta[:20])
        self.assertTrue((self.base / "archivos" / "a.txt").exists())
        p, _ = servir(crear_puerta(self.casos, POLITICA, ("127.0.0.1", self.directo)))  # sin llave se niega
        c = Cliente(p); c.entrar()
        self.assertEqual((c.pedir("GET", "/listar")[0], c.pedir("GET", "/eliminar")[0]), (200, 401))

    def test_la_ia_no_mira_valores_minimos(self):
        class Modelo:  # marca todo
            classes_ = ["normal", "ssti"]
        c = Clasificador(Modelo(), 0.5)
        c.puntajes = lambda textos: (np.ones(len(textos)), ["ssti"] * len(textos))
        self.assertIsNone(c.mirar([("next", "/"), ("q", ":)"), ("v", "")]))
        self.assertEqual(c.mirar([("next", "/"), ("q", "'")])[1], "'")
        self.assertEqual(c.mirar([("next", "/"), ("q", "{{7*7}}")])[1], "{{7*7}}")


class Escalaciones(unittest.TestCase):
    def ev(self, casos, destino, ip="10.0.0.5", politica=LIBRE):
        d = revisar(politica, "GET", destino, ip, "", (), casos.estado(ip)[1])
        return d.hallazgo.accion, casos.anotar(ip, "GET", d)[0] if d.hallazgo.accion != "pasar" else None

    def test_bloqueo(self):
        c = nuevos_casos()
        for i in range(2):
            self.ev(c, "/.env")
        self.assertEqual(c.filas("SELECT * FROM casos"), [])
        for i in range(4):
            self.ev(c, "/.env")
        caso, = c.filas("SELECT * FROM casos")
        self.assertEqual((caso["tipo"], caso["veces"]), ("bloqueo", 4))
        self.assertEqual(len(c.filas("SELECT * FROM avisos")), 1)
        with self.assertRaises(NoSePuede):
            c.resolver(caso["id"], "bloquear", "ope", "m", ["revision"])
        self.assertFalse(c.estado("10.0.0.5")[0])  # nadie queda bloqueado hasta que admin decide
        c.resolver(caso["id"], "bloquear", "ana", "escaneo", ["bloqueo"])
        self.assertTrue(c.estado("10.0.0.5")[0])
        self.assertFalse(c.estado("10.0.0.6")[0])

    def test_nunca_bloquear(self):
        c = nuevos_casos()
        for i in range(3):
            self.ev(c, "/.env", "127.0.0.1")
        with self.assertRaises(NoSePuede):
            c.resolver(1, "bloquear", "ana", "m", ["bloqueo"])

    def test_drop_table_lamp_pasa_y_se_revisa(self):
        c = nuevos_casos()
        self.assertEqual(self.ev(c, "/buscar?q=drop+table+lamp")[0], "raro")
        caso, = c.filas("SELECT * FROM casos")
        self.assertEqual(caso["tipo"], "revision")

    def test_falso_positivo_crea_regla_solo_con_admin(self):
        c = nuevos_casos()
        accion, evento = self.ev(c, "/copias/curso.sql")
        self.assertEqual(accion, "ataque")
        self.assertFalse(c.reportar(evento, "10.0.0.99"))  # otro equipo no puede reportarlo
        self.assertTrue(c.reportar(evento, "10.0.0.5"))
        c.resolver(1, "falso_positivo", "ope", "material de clase", ["revision"])
        self.assertEqual(self.ev(c, "/copias/curso.sql")[0], "ataque")
        c.resolver(2, "aprobar", "ana", "ok", ["regla"])
        self.assertEqual(self.ev(c, "/copias/curso.sql")[0], "pasar")
        self.assertEqual(self.ev(c, "/copias/otra.sql")[0], "ataque")
        self.assertEqual(self.ev(c, "/copias/.env")[0], "ataque")
        c.quitar_excepcion(1, "ana")
        self.assertEqual(self.ev(c, "/copias/curso.sql")[0], "ataque")

    def test_no_aprueba_lo_que_abre_ataques(self):
        c = nuevos_casos()
        for destino in ("/buscar?q=%27+or+1%3D1+--", "/buscar?q=../../fuera.txt"):
            _, evento = self.ev(c, destino)
            c.reportar(evento, "10.0.0.5")
            rev = c.filas("SELECT max(id) i FROM casos WHERE tipo='revision'")[0]["i"]
            c.resolver(rev, "falso_positivo", "ope", "m", ["revision"])
            regla = c.filas("SELECT max(id) i FROM casos WHERE tipo='regla'")[0]["i"]
            with self.assertRaises(NoSePuede, msg=destino):
                c.resolver(regla, "aprobar", "ana", "m", ["regla"])

    def test_limita_raros(self):
        c = nuevos_casos(raros_por_minuto=3)
        d = revisar(LIBRE, "GET", "/buscar?q=drop+table+x", "10.0.0.5")
        self.assertEqual([c.anotar("10.0.0.5", "GET", d)[1] for _ in range(5)], [False] * 3 + [True] * 2)


class Buzon(socketserver.StreamRequestHandler):
    def handle(self):
        self.wfile.write(b"220 lab\r\n")
        datos, sobre = False, {"para": "", "texto": ""}
        for linea in self.rfile:
            t = linea.decode().rstrip("\r\n")
            if datos:
                if t == ".":
                    self.server.correos.append(sobre); sobre = {"para": "", "texto": ""}; datos = False
                    self.wfile.write(b"250 ok\r\n")
                else:
                    sobre["texto"] += t + "\n"
            elif t.upper() == "DATA":
                datos = True; self.wfile.write(b"354 va\r\n")
            elif t.upper() == "QUIT":
                self.wfile.write(b"221 chao\r\n"); return
            else:
                if t.upper().startswith("RCPT"): sobre["para"] = t
                self.wfile.write(b"250 ok\r\n")


class CorreoYPanel(unittest.TestCase):
    def test_correo_por_caso_y_reintento(self):
        c = nuevos_casos()
        d = revisar(LIBRE, "GET", "/.env", "10.0.0.5")
        for _ in range(5): c.anotar("10.0.0.5", "GET", d)
        d = revisar(LIBRE, "GET", "/buscar?q=drop+table+x", "10.0.0.5")
        for _ in range(3): c.anotar("10.0.0.5", "GET", d)
        self.assertEqual(enviar_pendientes(c, {**CONFIG["correo"], "puerto": 1}), 0)
        with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Buzon) as s:
            s.correos = []; threading.Thread(target=s.serve_forever, daemon=True).start()
            correo = {**CONFIG["correo"], "puerto": s.server_address[1]}
            self.assertEqual((enviar_pendientes(c, correo), enviar_pendientes(c, correo)), (2, 0))
            s.shutdown()
        self.assertIn("[Chief Executive]", s.correos[0]["texto"]); self.assertIn("[Senior Executive]", s.correos[1]["texto"])
        self.assertTrue(all("avisos@example.internal" in x["para"] for x in s.correos))

    def test_panel(self):
        c = nuevos_casos()
        d = revisar(LIBRE, "GET", "/.env", "10.0.0.5")
        for _ in range(3): c.anotar("10.0.0.5", "GET", d)
        us = {n: {"clave": generate_password_hash("x"), "roles": [r]} for n, r in (("ana", "chief_executive"), ("ope", "senior_executive"), ("reg", "chief_operator"))}
        app = crear_panel(c, us, CONFIG["roles"], "k")
        def entrar(n, clave="x"):
            w = app.test_client()
            csrf = re.search(r'name="csrf" value="([^"]+)', w.get("/").text)[1]
            r = w.post("/entrar", data={"usuario": n, "clave": clave, "csrf": csrf})
            return w, r.status_code
        self.assertEqual(entrar("ana", "mala")[1], 401)
        self.assertNotIn("Caso 1", app.test_client().get("/caso/1").text)
        ope, _ = entrar("ope"); ana, _ = entrar("ana"); reg, _ = entrar("reg")
        for otro in (ope, reg): self.assertEqual(otro.get("/caso/1").status_code, 404)
        html = ana.get("/caso/1").text; csrf = re.search(r'name="csrf" value="([^"]+)', html)[1]
        self.assertEqual(ana.post("/caso/1", data={"decision": "bloquear", "motivo": "m"}).status_code, 400)
        self.assertEqual(ana.post("/caso/1", data={"decision": "bloquear", "motivo": "m", "csrf": csrf}).status_code, 302)
        self.assertTrue(c.estado("10.0.0.5")[0])


if __name__ == "__main__":
    unittest.main()
