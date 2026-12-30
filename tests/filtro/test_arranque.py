"""Prende arrancar.py de verdad, detrás de un Nginx simulado, y recorre un falso positivo por las tres personas."""
import json, os, re, subprocess, time, unittest
from comun import *
from werkzeug.security import generate_password_hash
PY = sys.executable


class Arranque(unittest.TestCase):
    def correr(self, usuarios):
        datos = Path(tempfile.mkdtemp(prefix="octo-datos-"))
        (datos / "usuarios.json").write_text(json.dumps(usuarios))
        app, self.base = micronas()
        destino, _ = servir(app)
        env = {**os.environ, "OCTO_DATOS": str(datos), "OCTO_DESTINO": f"127.0.0.1:{destino}", "OCTO_NGINX_SECRETO": "s3",
               "OCTO_LLAVE_APP": app.secret_key}
        return subprocess.Popen([PY, str(RAIZ / "scripts" / "filtro.py")], env=env, stderr=subprocess.PIPE, text=True)

    def test_no_prende_si_falta_una_persona(self):
        u = {"ana": {"clave": "x", "roles": ["chief_executive"]}}
        self.assertIn("senior_executive", self.correr(u).communicate(timeout=15)[1])
        u = {"ana": {"clave": "x", "roles": ["chief_executive", "chief_operator"]}}
        self.assertIn("un solo rol", self.correr(u).communicate(timeout=15)[1])

    def test_recorrido(self):
        h = generate_password_hash("x")
        p = self.correr({n: {"clave": h, "roles": [r]} for n, r in
                         (("bloq", "chief_executive"), ("ope", "senior_executive"), ("reg", "chief_operator"))})
        try:
            nginx = {"X-Real-IP": "203.0.113.7", "X-Octo-Nginx": "s3"}
            c = Cliente(5050)
            for _ in range(50):
                try: c.pedir("GET", "/", cabeceras=nginx); break
                except OSError: time.sleep(.2)
            texto = {"usuario": "x", "clave": "x", "nota": "usa 'a' and b = 1 en el ejemplo"}
            estado, html = c.pedir("POST", "/", texto, nginx)
            self.assertEqual(estado, 403)
            evento = re.search(r'value="([^"]+)', html)[1]
            self.assertEqual(c.pedir("POST", "/_octo/reporte", {"evento": evento}, nginx)[0], 200)
            def decidir(quien, caso, decision):
                w = Cliente(5051)
                csrf = lambda t: re.search(r'name="csrf" value="([^"]+)', t)[1]
                w.pedir("POST", "/entrar", {"usuario": quien, "clave": "x", "csrf": csrf(w.pedir("GET", "/")[1])})
                e, t = w.pedir("GET", f"/caso/{caso}")
                return e if e != 200 else w.pedir("POST", f"/caso/{caso}", {"decision": decision, "motivo": "m", "csrf": csrf(t)})[0]
            self.assertEqual(decidir("reg", 1, "falso_positivo"), 404)
            self.assertEqual(decidir("ope", 1, "falso_positivo"), 302)
            self.assertEqual(decidir("ope", 2, "aprobar"), 404)
            self.assertEqual(decidir("bloq", 2, "aprobar"), 404)
            self.assertEqual(decidir("reg", 2, "aprobar"), 302)
            self.assertEqual(c.pedir("POST", "/", texto, nginx)[0], 200)
            self.assertEqual(c.pedir("POST", "/", {**texto, "nota": "usa 'a' and b = 1 en el ejemplo' or 1=1 --"}, nginx)[0], 403)
        finally:
            p.terminate(); p.communicate()


if __name__ == "__main__":
    unittest.main()
