"""Bitácora, las tres escalaciones y las reglas que nacen de ellas. SQLite, sin dependencias."""
import json
import secrets
import sqlite3
import time
from contextlib import contextmanager

from .revisar import SIN_EXCEPCION, ataques_que_abre, en_redes, explicar

TABLAS = """
CREATE TABLE IF NOT EXISTS eventos (id TEXT PRIMARY KEY, cuando REAL, ip TEXT, metodo TEXT, ruta TEXT,
  patron TEXT, campo TEXT, regla TEXT, fragmento TEXT, huella TEXT, accion TEXT);
CREATE INDEX IF NOT EXISTS eventos_ip ON eventos (ip, accion, cuando);
CREATE TABLE IF NOT EXISTS casos (id INTEGER PRIMARY KEY, tipo TEXT, clave TEXT, estado TEXT DEFAULT 'abierto',
  abierto REAL, ip TEXT, evento TEXT, detalle TEXT, veces INTEGER DEFAULT 1,
  decision TEXT, motivo TEXT, decidido_por TEXT, decidido REAL);
CREATE UNIQUE INDEX IF NOT EXISTS un_caso_abierto ON casos (tipo, clave) WHERE estado = 'abierto';
CREATE TABLE IF NOT EXISTS bloqueos (id INTEGER PRIMARY KEY, ip TEXT, hasta REAL, caso INTEGER, autor TEXT);
CREATE TABLE IF NOT EXISTS excepciones (id INTEGER PRIMARY KEY, regla TEXT, patron TEXT, campo TEXT,
  fragmento TEXT, huella TEXT, caso INTEGER, autor TEXT, motivo TEXT, cuando REAL, quitada_por TEXT, quitada REAL);
CREATE TABLE IF NOT EXISTS avisos (id INTEGER PRIMARY KEY, tipo TEXT, asunto TEXT, cuerpo TEXT,
  enviado REAL, intentos INTEGER DEFAULT 0);
"""
DECISIONES = {
    "bloqueo": {"bloquear": "Bloquear la IP", "cerrar": "Cerrar sin bloquear"},
    "revision": {"ataque": "Es un ataque", "normal": "Es normal, cerrar", "falso_positivo": "Falso positivo"},
    "regla": {"aprobar": "Aprobar la excepción", "rechazar": "Rechazar"},
}


class NoSePuede(Exception):
    pass


class Casos:
    def __init__(self, ruta_bd, config, ataques=()):
        self.bd, self.c, self.ataques = str(ruta_bd), config, list(ataques)
        with self.abrir() as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(TABLAS)

    @contextmanager
    def abrir(self):
        con = sqlite3.connect(self.bd, timeout=5)
        con.row_factory = sqlite3.Row
        try:
            with con:
                yield con
        finally:
            con.close()

    def filas(self, sql, *a):
        with self.abrir() as con:
            return [dict(f) for f in con.execute(sql, a)]

    # --- lo que consulta la puerta en cada petición ---
    def estado(self, ip):
        with self.abrir() as con:
            bloqueada = con.execute("SELECT 1 FROM bloqueos WHERE ip=? AND hasta>?", (ip, time.time())).fetchone()
            exc = con.execute("SELECT regla,patron,campo,huella FROM excepciones WHERE quitada IS NULL")
            return bool(bloqueada), frozenset(tuple(f) for f in exc)

    def anotar(self, ip, metodo, decision):
        """Guarda el evento y abre el caso que toque. Devuelve (id del evento, ¿limitar la frecuencia?)."""
        h, ahora, ident = decision.hallazgo, time.time(), secrets.token_urlsafe(12)
        with self.abrir() as con:
            con.execute("INSERT INTO eventos VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (ident, ahora, ip, metodo[:20], decision.ruta[:200], decision.patron, h.campo[:60],
                         h.regla, h.fragmento, h.huella, h.accion))
            def cuantos(accion, segundos):
                return con.execute("SELECT count(*) FROM eventos WHERE ip=? AND accion=? AND cuando>?",
                                   (ip, accion, ahora - segundos)).fetchone()[0]
            limitar = False
            if h.accion == "ataque":
                n = cuantos("ataque", self.c["ventana_min"] * 60)
                if n >= self.c["ataques_para_escalar"]:
                    self._abrir_caso(con, "bloqueo", ip, ip, ident,
                                     f"{n} ataques en {self.c['ventana_min']} minutos; el último, {explicar(h.regla)}")
            elif h.accion == "raro" or h.regla in ("origen_no_permitido", "rol_no_permitido"):
                self._abrir_caso(con, "revision", f"{h.regla}|{decision.patron}|{h.campo}|{ip}", ip, ident,
                                 f"{'La IA cree que' if h.regla.startswith('ia_') else 'Regla'}: "
                                 f"{explicar(h.regla)}. En {decision.ruta[:200]}, campo {h.campo[:60]}")
                # Lo que marca la IA no cuenta: un error suyo no puede frenarle la conexión a nadie
                raros = con.execute("SELECT count(*) FROM eventos WHERE ip=? AND accion='raro' AND cuando>? "
                                    "AND regla NOT LIKE 'ia!_%' ESCAPE '!'", (ip, ahora - 60)).fetchone()[0]
                limitar = h.accion == "raro" and raros > self.c["raros_por_minuto"]
        return ident, limitar

    def _abrir_caso(self, con, tipo, clave, ip, evento, detalle):
        """Un solo caso abierto por clave: si se repite, sube el contador y no manda otro correo."""
        if con.execute("UPDATE casos SET veces=veces+1, detalle=? WHERE tipo=? AND clave=? AND estado='abierto'",
                       (detalle, tipo, clave)).rowcount:
            return
        n = con.execute("INSERT INTO casos (tipo,clave,abierto,ip,evento,detalle) VALUES (?,?,?,?,?,?)",
                        (tipo, clave, time.time(), ip, evento, detalle)).lastrowid
        con.execute("INSERT INTO avisos (tipo,asunto,cuerpo) VALUES (?,?,?)", (
            tipo, f"[OctoMatrix][{self.c['puestos'][tipo]}] Caso {n}",
            f"Para: {self.c['puestos'][tipo]}\n{detalle}\nIP: {ip}\n\nDecídelo en {self.c['url_panel']}/caso/{n}\n"))

    def reportar(self, evento, ip):
        """El botón «me bloquearon por error». Solo sirve para un corte propio y reciente."""
        with self.abrir() as con:
            e = con.execute("SELECT * FROM eventos WHERE id=? AND ip=? AND cuando>?",
                            (evento, ip, time.time() - 86400)).fetchone()
            abiertos = con.execute("SELECT count(*) FROM casos WHERE tipo='revision' AND estado='abierto' "
                                   "AND ip=? AND clave LIKE 'reporte|%'", (ip,)).fetchone()[0]
            if not e or abiertos >= 5:
                return False
            clave = f"reporte|{e['regla']}|{e['ruta']}|{e['campo']}|{e['huella']}|{ip}"
            self._abrir_caso(con, "revision", clave, ip, evento,
                             f"Avisan que se cortó por error: {explicar(e['regla'])}. En {e['ruta']} (campo {e['campo']})")
        return True

    # --- lo que decide una persona ---
    def resolver(self, caso, decision, autor, motivo, bandejas):
        with self.abrir() as con:
            con.execute("BEGIN IMMEDIATE")
            c = con.execute("SELECT * FROM casos WHERE id=? AND estado='abierto'", (caso,)).fetchone()
            if not c:
                raise NoSePuede("Ese caso no existe o ya se cerró.")
            if c["tipo"] not in bandejas:
                raise NoSePuede("Ese caso no es de tu bandeja.")
            if decision not in DECISIONES[c["tipo"]]:
                raise NoSePuede("Esa decisión no aplica a este caso.")
            if not motivo.strip():
                raise NoSePuede("Falta el motivo.")
            ahora, e = time.time(), con.execute("SELECT * FROM eventos WHERE id=?", (c["evento"],)).fetchone()
            if decision in ("ataque", "falso_positivo", "aprobar") and not e:
                raise NoSePuede("El evento de este caso ya se borró por antigüedad.")
            if decision == "bloquear":
                if en_redes(c["ip"], self.c["nunca_bloquear"]):
                    raise NoSePuede("Esa IP está en la lista que nunca se bloquea.")
                con.execute("INSERT INTO bloqueos (ip,hasta,caso,autor) VALUES (?,?,?,?)",
                            (c["ip"], ahora + self.c["bloqueo_min"] * 60, caso, autor))
            elif decision == "ataque":
                self._abrir_caso(con, "bloqueo", c["ip"], c["ip"], c["evento"],
                                 f"{autor} confirmó un ataque: {explicar(e['regla'])}. En {e['ruta']}")
            elif decision == "falso_positivo":
                clave = "|".join((e["regla"], e["patron"], e["campo"], e["huella"]))
                self._abrir_caso(con, "regla", clave, c["ip"], c["evento"],
                                 f"Falso positivo de {e['regla']} en {e['patron'] or e['ruta']}, campo {e['campo']}")
            elif decision == "aprobar":
                excepcion = (e["regla"], e["patron"], e["campo"], e["huella"])
                problema = self.problema(excepcion)
                if problema:
                    raise NoSePuede(problema)
                con.execute("INSERT INTO excepciones (regla,patron,campo,huella,fragmento,caso,autor,motivo,cuando) "
                            "VALUES (?,?,?,?,?,?,?,?,?)", (*excepcion, e["fragmento"], caso, autor, motivo[:300], ahora))
            con.execute("UPDATE casos SET estado='cerrado',decision=?,motivo=?,decidido_por=?,decidido=? WHERE id=?",
                        (decision, motivo[:300], autor, ahora, caso))

    def problema(self, excepcion):
        """Por qué no se puede aprobar esta excepción, o '' si se puede."""
        regla, patron, _, _ = excepcion
        if regla in SIN_EXCEPCION:
            return f"«{regla}» no admite excepciones: el cambio se hace a mano en politica.json."
        if not patron:
            return "La ruta no está declarada: primero va en politica.json."
        abre = ataques_que_abre(excepcion, self.ataques)
        return f"Dejaría pasar {len(abre)} ataques guardados, por ejemplo: {abre[0][:80]}" if abre else ""

    def quitar_excepcion(self, ident, autor):
        with self.abrir() as con:
            con.execute("UPDATE excepciones SET quitada=?, quitada_por=? WHERE id=? AND quitada IS NULL",
                        (time.time(), autor, ident))

    def desbloquear(self, ident):
        with self.abrir() as con:
            con.execute("UPDATE bloqueos SET hasta=? WHERE id=? AND hasta>?", (time.time(), ident, time.time()))

    def limpiar(self):
        """Borra eventos viejos, salvo los de casos abiertos."""
        with self.abrir() as con:
            con.execute("DELETE FROM eventos WHERE cuando<? AND id NOT IN "
                        "(SELECT evento FROM casos WHERE estado='abierto')",
                        (time.time() - self.c["guardar_dias"] * 86400,))


def cargar_json(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)
