"""Decide qué hacer con una petición. No toca red ni base de datos: así se puede probar sola.

Acciones, de menor a mayor: pasar, raro (pasa y se anota), negar (no cabe en la política), ataque.
"""
import hashlib
import ipaddress
import re
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, quote, unquote, unquote_to_bytes

_I = re.IGNORECASE
SECRETOS = re.compile(r"clave|contrase|passw|pwd|token|secret|csrf", _I)
CONTROL = re.compile(r"[\x00-\x1f\x7f]")
SEVERIDAD = {"pasar": 0, "raro": 1, "negar": 2, "ataque": 3}

# (regla, acción, expresión). Las de "raro" son palabras que también salen en textos normales.
FIRMAS_RUTA = [
    ("archivo_oculto", "ataque", re.compile(r"(?<=/)\.[^/]+", _I)),
    ("respaldo_expuesto", "ataque", re.compile(r"[^/]+\.(?:bak|old|swp|sql)$", _I)),
]
FIRMAS_VALOR = [
    ("path_traversal", "ataque", re.compile(
        r"^\s*\.\.[/\\]|(?:\.\.[/\\]){2,}|\.{4,}[/\\]|/etc/(?:passwd|shadow)|\b(?:win|boot)\.ini", _I)),
    ("inyeccion_crlf", "ataque", re.compile(r"\x00|[\r\n]+(?:location|set-cookie|content-\w+)\s*:", _I)),
    ("sql_injection", "ataque", re.compile(
        r"['\"]\s*(?:or|and)\s+['\"]?\w*['\"]?\s*(?:=|<|>|like\b)"
        r"|\b(?:or|and)\s+(\d+)\s*=\s*\1\b"
        r"|\bunion\s+(?:all\s+)?select\s+(?:(?:\d+|null)\b|[\w@*'\"(]+\s*(?:,|from\b|--))"
        r"|[;'\"]\s*(?:drop\s+table|insert\s+into|delete\s+from|waitfor\s+delay|exec\s+xp_)"
        r"|['\"]\s*(?:--|/\*|#)[\s-]*$|\b(?:and|or)\s+(?:sleep|benchmark)\s*\(", _I)),
    ("xss", "ataque", re.compile(r"<\s*script|<\w+[^>]*\bon\w+\s*=|javascript:\s*[\w.]+\s*\(", _I)),
    ("inyeccion_comandos", "ataque", re.compile(
        r"(?:;|\||&&)\s*(?:cat|ls|rm|wget|curl|nc|bash|sh|shutdown|whoami|id|python\d?)"
        r"(?:\s+(?:-|/|\$|https?:|\d+\.\d+)|\s*$)|\$\(\s*(?:cat|ls|rm|wget|curl|nc|bash|sh|whoami|id|uname)\b", _I)),
    ("xxe", "ataque", re.compile(r"<!entity|<!doctype[^>]*(?:\[|\bsystem\b)", _I)),
    ("sql_en_texto", "raro", re.compile(
        r"\b(?:drop\s+table|union\s+select|insert\s+into|delete\s+from)\b", _I)),
    ("comando_en_texto", "raro", re.compile(
        r"(?:;|\||&&|`)\s*(?:cat|ls|rm|wget|curl|nc|bash|sh|shutdown|whoami|id|python\d?)\b", _I)),
    ("ruta_en_texto", "raro", re.compile(r"(?<![.\w])\.\.[/\\]")),
    ("javascript_en_texto", "raro", re.compile(r"javascript:", _I)),
]
REDIRECCION = re.compile(r"^(?:next|redirect|return|continue|goto)$", _I)
HACIA_AFUERA = re.compile(r"^\s*(?:https?:)?[/\\]{2}([^/\\?#]*)", _I)
ESCANER = re.compile(r"sqlmap|nmap|nikto|wpscan|gobuster|dirbuster", _I)
# Regla o tipo de ataque -> (categoría del OWASP Top 10:2025, por qué). Según los CWE que lista cada categoría.
_A01, _A02, _A05 = "A01 Control de acceso roto", "A02 Configuración insegura", "A05 Inyección"
_A08 = "A08 Fallas de integridad"
OWASP = {
    **dict.fromkeys(("path_traversal", "lfi", "archivo_fuera_de_carpeta", "ruta_en_texto"), (_A01, "intenta salir de la carpeta permitida")),
    **dict.fromkeys(("open_redirect", "redireccion_abierta"), (_A01, "manda al usuario a otro sitio")),
    "ssrf": (_A01, "pide que el servidor visite una dirección interna"),
    "origen_no_permitido": (_A01, "usa una función restringida desde un equipo sin permiso"),
    "ruta_ambigua": (_A01, "escribe la ruta de una forma que puede evadir el control"),
    "rol_no_permitido": (_A01, "un usuario intenta algo que su rol no permite"),
    "sin_sesion": (_A01, "pide una función con rol sin haber entrado"),
    "ruta_no_declarada": (_A01, "pide una ruta que no está permitida"),
    "metodo_no_permitido": (_A01, "usa un método que esa ruta no permite"),
    "privilege_escalation": (_A01, "intenta darse un rol mayor"),
    "idor": (_A01, "pide datos de otra cuenta"),
    **dict.fromkeys(("archivo_oculto", "respaldo_expuesto"), (_A02, "busca archivos internos que no deberían publicarse")),
    "xxe": (_A02, "trae XML con entidades externas"),
    **dict.fromkeys(("sqli", "sql_injection", "sql_en_texto", "nosqli"), (_A05, "parece código de base de datos")),
    **dict.fromkeys(("xss", "javascript_en_texto"), (_A05, "parece código para el navegador")),
    **dict.fromkeys(("command_injection", "inyeccion_comandos", "comando_en_texto", "rce"), (_A05, "parece un comando del sistema")),
    **dict.fromkeys(("crlf", "inyeccion_crlf"), (_A05, "intenta agregar cabeceras a la respuesta")),
    "rfi": (_A05, "intenta cargar código desde otro sitio"),
    "ssti": (_A05, "parece código de plantilla"),
    **dict.fromkeys(("ldap_injection", "xpath_injection"), (_A05, "altera una consulta de directorio o XML")),
    "deserialization": (_A08, "trae un objeto serializado"),
}


def explicar(regla: str) -> str:
    categoria, porque = OWASP.get(regla.removeprefix("ia_"), ("Fuera del Top 10", "se sale de lo normal"))
    return f"{categoria}: {porque}"


# Quitar estas reglas con una excepción abriría el hueco que el filtro existe para tapar.
SIN_EXCEPCION = {"archivo_fuera_de_carpeta", "path_traversal", "ruta_ambigua", "ruta_no_declarada",
                 "metodo_no_permitido", "origen_no_permitido", "rol_no_permitido", "sin_sesion",
                 "escaner", "cuerpo_no_revisable"}


@dataclass
class Hallazgo:
    accion: str
    regla: str = ""
    campo: str = ""
    fragmento: str = ""
    huella: str = ""               # del valor completo: permite exceptuarlo sin guardarlo


@dataclass
class Decision:
    hallazgo: Hallazgo
    ruta: str                      # forma normalizada: es la que se reenvía
    consulta: list = field(default_factory=list)
    patron: str = ""               # ruta declarada en la política, p. ej. /descargar/<archivo>


class RutaMala(ValueError):
    def __init__(self, accion, regla):
        super().__init__(regla)
        self.accion, self.regla = accion, regla


def normalizar(destino: str):
    """'/a%20b?x=1' -> ('/a b', [('x','1')]). Lo que admita dos lecturas se rechaza, no se arregla."""
    cruda, _, consulta = destino.partition("?")
    if not cruda.startswith("/") or "#" in destino:
        raise RutaMala("negar", "ruta_ambigua")
    try:
        ruta = unquote_to_bytes(cruda).decode("utf-8")
        pares = parse_qsl(consulta, keep_blank_values=True, errors="strict", max_num_fields=200)
    except (UnicodeDecodeError, ValueError):
        raise RutaMala("negar", "ruta_ambigua") from None
    del_todo = ruta
    for _ in range(3):
        del_todo = unquote(del_todo)
    segmentos = [s.split(";")[0] for s in re.split(r"[/\\]", del_todo)]
    if ".." in segmentos:
        raise RutaMala("ataque", "path_traversal")
    if (re.search(r"%[0-9a-f]{2}", ruta, _I) or re.search(r"%(2f|5c)", cruda, _I) or "\\" in ruta
            or "//" in ruta or ";" in cruda or "." in segmentos or CONTROL.search(ruta)):
        raise RutaMala("negar", "ruta_ambigua")
    return ruta, pares


def codificar(ruta: str) -> str:
    return quote(ruta, safe="/-._~!$&'()*+,=:@")


def buscar_politica(politica: dict, ruta: str):
    """Devuelve (patrón, reglas, valores de los <huecos>) o None si la ruta no está declarada."""
    partes = ruta.split("/")
    for patron, reglas in politica["rutas"].items():
        moldes = patron.split("/")
        if len(moldes) != len(partes):
            continue
        huecos = []
        for molde, parte in zip(moldes, partes):
            if molde.startswith("<") and parte:
                huecos.append((molde.strip("<>"), parte))
            elif molde != parte:
                break
        else:
            return patron, reglas, huecos
    return None


def sale_de_carpeta(nombre: str) -> bool:
    for _ in range(4):
        if re.search(r"[/\\\x00]|^[a-z]:", nombre, _I) or nombre.strip(" ") in ("..", "."):
            return True
        nombre = unquote(nombre)
    return False


def huella(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8", "surrogatepass")).hexdigest()


def firmas(reglas, texto: str, patron: str, campo: str, excepciones) -> list:
    """Coincidencias sin excepción. Una excepción vale para ese texto exacto en esa ruta y campo:
    exceptuar solo el trozo («; curl») dejaría pasar cualquier ataque que lo contenga."""
    salida, h = [], huella(texto)
    for regla, accion, expresion in reglas:
        m = expresion.search(texto)
        if m and (regla, patron, campo, h) not in excepciones:
            salida.append(Hallazgo(accion, regla, campo, m.group(0)[:60], h))
    return salida


def revisar_valor(nombre, valor, patron, excepciones, hosts=()):
    if SECRETOS.search(nombre):  # una clave puede traer cualquier símbolo, y no debe quedar anotada
        return []
    h = firmas(FIRMAS_VALOR, valor, patron, nombre, excepciones)
    fuera = REDIRECCION.match(nombre) and HACIA_AFUERA.match(valor)
    if fuera and fuera.group(1).lower() not in hosts:
        if ("redireccion_abierta", patron, nombre, huella(valor)) not in excepciones:
            h.append(Hallazgo("ataque", "redireccion_abierta", nombre, fuera.group(0)[:60], huella(valor)))
    return h


def revisar(politica, metodo, destino, ip, agente="", formulario=(), excepciones=frozenset(), rol="") -> Decision:
    """rol: el del usuario que ya entró, o "" si no hay sesión válida."""
    try:
        ruta, consulta = normalizar(destino)
    except RutaMala as e:
        return Decision(Hallazgo(e.accion, e.regla, "ruta"), destino.partition("?")[0][:200])
    declarada = buscar_politica(politica, ruta)
    patron, reglas, huecos = declarada or ("", {}, [])
    hosts = {h.lower() for h in politica.get("hosts_propios", [])}

    # En una carpeta publicada a propósito, "curso.sql" es un archivo más y no un respaldo olvidado
    publicada = {n for n, _ in huecos} & set(reglas.get("archivos", ()))
    de_ruta = [f for f in FIRMAS_RUTA if not (publicada and f[0] == "respaldo_expuesto")]
    h = firmas(de_ruta + FIRMAS_VALOR, ruta, patron, "ruta", excepciones)
    for nombre, valor in [*consulta, *formulario]:
        h += revisar_valor(nombre, valor, patron, excepciones, hosts)
    archivos = set(reglas.get("archivos", ()))
    for nombre, valor in [*huecos, *consulta, *formulario]:
        if nombre in archivos and sale_de_carpeta(valor):
            h.append(Hallazgo("ataque", "archivo_fuera_de_carpeta", nombre, valor[:60]))
    if ESCANER.search(agente):
        h.append(Hallazgo("ataque", "escaner", "User-Agent"))

    permitidos = reglas.get("metodos", [])
    if not declarada:
        h.append(Hallazgo("negar", "ruta_no_declarada", "ruta"))
    elif metodo not in permitidos and not (metodo == "HEAD" and "GET" in permitidos):
        h.append(Hallazgo("negar", "metodo_no_permitido", "metodo", metodo[:20]))
    elif "desde" in reglas and not en_redes(ip, reglas["desde"]):
        h.append(Hallazgo("negar", "origen_no_permitido", "ip"))
    elif "roles" in reglas and rol not in reglas["roles"]:
        h.append(Hallazgo("negar", "rol_no_permitido" if rol else "sin_sesion", "rol", rol))
    peor = max(h, key=lambda x: SEVERIDAD[x.accion], default=Hallazgo("pasar"))
    return Decision(peor, ruta, consulta, patron)


def en_redes(ip: str, redes) -> bool:
    try:
        dir_ = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(dir_ in ipaddress.ip_network(r) for r in redes)


def ataques_que_abre(excepcion: tuple, ataques) -> list:
    """Prueba una excepción: ¿qué ataques guardados dejarían de cortarse en esa ruta y campo?"""
    _, patron, campo, _ = excepcion
    abre = [t for t in ataques if huella(t) == excepcion[3]]
    if abre:
        return abre
    for texto in ataques:
        def corta(exc):
            if campo == "ruta":
                h = firmas(FIRMAS_RUTA + FIRMAS_VALOR, texto, patron, campo, exc)
            else:
                h = revisar_valor(campo, texto, patron, exc)
            return any(x.accion == "ataque" for x in h)
        if corta(frozenset()) and not corta(frozenset([excepcion])):
            abre.append(texto)
    return abre
