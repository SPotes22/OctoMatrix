"""Manda por correo los avisos pendientes. Si el correo falla, quedan en cola y se reintentan."""
import logging
import smtplib
import threading
import time
from email.message import EmailMessage

log = logging.getLogger("octomatrix.avisos")


def enviar_pendientes(casos, correo) -> int:
    pendientes = casos.filas("SELECT * FROM avisos WHERE enviado IS NULL ORDER BY id LIMIT 50")
    if not pendientes:
        return 0
    enviados = 0
    try:
        with smtplib.SMTP(correo["servidor"], correo["puerto"], timeout=5) as s:
            for a in pendientes:
                m = EmailMessage()
                m["From"], m["To"], m["Subject"] = correo["de"], correo["para"][a["tipo"]], a["asunto"]
                m.set_content(a["cuerpo"])
                s.send_message(m)
                with casos.abrir() as con:
                    con.execute("UPDATE avisos SET enviado=? WHERE id=?", (time.time(), a["id"]))
                enviados += 1
    except (OSError, smtplib.SMTPException) as e:
        log.warning("correo no disponible, se reintenta: %s", e)
        with casos.abrir() as con:
            con.execute("UPDATE avisos SET intentos=intentos+1 WHERE enviado IS NULL")
    return enviados


def en_segundo_plano(casos, correo, cada=15):
    def ciclo():
        vuelta = 0
        while True:
            try:
                enviar_pendientes(casos, correo)
                if vuelta % 240 == 0:
                    casos.limpiar()
            except Exception:
                log.exception("fallo el ciclo de avisos")
            vuelta += 1
            time.sleep(cada)
    threading.Thread(target=ciclo, daemon=True).start()
