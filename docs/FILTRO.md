# OctoMatrix

Filtro HTTP que va entre Nginx y la aplicación. Revisa ruta, método, origen y formulario, y escala los casos a tres personas distintas.

| Bandeja | Rol | Qué decide |
|---|---|---|
| Bloqueos | `admin_bloqueos` | Bloquear por un tiempo la IP que atacó 3 veces en 10 minutos |
| Operaciones | `operaciones` | Si algo raro, o un corte reportado por error, es ataque, normal o falso positivo |
| Reglas | `admin_reglas` | Aprobar o rechazar la excepción de un falso positivo |

El ataque se corta de inmediato; a las personas les llega el caso. Ninguna excepción se activa sola.

Las reglas seguras cortan. La IA mira aparte lo que las reglas dejaron pasar y solo abre casos para operaciones: no demora la petición, no corta y no cuenta para limitar a nadie. Cada caso dice la categoría del OWASP Top 10:2025 y el porqué; ver [OWASP.md](OWASP.md).

## Probar

```
cd tests/filtro
python test_octo.py                              # filtro, casos, correo, panel e IA
python test_arranque.py                          # servicio completo y las tres personas
cd ../..
python scripts/entrenar_clasificador.py --final  # entrena la IA y la mide
python scripts/medir_filtro.py                   # borrado fuera de la carpeta, nombres normales y demora
python scripts/medir_registro.py access.log      # falsos positivos con tráfico propio
```

Además de `requirements.txt` hacen falta `flask`, `waitress`, `flask-login` y `flask-bcrypt` (las dos últimas, solo para microNAS).

## Prender

```
python scripts/filtro.py usuario NOMBRE admin_bloqueos     # y otro para operaciones, y otro para admin_reglas
python scripts/filtro.py
```

No prende si falta alguno de los tres roles o si una persona tiene dos. El panel queda en `http://127.0.0.1:5051`.

Los ajustes están en `octomatrix/filtro/`:

- `politica.json`: rutas, métodos, campos que son archivos y desde qué IP. Lo que no esté declarado se niega.
- `config.json`: límites, correo de cada bandeja (`correo.para`), IP que nunca se bloquean.
- `data/filtro/config.json` (opcional, no se versiona): cambia ahí correos e IP de tu instalación sin tocar el repo.
- `ataques.json`: ataques guardados que ninguna excepción puede dejar pasar.

## Nginx y ngrok (borradores en `despliegue/`, sin instalar)

ngrok debe apuntar a `127.0.0.1:8089` (Nginx), nunca a 5050, 5051, 8000 ni a otro servicio:

```
ngrok config add-authtoken EL_TUYO
ngrok http 8089 --traffic-policy-file despliegue/ngrok-politica.yml
```

- La puerta solo atiende lo que traiga la clave de Nginx (`OCTO_NGINX_SECRETO`), así nadie se inventa la IP.
- microNAS debe correr con claves propias: las del repo son públicas.
- `/eliminar` solo abre desde las IP de `desde`, o sea que no se usa desde afuera.
- El plan gratis de ngrok da 1 GB al mes y muestra una página de aviso antes de entrar.

## Límites

- No revisa WebSocket, JSON ni el contenido de los archivos que se suben.
- No sabe qué usuario entró a la aplicación: el control de rutas es por IP, no por rol.
- Una excepción vale para ese texto exacto en esa ruta y campo. Para algo más amplio hay que cambiar la regla a mano.
