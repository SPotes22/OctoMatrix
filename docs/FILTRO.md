# OctoMatrix

Filtro HTTP que va entre Nginx y la aplicación. Revisa ruta, método, origen y formulario, y escala los casos a tres personas distintas.

| Cargo | Rol | Bandeja | Qué decide |
|---|---|---|---|
| Chief Executive | `chief_executive` | Bloqueos | Bloquear por un tiempo la IP que atacó 3 veces en 10 minutos |
| Senior Executive | `senior_executive` | Por revisar | Si algo raro, o un corte reportado por error, es ataque, normal o falso positivo |
| Chief Operator | `chief_operator` | Reglas nuevas | Aprobar o rechazar la excepción de un falso positivo |

El ataque se corta de inmediato; a las personas les llega el caso. Ninguna excepción se activa sola.

Las reglas seguras cortan. La IA mira aparte lo que las reglas dejaron pasar y solo abre casos para Senior Executive: no demora la petición, no corta y no cuenta para limitar a nadie. Cada caso dice la categoría del OWASP Top 10:2025 y el porqué; ver [OWASP.md](OWASP.md).

## Probar

```
cd tests/filtro
python -m pytest -q ../test_base.py              # señales y ataques de ejemplo
python test_octo.py                              # filtro, casos, correo, panel e IA
python test_arranque.py                          # servicio completo y las tres personas
cd ../..
python scripts/entrenar_clasificador.py          # entrena la IA: models/clasificador.pkl
python scripts/medir_modelo.py                   # la mide con textos y ataques que no vio (Windows con Git)
python scripts/medir_modelo.py --comprobar       # revisa que en este equipo se comporte igual
python scripts/medir_filtro.py                   # borrado fuera de la carpeta, nombres normales y demora
python scripts/medir_registro.py access.log      # falsos positivos con tráfico propio
```

Todo lo necesario está en `requirements.txt`.

## Prender

```
python scripts/filtro.py usuario NOMBRE chief_executive     # y otro con senior_executive, y otro con chief_operator
python scripts/filtro.py
```

Con `OCTO_LLAVE_APP` (la `secret_key` de la aplicación protegida) sabe qué rol tiene quien entró. Sin ella niega todo lo que pida rol.

No prende si falta alguno de los tres roles o si una persona tiene dos. El panel queda en `http://127.0.0.1:5051`.

Los ajustes están en `octomatrix/filtro/`:

- `politica.json`: rutas, métodos, campos que son archivos, qué roles y desde qué IP. Lo que no esté declarado se niega.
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
- El rol sale de la sesión firmada de Flask y de la lista `sesion.usuarios` de `politica.json`: un usuario nuevo se agrega también ahí. Con otra tecnología hay que escribir otro lector.
- Si la `secret_key` de la aplicación es pública, cualquiera puede fabricarse una sesión de administrador, con filtro o sin él.
- Una excepción vale para ese texto exacto en esa ruta y campo. Para algo más amplio hay que cambiar la regla a mano.
