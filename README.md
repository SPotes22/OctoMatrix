# OctoMatrix

Filtro HTTP que va entre Nginx y la aplicación. Corta los ataques claros, controla rutas, métodos y roles, y escala los casos a personas. Es el prototipo de un trabajo de grado y se prueba con [microNAS](https://github.com/SPotes22/MicroNAS-Flask).

```
cliente ──► Nginx ──► OctoMatrix ──► aplicación
                          │
                          ├─ reglas: cortan
                          ├─ IA: solo escala, nunca bloquea
                          └─ casos: Chief Executive, Senior Executive y Chief Operator
```

| Cargo | Qué decide |
|---|---|
| Chief Executive | Bloquear por un tiempo la IP que ataca |
| Senior Executive | Si un caso es ataque, normal o falso positivo |
| Chief Operator | Aprobar o rechazar la excepción de un falso positivo |

## Empezar

```bash
git clone https://github.com/SPotes22/OctoMatrix && cd OctoMatrix
pip install -r requirements.txt
python -m pytest -q tests/test_base.py
cd tests/filtro && python test_octo.py && python test_arranque.py
```

Para prenderlo, entrenar la IA y medir, sigue [docs/FILTRO.md](docs/FILTRO.md).

## Qué hay aquí

| Carpeta | Contenido |
|---|---|
| `octomatrix/filtro/` | La puerta, las reglas, la IA, los casos, los correos y el panel |
| `octomatrix/data/`, `octomatrix/features.py` | Ataques de ejemplo y señales con que se entrena la IA |
| `scripts/` | Prender el filtro, entrenar la IA y medir |
| `tests/` | Pruebas, con una copia de microNAS para atacarla sin riesgo. Es la versión vulnerable, etiqueta [`vulnerable-tesis`](https://github.com/SPotes22/MicroNAS-Flask/tree/vulnerable-tesis); `main` ya está corregido |
| `despliegue/` | Borradores de Nginx y ngrok, sin probar |
| [`docs/FILTRO.md`](docs/FILTRO.md) | Uso, ajustes y límites |
| [`docs/OWASP.md`](docs/OWASP.md) | Qué detecta del OWASP Top 10:2025 y las mediciones |
| [`docs/papers/`](docs/papers/) | Informe, paper y manual del modelo anterior |

## Modelo anterior

El detector MoE, sus datos, su entrenamiento, la presentación y el primer prototipo están completos en la rama [`archivo-modelo-anterior`](https://github.com/SPotes22/OctoMatrix/tree/archivo-modelo-anterior).
