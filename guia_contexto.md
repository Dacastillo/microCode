# Guía para Agregar Contexto a los Ejecutables

Cómo mejorar los resultados de los modelos de IA proveyendo contexto explícito.

---

## Por Qué el Contexto Importa

Los modelos locales pequeños (3B-7B parámetros) tienen limitaciones:

| Limitación | Impacto | Solución |
|------------|---------|----------|
| Ventana de contexto (~4K tokens) | No puede leer todo el proyecto | Proveer solo lo relevante |
| Conocimiento congelado | No conoce librerías nuevas | Inyectar documentación |
| Sin internet | No puede consultar PyPI/docs | Archivos de referencia locales |
| Tendencia a alucinar | Inventa funciones que no existen | Dar ejemplos concretos |

**Principio clave:** Un modelo de 3B bien dirigido > un modelo de 7B sin contexto.

---

## Estrategias de Contexto

### 1. Archivos de Referencia en el Proyecto

Crea una carpeta `docs/` con documentación específica:

```
tu_proyecto/
├── docs/
│   ├── API_REFERENCE.md      # Funciones disponibles
│   ├── EXAMPLES.md           # Patrones de uso común
│   ├── ARCHITECTURE.md       # Descripción de la arquitectura
│   └── DEPENDENCIES.md       # Librerías usadas y versiones
├── src/
└── tests/
```

#### Template: API_REFERENCE.md

```markdown
# Referencia de API - Mi Proyecto

## Módulos principales

### src/database.py
- `connect(url: str) -> Connection`
  - Establece conexión SQLite/PostgreSQL
  - Retorna objeto Connection o lanza DatabaseError
  
- `query(conn, sql: str, params: dict) -> list[dict]`
  - Ejecuta query con parámetros parametrizados
  - Retorna lista de diccionarios (filas)
  - Ejemplo:
    ```python
    rows = query(conn, "SELECT * FROM users WHERE id = :id", {"id": 42})
    ```

### src/auth.py
- `authenticate(username, password) -> Token`
  - Valida credenciales contra la BD
  - Retorna JWT token con expiración 24h
  - Lanza AuthError si falla

- `verify_token(token: str) -> dict`
  - Verifica firma y expiración
  - Retorna payload del token
  - Lanza TokenExpiredError o InvalidTokenError
```

#### Template: EXAMPLES.md

```markdown
# Ejemplos de Uso

## Patrón: CRUD completo

```python
from database import connect, query
from auth import authenticate

# 1. Conectar
conn = connect("sqlite:///app.db")

# 2. Autenticar
token = authenticate("admin", "secret123")

# 3. Crear
query(conn, 
    "INSERT INTO users (name, email) VALUES (:name, :email)",
    {"name": "Alice", "email": "alice@example.com"}
)

# 4. Leer
users = query(conn, "SELECT * FROM users", {})

# 5. Actualizar
query(conn,
    "UPDATE users SET email = :email WHERE id = :id",
    {"email": "new@example.com", "id": 1}
)

# 6. Eliminar
query(conn, "DELETE FROM users WHERE id = :id", {"id": 1})
```

## Patrón: Manejo de errores

```python
from database import DatabaseError
from auth import AuthError, TokenExpiredError

try:
    token = authenticate(user, pwd)
except AuthError as e:
    print(f"Falló autenticación: {e}")
except TokenExpiredError:
    print("Token expirado, pedir login")
```
```

---

### 2. System Prompt Personalizado

Edita `microAgent.py` para agregar contexto específico de tu proyecto:

```python
SYSTEM_PROMPT = """
Eres MicroAgent, un asistente de programación experto.

## Contexto del Proyecto Actual

Este proyecto es una API REST para gestión de usuarios usando:
- FastAPI para los endpoints
- SQLAlchemy 2.0 para la base de datos
- Pydantic v2 para validación
- JWT para autenticación

## Convenciones del Proyecto

1. **Estructura de archivos:**
   - Rutas en `routes/`
   - Modelos en `models/`
   - Schemas en `schemas/`
   - Tests en `tests/`

2. **Estilo de código:**
   - Type hints obligatorios
   - Docstrings en formato Google
   - Tests con pytest

3. **Patrones a seguir:**
   - Repository pattern para acceso a datos
   - Dependency injection de FastAPI
   - Async/await para operaciones I/O

## Reglas Específicas

- Nunca uses `query()` directo de SQLAlchemy, usa `select()`
- Los endpoints siempre retornan Response models, no dicts
- Los tests usan fixtures de `conftest.py`
- Antes de modificar un archivo, léelo primero
"""
```

---

### 3. Contexto en la Conversación

Antes de pedir una tarea compleja, establece el contexto:

```
you> Voy a pedirte que trabajes en el módulo de autenticación.
     Primero, lee estos archivos para entender el contexto:
     - src/auth/login.py
     - src/auth/middleware.py
     - docs/API_REFERENCE.md
     
     (espera a que lea)
     
     Ahora, agrega soporte para refresh tokens siguiendo el
     mismo patrón que ya existe para los access tokens.
```

#### Técnica: "Teaching Moment"

Enseña al agente sobre librerías específicas antes de usarlas:

```
you> Voy a enseñarte cómo usamos la librería `httpx` en este proyecto:

     1. Import: import httpx
     
     2. Cliente asíncrono:
        async with httpx.AsyncClient() as client:
            response = await client.get(url)
     
     3. Manejo de errores:
        try:
            response = await client.get(url)
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            print(f"HTTP error: {e}")
        except httpx.RequestError as e:
            print(f"Request failed: {e}")
     
     Ahora usa httpx para agregar un endpoint que consulte
     la API externa de GitHub y obtenga los repositorios de un usuario.
```

---

### 4. Estructura de Proyecto como Contexto

El comando `/map` da contexto estructural. Úsalo estratégicamente:

```
you> /map

(El agente ve la estructura completa)

you> Como ves, tenemos una carpeta `services/` vacía.
     Crea allí un nuevo servicio `email_service.py` que siga
     el mismo patrón que `services/sms_service.py`.
```

---

### 5. Historial como Contexto Acumulado

Cada mensaje en la conversación suma contexto. Aprovecha esto:

```
you> Lee config.py y dime qué variables de entorno usa

agent> (lee y responde)

you> (en el siguiente mensaje, el agente ya sabe de config.py)
     Ahora agrega una nueva variable EMAIL_TIMEOUT con default 30
     y actualiza la validación para que sea entero positivo
```

**Importante:** Usa `/reset` cuando:
- Cambias de tema completamente
- La conversación es muy larga y el modelo se confunde
- Terminaste una tarea compleja y empezás otra

NO uses `/reset` cuando:
- Estás en medio de una tarea multi-paso
- Le enseñaste algo específico que necesita recordar
- El contexto acumulado es útil para la tarea actual

---

### 6. Contexto para Cada Herramienta

#### Para `read_file`:

```
you> Lee src/main.py y busca la función `process_data`.
     Fijate cómo maneja los errores y qué excepciones puede lanzar.
```

#### Para `search_in_files`:

```
you> Busca el patrón `async def.*database` en todos los archivos .py
     para encontrar todas las funciones asíncronas que tocan la BD.
```

#### Para `write_file`:

```
you> Crea src/validators.py con las siguientes funciones de validación:
     - validate_email(email: str) -> bool
     - validate_phone(phone: str) -> bool  
     - validate_password(password: str) -> list[str]  # retorna errores
     
     Usa las mismas convenciones de type hints que el resto del proyecto.
     Lee src/utils.py para ver el estilo de código.
```

#### Para `run_command`:

```
you> Ejecuta `pytest tests/test_auth.py -v` para ver si los tests
     de autenticación pasan. Si fallan, lee el archivo de test
     y el módulo de auth para diagnosticar el problema.
```

---

### 7. Contexto para microSearch.py

Para búsquedas web más relevantes:

```
you> Busca información sobre "FastAPI dependency injection best practices 2025"
     y luego crea un ejemplo siguiendo lo que encuentres.
```

El agente buscará, leerá los resultados, y generará código basado en las fuentes.

---

### 8. Contexto para microNotebook.py

Al agregar documentos:

```
you> /add docs/mi_documentacion.pdf

(El documento se indexa con TF-IDF)

you> /chat ¿Qué dice el documento sobre autenticación JWT?
```

El agente buscará chunks relevantes y responderá basado en el contenido.

---

### 9. Contexto para microResearch.py

El sistema autónomo usa el historial de experimentos como contexto:

```
Experimento #1: baseline (val_loss: 1.234)
Experimento #2: aumentar capas a 3 (val_loss: 1.189) ✓ mejora
Experimento #3: aumentar embedding a 64 (val_loss: 1.156) ✓ mejora
Experimento #4: cambiar learning rate a 0.001 (val_loss: 1.200) ✗ peor

→ El LLM usará este historial para proponer el próximo experimento
```

---

## Checklist de Contexto

Antes de empezar una sesión con el agente:

- [ ] ¿Hay archivos de referencia en `docs/`?
- [ ] ¿El system prompt menciona el stack tecnológico?
- [ ] ¿Las convenciones del proyecto están documentadas?
- [ ] ¿Hay ejemplos de código para patrones comunes?
- [ ] ¿El agente leyó los archivos relevantes antes de modificar?

---

## Errores Comunes

| Error | Síntoma | Solución |
|-------|---------|----------|
| Muy poco contexto | El agente adivina, alucina funciones | Agregar API_REFERENCE.md |
| Demasiado contexto | El agente se pierde, usa tokens en vez de trabajar | Ser específico, usar /reset |
| Contexto desactualizado | El agente usa patrones viejos | Actualizar docs, mencionar cambios |
| Sin ejemplos | El agente no entiende el estilo esperado | Agregar EXAMPLES.md |

---

## Resumen

1. **Documentación > Modelo grande**: Un 3B con buena documentación supera a un 7B sin contexto
2. **Ejemplos concretos**: Los modelos pequeños aprenden mejor de ejemplos que de explicaciones
3. **Contexto incremental**: Construí contexto paso a paso en la conversación
4. **Reset estratégico**: Limpiá cuando cambies de tema, mantené cuando estés en una tarea
5. **Verificá siempre**: El agente puede alucinar, revisá el código generado

---

*Guía creada el 2026-03-09*
