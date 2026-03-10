# MicroCode — Documentación Unificada

Colección de herramientas de IA ultraligeras inspiradas en la filosofía de `microGPT.py`: **un solo archivo .py, mínimas dependencias, código limpio**.

---

## Tabla de Contenidos

1. [Filosofía del Proyecto](#filosofía-del-proyecto)
2. [Herramientas Disponibles](#herramientas-disponibles)
3. [Guía Rápida de Uso](#guía-rápida-de-uso)
4. [Optimización de RAM para 4GB](#optimización-de-ram-para-4gb)
5. [Cómo Agregar Contexto a los Ejecutables](#cómo-agregar-contexto-a-los-ejecutables)

---

## Filosofía del Proyecto

Todos los scripts siguen estos principios:

- **Un solo archivo `.py`** — Sin módulos externos complejos
- **Dependencias mínimas** — Solo stdlib de Python + Ollama local
- **Código limpio** — Legible, sin abstracciones innecesarias
- **Autónomos** — Cada archivo funciona por sí mismo

---

## Herramientas Disponibles

| Archivo | Descripción | Inspiración |
|---------|-------------|-------------|
| `microGPT.py` | Algoritmo completo de GPT en puro Python (entrenamiento + inferencia) | @karpathy |
| `microAgent.py` | Agente de coding con tool-use (leer, escribir, ejecutar, buscar) | Claude Code, Aider |
| `microSearch.py` | Chat con búsqueda web en tiempo real, citando fuentes | Vane |
| `microNotebook.py` | Cuaderno de investigación con RAG local (TF-IDF casero) | Open Notebook |
| `microResearch.py` | Sistema autónomo de experimentación de IA | autoresearch-master |

### Requisitos comunes

```bash
# 1. Instalar Ollama (https://ollama.ai)
# 2. Pull de un modelo (recomendado para 4GB RAM)
ollama pull qwen2.5-coder:3b
ollama pull llama3.2:3b

# 3. Ejecutar Ollama
ollama serve

# 4. Correr cualquier herramienta
python3 microAgent.py /ruta/proyecto
python3 microSearch.py
python3 microNotebook.py
python3 microResearch.py
```

---

## Guía Rápida de Uso

### microAgent.py — Agente de Coding

```bash
# Apuntar a un proyecto
python3 microAgent.py /ruta/a/tu/proyecto

# Comandos disponibles
/help   # ver ayuda
/map    # ver árbol del proyecto
/model  # ver o cambiar modelo
/reset  # limpiar conversación
/exit   # salir
```

**Ejemplos de uso:**
- "List the files and explain the project"
- "Read main.py and find bugs"
- "Search for TODO across all files"
- "Run pytest and fix failures"

### microSearch.py — Chat con Búsqueda Web

```bash
python3 microSearch.py

# Comandos
/search <query>   # Buscar sin LLM
/history          # Ver historial
/clear            # Limpiar conversación
/model <nombre>   # Cambiar modelo
/exit             # Salir

# Escribe tu pregunta directamente para buscar + responder con IA
# Prefija con '!' para responder sin buscar
```

### microNotebook.py — Cuaderno de Investigación

```bash
python3 microNotebook.py

# Comandos
/new <nombre>        # Crear cuaderno
/open <nombre>       # Abrir cuaderno
/list                # Listar cuadernos
/add <archivo>       # Agregar documento
/docs                # Listar documentos
/search <query>      # Buscar en documentos
/chat <pregunta>     # Chatear con contexto RAG
/summarize [doc]     # Generar resumen
/notes [tema]        # Generar notas
/export              # Exportar notas a markdown
```

### microResearch.py — Investigación Autónoma

```bash
python3 microResearch.py

# El sistema experimenta indefinidamente
# Presiona Ctrl+C para detener
# Resultados en ~/.microresearch_results.tsv
```

---

## Optimización de RAM para 4GB

### Modelos recomendados (caben en 4 GB)

| Modelo | Tamaño | Calidad | Comando |
|--------|--------|---------|---------|
| **qwen2.5-coder:3b** | ~2.0 GB | Muy buena | `ollama pull qwen2.5-coder:3b` |
| **llama3.2:3b** | ~2.0 GB | Buena | `ollama pull llama3.2:3b` |
| **qwen2.5-coder:7b** | ~3.8 GB | Excelente | `ollama pull qwen2.5-coder:7b` |

### Configurar Ollama para poca RAM

```bash
# ~/.bashrc
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_KEEP_ALIVE=5m

# Liberar RAM antes de usar
sync && echo 3 | sudo tee /proc/sys/vm/drop_caches
```

### Cuantización recomendada

| Cuantización | Tamaño 7B | Calidad |
|--------------|-----------|---------|
| q4_K_M | ~4 GB | Mínima pérdida (recomendado) |
| q4_0 | ~3.8 GB | Leve pérdida |
| q3_K_S | ~3 GB | Notable |

---

## Cómo Agregar Contexto a los Ejecutables

Para mejorar los resultados de los modelos pequeños, proveer contexto explícito es fundamental.

### 1. Inyectar Documentación en el Proyecto

Crea archivos de referencia que el agente pueda leer:

```
tu_proyecto/
  docs/
    api_reference.md    # Resumen de APIs usadas
    examples.md         # Ejemplos de código
  src/
    ...
```

**Formato recomendado:**

```markdown
# Mi Librería v2.0 - Referencia

## Instalación
pip install mi-libreria

## Funciones principales

### funcion_a(param1: str, param2: int) -> Result
Descripción breve.

Ejemplo:
    result = funcion_a("test", 42)

## Patrones comunes

### Procesar y guardar
    data = funcion_a("input", 10)
    output = funcion_b(data.items)
    output.to_csv("result.csv")
```

### 2. Usar Prompts Específicos

**Mal:**
> "Fix the bugs in this project"

**Bien:**
> "Read src/parser.py, find the function parse_csv, and fix the IndexError that happens when the CSV has empty rows"

### 3. Dividir Tareas Complejas

En vez de una tarea grande, dividir en pasos:

```
1. "Read auth/login.py and list what functions it has"
2. "Now modify the authenticate() function to return JWT"
3. "Now read auth/middleware.py and update it to verify JWT"
```

### 4. Enseñar en la Conversación

```
you> I'm going to teach you about library X:
     - Import: from libx import Client
     - Initialize: client = Client(api_key="...")
     - Main method: client.process(data, mode="fast")
     
     Now use library X to process all CSV files in data/
```

### 5. Usar /reset Estratégicamente

- `/reset` limpia la memoria del agente
- Usar cuando cambies de tema
- NO usar mientras estás en medio de una tarea compleja

### 6. Proveer Contexto Estructural

Antes de pedir cambios, da contexto:

> "The project uses FastAPI with SQLAlchemy. Models are in models.py, routes in routes/. Add a DELETE endpoint for users."

Esto ahorra iteraciones exploratorias y usa menos contexto total.

### 7. Leer Antes de Escribir

Siempre pedir que lea archivos antes de modificar:

> "Read config.py first, then add the new setting for API_TIMEOUT"

### 8. Pedir Verificación

Forzar al agente a validar su trabajo:

> "Run the tests after making changes"
> "Execute the script and show me the output"

---

## Limitaciones a Tener en Cuenta

- **Ventana de contexto**: modelos pequeños tienen ~4K-8K tokens. No pases documentación de 50 páginas.
- **Conocimiento frozen**: si la librería salió después del entrenamiento, necesita documentación explícita.
- **Alucinaciones**: con librerías poco conocidas, el modelo puede inventar funciones. Verifica siempre.
- **Sin internet**: el agente no puede hacer `pip install`. Ten las dependencias instaladas antes.

---

## Buenas Prácticas Generales

1. **Sé específico** en tus prompts
2. **Pide verificación** después de cambios
3. **Divide tareas grandes** en pasos pequeños
4. **Lee antes de escribir** para evitar sobrescribir código
5. **Usa /reset** entre tareas no relacionadas
6. **Provee contexto estructural** del proyecto

---

*Documentación generada el 2026-03-09*
