"""
microSearch.py — Chat de IA con búsqueda en internet
Inspirado en Vane. Filosofía: un solo archivo .py, mínimas dependencias.
Backend: Ollama local (HTTP), Búsqueda: DuckDuckGo HTML scraping (sin API key)
"""

import urllib.request
import urllib.parse
import urllib.error
import json
import re
import html
import os
import sys
from html.parser import HTMLParser

# =============================================================================
# Configuración
# =============================================================================
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
HISTORY_FILE = os.path.expanduser("~/.microsearch_history.json")
MAX_HISTORY_MESSAGES = 50

# =============================================================================
# DuckDuckGo Search (HTML scraping sin API key)
# =============================================================================
class DuckDuckGoParser(HTMLParser):
    """Parser simple para extraer resultados de DuckDuckGo HTML."""
    
    def __init__(self):
        super().__init__()
        self.results = []
        self._in_result = False
        self._current_title = ""
        self._current_url = ""
        self._current_snippet = ""
        self._in_title = False
        self._in_snippet = False
        self._in_url = False
    
    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        
        # Resultados en formato moderno de DuckDuckGo
        if tag == 'a' and 'class' in attrs_dict:
            cls = attrs_dict.get('class', '')
            if 'result__a' in cls or 'result__url' in cls:
                self._in_result = True
                self._in_url = True
                self._current_url = attrs_dict.get('href', '')
        
        if tag == 'h2':
            self._in_title = True
            self._current_title = ""
        
        if tag == 'a' and self._in_result:
            href = attrs_dict.get('href', '')
            if href and 'duckduckgo.com' not in href:
                self._current_url = href
    
    def handle_endtag(self, tag):
        if tag == 'h2':
            self._in_title = False
        
        if tag == 'a' and self._in_url:
            self._in_url = False
            if self._current_title and self._current_url:
                # Evitar duplicados
                if not any(r['url'] == self._current_url for r in self.results):
                    self.results.append({
                        'title': self._current_title.strip(),
                        'url': self._current_url,
                        'snippet': self._current_snippet.strip()
                    })
                self._current_title = ""
                self._current_url = ""
                self._current_snippet = ""
                self._in_result = False
    
    def handle_data(self, data):
        if self._in_title:
            self._current_title += data
        elif self._in_result and not self._in_title:
            self._current_snippet += data


def duckduckgo_search(query, num_results=5):
    """
    Realiza búsqueda en DuckDuckGo y extrae resultados.
    Retorna lista de dicts con 'title', 'url', 'snippet'.
    """
    base_url = "https://html.duckduckgo.com/html/"
    params = urllib.parse.urlencode({'q': query})
    url = f"{base_url}?{params}"
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
    }
    
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            html_content = response.read().decode('utf-8', errors='ignore')
    except urllib.error.URLError as e:
        print(f"[!] Error de conexión: {e}")
        return []
    except Exception as e:
        print(f"[!] Error en búsqueda: {e}")
        return []
    
    parser = DuckDuckGoParser()
    try:
        parser.feed(html_content)
    except Exception as e:
        print(f"[!] Error parseando HTML: {e}")
        return []
    
    return parser.results[:num_results]


# =============================================================================
# Cliente LLM (Ollama HTTP API)
# =============================================================================
def llm_chat(messages, model=None, stream=False):
    """
    Envía mensajes a Ollama y retorna respuesta.
    messages: lista de dicts {'role': 'user'|'assistant'|'system', 'content': '...'}
    """
    model = model or DEFAULT_MODEL
    url = f"{OLLAMA_BASE_URL}/api/chat"
    
    payload = {
        "model": model,
        "messages": messages,
        "stream": stream
    }
    
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=data,
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result.get('message', {}).get('content', '')
    except urllib.error.URLError as e:
        return f"[!] Error conectando a Ollama: {e}"
    except Exception as e:
        return f"[!] Error: {e}"


def get_available_models():
    """Obtiene lista de modelos disponibles en Ollama."""
    url = f"{OLLAMA_BASE_URL}/api/tags"
    try:
        req = urllib.request.Request(url, method='GET')
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode('utf-8'))
            return [m['name'] for m in data.get('models', [])]
    except Exception:
        return [DEFAULT_MODEL]


# =============================================================================
# Construcción de Prompts con Contexto Web
# =============================================================================
def build_search_prompt(query, results):
    """Construye prompt con resultados de búsqueda como contexto."""
    if not results:
        return f"Pregunta: {query}\n\n(No se encontraron resultados de búsqueda. Responde con tu conocimiento general.)"
    
    context_parts = []
    for i, r in enumerate(results, 1):
        snippet = r.get('snippet', 'Sin descripción')
        title = r.get('title', 'Sin título')
        url = r.get('url', 'URL desconocida')
        context_parts.append(f"[{i}] {title}\n    Fuente: {url}\n    Info: {snippet}")
    
    context = "\n\n".join(context_parts)
    
    return f"""Basándote en los siguientes resultados de búsqueda, responde la pregunta del usuario.
Incluye citas como [1], [2], etc. referenciando las fuentes. Si la información no es suficiente, dilo.

=== RESULTADOS DE BÚSQUEDA ===
{context}
=== FIN DE RESULTADOS ===

Pregunta: {query}

Responde en español de forma clara y cita las fuentes usadas:"""


def build_direct_prompt(query):
    """Prompt para respuesta directa sin búsqueda."""
    return f"Responde de forma clara y concisa en español:\n\n{query}"


# =============================================================================
# Historial de Conversación
# =============================================================================
def load_history():
    """Carga historial desde archivo JSON."""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_history(history):
    """Guarda historial en archivo JSON."""
    try:
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history[-MAX_HISTORY_MESSAGES:], f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[!] Error guardando historial: {e}")


def format_citations(results):
    """Formatea citas para mostrar al usuario."""
    if not results:
        return ""
    lines = []
    for i, r in enumerate(results, 1):
        title = r.get('title', 'Sin título')[:60]
        url = r.get('url', '')
        lines.append(f"  [{i}] {title} — {url}")
    return "\n".join(lines)


# =============================================================================
# Interfaz de Línea de Comandos
# =============================================================================
def print_help():
    """Imprime ayuda de comandos."""
    print("""
Comandos disponibles:
  /search <query>   — Buscar en web sin preguntar al LLM (solo resultados)
  /history          — Ver historial de conversación
  /clear            — Limpiar conversación actual
  /model [nombre]   — Ver o cambiar modelo de Ollama
  /models           — Listar modelos disponibles
  /help             — Mostrar esta ayuda
  /exit             — Salir

Simplemente escribe tu pregunta para buscar y responder con IA.
Prefija con '!' para responder sin buscar (ej: '!¿Qué es Python?')
""")


def print_banner():
    """Imprime banner de bienvenida."""
    print("""
╔═══════════════════════════════════════════════════════════╗
║              microSearch.py — IA con Búsqueda Web         ║
║         Inspirado en Vane | Filosofía: un solo .py        ║
╚═══════════════════════════════════════════════════════════╝

Escribe tu pregunta o usa /help para ver comandos.
""")


def cmd_search(query):
    """Comando /search: solo muestra resultados sin LLM."""
    print(f"\n🔍 Buscando: {query}...\n")
    results = duckduckgo_search(query, num_results=7)
    
    if not results:
        print("  No se encontraron resultados.")
        return
    
    for i, r in enumerate(results, 1):
        title = r.get('title', 'Sin título')
        url = r.get('url', '')
        snippet = r.get('snippet', '')[:150]
        print(f"  [{i}] {title}")
        print(f"      {url}")
        if snippet:
            print(f"      {snippet}...")
        print()


def cmd_history(history):
    """Comando /history: muestra historial."""
    if not history:
        print("  Historial vacío.")
        return
    
    print("\n=== Historial ===")
    for i, msg in enumerate(history[-10:], 1):
        role = "👤" if msg['role'] == 'user' else "🤖"
        content = msg['content'][:100] + "..." if len(msg['content']) > 100 else msg['content']
        print(f"  {i}. {role} {content}")
    print()


def cmd_model(model_name=None):
    """Comando /model: ver o cambiar modelo."""
    global DEFAULT_MODEL
    
    if model_name:
        # Verificar si el modelo existe
        available = get_available_models()
        if model_name in available or model_name:  # Permitir cualquier nombre
            DEFAULT_MODEL = model_name
            print(f"  ✅ Modelo cambiado a: {model_name}")
        else:
            print(f"  ⚠️ Modelo '{model_name}' no encontrado. Usando {DEFAULT_MODEL}")
    else:
        print(f"  Modelo actual: {DEFAULT_MODEL}")


def cmd_models():
    """Comando /models: lista modelos disponibles."""
    print("\n📦 Modelos disponibles en Ollama:")
    available = get_available_models()
    for m in available:
        marker = "✓" if m == DEFAULT_MODEL else " "
        print(f"  [{marker}] {m}")
    print()


def cmd_clear(history):
    """Comando /clear: limpia historial."""
    history.clear()
    save_history(history)
    print("  ✅ Conversación limpiada.")


def process_query(user_input, conversation_history, do_search=True):
    """Procesa pregunta del usuario, opcionalmente con búsqueda web."""
    results = []
    
    if do_search:
        print(f"\n🔍 Buscando: {user_input}...")
        results = duckduckgo_search(user_input, num_results=5)
        
        if results:
            print(f"  ✅ {len(results)} resultados encontrados.")
        else:
            print("  ⚠️ No se encontraron resultados.")
    
    # Construir prompt
    if do_search and results:
        prompt = build_search_prompt(user_input, results)
    else:
        prompt = build_direct_prompt(user_input)
    
    # Preparar mensajes para LLM
    messages = conversation_history[-10:] + [{'role': 'user', 'content': prompt}]
    
    print("\n🤖 Pensando...")
    response = llm_chat(messages)
    
    # Mostrar respuesta
    print(f"\n{response}\n")
    
    # Mostrar fuentes si las hay
    if results:
        print("📚 Fuentes:")
        print(format_citations(results))
        print()
    
    # Actualizar historial
    conversation_history.append({'role': 'user', 'content': user_input})
    conversation_history.append({'role': 'assistant', 'content': response})
    save_history(conversation_history)
    
    return results


def main():
    """Loop principal interactivo."""
    print_banner()
    
    # Cargar historial
    history = load_history()
    conversation = []
    
    # Verificar conexión con Ollama
    try:
        models = get_available_models()
        if models:
            print(f"✅ Conectado a Ollama | Modelo: {DEFAULT_MODEL}")
        else:
            print(f"⚠️ Ollama responde pero no hay modelos. Asegúrate de tener uno instalado (ej: ollama pull {DEFAULT_MODEL})")
    except Exception as e:
        print(f"⚠️ No se pudo conectar a Ollama en {OLLAMA_BASE_URL}")
        print(f"   Error: {e}")
        print(f"   Configura OLLAMA_BASE_URL si es necesario.")
        print()
    
    while True:
        try:
            user_input = input("\n👤 Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 ¡Hasta luego!")
            break
        
        if not user_input:
            continue
        
        # Procesar comandos
        if user_input.startswith('/'):
            parts = user_input[1:].split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else None
            
            if cmd == 'exit' or cmd == 'quit':
                print("\n👋 ¡Hasta luego!")
                break
            elif cmd == 'help':
                print_help()
            elif cmd == 'search':
                if arg:
                    cmd_search(arg)
                else:
                    print("  Uso: /search <query>")
            elif cmd == 'history':
                cmd_history(history)
            elif cmd == 'clear':
                cmd_clear(conversation)
            elif cmd == 'model':
                cmd_model(arg)
            elif cmd == 'models':
                cmd_models()
            else:
                print(f"  ❌ Comando desconocido: /{cmd}. Usa /help")
            continue
        
        # Detectar modo directo (prefijo !)
        if user_input.startswith('!'):
            user_input = user_input[1:].strip()
            process_query(user_input, conversation, do_search=False)
        else:
            process_query(user_input, conversation, do_search=True)


if __name__ == "__main__":
    main()
