"""
microNotebook.py — Cuaderno de investigación con IA
Inspirado en Open Notebook. Filosofía: un solo archivo .py, mínimas dependencias.
Backend: Ollama local (HTTP), Indexación: TF-IDF casero (sin numpy/sklearn)
"""

import urllib.request
import urllib.error
import json
import re
import math
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional

# =============================================================================
# Configuración
# =============================================================================
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
NOTEBOOKS_DIR = Path(os.path.expanduser("~/.micronotebook"))
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 500  # palabras por chunk
CHUNK_OVERLAP = 50  # palabras de solapamiento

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
# TF-IDF Casero (sin dependencias externas)
# =============================================================================
def tokenize(text):
    """Tokeniza texto en palabras (minúsculas, solo alfanuméricas)."""
    text = text.lower()
    words = re.findall(r'\b[a-záéíóúñü]+\b', text)
    return words


def build_tfidf_index(chunks):
    """
    Construye índice TF-IDF para una lista de chunks.
    Retorna: (idf, chunk_tfidf)
    - idf: dict {term: idf_score}
    - chunk_tfidf: lista de Counter {term: tfidf_score} por chunk
    """
    num_docs = len(chunks)
    
    # Calcular frecuencia de términos por documento
    doc_freq = Counter()  # cuántos docs contiene cada término
    doc_tf = []  # TF por documento
    
    for chunk in chunks:
        tokens = tokenize(chunk.get('text', ''))
        tf = Counter(tokens)
        doc_tf.append(tf)
        doc_freq.update(tf.keys())
    
    # Calcular IDF: log(N / df)
    idf = {}
    for term, df in doc_freq.items():
        idf[term] = math.log(num_docs / df) if df > 0 else 0
    
    # Calcular TF-IDF por documento
    chunk_tfidf = []
    for tf in doc_tf:
        tfidf = Counter()
        for term, freq in tf.items():
            tfidf[term] = freq * idf.get(term, 0)
        chunk_tfidf.append(tfidf)
    
    return idf, chunk_tfidf


def cosine_similarity(vec1, vec2):
    """Calcula similitud coseno entre dos vectores sparse (Counter)."""
    # Intersección de términos
    common_terms = set(vec1.keys()) & set(vec2.keys())
    
    if not common_terms:
        return 0.0
    
    # Producto punto
    dot_product = sum(vec1[t] * vec2[t] for t in common_terms)
    
    # Magnitudes
    mag1 = math.sqrt(sum(v ** 2 for v in vec1.values()))
    mag2 = math.sqrt(sum(v ** 2 for v in vec2.values()))
    
    if mag1 == 0 or mag2 == 0:
        return 0.0
    
    return dot_product / (mag1 * mag2)


def search_chunks(query, chunks, chunk_tfidf, top_k=5):
    """
    Busca chunks relevantes para una query usando TF-IDF + cosine similarity.
    Retorna lista de (chunk, score) ordenada por score descendente.
    """
    query_tokens = tokenize(query)
    query_tf = Counter(query_tokens)
    
    # Convertir query a TF-IDF usando IDF del índice
    query_tfidf = Counter()
    for term, freq in query_tf.items():
        if term in chunk_tfidf[0] if chunk_tfidf else {}:
            # Necesitamos el IDF global - lo reconstruimos
            pass
    
    # Simplificación: usar solo TF de la query y comparar con TF-IDF de chunks
    scores = []
    for i, chunk in enumerate(chunks):
        if i < len(chunk_tfidf):
            score = cosine_similarity(query_tf, chunk_tfidf[i])
            scores.append((chunk, score))
    
    # Ordenar por score descendente
    scores.sort(key=lambda x: x[1], reverse=True)
    
    return scores[:top_k]


# =============================================================================
# Lectura de Archivos (TXT, MD, PDF básico)
# =============================================================================
def read_text_file(path):
    """Lee archivo de texto plano."""
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()


def read_pdf_basic(path):
    """
    Lectura básica de PDF extrayendo texto de streams.
    Sin dependencias externas - funciona solo para PDFs simples.
    """
    text = ""
    try:
        with open(path, 'rb') as f:
            content = f.read().decode('latin-1', errors='ignore')
        
        # Extraer streams de texto (método básico)
        # Buscar patrones de texto entre paréntesis seguidos de 'Tj' o 'TJ'
        text_matches = re.findall(r'\(([^)]*)\)\s*Tj', content)
        text = ' '.join(text_matches)
        
        # También intentar extraer de streams FlateDecode
        if len(text) < 100:
            # Buscar streams comprimidos
            stream_matches = re.findall(r'stream\s*(.*?)\s*endstream', content, re.DOTALL)
            for stream in stream_matches:
                try:
                    # Intentar descomprimir (básico)
                    decoded = re.sub(r'[^\x20-\x7E]', ' ', stream)
                    text += ' ' + decoded
                except Exception:
                    pass
        
        # Limpieza básica
        text = re.sub(r'\s+', ' ', text).strip()
        
    except Exception as e:
        text = f"[Error leyendo PDF: {e}]"
    
    return text


def ingest_file(file_path):
    """
    Ingesta un archivo y lo divide en chunks.
    Retorna lista de dicts: {'text': str, 'source': str, 'chunk_id': int}
    """
    path = Path(file_path)
    
    if not path.exists():
        raise FileNotFoundError(f"Archivo no encontrado: {file_path}")
    
    # Leer contenido según extensión
    ext = path.suffix.lower()
    if ext in ['.txt', '.md', '.markdown', '.py', '.js', '.html']:
        content = read_text_file(path)
    elif ext == '.pdf':
        content = read_pdf_basic(path)
        if len(content) < 50:
            print(f"  ⚠️ PDF puede requerir PyMuPDF para mejor extracción.")
    else:
        # Intentar como texto plano
        content = read_text_file(path)
    
    if not content.strip():
        return []
    
    # Dividir en chunks por palabras
    words = content.split()
    chunks = []
    
    start = 0
    chunk_id = 0
    while start < len(words):
        end = min(start + CHUNK_SIZE, len(words))
        chunk_text = ' '.join(words[start:end])
        
        chunks.append({
            'text': chunk_text,
            'source': str(path),
            'chunk_id': chunk_id,
            'word_count': len(chunk_text.split())
        })
        
        chunk_id += 1
        start = end - CHUNK_OVERLAP  # Solapamiento
    
    return chunks


# =============================================================================
# Estructuras de Datos
# =============================================================================
@dataclass
class Document:
    name: str
    path: str
    chunks: List[Dict] = field(default_factory=list)
    ingested_at: str = ""
    
    def to_dict(self):
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data):
        return cls(**data)


@dataclass
class Note:
    title: str
    content: str
    created_at: str = ""
    tags: List[str] = field(default_factory=list)
    
    def to_dict(self):
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data):
        return cls(**data)


class Notebook:
    """Gestiona un cuaderno de investigación."""
    
    def __init__(self, name):
        self.name = name
        self.path = NOTEBOOKS_DIR / name
        self.data_file = self.path / "notebook.json"
        self.documents: List[Document] = []
        self.notes: List[Note] = []
        self.chunks: List[Dict] = []
        self.tfidf_index = None
        self.chunk_tfidf = None
        self.model = DEFAULT_MODEL
        
        self._load()
    
    def _load(self):
        """Carga cuaderno desde disco."""
        if self.data_file.exists():
            try:
                with open(self.data_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                self.documents = [Document.from_dict(d) for d in data.get('documents', [])]
                self.notes = [Note.from_dict(n) for n in data.get('notes', [])]
                self.model = data.get('model', DEFAULT_MODEL)
                
                # Reconstruir chunks
                self.chunks = []
                for doc in self.documents:
                    self.chunks.extend(doc.chunks)
                
                # Reconstruir índice TF-IDF
                if self.chunks:
                    self.tfidf_index, self.chunk_tfidf = build_tfidf_index(self.chunks)
                    
            except Exception as e:
                print(f"  ⚠️ Error cargando cuaderno: {e}")
    
    def _save(self):
        """Guarda cuaderno en disco."""
        self.path.mkdir(parents=True, exist_ok=True)
        
        data = {
            'documents': [d.to_dict() for d in self.documents],
            'notes': [n.to_dict() for n in self.notes],
            'model': self.model
        }
        
        with open(self.data_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def add_document(self, file_path):
        """Agrega un documento al cuaderno."""
        path = Path(file_path).resolve()
        
        if not path.exists():
            raise FileNotFoundError(f"Archivo no encontrado: {file_path}")
        
        # Verificar si ya existe
        for doc in self.documents:
            if Path(doc.path).resolve() == path:
                print(f"  ⚠️ Documento ya existe: {doc.name}")
                return
        
        # Ingestar archivo
        chunks = ingest_file(file_path)
        
        if not chunks:
            print(f"  ⚠️ Archivo vacío o no legible: {file_path}")
            return
        
        doc = Document(
            name=path.name,
            path=str(path),
            chunks=chunks,
            ingested_at=str(path.stat().st_mtime)
        )
        
        self.documents.append(doc)
        self.chunks.extend(chunks)
        
        # Reconstruir índice
        self.tfidf_index, self.chunk_tfidf = build_tfidf_index(self.chunks)
        
        self._save()
        print(f"  ✅ Documento agregado: {doc.name} ({len(chunks)} chunks)")
    
    def search(self, query, top_k=5):
        """Busca chunks relevantes para una query."""
        if not self.chunks or not self.chunk_tfidf:
            return []
        
        results = search_chunks(query, self.chunks, self.chunk_tfidf, top_k)
        return [(r[0], r[1]) for r in results if r[1] > 0]
    
    def generate_summary(self, doc_name=None):
        """Genera resumen de un documento usando LLM."""
        if not self.documents:
            return "No hay documentos en el cuaderno."
        
        # Encontrar documento
        doc = None
        if doc_name:
            for d in self.documents:
                if doc_name.lower() in d.name.lower():
                    doc = d
                    break
        else:
            doc = self.documents[-1]  # Último documento
        
        if not doc:
            return f"Documento no encontrado: {doc_name}"
        
        # Unir primeros chunks para el resumen (limitar tokens)
        max_chunks = min(5, len(doc.chunks))
        text = ' '.join(c['text'] for c in doc.chunks[:max_chunks])
        
        prompt = f"""Resume el siguiente documento en español. Incluye puntos clave y conclusiones:

=== DOCUMENTO: {doc.name} ===
{text[:3000]}...
=== FIN ===

Resumen:"""
        
        messages = [{'role': 'user', 'content': prompt}]
        summary = llm_chat(messages, model=self.model)
        
        # Guardar como nota
        note = Note(
            title=f"Resumen: {doc.name}",
            content=summary,
            created_at=str(os.path.getmtime(self.data_file)) if self.data_file.exists() else "",
            tags=['resumen', doc.name]
        )
        self.notes.append(note)
        self._save()
        
        return summary
    
    def generate_notes(self, topic=None):
        """Genera notas temáticas basadas en el contenido del cuaderno."""
        if not self.chunks:
            return "No hay contenido en el cuaderno."
        
        # Unir muestra de chunks
        sample_chunks = self.chunks[:10]
        text = ' '.join(c['text'] for c in sample_chunks)
        
        if topic:
            prompt = f"""Basándote en el siguiente contenido del cuaderno, genera notas organizadas sobre el tema: {topic}

=== CONTENIDO ===
{text[:4000]}...
=== FIN ===

Genera notas estructuradas en español:"""
        else:
            prompt = f"""Basándote en el siguiente contenido, genera notas organizadas con los conceptos clave:

=== CONTENIDO ===
{text[:4000]}...
=== FIN ===

Genera notas estructuradas en español:"""
        
        messages = [{'role': 'user', 'content': prompt}]
        notes_content = llm_chat(messages, model=self.model)
        
        note = Note(
            title=f"Notas: {topic or 'General'}",
            content=notes_content,
            created_at="",
            tags=['notas', topic or 'general']
        )
        self.notes.append(note)
        self._save()
        
        return notes_content
    
    def export_notes(self, output_path=None):
        """Exporta notas a archivo Markdown."""
        if not self.notes:
            return "No hay notas para exportar."
        
        if not output_path:
            output_path = self.path / f"notes_{self.name}.md"
        else:
            output_path = Path(output_path)
        
        lines = [f"# Notas del Cuaderno: {self.name}", ""]
        
        for note in self.notes:
            lines.append(f"## {note.title}")
            lines.append("")
            lines.append(note.content)
            lines.append("")
            if note.tags:
                lines.append(f"*Tags: {', '.join(note.tags)}*")
            lines.append("")
            lines.append("---")
            lines.append("")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        
        return str(output_path)


# =============================================================================
# Estado Global
# =============================================================================
current_notebook: Optional[Notebook] = None


def list_notebooks():
    """Lista cuadernos disponibles."""
    if not NOTEBOOKS_DIR.exists():
        return []
    
    notebooks = []
    for item in NOTEBOOKS_DIR.iterdir():
        if item.is_dir() and (item / "notebook.json").exists():
            notebooks.append(item.name)
    
    return sorted(notebooks)


def create_notebook(name):
    """Crea un nuevo cuaderno."""
    path = NOTEBOOKS_DIR / name
    if path.exists():
        raise ValueError(f"El cuaderno '{name}' ya existe.")
    
    path.mkdir(parents=True, exist_ok=True)
    
    # Crear archivo vacío
    data = {'documents': [], 'notes': [], 'model': DEFAULT_MODEL}
    with open(path / "notebook.json", 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    return Notebook(name)


def open_notebook(name):
    """Abre un cuaderno existente."""
    return Notebook(name)


# =============================================================================
# Interfaz de Línea de Comandos
# =============================================================================
def print_help():
    """Imprime ayuda de comandos."""
    print("""
Comandos disponibles:
  /new <nombre>        — Crear nuevo cuaderno
  /open <nombre>       — Abrir cuaderno existente
  /list                — Listar cuadernos disponibles
  /add <archivo>       — Agregar documento al cuaderno actual
  /docs                — Listar documentos del cuaderno
  /search <query>      — Buscar en documentos del cuaderno
  /chat <pregunta>     — Chatear con IA usando contexto del cuaderno (RAG)
  /summarize [doc]     — Generar resumen de un documento
  /notes [tema]        — Generar notas temáticas
  /view-notes          — Ver notas generadas
  /export [archivo]    — Exportar notas a Markdown
  /model [nombre]      — Ver o cambiar modelo de Ollama
  /models              — Listar modelos disponibles
  /help                — Mostrar esta ayuda
  /exit                — Salir
""")


def print_banner():
    """Imprime banner de bienvenida."""
    print("""
╔═══════════════════════════════════════════════════════════════╗
║     microNotebook.py — Cuaderno de Investigación con IA       ║
║        Inspirado en Open Notebook | Filosofía: un solo .py    ║
╚═══════════════════════════════════════════════════════════════╝

Escribe /help para ver comandos disponibles.
""")


def cmd_new(name):
    """Comando /new: crear cuaderno."""
    global current_notebook
    
    if not name:
        print("  ⚠️ Uso: /new <nombre>")
        return
    
    try:
        current_notebook = create_notebook(name)
        print(f"  ✅ Cuaderno creado: {name}")
    except ValueError as e:
        print(f"  ⚠️ {e}")


def cmd_open(name):
    """Comando /open: abrir cuaderno."""
    global current_notebook
    
    if not name:
        print("  ⚠️ Uso: /open <nombre>")
        return
    
    try:
        current_notebook = open_notebook(name)
        print(f"  ✅ Cuaderno abierto: {name}")
        print(f"     Documentos: {len(current_notebook.documents)}")
        print(f"     Notas: {len(current_notebook.notes)}")
    except Exception as e:
        print(f"  ⚠️ Error: {e}")


def cmd_list():
    """Comando /list: listar cuadernos."""
    notebooks = list_notebooks()
    
    if not notebooks:
        print("  No hay cuadernos creados.")
        return
    
    print("\n📚 Cuadernos disponibles:")
    for nb in notebooks:
        marker = "✓" if current_notebook and current_notebook.name == nb else " "
        print(f"  [{marker}] {nb}")
    print()


def cmd_add(file_path):
    """Comando /add: agregar documento."""
    global current_notebook
    
    if not current_notebook:
        print("  ⚠️ Abre un cuaderno primero (/open <nombre>)")
        return
    
    if not file_path:
        print("  ⚠️ Uso: /add <archivo>")
        return
    
    try:
        current_notebook.add_document(file_path)
    except FileNotFoundError as e:
        print(f"  ⚠️ {e}")
    except Exception as e:
        print(f"  ⚠️ Error: {e}")


def cmd_docs():
    """Comando /docs: listar documentos."""
    if not current_notebook:
        print("  ⚠️ Abre un cuaderno primero.")
        return
    
    if not current_notebook.documents:
        print("  No hay documentos en este cuaderno.")
        return
    
    print(f"\n📄 Documentos en '{current_notebook.name}':")
    for i, doc in enumerate(current_notebook.documents, 1):
        chunks = len(doc.chunks)
        print(f"  {i}. {doc.name} ({chunks} chunks)")
    print()


def cmd_search(query):
    """Comando /search: buscar en documentos."""
    if not current_notebook:
        print("  ⚠️ Abre un cuaderno primero.")
        return
    
    if not query:
        print("  ⚠️ Uso: /search <query>")
        return
    
    if not current_notebook.chunks:
        print("  No hay contenido indexado.")
        return
    
    results = current_notebook.search(query, top_k=5)
    
    if not results:
        print("  No se encontraron resultados relevantes.")
        return
    
    print(f"\n🔍 Resultados para: {query}")
    for chunk, score in results:
        source = Path(chunk['source']).name
        text = chunk['text'][:200].replace('\n', ' ')
        print(f"\n  [{score:.3f}] {source} (chunk {chunk['chunk_id']})")
        print(f"      {text}...")
    print()


def cmd_chat(question):
    """Comando /chat: chatear con contexto RAG."""
    if not current_notebook:
        print("  ⚠️ Abre un cuaderno primero.")
        return
    
    if not question:
        print("  ⚠️ Uso: /chat <pregunta>")
        return
    
    # Buscar chunks relevantes
    context_chunks = []
    if current_notebook.chunks:
        results = current_notebook.search(question, top_k=5)
        context_chunks = [r[0]['text'] for r in results if r[1] > 0]
    
    # Construir prompt
    if context_chunks:
        context = "\n\n".join(context_chunks)
        prompt = f"""Basándote en el siguiente contexto de los documentos del cuaderno, responde la pregunta.
Si la información no está en el contexto, dilo claramente.

=== CONTEXTO DE DOCUMENTOS ===
{context}
=== FIN DEL CONTEXTO ===

Pregunta: {question}

Responde en español:"""
    else:
        prompt = f"Responde en español: {question}"
    
    messages = [{'role': 'user', 'content': prompt}]
    print("\n🤖 Pensando...")
    response = llm_chat(messages, model=current_notebook.model)
    
    print(f"\n{response}\n")


def cmd_summarize(doc_name=None):
    """Comando /summarize: generar resumen."""
    if not current_notebook:
        print("  ⚠️ Abre un cuaderno primero.")
        return
    
    print("\n🤖 Generando resumen...")
    summary = current_notebook.generate_summary(doc_name)
    print(f"\n{summary}\n")


def cmd_notes(topic=None):
    """Comando /notes: generar notas."""
    if not current_notebook:
        print("  ⚠️ Abre un cuaderno primero.")
        return
    
    print("\n🤖 Generando notas...")
    notes = current_notebook.generate_notes(topic)
    print(f"\n{notes}\n")


def cmd_view_notes():
    """Comando /view-notes: ver notas."""
    if not current_notebook:
        print("  ⚠️ Abre un cuaderno primero.")
        return
    
    if not current_notebook.notes:
        print("  No hay notas generadas.")
        return
    
    print(f"\n📝 Notas en '{current_notebook.name}':")
    for i, note in enumerate(current_notebook.notes, 1):
        print(f"\n  {i}. {note.title}")
        content = note.content[:200].replace('\n', ' ')
        print(f"      {content}...")
    print()


def cmd_export(output_path=None):
    """Comando /export: exportar notas."""
    if not current_notebook:
        print("  ⚠️ Abre un cuaderno primero.")
        return
    
    result = current_notebook.export_notes(output_path)
    if result.startswith("/"):
        print(f"  ✅ Notas exportadas a: {result}")
    else:
        print(f"  {result}")


def cmd_model(model_name=None):
    """Comando /model: ver o cambiar modelo."""
    global current_notebook, DEFAULT_MODEL
    
    if not current_notebook:
        print("  ⚠️ Abre un cuaderno primero.")
        return
    
    if model_name:
        current_notebook.model = model_name
        DEFAULT_MODEL = model_name
        print(f"  ✅ Modelo cambiado a: {model_name}")
        current_notebook._save()
    else:
        print(f"  Modelo actual: {current_notebook.model}")


def cmd_models():
    """Comando /models: listar modelos."""
    print("\n📦 Modelos disponibles en Ollama:")
    available = get_available_models()
    for m in available:
        marker = "✓" if m == DEFAULT_MODEL else " "
        print(f"  [{marker}] {m}")
    print()


def main():
    """Loop principal interactivo."""
    print_banner()
    
    # Verificar conexión con Ollama
    try:
        models = get_available_models()
        if models:
            print(f"✅ Conectado a Ollama | Modelo: {DEFAULT_MODEL}")
        else:
            print(f"⚠️ Ollama responde pero no hay modelos. (ej: ollama pull {DEFAULT_MODEL})")
    except Exception as e:
        print(f"⚠️ No se pudo conectar a Ollama en {OLLAMA_BASE_URL}")
        print(f"   Error: {e}")
        print()
    
    while True:
        try:
            user_input = input("\n📘 Notebook> ").strip()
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
            elif cmd == 'new':
                cmd_new(arg)
            elif cmd == 'open':
                cmd_open(arg)
            elif cmd == 'list':
                cmd_list()
            elif cmd == 'add':
                cmd_add(arg)
            elif cmd == 'docs':
                cmd_docs()
            elif cmd == 'search':
                cmd_search(arg)
            elif cmd == 'chat':
                cmd_chat(arg)
            elif cmd == 'summarize':
                cmd_summarize(arg)
            elif cmd == 'notes':
                cmd_notes(arg)
            elif cmd == 'view-notes':
                cmd_view_notes()
            elif cmd == 'export':
                cmd_export(arg)
            elif cmd == 'model':
                cmd_model(arg)
            elif cmd == 'models':
                cmd_models()
            else:
                print(f"  ❌ Comando desconocido: /{cmd}. Usa /help")
            continue
        
        # Input directo: asumir que es chat si hay cuaderno abierto
        if current_notebook:
            cmd_chat(user_input)
        else:
            print("  ⚠️ Abre un cuaderno primero (/open <nombre>) o crea uno (/new <nombre>)")


if __name__ == "__main__":
    main()
