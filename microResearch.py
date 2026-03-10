"""
microResearch.py — Sistema autónomo de investigación de IA
Inspirado en autoresearch-master. Filosofía: un solo archivo .py, mínimas dependencias.

Un agente autónomo que:
1. Propone experimentos (modifica hiperparámetros/arquitectura)
2. Entrena modelos pequeños con presupuesto de tiempo fijo
3. Registra resultados y decide si continuar o revertir
4. Itera indefinidamente buscando mejorar la pérdida

Backend: Ollama local para generación de ideas + entrenamiento local puro Python
"""

import os
import sys
import time
import math
import random
import json
import urllib.request
import urllib.error
import copy
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple

random.seed(42)

# =============================================================================
# Configuración Global
# =============================================================================
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
RESULTS_FILE = os.path.expanduser("~/.microresearch_results.tsv")
CACHE_DIR = os.path.expanduser("~/.cache/microresearch")

# Constantes de entrenamiento (fijas, como en autoresearch)
TIME_BUDGET = 60        # segundos por experimento (1 minuto para demo)
SEQ_LEN = 64            # longitud de secuencia
VOCAB_SIZE = 65         # caracteres ASCII imprimibles + BOS
DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt"

os.makedirs(CACHE_DIR, exist_ok=True)

# =============================================================================
# Cliente LLM (Ollama) para generación de ideas
# =============================================================================
def llm_chat(messages, model=None):
    """Envía mensajes a Ollama y retorna respuesta."""
    model = model or DEFAULT_MODEL
    url = f"{OLLAMA_BASE_URL}/api/chat"
    
    payload = {
        "model": model,
        "messages": messages,
        "stream": False
    }
    
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=data,
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result.get('message', {}).get('content', '')
    except Exception as e:
        return f"[!] Error Ollama: {e}"


def generate_experiment_idea(history: List[Dict]) -> str:
    """Usa LLM para generar una idea de experimento basada en resultados previos."""
    # Construir resumen del historial
    if not history:
        return "baseline"
    
    summary_lines = []
    for exp in history[-5:]:  # Últimos 5 experimentos
        status = exp.get('status', 'unknown')
        desc = exp.get('description', '')
        loss = exp.get('val_loss', 0)
        summary_lines.append(f"- {desc}: loss={loss:.4f}, status={status}")
    
    summary = "\n".join(summary_lines)
    
    prompt = f"""Eres un investigador de ML autónomo. Propon un cambio pequeño al modelo para mejorar la pérdida.

Historial reciente:
{summary}

Responde SOLO con una descripción corta (max 10 palabras) del cambio a probar.
Ejemplos: "aumentar capas a 2", "cambiar LR a 0.05", "usar embedding de 32"
Idea:"""
    
    messages = [{'role': 'user', 'content': prompt}]
    idea = llm_chat(messages)
    
    # Limpiar respuesta
    idea = idea.strip().strip('"').strip("'")
    if len(idea) > 80:
        idea = idea[:77] + "..."
    
    return idea if idea else "cambio aleatorio"


# =============================================================================
# Descarga y Preparación de Datos
# =============================================================================
def download_data():
    """Descarga dataset de nombres."""
    data_path = os.path.join(CACHE_DIR, "names.txt")
    
    if os.path.exists(data_path):
        return data_path
    
    print("  📥 Descargando datos...")
    try:
        urllib.request.urlretrieve(DATA_URL, data_path)
        return data_path
    except Exception as e:
        print(f"  ⚠️ Error descargando datos: {e}")
        # Generar datos sintéticos si falla
        return generate_synthetic_data()


def generate_synthetic_data():
    """Genera datos sintéticos si no hay conexión."""
    data_path = os.path.join(CACHE_DIR, "names.txt")
    
    # Nombres comunes en inglés
    names = [
        "emma", "olivia", "ava", "isabella", "sophia", "charlotte", "mia", "amelia",
        "harper", "evelyn", "abigail", "emily", "elizabeth", "mila", "ella", "avery",
        "sofia", "camila", "aria", "scarlett", "victoria", "madison", "luna", "grace",
        "james", "john", "robert", "michael", "william", "david", "richard", "joseph",
        "thomas", "charles", "christopher", "daniel", "matthew", "anthony", "donald",
    ]
    
    with open(data_path, 'w') as f:
        for _ in range(100):  # Repetir para tener más datos
            for name in names:
                f.write(name + '\n')
    
    return data_path


def load_dataset(path):
    """Carga dataset y crea splits train/val."""
    with open(path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    random.shuffle(lines)
    split_idx = int(len(lines) * 0.9)
    
    return {
        'train': lines[:split_idx],
        'val': lines[split_idx:],
        'chars': sorted(set(''.join(lines)))
    }


# =============================================================================
# Tokenizer
# =============================================================================
class SimpleTokenizer:
    """Tokenizer a nivel de carácter."""
    
    def __init__(self, chars):
        self.chars = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.bos_id = len(chars)  # Token BOS al final
        self.vocab_size = len(chars) + 1
    
    def encode(self, text, add_bos=True):
        ids = [self.stoi.get(ch, 0) for ch in text]
        if add_bos:
            ids.insert(0, self.bos_id)
        return ids
    
    def decode(self, ids):
        return ''.join(self.itos.get(i, '?') for i in ids if i != self.bos_id)


# =============================================================================
# MicroModel: Transformer ultraligero en puro Python
# =============================================================================
@dataclass
class ModelConfig:
    n_layer: int = 2
    n_embd: int = 32
    n_head: int = 4
    block_size: int = 64
    
    def to_dict(self):
        return asdict(self)


class Value:
    """Scalar con autograd para backprop."""
    __slots__ = ('data', 'grad', '_children', '_local_grads', 'label')
    
    def __init__(self, data, children=(), local_grads=(), label=''):
        self.data = data
        self.grad = 0.0
        self._children = children
        self._local_grads = local_grads
        self.label = label
    
    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"
    
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), (1.0, 1.0))
        return out
    
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), (other.data, self.data))
        return out
    
    def __pow__(self, other):
        if isinstance(other, Value):
            raise NotImplementedError("Power con Value no soportado")
        out = Value(self.data ** other, (self,), (other * self.data ** (other - 1),))
        return out
    
    def __neg__(self):
        return self * -1
    
    def __sub__(self, other):
        return self + (-other)
    
    def __radd__(self, other):
        return self + other
    
    def __rmul__(self, other):
        return self * other
    
    def __truediv__(self, other):
        return self * (other ** -1)
    
    def relu(self):
        out = Value(max(0, self.data), (self,), (float(self.data > 0),))
        return out
    
    def sigmoid(self):
        x = self.data
        sig = 1.0 / (1.0 + math.exp(-max(-500, min(500, x))))
        out = Value(sig, (self,), (sig * (1 - sig),))
        return out
    
    def tanh(self):
        x = self.data
        tanh_val = math.tanh(max(-500, min(500, x)))
        out = Value(tanh_val, (self,), (1 - tanh_val ** 2,))
        return out
    
    def exp(self):
        x = min(500, self.data)
        e = math.exp(x)
        out = Value(e, (self,), (e,))
        return out
    
    def log(self):
        x = max(1e-10, self.data)
        out = Value(math.log(x), (self,), (1.0 / x,))
        return out
    
    def backward(self):
        topo = []
        visited = set()
        
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        
        build_topo(self)
        self.grad = 1.0
        
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad


def init_matrix(rows, cols, std=0.1):
    """Inicializa matriz de Values."""
    return [[Value(random.gauss(0, std)) for _ in range(cols)] for _ in range(rows)]


def matmul(x, w):
    """Multiplicación matriz-vector."""
    return [sum(wi * xi for wi, xi in zip(row, x)) for row in w]


def softmax(logits):
    """Softmax estable."""
    max_val = max(v.data for v in logits)
    exps = [(v - max_val).exp() for v in logits]
    total = sum(e.data for e in exps)
    return [e / total for e in exps]


class MicroTransformer:
    """Transformer minimalista."""
    
    def __init__(self, config: ModelConfig, vocab_size: int):
        self.config = config
        self.vocab_size = vocab_size
        self.n_embd = config.n_embd
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        
        # Embeddings
        self.wte = init_matrix(vocab_size, config.n_embd)  # token embedding
        self.wpe = init_matrix(config.block_size, config.n_embd)  # position embedding
        
        # Transformer layers
        self.layers = []
        for _ in range(config.n_layer):
            layer = {
                'attn_q': init_matrix(config.n_embd, config.n_embd),
                'attn_k': init_matrix(config.n_embd, config.n_embd),
                'attn_v': init_matrix(config.n_embd, config.n_embd),
                'attn_o': init_matrix(config.n_embd, config.n_embd),
                'mlp_fc1': init_matrix(4 * config.n_embd, config.n_embd),
                'mlp_fc2': init_matrix(config.n_embd, 4 * config.n_embd),
            }
            self.layers.append(layer)
        
        # Output
        self.lm_head = init_matrix(vocab_size, config.n_embd)
        
        # Recolectar todos los parámetros
        self.params = self._collect_params()
    
    def _collect_params(self):
        """Recolecta todos los parámetros en una lista plana."""
        params = []
        for row in self.wte:
            params.extend(row)
        for row in self.wpe:
            params.extend(row)
        for layer in self.layers:
            for key in layer:
                for row in layer[key]:
                    params.extend(row)
        for row in self.lm_head:
            params.extend(row)
        return params
    
    def forward(self, token_ids):
        """Forward pass para una secuencia."""
        n = len(token_ids)
        assert n <= self.config.block_size
        
        # Token + position embeddings
        x = []
        for pos, tok_id in enumerate(token_ids):
            tok_emb = self.wte[tok_id]
            pos_emb = self.wpe[pos]
            x.append([t + p for t, p in zip(tok_emb, pos_emb)])
        
        # Transformer layers
        for layer in self.layers:
            x = self._attention_block(x, layer)
            x = self._mlp_block(x, layer)
        
        # Output logits
        logits = []
        for h in x:
            out = matmul(h, self.lm_head)
            logits.append(out)
        
        return logits
    
    def _attention_block(self, x, layer):
        """Bloque de atención multi-head."""
        B = len(x)
        C = len(x[0]) if x else 0
        
        # Q, K, V
        q = [matmul(h, layer['attn_q']) for h in x]
        k = [matmul(h, layer['attn_k']) for h in x]
        v = [matmul(h, layer['attn_v']) for h in x]
        
        # Attention por head
        out = []
        for t in range(B):
            attn_out = [Value(0.0) for _ in range(C)]
            
            for h in range(self.n_head):
                hs = h * self.head_dim
                q_h = q[t][hs:hs + self.head_dim]
                
                # Calcular scores de atención
                scores = []
                for s in range(t + 1):  # Causal: solo pasado
                    k_s = k[s][hs:hs + self.head_dim]
                    score = sum(q_h[j] * k_s[j] for j in range(self.head_dim))
                    score = score / (self.head_dim ** 0.5)
                    scores.append(score)
                
                # Softmax
                weights = softmax(scores)
                
                # Weighted sum de values
                head_out = [Value(0.0) for _ in range(self.head_dim)]
                for s in range(len(weights)):
                    v_s = v[s][hs:hs + self.head_dim]
                    for j in range(self.head_dim):
                        head_out[j] = head_out[j] + weights[s] * v_s[j]
                
                for j in range(self.head_dim):
                    attn_out[hs + j] = attn_out[hs + j] + head_out[j]
            
            # Proyección de salida
            out_t = matmul(attn_out, layer['attn_o'])
            
            # Residual connection
            out.append([x[t][j] + out_t[j] for j in range(C)])
        
        return out
    
    def _mlp_block(self, x, layer):
        """Bloque MLP con ReLU."""
        B = len(x)
        C = len(x[0]) if x else 0
        
        out = []
        for h in x:
            # FC1 + ReLU
            hidden = matmul(h, layer['mlp_fc1'])
            hidden = [v.relu() for v in hidden]
            
            # FC2
            out_h = matmul(hidden, layer['mlp_fc2'])
            
            # Residual
            out.append([h[j] + out_h[j] for j in range(C)])
        
        return out
    
    def get_config_dict(self):
        return self.config.to_dict()


# =============================================================================
# Entrenamiento
# =============================================================================
@dataclass
class TrainResult:
    val_loss: float
    train_loss: float
    training_seconds: float
    total_seconds: float
    num_params: int
    config: Dict
    status: str  # 'success', 'crash', 'timeout'
    description: str
    timestamp: str = ""
    
    def to_tsv_row(self) -> str:
        return f"{self.timestamp}\t{self.val_loss:.6f}\t{self.train_loss:.6f}\t{self.training_seconds:.1f}\t{self.num_params}\t{self.status}\t{self.description}"


def train_model(config: ModelConfig, tokenizer: SimpleTokenizer, train_data: List[str], 
                val_data: List[str], time_budget: float) -> TrainResult:
    """Entrena modelo con presupuesto de tiempo fijo."""
    
    start_time = time.time()
    status = 'success'
    description = config.to_dict().get('description', 'experiment')
    
    try:
        # Crear modelo
        model = MicroTransformer(config, tokenizer.vocab_size)
        
        # Optimador: Adam simplificado
        lr = 0.01
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m = [0.0 for _ in model.params]
        v = [0.0 for _ in model.params]
        
        # Preparar datos
        train_encoded = [tokenizer.encode(s) for s in train_data]
        val_encoded = [tokenizer.encode(s) for s in val_data]
        
        # Loop de entrenamiento
        step = 0
        t0 = time.time()
        train_losses = []
        
        while True:
            elapsed = time.time() - t0
            if elapsed > time_budget:
                break
            
            # Tomar batch
            doc = train_encoded[step % len(train_encoded)]
            tokens = doc[:config.block_size]
            n = len(tokens) - 1
            
            if n < 1:
                step += 1
                continue
            
            # Forward + backward
            losses = []
            for pos in range(n):
                token_ids = tokens[:pos + 1]
                target_id = tokens[pos + 1]
                
                logits = model.forward(token_ids)
                probs = softmax(logits[-1])
                
                # Cross-entropy loss
                loss = -probs[target_id].log()
                losses.append(loss)
            
            avg_loss = sum(l.data for l in losses) / len(losses)
            train_losses.append(avg_loss)
            
            # Backward
            avg_loss.backward()
            
            # Adam update
            lr_decay = lr * (1 - step / 1000)
            for i, p in enumerate(model.params):
                m[i] = beta1 * m[i] + (1 - beta1) * p.grad
                v[i] = beta2 * v[i] + (1 - beta2) * p.grad ** 2
                
                m_hat = m[i] / (1 - beta1 ** (step + 1))
                v_hat = v[i] / (1 - beta2 ** (step + 1))
                
                p.data -= lr_decay * m_hat / (math.sqrt(v_hat) + eps)
                p.grad = 0.0
            
            step += 1
            
            # Logging
            if step % 50 == 0:
                avg_train = sum(train_losses[-50:]) / min(50, len(train_losses))
                print(f"  Step {step:4d} | loss: {avg_train:.4f} | elapsed: {elapsed:.1f}s", end='\r')
        
        # Evaluación en validación
        val_losses = []
        for doc in val_encoded[:20]:  # Subset de validación
            tokens = doc[:config.block_size]
            n = len(tokens) - 1
            if n < 1:
                continue
            
            doc_losses = []
            for pos in range(n):
                token_ids = tokens[:pos + 1]
                target_id = tokens[pos + 1]
                
                logits = model.forward(token_ids)
                probs = softmax(logits[-1])
                loss = -probs[target_id].log()
                doc_losses.append(loss.data)
            
            if doc_losses:
                val_losses.append(sum(doc_losses) / len(doc_losses))
        
        val_loss = sum(val_losses) / len(val_losses) if val_losses else float('inf')
        train_loss = sum(train_losses[-10:]) / len(train_losses[-10:]) if train_losses else float('inf')
        
    except Exception as e:
        status = 'crash'
        val_loss = float('inf')
        train_loss = float('inf')
        description = f"{description} (CRASH: {str(e)[:50]})"
    
    training_seconds = time.time() - t0
    total_seconds = time.time() - start_time
    
    result = TrainResult(
        val_loss=val_loss if val_loss != float('inf') else 9.999,
        train_loss=train_loss if train_loss != float('inf') else 9.999,
        training_seconds=training_seconds,
        total_seconds=total_seconds,
        num_params=len(model.params) if status == 'success' else 0,
        config=config.to_dict(),
        status=status,
        description=description,
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    
    return result


# =============================================================================
# Gestión de Resultados
# =============================================================================
def init_results_file():
    """Inicializa archivo de resultados TSV."""
    if not os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, 'w') as f:
            f.write("timestamp\tval_loss\ttrain_loss\ttraining_seconds\tparams\tstatus\tdescription\n")


def append_result(result: TrainResult):
    """Agrega resultado al archivo TSV."""
    with open(RESULTS_FILE, 'a') as f:
        f.write(result.to_tsv_row() + '\n')


def load_results_history() -> List[Dict]:
    """Carga historial de resultados."""
    if not os.path.exists(RESULTS_FILE):
        return []
    
    results = []
    with open(RESULTS_FILE, 'r') as f:
        lines = f.readlines()[1:]  # Saltar header
        for line in lines:
            parts = line.strip().split('\t')
            if len(parts) >= 7:
                results.append({
                    'timestamp': parts[0],
                    'val_loss': float(parts[1]),
                    'train_loss': float(parts[2]),
                    'training_seconds': float(parts[3]),
                    'params': int(parts[4]),
                    'status': parts[5],
                    'description': parts[6]
                })
    
    return results


# =============================================================================
# Modificación de Configuración (Experimentación)
# =============================================================================
def modify_config(base_config: ModelConfig, idea: str) -> ModelConfig:
    """Modifica configuración basada en idea."""
    new_config = copy.deepcopy(base_config)
    
    # Parsear idea y aplicar cambios
    idea_lower = idea.lower()
    
    if 'capa' in idea_lower or 'layer' in idea_lower:
        nums = [int(s) for s in idea.split() if s.isdigit()]
        if nums:
            new_config.n_layer = max(1, min(4, nums[0]))
    
    if 'embedding' in idea_lower or 'embd' in idea_lower:
        nums = [int(s) for s in idea.split() if s.isdigit()]
        if nums:
            new_config.n_embd = max(16, min(128, nums[0]))
    
    if 'head' in idea_lower:
        nums = [int(s) for s in idea.split() if s.isdigit()]
        if nums:
            new_config.n_head = max(1, min(8, nums[0]))
    
    if 'bloque' in idea_lower or 'block' in idea_lower or 'seq' in idea_lower:
        nums = [int(s) for s in idea.split() if s.isdigit()]
        if nums:
            new_config.block_size = max(32, min(128, nums[0]))
    
    # Si no se reconoció nada, hacer cambio aleatorio pequeño
    if new_config.to_dict() == base_config.to_dict():
        choice = random.choice(['layer', 'embd', 'head'])
        if choice == 'layer':
            new_config.n_layer = base_config.n_layer + random.choice([-1, 1])
            new_config.n_layer = max(1, min(4, new_config.n_layer))
        elif choice == 'embd':
            new_config.n_embd = base_config.n_embd + random.choice([-8, 8])
            new_config.n_embd = max(16, min(128, new_config.n_embd))
        else:
            new_config.n_head = base_config.n_head + random.choice([-1, 1])
            new_config.n_head = max(1, min(8, new_config.n_head))
    
    # Asegurar que n_embd sea divisible por n_head
    if new_config.n_embd % new_config.n_head != 0:
        new_config.n_embd = (new_config.n_embd // new_config.n_head) * new_config.n_head
    
    new_config.description = idea
    
    return new_config


# =============================================================================
# Loop Principal de Investigación
# =============================================================================
def print_banner():
    print("""
╔═══════════════════════════════════════════════════════════════════╗
║     microResearch.py — Sistema Autónomo de Investigación de IA    ║
║        Inspirado en autoresearch-master | Filosofía: un solo .py  ║
╚═══════════════════════════════════════════════════════════════════╝

El agente experimentará indefinidamente buscando mejorar la pérdida.
Presiona Ctrl+C para detener.
""")


def print_experiment_header(exp_num: int, idea: str):
    print(f"\n{'='*60}")
    print(f"🔬 Experimento #{exp_num}")
    print(f"💡 Idea: {idea}")
    print(f"{'='*60}")


def print_result(result: TrainResult):
    status_icon = "✅" if result.status == 'success' else "❌"
    print(f"\n{status_icon} Resultado:")
    print(f"   val_loss:  {result.val_loss:.6f}")
    print(f"   train_loss: {result.train_loss:.6f}")
    print(f"   params:    {result.num_params:,}")
    print(f"   tiempo:    {result.training_seconds:.1f}s")
    print(f"   estado:    {result.status}")


def main():
    """Loop principal de investigación autónoma."""
    print_banner()
    
    # Inicializar
    init_results_file()
    history = load_results_history()
    
    # Preparar datos
    data_path = download_data()
    data = load_dataset(data_path)
    tokenizer = SimpleTokenizer(data['chars'])
    
    print(f"📊 Dataset: {len(data['train'])} train, {len(data['val'])} val")
    print(f"📝 Vocab: {tokenizer.vocab_size} tokens")
    
    # Verificar Ollama
    ollama_available = False
    try:
        url = f"{OLLAMA_BASE_URL}/api/tags"
        req = urllib.request.Request(url, method='GET')
        with urllib.request.urlopen(req, timeout=5) as response:
            ollama_available = True
            print(f"🤖 Ollama disponible: {DEFAULT_MODEL}")
    except Exception:
        print(f"⚠️ Ollama no disponible. Usando cambios aleatorios.")
    
    # Configuración base
    base_config = ModelConfig(
        n_layer=2,
        n_embd=32,
        n_head=4,
        block_size=SEQ_LEN
    )
    
    best_val_loss = float('inf')
    best_config = base_config
    exp_num = len(history) + 1
    
    print(f"\n🚀 Iniciando loop de experimentación...")
    print(f"   Presupuesto por experimento: {TIME_BUDGET}s")
    print(f"   Experimentos previos: {len(history)}")
    if history:
        print(f"   Mejor val_loss: {min(h['val_loss'] for h in history if h['status'] == 'success'):.6f}")
    
    try:
        while True:
            # Generar idea
            if ollama_available:
                idea = generate_experiment_idea(history)
            else:
                idea = f"cambio aleatorio #{exp_num}"
            
            print_experiment_header(exp_num, idea)
            
            # Modificar configuración
            config = modify_config(best_config, idea)
            config.description = idea
            
            print(f"   Config: layers={config.n_layer}, embd={config.n_embd}, heads={config.n_head}")
            
            # Entrenar
            result = train_model(
                config=config,
                tokenizer=tokenizer,
                train_data=data['train'],
                val_data=data['val'],
                time_budget=TIME_BUDGET
            )
            
            # Registrar resultado
            append_result(result)
            history.append({
                'val_loss': result.val_loss,
                'status': result.status,
                'description': result.description
            })
            
            print_result(result)
            
            # Decidir si mantener configuración
            if result.status == 'success' and result.val_loss < best_val_loss:
                print(f"   🎉 ¡Mejora! {best_val_loss:.6f} → {result.val_loss:.6f}")
                best_val_loss = result.val_loss
                best_config = config
            else:
                print(f"   ↩️  Revertir a mejor configuración")
            
            exp_num += 1
            
            # Pequeña pausa entre experimentos
            time.sleep(1)
    
    except KeyboardInterrupt:
        print(f"\n\n👋 Detenido por usuario después de {exp_num - 1} experimentos")
        print(f"🏆 Mejor val_loss: {best_val_loss:.6f}")
        print(f"📊 Resultados guardados en: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
