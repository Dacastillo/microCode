"""
MicroAgent — AI coding agent in a single file, zero external dependencies.
Inspired by Karpathy's microGPT: everything in one file, nothing else needed.
Uses Ollama as local LLM backend via raw HTTP.
"""

import os
import sys
import json
import re
import subprocess
import pathlib
import urllib.request
import urllib.error

# ============================================================================
# 1. CONFIG
# ============================================================================

CFG = {
    "model": os.environ.get("MICROAGENT_MODEL", "qwen2.5-coder:7b"),
    "url": os.environ.get("MICROAGENT_URL", "http://localhost:11434"),
    "max_iter": int(os.environ.get("MICROAGENT_MAX_ITER", "15")),
}
ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()

SYSTEM_PROMPT = f"""\
You are MicroAgent, a coding assistant that works inside the project directory.
Project root: {ROOT}

## Process
1. Read relevant files before modifying them.
2. Explain briefly what you will do before using tools.
3. After each tool, interpret the result.
4. When done, summarize the changes.

## Rules
- Never access files outside the project root.
- Prefer small, incremental changes.
- If a command could be destructive, warn the user first.
- Use tools when you need to interact with the filesystem or run commands.
"""

# ============================================================================
# 2. LLM CLIENT — raw HTTP to Ollama /api/chat
# ============================================================================

def llm_chat(messages, tools=None):
    """Send a chat request to Ollama and return the parsed response."""
    body = {
        "model": CFG["model"],
        "messages": messages,
        "stream": False,
    }
    if tools:
        body["tools"] = tools

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{CFG['url']}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        return {"error": f"Cannot reach Ollama at {CFG['url']}: {e}"}
    except Exception as e:
        return {"error": f"LLM request failed: {e}"}

# ============================================================================
# 3. SECURITY
# ============================================================================

def safe_path(path_str):
    """Resolve path and ensure it stays within ROOT."""
    resolved = (ROOT / path_str).resolve()
    if not str(resolved).startswith(str(ROOT)):
        raise ValueError(f"Access denied — outside project root: {path_str}")
    return resolved

COMMAND_BLACKLIST = re.compile(
    r"rm\s+-rf\s+/|mkfs|dd\s+if=|:(){ :|fork bomb|shutdown|reboot|halt|poweroff",
    re.IGNORECASE,
)

def check_command(cmd):
    if COMMAND_BLACKLIST.search(cmd):
        raise ValueError(f"Blocked dangerous command: {cmd}")

# ============================================================================
# 4. TOOLS — JSON schemas (Ollama/OpenAI format) + implementations
# ============================================================================

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file (UTF-8). Returns the text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file"}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file. Creates parent dirs if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path"},
                    "content": {"type": "string", "description": "Full file content"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and folders in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default: '.')"}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the project root. Returns stdout, stderr, and exit code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 30)"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_in_files",
            "description": "Search for a regex pattern across project files. Returns matching lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search"},
                    "path": {"type": "string", "description": "Subdirectory to search (default: '.')"},
                    "file_glob": {"type": "string", "description": "Glob filter (default: '**/*')"},
                },
                "required": ["pattern"],
            },
        },
    },
]

# --- Tool implementations ---

def tool_read_file(path, **_):
    p = safe_path(path)
    if not p.is_file():
        return f"Error: '{path}' is not a file or does not exist."
    text = p.read_text(encoding="utf-8", errors="replace")
    if len(text) > 20000:
        text = text[:20000] + f"\n... [truncated, total {len(text)} chars]"
    return text

def tool_write_file(path, content, **_):
    p = safe_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Written: {path} ({len(content)} chars)"

def tool_list_directory(path=".", **_):
    p = safe_path(path)
    if not p.is_dir():
        return f"Error: '{path}' is not a directory."
    items = sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name))
    lines = []
    for item in items[:200]:
        tag = "[D]" if item.is_dir() else "[F]"
        lines.append(f"{tag} {item.name}")
    return "\n".join(lines) or "(empty directory)"

def tool_run_command(command, timeout=30, **_):
    check_command(command)
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True,
            text=True, timeout=int(timeout), cwd=ROOT,
        )
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {timeout}s"
    out = result.stdout[-4000:] if result.stdout else ""
    err = result.stderr[-2000:] if result.stderr else ""
    return f"STDOUT:\n{out}\nSTDERR:\n{err}\nEXIT: {result.returncode}"

def tool_search_in_files(pattern, path=".", file_glob="**/*", **_):
    search_root = safe_path(path)
    results = []
    try:
        regex = re.compile(pattern)
    except re.error as e:
        return f"Invalid regex: {e}"
    for fpath in search_root.glob(file_glob):
        if fpath.is_file():
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
                for i, line in enumerate(text.splitlines(), 1):
                    if regex.search(line):
                        rel = fpath.relative_to(ROOT)
                        results.append(f"{rel}:{i}: {line.strip()}")
                        if len(results) >= 100:
                            results.append("... (truncated at 100 matches)")
                            return "\n".join(results)
            except Exception:
                pass
    return "\n".join(results) or "No matches found."

TOOL_MAP = {
    "read_file": tool_read_file,
    "write_file": tool_write_file,
    "list_directory": tool_list_directory,
    "run_command": tool_run_command,
    "search_in_files": tool_search_in_files,
}

def execute_tool(name, arguments):
    fn = TOOL_MAP.get(name)
    if not fn:
        return f"Error: unknown tool '{name}'"
    try:
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        return fn(**arguments)
    except Exception as e:
        return f"Error in {name}: {e}"

# ============================================================================
# 5. PROJECT MAP — quick structural overview
# ============================================================================

IGNORE_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "dist", "build", ".tox", ".mypy_cache"}

def build_project_map(root=ROOT, max_depth=3):
    from pathlib import Path
    lines = []
    def walk(path, depth=0):
        if depth > max_depth:
            return
        try:
            path = Path(path) if not isinstance(path, Path) else path
            entries = sorted(path.iterdir(), key=lambda x: (x.is_file(), x.name))
        except PermissionError:
            return
        for item in entries:
            if item.name in IGNORE_DIRS or item.name.startswith("."):
                continue
            prefix = "  " * depth
            if item.is_dir():
                lines.append(f"{prefix}[D] {item.name}/")
                walk(item, depth + 1)
            else:
                size = item.stat().st_size
                lines.append(f"{prefix}[F] {item.name} ({size} B)")
    walk(root)
    return "\n".join(lines) or "(empty project)"

# ============================================================================
# 6. AGENT LOOP — ReAct loop with tool calling
# ============================================================================

def agent_loop(messages):
    """Run the agent loop: send to LLM, execute tool calls, repeat."""
    for iteration in range(CFG["max_iter"]):
        resp = llm_chat(messages, tools=TOOLS_SCHEMA)

        if "error" in resp:
            print(f"\n[error] {resp['error']}")
            return

        msg = resp.get("message", {})
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
        tool_calls = msg.get("tool_calls", None)

        # Append the assistant message to history
        messages.append(msg)

        # If there are tool calls, execute them and continue the loop
        if tool_calls:
            for tc in tool_calls:
                fn = tc.get("function", {})
                name = fn.get("name", "")
                args = fn.get("arguments", {})
                print(f"  [{name}] ", end="")
                # Show a short summary of args
                if name == "read_file":
                    print(args.get("path", ""))
                elif name == "write_file":
                    print(args.get("path", ""))
                elif name == "list_directory":
                    print(args.get("path", "."))
                elif name == "run_command":
                    print(args.get("command", ""))
                elif name == "search_in_files":
                    print(args.get("pattern", ""))
                else:
                    print(json.dumps(args)[:80])

                result = execute_tool(name, args)
                # Add tool result as a tool message
                messages.append({
                    "role": "tool",
                    "content": result,
                })
            continue  # Send results back to LLM

        # No tool calls — this is the final text response
        if content:
            print(f"\n{content}")
        return

    print("\n[warning] Reached max iterations, stopping agent loop.")

# ============================================================================
# 7. CLI — pure input()/print()
# ============================================================================

HELP_TEXT = """\
MicroAgent — AI coding agent (zero dependencies, single file)
Commands:
  /help   Show this help
  /map    Show project file tree
  /reset  Clear conversation history
  /model  Show or change model (e.g. /model llama3.1:8b)
  /exit   Quit
"""

def main():
    print(f"MicroAgent [{CFG['model']}]")
    print(f"Project: {ROOT}")
    print("Type /help for commands, /exit to quit.\n")

    # Verify Ollama is reachable
    try:
        urllib.request.urlopen(f"{CFG['url']}/api/tags", timeout=5)
    except Exception:
        print(f"[error] Cannot connect to Ollama at {CFG['url']}")
        print("Make sure Ollama is running: ollama serve")
        sys.exit(1)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        try:
            user_input = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        # --- CLI commands ---
        if user_input == "/exit":
            print("Bye!")
            break
        elif user_input == "/help":
            print(HELP_TEXT)
            continue
        elif user_input == "/map":
            print(build_project_map())
            continue
        elif user_input == "/reset":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("(conversation reset)")
            continue
        elif user_input.startswith("/model"):
            parts = user_input.split(maxsplit=1)
            if len(parts) > 1:
                CFG["model"] = parts[1]
                print(f"Model changed to: {CFG['model']}")
            else:
                print(f"Current model: {CFG['model']}")
            continue

        # --- Normal message: send to agent ---
        messages.append({"role": "user", "content": user_input})
        print("thinking...", end="", flush=True)
        print("\r          \r", end="")  # clear "thinking..."
        agent_loop(messages)

if __name__ == "__main__":
    main()
