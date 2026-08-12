"""Launch the Vite development frontend as a detached Windows process."""
from pathlib import Path
import os
import subprocess
import time

root = Path(__file__).resolve().parent
frontend = root / "frontend"
logs = root / "logs"
logs.mkdir(exist_ok=True)
node = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "nodejs" / "node.exe"
vite = frontend / "node_modules" / "vite" / "bin" / "vite.js"

if not node.exists() or not vite.exists():
    raise SystemExit("Node.js or the frontend dependencies are missing. Run npm.cmd install in frontend first.")

PORT = 5173

# --- Kill any process already holding the port ---
pid_file = logs / "frontend.pid"
try:
    old_pid = int(pid_file.read_text(encoding="utf-8").strip())
    subprocess.run(["taskkill", "/F", "/PID", str(old_pid)], capture_output=True)
except Exception:
    pass

# Also kill by port as a fallback
result = subprocess.run(
    ["netstat", "-ano"], capture_output=True, text=True
)
for line in result.stdout.splitlines():
    if f":{PORT}" in line and "LISTENING" in line:
        parts = line.strip().split()
        pid = parts[-1]
        subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True)
        time.sleep(0.5)

stdout = open(logs / "frontend.log", "a", encoding="utf-8")
flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | 0x01000000
try:
    process = subprocess.Popen(
        [str(node), str(vite), "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=frontend, stdout=stdout, stderr=subprocess.STDOUT,
        creationflags=flags, close_fds=True,
    )
except OSError:
    process = subprocess.Popen(
        [str(node), str(vite), "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=frontend, stdout=stdout, stderr=subprocess.STDOUT,
        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP, close_fds=True,
    )

pid_file.write_text(str(process.pid), encoding="utf-8")
print(f"Frontend started with PID {process.pid}. Logs: {logs / 'frontend.log'}")
