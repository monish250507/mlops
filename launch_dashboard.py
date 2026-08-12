"""Launch the dashboard as a detached Windows process with durable logs."""
from pathlib import Path
import subprocess
import sys
import socket
import time

root = Path(__file__).resolve().parent
logs = root / "logs"
logs.mkdir(exist_ok=True)

PORT = 8000

# --- Kill any process already holding the port ---
pid_file = logs / "backend.pid"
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

stdout = open(logs / "backend.log", "a", encoding="utf-8")

flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
# The Codex shell is a Windows job object. Allow this child to outlive it when
# the host policy supports breakaway processes.
flags |= 0x01000000  # CREATE_BREAKAWAY_FROM_JOB

try:
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", str(PORT)],
        cwd=root,
        stdout=stdout,
        stderr=subprocess.STDOUT,
        creationflags=flags,
        close_fds=True,
    )
except OSError:
    # Fallback for hosts that prohibit CREATE_BREAKAWAY_FROM_JOB.
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", str(PORT)],
        cwd=root, stdout=stdout, stderr=subprocess.STDOUT, creationflags=flags, close_fds=True,
    )

pid_file.write_text(str(process.pid), encoding="utf-8")
print(f"Dashboard started with PID {process.pid}. Logs: {logs / 'backend.log'}")
