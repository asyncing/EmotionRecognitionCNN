import os
import json
import time
from datetime import datetime

LOG_DIR = "logs"
EVENT_FILE = os.path.join(LOG_DIR, "live_events.jsonl")
TEXT_LOG_FILE = os.path.join(LOG_DIR, "latest_session.log")
CONTROL_FILE = os.path.join(LOG_DIR, "train_control.json")


def init_log_session(reset: bool = True):
    os.makedirs(LOG_DIR, exist_ok=True)
    if reset:
        with open(EVENT_FILE, "w", encoding="utf-8") as f:
            f.write("")
        with open(TEXT_LOG_FILE, "w", encoding="utf-8") as f:
            f.write(f"=== Session started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
    set_control_command("RUN")


def set_control_command(command: str, meta: dict | None = None):
    """Atomically writes a control command ('RUN', 'PAUSE', 'CONTINUE', 'SAVE_AND_FINISH', 'ABORT')."""
    os.makedirs(LOG_DIR, exist_ok=True)
    payload = {
        "command": command.upper(),
        "ts": time.time(),
        "meta": meta or {},
    }
    tmp_path = f"{CONTROL_FILE}.{os.getpid()}.tmp"
    for _ in range(8):
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp_path, CONTROL_FILE)
            return
        except OSError:
            time.sleep(0.02)
    try:
        with open(CONTROL_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f)
    except Exception:
        pass


def get_control_command() -> str:
    """Reads the active control command safely across Windows processes."""
    if not os.path.exists(CONTROL_FILE):
        return "RUN"
    for _ in range(5):
        try:
            with open(CONTROL_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return str(data.get("command", "RUN")).upper()
        except Exception:
            time.sleep(0.015)
    return "RUN"


def emit_event(source: str, level: str, message: str, meta: dict | None = None):
    """
    Appends a structured JSON event for live_monitor.py and writes a readable line
    to logs/latest_session.log. Safe across multiple Windows processes.
    """
    os.makedirs(LOG_DIR, exist_ok=True)
    now = datetime.now()
    record = {
        "ts": now.strftime("%H:%M:%S"),
        "epoch_ts": time.time(),
        "source": source.upper(),
        "level": level.upper(),
        "message": message,
        "meta": meta or {},
    }
    try:
        with open(EVENT_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass

    if level.upper() != "TELEMETRY":
        try:
            with open(TEXT_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"[{record['ts']}] [{record['source']}] [{record['level']}] {message}\n")
        except Exception:
            pass