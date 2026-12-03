import os
import sys
import json
import time
import shutil
import ctypes
import subprocess
from collections import deque
from datetime import datetime

from logger_utils import LOG_DIR, EVENT_FILE, init_log_session

# Optional modern UI & telemetry packages (with graceful fallbacks)
try:
    from rich.console import Console
    from rich.live import Live
    from rich.layout import Layout
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich import box
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

try:
    import psutil
    psutil.cpu_percent(interval=None)
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
    HAS_NVML = True
except Exception:
    _NVML_HANDLE = None
    HAS_NVML = False


if os.name == "nt":
    try:
        ctypes.windll.kernel32.SetConsoleTitleW("EmotionRecognitionCNN // Live Telemetry & Logs")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Hardware Telemetry Collectors (CPU, RAM, GPU, VRAM)
# ---------------------------------------------------------------------------
def get_cpu_ram_stats():
    if HAS_PSUTIL:
        cpu_pct = psutil.cpu_percent(interval=None)
        cores = psutil.cpu_count(logical=True) or 1
        mem = psutil.virtual_memory()
        ram_used_gb = mem.used / (1024 ** 3)
        ram_total_gb = mem.total / (1024 ** 3)
        ram_pct = mem.percent
        return cpu_pct, cores, ram_used_gb, ram_total_gb, ram_pct

    # Windows ctypes fallback if psutil is not installed
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        total_gb = stat.ullTotalPhys / (1024 ** 3)
        used_gb = (stat.ullTotalPhys - stat.ullAvailPhys) / (1024 ** 3)
        return 0.0, os.cpu_count() or 1, used_gb, total_gb, float(stat.dwMemoryLoad)

    return 0.0, os.cpu_count() or 1, 0.0, 0.0, 0.0


def get_gpu_vram_stats():
    if HAS_NVML and _NVML_HANDLE is not None:
        try:
            name = pynvml.nvmlDeviceGetName(_NVML_HANDLE)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            util = pynvml.nvmlDeviceGetUtilizationRates(_NVML_HANDLE)
            mem = pynvml.nvmlDeviceGetMemoryInfo(_NVML_HANDLE)
            temp = pynvml.nvmlDeviceGetTemperature(_NVML_HANDLE, pynvml.NVML_TEMPERATURE_GPU)
            try:
                power_w = pynvml.nvmlDeviceGetPowerUsage(_NVML_HANDLE) / 1000.0
            except Exception:
                power_w = 0.0

            vram_used_gb = mem.used / (1024 ** 3)
            vram_total_gb = mem.total / (1024 ** 3)
            vram_pct = (mem.used / max(1, mem.total)) * 100.0
            return name, float(util.gpu), vram_used_gb, vram_total_gb, vram_pct, int(temp), power_w
        except Exception:
            pass

    # Fallback to nvidia-smi CLI (included with all NVIDIA Windows drivers)
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1.5,
        ).strip()
        if out:
            first_line = out.splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            name = parts[0]
            gpu_pct = float(parts[1])
            vram_used_gb = float(parts[2]) / 1024.0
            vram_total_gb = float(parts[3]) / 1024.0
            vram_pct = (vram_used_gb / max(0.01, vram_total_gb)) * 100.0
            temp = int(float(parts[4]))
            power_w = float(parts[5]) if parts[5] not in ("N/A", "[N/A]") else 0.0
            return name, gpu_pct, vram_used_gb, vram_total_gb, vram_pct, temp, power_w
    except Exception:
        pass

    return "No NVIDIA GPU", 0.0, 0.0, 0.0, 0.0, 0, 0.0


# ---------------------------------------------------------------------------
# UI Helpers
# ---------------------------------------------------------------------------
def make_bar(pct: float, width: int = 20, color: str = "cyan") -> str:
    pct = max(0.0, min(100.0, pct))
    filled = int(round((pct / 100.0) * width))
    empty = width - filled
    return f"[{color}]{'█' * filled}[/][bright_black]{'░' * empty}[/]"


def format_eta(seconds: float) -> str:
    if seconds <= 0 or seconds > 86400:
        return "--:--"
    mins, secs = divmod(int(seconds), 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m"
    return f"{mins:02d}m {secs:02d}s"


LEVEL_STYLES = {
    "INFO": "cyan",
    "DATA": "blue",
    "MODEL": "magenta",
    "PHASE": "bold bright_cyan",
    "BATCH": "bright_black",
    "EPOCH": "bold green",
    "CKPT": "bold yellow",
    "EVAL": "bright_blue",
    "WARN": "yellow",
    "ERROR": "bold red",
}


class MonitorState:
    def __init__(self):
        self.start_time = time.time()
        self.status = "IDLE // Waiting for queue"
        self.active_model = "None"
        self.active_phase = "-"
        self.epoch_str = "-"
        self.batch_cur = 0
        self.batch_total = 0
        self.speed_ips = 0.0
        self.eta_sec = 0.0
        self.loss = None
        self.acc = None
        self.best_val_acc = None
        self.logs = deque(maxlen=300)

    def ingest(self, event: dict):
        level = event.get("level", "INFO").upper()
        source = event.get("source", "SYS").upper()
        msg = event.get("message", "")
        ts = event.get("ts", datetime.now().strftime("%H:%M:%S"))
        meta = event.get("meta") or {}

        if "status" in meta:
            self.status = meta["status"]
        if "model" in meta:
            self.active_model = meta["model"]
        if "phase" in meta:
            self.active_phase = meta["phase"]
        if "epoch" in meta and "total_epochs" in meta:
            self.epoch_str = f"{meta['epoch']}/{meta['total_epochs']}"
        if "batch" in meta and "total_batches" in meta:
            self.batch_cur = int(meta["batch"])
            self.batch_total = int(meta["total_batches"])
        if "speed_ips" in meta:
            self.speed_ips = float(meta["speed_ips"])
        if "eta_sec" in meta:
            self.eta_sec = float(meta["eta_sec"])
        if "loss" in meta:
            self.loss = float(meta["loss"])
        if "acc" in meta:
            self.acc = float(meta["acc"])
        if "best_val_acc" in meta and meta["best_val_acc"] is not None:
            self.best_val_acc = float(meta["best_val_acc"])

        if level != "TELEMETRY":
            self.logs.append((ts, source, level, msg))


def build_rich_dashboard(state: MonitorState) -> Layout:
    term_size = shutil.get_terminal_size((124, 38))
    term_h = term_size.lines

    cpu_pct, cores, ram_used, ram_total, ram_pct = get_cpu_ram_stats()
    gpu_name, gpu_pct, vram_used, vram_total, vram_pct, gpu_temp, gpu_power = get_gpu_vram_stats()
    short_gpu = gpu_name.replace("NVIDIA GeForce ", "")

    # 1. Header
    uptime = format_eta(time.time() - state.start_time)
    header_grid = Table.grid(expand=True)
    header_grid.add_column(justify="left", ratio=2)
    header_grid.add_column(justify="center", ratio=2)
    header_grid.add_column(justify="right", ratio=1)
    header_grid.add_row(
        "[bold white]EMOTION CNN // LIVE TELEMETRY & EXECUTION LOGS[/]",
        f"[bold cyan]{state.status}[/]",
        f"[dim]Uptime:[/] [bold white]{uptime}[/]",
    )
    header_panel = Panel(header_grid, box=box.ROUNDED, border_style="bright_blue", padding=(0, 1))

    # 2. Hardware Telemetry Cards (CPU, RAM, GPU, VRAM)
    hw_grid = Table.grid(expand=True, padding=(0, 1))
    hw_grid.add_column(ratio=1)
    hw_grid.add_column(ratio=1)
    hw_grid.add_column(ratio=1)
    hw_grid.add_column(ratio=1)

    cpu_color = "red" if cpu_pct > 90 else ("yellow" if cpu_pct > 75 else "cyan")
    ram_color = "red" if ram_pct > 90 else ("yellow" if ram_pct > 80 else "magenta")
    gpu_color = "red" if gpu_pct > 95 else "green"
    vram_color = "red" if vram_pct > 92 else ("yellow" if vram_pct > 80 else "yellow")

    cpu_card = Panel(
        f"[bold {cpu_color}]{cpu_pct:5.1f}%[/]  [dim]({cores} threads)[/]\n{make_bar(cpu_pct, 18, cpu_color)}",
        title="[bold cyan]CPU[/]",
        box=box.ROUNDED,
        border_style="cyan",
        padding=(0, 1),
    )
    ram_card = Panel(
        f"[bold {ram_color}]{ram_used:4.1f}[/] / {ram_total:4.1f} GB [dim]({ram_pct:.0f}%)[/]\n{make_bar(ram_pct, 18, ram_color)}",
        title="[bold magenta]SYSTEM RAM[/]",
        box=box.ROUNDED,
        border_style="magenta",
        padding=(0, 1),
    )
    gpu_card = Panel(
        f"[bold {gpu_color}]{gpu_pct:5.1f}%[/]  [dim]{gpu_temp}°C | {gpu_power:.0f}W[/]\n{make_bar(gpu_pct, 18, gpu_color)}",
        title=f"[bold green]GPU ({short_gpu})[/]",
        box=box.ROUNDED,
        border_style="green",
        padding=(0, 1),
    )
    vram_card = Panel(
        f"[bold {vram_color}]{vram_used:4.2f}[/] / {vram_total:4.2f} GB [dim]({vram_pct:.0f}%)[/]\n{make_bar(vram_pct, 18, vram_color)}",
        title="[bold yellow]GPU VRAM[/]",
        box=box.ROUNDED,
        border_style="yellow",
        padding=(0, 1),
    )
    hw_grid.add_row(cpu_card, ram_card, gpu_card, vram_card)

    # 3. Active Job / Batch Progress Panel
    batch_pct = (state.batch_cur / state.batch_total * 100.0) if state.batch_total > 0 else 0.0
    loss_str = f"{state.loss:.4f}" if state.loss is not None else "--"
    acc_str = f"{state.acc * 100:.2f}%" if state.acc is not None else "--"
    best_str = f"{state.best_val_acc * 100:.2f}%" if state.best_val_acc is not None else "--"

    prog_grid = Table.grid(expand=True)
    prog_grid.add_column(justify="left", ratio=3)
    prog_grid.add_column(justify="right", ratio=2)
    prog_grid.add_row(
        f"[dim]Model:[/] [bold white]{state.active_model}[/]   "
        f"[dim]Phase:[/] [bold cyan]{state.active_phase}[/]   "
        f"[dim]Epoch:[/] [bold white]{state.epoch_str}[/]",
        f"[dim]Loss:[/] [bold white]{loss_str}[/]  "
        f"[dim]Acc:[/] [bold green]{acc_str}[/]  "
        f"[dim]Best Val:[/] [bold yellow]{best_str}[/]",
    )
    prog_grid.add_row(
        f"{make_bar(batch_pct, 34, 'bright_green')}  "
        f"[bold white]{state.batch_cur}/{state.batch_total}[/] [dim]({batch_pct:5.1f}%)[/]",
        f"[dim]Speed:[/] [bold cyan]{state.speed_ips:5.1f} img/s[/]   "
        f"[dim]Epoch ETA:[/] [bold white]{format_eta(state.eta_sec)}[/]",
    )
    prog_panel = Panel(
        prog_grid,
        title="[bold white]Active Pipeline Progress[/]",
        box=box.ROUNDED,
        border_style="bright_black",
        padding=(0, 1),
    )

    # 4. Real-Time Scrolling Log Stream
    visible_lines = max(8, term_h - 17)
    recent_logs = list(state.logs)[-visible_lines:]
    log_text = Text()
    if not recent_logs:
        log_text.append("Waiting for pipeline events...", style="dim")
    else:
        for idx, (ts, source, level, msg) in enumerate(recent_logs):
            if idx > 0:
                log_text.append("\n")
            style = LEVEL_STYLES.get(level, "white")
            log_text.append(f"{ts} ", style="dim")
            log_text.append(f"[{source:<5}] ", style="bold white")
            log_text.append(f"[{level:<5}] ", style=style)
            log_text.append(msg, style="white" if level != "BATCH" else "bright_white")

    log_panel = Panel(
        log_text,
        title="[bold white]Real-Time Execution Stream[/] [dim](Full log saved to logs/latest_session.log)[/]",
        box=box.ROUNDED,
        border_style="bright_black",
        padding=(0, 1),
    )

    layout = Layout()
    layout.split_column(
        Layout(header_panel, size=3),
        Layout(hw_grid, size=4),
        Layout(prog_panel, size=4),
        Layout(log_panel, ratio=1),
    )
    return layout


def run_monitor():
    os.makedirs(LOG_DIR, exist_ok=True)
    if not os.path.exists(EVENT_FILE):
        init_log_session(reset=True)

    state = MonitorState()
    file_pos = 0

    def poll_events():
        nonlocal file_pos
        if not os.path.exists(EVENT_FILE):
            return
        try:
            current_size = os.path.getsize(EVENT_FILE)
            if current_size < file_pos:
                # Log file was reset for a new session
                file_pos = 0
            with open(EVENT_FILE, "r", encoding="utf-8", errors="replace") as f:
                f.seek(file_pos)
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        state.ingest(json.loads(line))
                    except json.JSONDecodeError:
                        pass
                file_pos = f.tell()
        except Exception:
            pass

    if HAS_RICH:
        console = Console()
        with Live(build_rich_dashboard(state), console=console, refresh_per_second=4, screen=True) as live:
            while True:
                poll_events()
                live.update(build_rich_dashboard(state))
                time.sleep(0.25)
    else:
        print("=== LIVE TELEMETRY & LOG MONITOR (Install 'rich' for full TUI dashboard) ===")
        last_hw_print = 0.0
        while True:
            poll_events()
            now = time.time()
            if now - last_hw_print >= 3.0:
                cpu_pct, _, ram_u, ram_t, _ = get_cpu_ram_stats()
                _, gpu_pct, vram_u, vram_t, _, temp, _ = get_gpu_vram_stats()
                print(
                    f"[HW] CPU: {cpu_pct:.1f}% | RAM: {ram_u:.1f}/{ram_t:.1f}GB | "
                    f"GPU: {gpu_pct:.1f}% ({temp}C) | VRAM: {vram_u:.2f}/{vram_t:.2f}GB"
                )
                last_hw_print = now
            while state.logs:
                ts, src, lvl, msg = state.logs.popleft()
                print(f"{ts} [{src}] [{lvl}] {msg}")
            time.sleep(0.25)


if __name__ == "__main__":
    try:
        run_monitor()
    except KeyboardInterrupt:
        sys.exit(0)