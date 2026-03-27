#!/usr/bin/env python3
"""
gpu_dashboard.py — Live GPU monitor with a beautiful terminal UI.

Author: Jade Dawson (github.com/jadericdawson)

Supports local and remote (SSH) NVIDIA GPUs.
Run with no arguments for interactive setup, or pass flags directly.

Usage:
  python3 gpu_dashboard.py                        # interactive prompts
  python3 gpu_dashboard.py --local                # local GPU
  python3 gpu_dashboard.py --host 1.2.3.4         # remote, password auth
  python3 gpu_dashboard.py --host 1.2.3.4 --port 22 --user ubuntu --key ~/.ssh/id_rsa
  python3 gpu_dashboard.py --ssh-host myserver    # use ~/.ssh/config host alias

Requirements:
  pip install rich paramiko
"""

import argparse
import re
import subprocess
import sys
import time
from getpass import getpass
from pathlib import Path

try:
    import paramiko
except ImportError:
    print("Missing dependency: pip install paramiko")
    sys.exit(1)

try:
    from rich.console import Console
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich import box
except ImportError:
    print("Missing dependency: pip install rich")
    sys.exit(1)

POLL_INTERVAL = 2
BAR_WIDTH = 36
QUERY = (
    "name,driver_version,temperature.gpu,utilization.gpu,utilization.memory,"
    "memory.used,memory.total,power.draw,power.limit,clocks.current.sm,clocks.max.sm"
)

console = Console()


# ── Connection setup ───────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Live GPU dashboard — local or remote SSH",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Requirements:")[0].strip()
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--local",    action="store_true", help="Monitor local GPU (no SSH)")
    mode.add_argument("--host",     metavar="IP/HOSTNAME", help="Remote host IP or hostname")
    mode.add_argument("--ssh-host", metavar="ALIAS",       help="Use a host alias from ~/.ssh/config")
    p.add_argument("--port",     type=int, default=22,   help="SSH port (default: 22)")
    p.add_argument("--user",     default="",             help="SSH username (default: current user)")
    p.add_argument("--key",      metavar="PATH",         help="Path to SSH private key")
    p.add_argument("--password", action="store_true",    help="Prompt for SSH password instead of key")
    p.add_argument("--interval", type=float, default=2,  help="Poll interval in seconds (default: 2)")
    return p.parse_args()


def prompt_setup():
    """Interactive setup when no args are provided."""
    console.print("\n[bold cyan]⚡ GPU Dashboard — Setup[/]\n")
    console.print("  [1] Local GPU")
    console.print("  [2] Remote GPU (SSH)")
    console.print("  [3] SSH config alias (e.g. 'myserver' from ~/.ssh/config)\n")

    choice = input("Choose [1/2/3]: ").strip()

    if choice == "1":
        return {"mode": "local"}

    if choice == "3":
        alias = input("SSH config alias: ").strip()
        return {"mode": "ssh_alias", "alias": alias}

    # Remote SSH
    host = input("Host IP or hostname: ").strip()
    port = input("Port [22]: ").strip() or "22"
    user = input(f"Username [{Path.home().name}]: ").strip() or Path.home().name
    console.print("  [1] SSH key (recommended)")
    console.print("  [2] Password")
    auth = input("Auth method [1/2]: ").strip()
    key, password = None, None
    if auth == "2":
        password = getpass("Password: ")
    else:
        default_key = next(
            (str(p) for p in [
                Path.home()/".ssh/id_rsa",
                Path.home()/".ssh/id_ed25519",
                Path.home()/".ssh/id_ecdsa",
            ] if p.exists()), ""
        )
        key_input = input(f"Key path [{default_key}]: ").strip() or default_key
        key = str(Path(key_input).expanduser()) if key_input else None

    return {"mode": "remote", "host": host, "port": int(port),
            "user": user, "key": key, "password": password}


def read_ssh_config_alias(alias):
    """Parse ~/.ssh/config for a named host block."""
    cfg_path = Path.home() / ".ssh" / "config"
    if not cfg_path.exists():
        return None, 22, None, None
    cfg = cfg_path.read_text()
    block = re.search(rf'Host\s+{re.escape(alias)}.*?(?=\nHost |\Z)', cfg, re.DOTALL)
    if not block:
        return None, 22, None, None
    b = block.group()
    ip   = re.search(r'HostName\s+(\S+)', b)
    port = re.search(r'Port\s+(\S+)', b)
    key  = re.search(r'IdentityFile\s+(\S+)', b)
    user = re.search(r'User\s+(\S+)', b)
    return (
        ip.group(1)  if ip   else None,
        int(port.group(1)) if port else 22,
        str(Path(key.group(1).strip('"')).expanduser()) if key else None,
        user.group(1) if user else "ubuntu",
    )


def connect_ssh(host, port, user, key=None, password=None):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kwargs = dict(hostname=host, port=port, username=user, timeout=15, banner_timeout=30)
    if password:
        kwargs["password"] = password
    elif key:
        kwargs["key_filename"] = key
    client.connect(**kwargs)
    return client


# ── nvidia-smi polling ─────────────────────────────────────────────────────────

def poll_remote(client):
    _, out, _ = client.exec_command(
        f"nvidia-smi --query-gpu={QUERY} --format=csv,noheader,nounits 2>/dev/null; "
        "nvidia-smi --query-compute-apps=pid,process_name,used_memory "
        "--format=csv,noheader,nounits 2>/dev/null"
    )
    return _parse_smi(out.read().decode())


def poll_local():
    result = subprocess.run(
        ["nvidia-smi",
         f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )
    proc_result = subprocess.run(
        ["nvidia-smi",
         "--query-compute-apps=pid,process_name,used_memory",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )
    return _parse_smi(result.stdout + "\n" + proc_result.stdout)


def _parse_smi(raw):
    lines = raw.strip().splitlines()
    keys = ["name","driver","temp","gpu_util","mem_util",
            "mem_used","mem_total","pwr_draw","pwr_limit","clk","clk_max"]
    gpu = dict(zip(keys, [p.strip() for p in lines[0].split(',')])) if lines else {}
    procs = []
    for l in lines[1:]:
        p = [x.strip() for x in l.split(',')]
        if len(p) >= 3 and p[0] not in ('', '[N/A]'):
            procs.append(p)
    return gpu, procs


# ── display helpers ────────────────────────────────────────────────────────────

def flt(v, default=0.0):
    try: return float(v)
    except: return default


def bar(value, total, color):
    pct = min(value / total, 1.0) if total else 0
    filled = int(pct * BAR_WIDTH)
    t = Text()
    t.append("█" * filled,                style=f"bold {color}")
    t.append("░" * (BAR_WIDTH - filled),  style="dim")
    t.append(f"  {pct*100:5.1f}%",        style="bold white")
    return t


def build_display(gpu, procs, elapsed, connected, label):
    if not gpu:
        return Panel(Text("  Waiting for GPU data...", style="yellow"),
                     title="[bold cyan]⚡ GPU Monitor[/]", border_style="cyan")

    temp     = flt(gpu.get("temp"))
    gpu_util = flt(gpu.get("gpu_util"))
    mem_util = flt(gpu.get("mem_util"))
    mem_used = flt(gpu.get("mem_used"))
    mem_tot  = flt(gpu.get("mem_total", "1"))
    pwr_draw = flt(gpu.get("pwr_draw"))
    pwr_lim  = flt(gpu.get("pwr_limit", "350"))
    clk      = flt(gpu.get("clk"))
    clk_max  = flt(gpu.get("clk_max"))

    temp_color = "green" if temp < 60 else "yellow" if temp < 80 else "red"
    util_color = "green" if gpu_util < 50 else "yellow" if gpu_util < 85 else "red"
    mem_frac   = mem_used / max(mem_tot, 1)
    mem_color  = "cyan" if mem_frac < 0.8 else "yellow" if mem_frac < 0.95 else "red"

    # Bars + stats
    top = Table.grid(padding=(0, 3))
    top.add_column(min_width=52)
    top.add_column(min_width=28)

    bars = Table.grid(padding=(0, 1))
    bars.add_column(width=10, justify="right")
    bars.add_column()
    bars.add_row(Text("GPU Util",  style="bold white"), bar(gpu_util, 100,     util_color))
    bars.add_row(Text("VRAM",      style="bold white"), bar(mem_used, mem_tot, mem_color))
    bars.add_row(Text("Mem BW",    style="bold white"), bar(mem_util, 100,     "magenta"))
    bars.add_row(Text("Power",     style="bold white"), bar(pwr_draw, pwr_lim, "yellow"))

    stats = Table(box=None, show_header=False, padding=(0, 1))
    stats.add_column(style="dim", width=10)
    stats.add_column(style="bold white")
    stats.add_row("GPU",      f"[bold cyan]{gpu.get('name','?')}[/]")
    stats.add_row("Driver",   gpu.get("driver", "?"))
    stats.add_row("Temp",     f"[{temp_color}]{temp:.0f} °C[/]")
    stats.add_row("VRAM",     f"[{mem_color}]{mem_used/1024:.1f} / {mem_tot/1024:.1f} GB[/]")
    stats.add_row("Power",    f"{pwr_draw:.0f} / {pwr_lim:.0f} W")
    stats.add_row("SM Clock", f"{clk:.0f} / {clk_max:.0f} MHz")
    stats.add_row("Uptime",   f"{int(elapsed//3600):02d}:{int((elapsed%3600)//60):02d}:{int(elapsed%60):02d}")

    top.add_row(bars, stats)

    # Process table
    pt = Table(box=box.SIMPLE, show_header=True, header_style="bold magenta",
               expand=True, padding=(0, 1))
    pt.add_column("PID",       style="cyan",  width=8)
    pt.add_column("Process",   style="white", ratio=1)
    pt.add_column("VRAM (MB)", style="green", width=12, justify="right")
    if procs:
        for p in procs:
            pt.add_row(p[0], Path(p[1]).name, p[2] if len(p) > 2 else "?")
    else:
        pt.add_row("—", "[dim]No GPU processes[/]", "—")

    outer = Table.grid(padding=(0, 0))
    outer.add_column()
    outer.add_row(top)
    outer.add_row(Text(""))
    outer.add_row(pt)

    status = "[green]● LIVE[/]" if connected else "[red]● RECONNECTING[/]"
    return Panel(
        outer,
        title=f"[bold cyan]⚡ GPU Monitor[/]  {status}  [dim]{label}  {time.strftime('%H:%M:%S')}[/]",
        border_style="cyan",
        padding=(1, 2),
    )


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    global POLL_INTERVAL
    POLL_INTERVAL = args.interval

    # Determine mode
    if args.local:
        cfg = {"mode": "local"}
    elif args.host:
        cfg = {
            "mode": "remote",
            "host": args.host,
            "port": args.port,
            "user": args.user or Path.home().name,
            "key":  str(Path(args.key).expanduser()) if args.key else None,
            "password": getpass("Password: ") if args.password else None,
        }
    elif args.ssh_host:
        cfg = {"mode": "ssh_alias", "alias": args.ssh_host}
    else:
        cfg = prompt_setup()

    # Resolve SSH alias
    if cfg["mode"] == "ssh_alias":
        ip, port, key, user = read_ssh_config_alias(cfg["alias"])
        if not ip:
            console.print(f"[red]Host alias '{cfg['alias']}' not found in ~/.ssh/config[/]")
            sys.exit(1)
        cfg = {"mode": "remote", "host": ip, "port": port, "user": user, "key": key, "password": None}

    # Connect
    client = None
    label = "local"
    if cfg["mode"] == "remote":
        label = f"{cfg['user']}@{cfg['host']}:{cfg['port']}"
        console.print(f"\n[cyan]Connecting to {label}...[/]")
        for attempt in range(10):
            try:
                client = connect_ssh(cfg["host"], cfg["port"], cfg["user"],
                                     cfg.get("key"), cfg.get("password"))
                console.print("[green]Connected.[/]")
                break
            except Exception as e:
                console.print(f"  [{attempt+1}/10] {e}")
                time.sleep(5)
        else:
            console.print("[red]Could not connect after 10 attempts.[/]")
            sys.exit(1)
    else:
        # Verify local nvidia-smi exists
        result = subprocess.run(["which", "nvidia-smi"], capture_output=True)
        if result.returncode != 0:
            console.print("[red]nvidia-smi not found. Is an NVIDIA GPU installed?[/]")
            sys.exit(1)
        console.print("[green]Local GPU detected.[/]")

    console.print(f"Polling every {POLL_INTERVAL}s — [dim]Ctrl+C to exit[/]\n")

    def do_poll():
        if client:
            return poll_remote(client)
        return poll_local()

    start = time.time()
    gpu, procs, connected = {}, [], True

    with Live(console=console, refresh_per_second=1, screen=True) as live:
        while True:
            try:
                gpu, procs = do_poll()
                connected = True
            except Exception:
                connected = False
                if client:
                    try:
                        client.connect(cfg["host"], cfg["port"], cfg["user"],
                                       key_filename=cfg.get("key"),
                                       password=cfg.get("password"), timeout=10)
                    except Exception:
                        pass
            live.update(build_display(gpu, procs, time.time() - start, connected, label))
            time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDone.")
