#!/usr/bin/env python3
"""Start the actual dashboard and open it only after its server is ready.

This checkout launcher uses only Python's standard library. It prefers a ready
Docker Compose installation, otherwise installs the app in a local environment.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser


ROOT = Path(__file__).resolve().parent
REQUIRED_IMPORTS = (
    "streamlit", "openai", "litellm", "pandas", "pydantic", "yaml",
    "dotenv", "scipy", "matplotlib", "seaborn", "statsmodels", "sklearn", "reportlab",
    "PIL.Image", "cryptography.hazmat.primitives.ciphers.aead", "cryptography.hazmat.primitives.kdf.scrypt",
)


def docker_status():
    """Return an actionable reason if Compose cannot actually start a service."""
    if shutil.which("docker") is None:
        return False, "Docker is not installed."
    for arguments, label in [
        (["docker", "info", "--format", "{{.ServerVersion}}"], "Docker engine"),
        (["docker", "compose", "version", "--short"], "Docker Compose"),
    ]:
        try:
            result = subprocess.run(arguments, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return False, f"{label} is unavailable or did not respond."
        if result.returncode:
            return False, f"{label} is unavailable. Start Docker Desktop or your Docker engine and check its permissions."
    return True, "Docker engine and Compose are ready."


def environment_python():
    folder = "Scripts" if os.name == "nt" else "bin"
    executable = "python.exe" if os.name == "nt" else "python"
    return ROOT / ".venv" / folder / executable


def python_ready(executable):
    if not Path(executable).is_file():
        return False
    # Isolated mode prevents the current directory or PYTHONPATH from making
    # a missing install (or an editable install of a different checkout) pass.
    command = (
        "from importlib.metadata import version\n"
        "from pathlib import Path\n"
        "import chameleon\n"
        "if Path(chameleon.__file__).resolve() != Path('chameleon/__init__.py').resolve() "
        "or version('chameleon-eval') != chameleon.__version__:\n"
        "    raise SystemExit(1)\n"
        "import " + ", ".join(REQUIRED_IMPORTS)
    )
    try:
        result = subprocess.run(
            [str(executable), "-I", "-c", command], cwd=ROOT,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def prepare_python():
    """Install into the checkout's own environment, never global Python."""
    executable = environment_python()
    if python_ready(executable):
        return executable
    if not executable.is_file():
        print("Creating Chameleon's local Python environment...", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(ROOT / ".venv")], check=True)
    print("Installing the dashboard and model adapters. First startup needs internet access...", flush=True)
    subprocess.run(
        [str(executable), "-m", "pip", "install", "-e", ".[all,ui,providers]"],
        cwd=ROOT, check=True,
    )
    if not python_ready(executable):
        raise RuntimeError("Installation finished but required packages cannot be imported. Check the installation output above.")
    return executable


def port_available(port):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False


def owns_docker_port(port):
    """Reuse only this checkout's running Compose service and loopback mapping.

    Inspect selected public metadata, never the container environment or secrets.
    """
    try:
        listing = subprocess.run(
            ["docker", "ps", "--filter", "label=com.docker.compose.service=chameleon", "--format", "{{.ID}}"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        template = "\t".join([
            '{{json (index .Config.Labels "com.docker.compose.project.working_dir")}}',
            '{{json (index .Config.Labels "com.docker.compose.service")}}',
            '{{json .NetworkSettings.Ports}}',
            '{{json .State.Running}}',
        ])
        for container in listing.stdout.splitlines():
            if not container.strip():
                continue
            inspected = subprocess.run(
                ["docker", "inspect", "--format", template, container.strip()],
                capture_output=True, text=True, timeout=10, check=True,
            )
            working_dir, service, ports, running = [json.loads(field) for field in inspected.stdout.strip().split("\t")]
            if not running or service != "chameleon" or not isinstance(working_dir, str):
                continue
            if Path(working_dir).resolve() != ROOT.resolve() or not isinstance(ports, dict):
                continue
            for mapping in ports.get("8501/tcp") or []:
                if mapping.get("HostIp") == "127.0.0.1" and mapping.get("HostPort") == str(port):
                    return True
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        pass
    return False


def wait_until_ready(process, port, timeout=600):
    """A successful process spawn is not proof that a browser URL works."""
    deadline = time.monotonic() + timeout
    health = f"http://127.0.0.1:{port}/_stcore/health"
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Dashboard stopped before becoming ready (exit code {process.returncode}). Check the output above.")
        try:
            with urllib.request.urlopen(health, timeout=2) as response:
                if response.status == 200 and response.read().strip() == b"ok":
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Dashboard did not become ready within {timeout:g} seconds. Check the output above for build or startup errors.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Install and start the Chameleon benchmark dashboard.")
    parser.add_argument("--mode", choices=["auto", "docker", "python"], default="auto")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true", help="Print the verified URL without opening a browser")
    parser.add_argument("--detach", action="store_true", help="Keep Docker running after this launcher exits (Docker only)")
    parser.add_argument("--startup-timeout", type=float, default=600, help="Seconds to wait for the dashboard health check (default: 600)")
    parser.add_argument("--check", action="store_true", help="Check startup requirements without installing or starting anything")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.startup_timeout <= 0:
        parser.error("--startup-timeout must be positive")
    if sys.version_info < (3, 9):
        print("Chameleon needs Python 3.9 or newer. Install Python 3.11 or newer and run this launcher again.", file=sys.stderr)
        return 1

    docker_ready, docker_message = docker_status() if args.mode != "python" else (False, "Docker was not selected.")
    using_docker = docker_ready and args.mode != "python"
    free_port = port_available(args.port)
    own_port = not free_port and using_docker and owns_docker_port(args.port)
    if args.check:
        print(docker_message)
        runtime_ready = docker_ready
        if args.mode != "docker":
            native_ready = python_ready(environment_python())
            print("Local Python environment: " + ("ready" if native_ready else "needs installation"))
            runtime_ready = runtime_ready or native_ready
        print(f"Port {args.port}: " + ("available" if free_port else "this checkout's Docker dashboard is running" if own_port else "unavailable"))
        if args.detach and not using_docker:
            print("--detach requires a working Docker installation.", file=sys.stderr)
            return 1
        return 0 if runtime_ready and (free_port or own_port) else 1
    if not free_port and not own_port:
        print(f"Cannot use port {args.port}. Another process is using it, or this environment cannot bind a local server. Stop the existing server or run: python start.py --port {args.port + 1 if args.port < 65535 else 8501}", file=sys.stderr)
        return 1
    if args.mode == "docker" and not docker_ready:
        print(docker_message + " Or use: python start.py --mode python", file=sys.stderr)
        return 1

    process = None
    if args.detach and not using_docker:
        print("--detach requires a working Docker installation. Use --mode docker, or omit --detach and keep the terminal open.", file=sys.stderr)
        return 1
    compose_started = False
    leave_running = False
    environment = os.environ.copy()
    environment["CHAMELEON_PORT"] = str(args.port)
    try:
        if using_docker:
            command = ["docker", "compose", "up", "--build", "--detach"]
        else:
            if args.mode == "auto":
                print(docker_message + " Using the local Python installation.", flush=True)
            executable = prepare_python()
            command = [
                str(executable), "-m", "streamlit", "run", str(ROOT / "chameleon" / "ui.py"),
                "--server.address", "127.0.0.1", "--server.port", str(args.port),
                "--server.headless", "true", "--browser.gatherUsageStats", "false",
                "--", "--projects-dir", str(ROOT / "Projects"),
            ]
        print("Starting Chameleon." + (" Docker will keep it running in the background." if args.detach else " Keep this terminal open; Ctrl+C stops the dashboard."), flush=True)
        if using_docker:
            if own_port:
                print("Updating this checkout's running Docker dashboard...", flush=True)
            subprocess.run(command, cwd=ROOT, env=environment, check=True)
            compose_started = True
            if not args.detach:
                process = subprocess.Popen(["docker", "compose", "logs", "--follow", "chameleon"], cwd=ROOT, env=environment)
        else:
            process = subprocess.Popen(command, cwd=ROOT, env=environment)
            compose_started = using_docker
        wait_until_ready(process, args.port, args.startup_timeout)
        url = f"http://127.0.0.1:{args.port}/"
        print(f"Chameleon is ready: {url}\nUpload your questions, connect your model, generate and review variants, then run the benchmark.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        if args.detach:
            leave_running = True
            print("Stop the dashboard later with: docker compose stop chameleon", flush=True)
            return 0
        return process.wait()
    except KeyboardInterrupt:
        print("\nStopping Chameleon...", flush=True)
        return 0
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Chameleon could not start: {error}", file=sys.stderr)
        print("The dashboard is not running. Run python start.py --check for startup diagnostics.", file=sys.stderr)
        return 1
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if compose_started and not leave_running:
            subprocess.run(["docker", "compose", "stop", "chameleon"], cwd=ROOT, env=environment, check=False)


if __name__ == "__main__":
    raise SystemExit(main())
