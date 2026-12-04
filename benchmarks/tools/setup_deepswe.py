#!/usr/bin/env python3
"""Install everything DeepSWE-BAR-6 needs into folders the app owns.

    python benchmarks/tools/setup_deepswe.py [--force] [--port PORT]

  1. Pier (pinned) in its own virtualenv: ~/.model_chat_bench/tools/pier/
     Uses `uv` when available (it can fetch Python 3.12 if the system lacks
     it), else `python -m venv` + pip, which needs Python >= 3.12.
  2. The DeepSWE task repo, cloned and pinned: ~/.model_chat_bench/deepswe/
  3. With --port, lets Pier's sandbox proxy reach a model server on that port.
  4. Checks Docker and Git. These are not installed: Docker needs root.

Nothing is written outside ~/.model_chat_bench/. To uninstall, delete
~/.model_chat_bench/tools/pier/. Safe to re-run: finished steps are skipped;
--force reinstalls Pier.
"""
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks import deepswe as ds  # noqa: E402

PACKAGE = f"datacurve-pier=={ds.PIER_VERSION}"
MIN_PY = (3, 12)


def step(msg: str) -> None:
    print(f"\n==> {msg}", flush=True)


def run(cmd) -> None:
    print("    $ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def managed_version():
    if not ds.MANAGED_PIER.exists():
        return None
    out = subprocess.run([str(ds.MANAGED_PIER), "--version"], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def install_pier(force: bool) -> None:
    home = ds.PIER_HOME
    have = managed_version()
    if have and ds.PIER_VERSION in have and not force:
        step(f"Pier {ds.PIER_VERSION} already installed in {home}")
        return
    step(f"Installing Pier {ds.PIER_VERSION} into {home}")
    if home.exists():
        shutil.rmtree(home)
    home.parent.mkdir(parents=True, exist_ok=True)
    py = home / "bin" / "python"
    try:
        uv = shutil.which("uv")
        if uv:
            run([uv, "venv", "--quiet", "--python", "3.12", home])
            run([uv, "pip", "install", "--quiet", "--python", py, PACKAGE])
        else:
            if sys.version_info < MIN_PY:
                sys.exit(f"Pier needs Python {'.'.join(map(str, MIN_PY))}+ (this is "
                         f"{sys.version.split()[0]}). Install uv (https://docs.astral.sh/uv/) "
                         "and re-run; it fetches a suitable Python by itself.")
            run([sys.executable, "-m", "venv", home])
            run([py, "-m", "pip", "install", "--quiet", "--upgrade", "pip"])
            run([py, "-m", "pip", "install", "--quiet", PACKAGE])
    except (subprocess.CalledProcessError, OSError) as e:
        shutil.rmtree(home, ignore_errors=True)  # never leave a half-built install
        sys.exit(f"Pier install failed: {e}")
    version = managed_version()
    if not version:
        shutil.rmtree(home, ignore_errors=True)
        sys.exit("Pier installed but `pier --version` failed.")
    print(f"    ok: {version}")


def checkout() -> None:
    commit = ds.load_subset()["deepswe_commit"]
    step(f"Preparing DeepSWE tasks in {ds.CHECKOUT_DIR} (commit {commit[:10]})")
    if not shutil.which("git"):
        sys.exit("Git is not installed (sudo apt install git).")
    ds.ensure_checkout(commit)
    print("    ok")


def patch_port(port: int) -> None:
    step(f"Allowing port {port} through Pier's sandbox proxy")
    if ds.ports_patch_ok(port):
        print("    already allowed")
        return
    print("    " + ds.apply_ports_patch(port))
    if not ds.ports_patch_ok(port):
        sys.exit("Port patch did not apply.")


def check_docker() -> bool:
    step("Checking Docker")
    if not shutil.which("docker"):
        print("    Docker is not installed. Install Docker Engine "
              "(https://docs.docker.com/engine/install/), then: sudo usermod -aG docker $USER")
        return False
    ok = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                        capture_output=True, text=True)
    if ok.returncode != 0:
        print("    Docker is installed but not usable: is the daemon running, and is your "
              "user in the docker group? (sudo usermod -aG docker $USER, then log in again)")
        return False
    free = ds.docker_free_gb()
    note = f", {free:.0f} GB free" if free is not None else ""
    print(f"    ok: Docker {ok.stdout.strip()}{note}")
    if free is not None and free < ds.MIN_DOCKER_FREE_GB:
        print(f"    warning: runs need about {ds.MIN_DOCKER_FREE_GB} GB free")
    return True


def main(argv) -> int:
    force = "--force" in argv
    port = None
    if "--port" in argv:
        i = argv.index("--port")
        try:
            port = int(argv[i + 1])
        except (IndexError, ValueError):
            sys.exit("--port needs a number")
    install_pier(force)
    checkout()
    if port and port not in (80, 443):
        patch_port(port)
    docker_ok = check_docker()
    step("Done" if docker_ok else "Done, except Docker (see above)")
    return 0 if docker_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
