#!/usr/bin/env python3
"""Let Pier's egress proxy reach model servers on extra ports (default 8000).

Pier's sandbox proxy (squid) only allows ports 80/443, so an agent can't reach
a LAN vLLM server on :8000. This adds ports to `acl Safe_ports` in Pier's
installed agent_setup.py. The host allowlist still limits the agent to the
model server. Re-run after upgrading Pier.

    python patch_pier_ports.py [--check] [--pier PATH] [PORT ...]

--pier names the pier executable (default: `pier` on PATH).
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

MARK = "acl Safe_ports port 80 443"


def find_agent_setup(pier_cmd: str = "pier") -> Path:
    pier = shutil.which(pier_cmd)
    if not pier:
        sys.exit("pier is not installed")
    py = Path(pier).resolve().parent / "python"
    out = subprocess.run([str(py), "-c", "import pier.environments.agent_setup as m; print(m.__file__)"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"cannot locate pier: {out.stderr.strip()}")
    return Path(out.stdout.strip())


def allowed_ports(text: str) -> set:
    m = re.search(r"acl Safe_ports port ([\d ]+)", text)
    return set(m.group(1).split()) if m else set()


def main(argv):
    argv = list(argv)
    pier_cmd = "pier"
    if "--pier" in argv:
        i = argv.index("--pier")
        if i + 1 >= len(argv):
            sys.exit("--pier needs a path")
        pier_cmd = argv[i + 1]
        del argv[i:i + 2]
    check = "--check" in argv
    ports = [a for a in argv if a.isdigit()] or ["8000"]
    path = find_agent_setup(pier_cmd)
    text = path.read_text()
    have = allowed_ports(text)
    missing = [p for p in ports if p not in have]
    if check:
        print("ok" if not missing else f"missing ports: {' '.join(missing)}")
        return 0 if not missing else 1
    if not missing:
        print(f"already allows {' '.join(sorted(have))} ({path})")
        return 0
    if MARK not in text and not have:
        sys.exit(f"unexpected squid config in {path}; not patching")
    backup = path.with_suffix(".py.orig")
    if not backup.exists():
        shutil.copy2(path, backup)
    new_ports = " ".join(sorted(have | set(ports), key=int))
    text = re.sub(r"acl Safe_ports port [\d ]+", f"acl Safe_ports port {new_ports}", text, count=1)
    path.write_text(text)
    print(f"patched {path}: Safe_ports = {new_ports} (backup: {backup.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
