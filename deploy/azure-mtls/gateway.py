"""Render, deploy or roll back the ARCA mTLS gateway on its Linux Docker host."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import ssl
import stat
import subprocess
import sys
import time

from proxy import IMAGE, SERVER_NAME, release, render, trusted_parent

NAME = "arca-model-mtls"
BACKUP = NAME + "-previous"
SWAP = NAME + "-switching"
OWNER = "org.arca.mtls.state"
BUILD = "org.arca.mtls.release"


def docker(*args, capture=False):
    result = subprocess.run(["docker", *args], check=True, text=True,
                            stdout=subprocess.PIPE if capture else subprocess.DEVNULL)
    return result.stdout.strip() if capture else None


def inspect(name, owner):
    rows = docker("ps", "-a", "--format", "{{.Names}}", "--filter", "name=^/" + name + "$", capture=True)
    if name not in rows.splitlines():
        return None
    data = json.loads(docker("inspect", "--type", "container", name, capture=True))[0]
    if data["Config"]["Labels"].get(OWNER) != owner:
        raise ValueError("An existing container uses a gateway name with a different owner.")
    return data


@contextlib.contextmanager
def locked(path):
    if not path.is_absolute() or path.resolve() != path or not path.parent.is_dir():
        raise ValueError("Supply a canonical absolute state path inside an existing, trusted parent.")
    for parent in path.parents:
        if not trusted_parent(parent.stat()):
            raise ValueError("The state parent permits untrusted writes.")
    path.mkdir(mode=0o700, exist_ok=True)
    meta = path.stat()
    if meta.st_uid != os.getuid() or stat.S_IMODE(meta.st_mode) != 0o700:
        raise ValueError("The state directory must belong to this operator and have mode 0700.")
    owner = hashlib.sha256(os.fsencode(path)).hexdigest()
    with (path / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield owner


def running(data):
    return data is not None and data["State"]["Running"]


def restore_backup(owner):
    """Recover if the previous process was interrupted between container renames."""
    current, backup, swap = (inspect(name, owner) for name in (NAME, BACKUP, SWAP))
    if swap:
        raise ValueError(f"Interrupted rollback: inspect {NAME}, {BACKUP} and {SWAP} before retrying.")
    if not running(current) and backup:
        if current is not None:
            docker("rm", "-f", NAME)
        docker("rename", BACKUP, NAME)
        docker("start", NAME)


def probe(args, owner):
    # An empty or unrelated listener cannot pass a handshake with the configured server leaf.
    expected = ssl.PEM_cert_to_DER_cert(args.server_cert.read_text().partition("-----END CERTIFICATE-----")[0]
                                       + "-----END CERTIFICATE-----")
    client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client.check_hostname = False
    client.verify_mode = ssl.CERT_NONE
    for _ in range(20):
        if not running(inspect(NAME, owner)):
            break
        try:
            with socket.create_connection(("127.0.0.1", args.port), timeout=1) as sock:
                with client.wrap_socket(sock, server_hostname=SERVER_NAME) as tls:
                    if tls.getpeercert(binary_form=True) != expected:
                        raise ValueError("Loopback TLS presented a different server certificate.")
                    return
        except OSError:
            time.sleep(0.25)
    raise ValueError("The replacement did not start or serve its exact TLS leaf on loopback.")


def deploy(args, owner):
    build, content = release(args, args.state_dir)
    data = inspect(NAME, owner)
    if running(data) and data["Config"]["Labels"].get(BUILD) == build:
        probe(args, owner)
        print("The requested release is already serving on loopback.")
        return

    config = args.state_dir / (build + ".conf")
    if not config.exists():
        with config.open("xb") as target:
            target.write(content)
        config.chmod(0o400)
    if config.is_symlink() or config.read_bytes() != content:
        raise ValueError("An existing release config differs from its expected content.")
    mounts = [(config, "/etc/nginx/nginx.conf"), (args.server_key, "/certs/server.key"),
              (args.server_cert, "/certs/server.pem"), (args.client_ca, "/certs/client-ca.pem")]
    flags = ["--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
             "--network", "host", "--pids-limit", "48", "--memory", "128m", "--cpus", "0.5",
             "--tmpfs", f"/tmp:rw,nosuid,nodev,noexec,size=48m,mode=0700,uid={os.getuid()},gid={os.getgid()}",
             "--user", f"{os.getuid()}:{os.getgid()}",
             "--log-opt", "max-size=2m", "--log-opt", "max-file=2", "--entrypoint", "nginx"]
    for src, dst in mounts:
        if ',' in str(src) or '"' in str(src) or '\n' in str(src):
            raise ValueError("Unsupported bind mount path.")
        flags.extend(["--mount", f"type=bind,src={src},dst={dst},readonly"])
    docker("run", "--rm", *flags, IMAGE, "-t")
    if inspect(BACKUP, owner):
        raise ValueError("A previous release is retained. Verify the active release, then run retire before deploying.")
    if data:
        docker("stop", NAME)
        docker("rename", NAME, BACKUP)
    try:
        docker("run", "-d", "--name", NAME, "--label", OWNER + "=" + owner, "--label", BUILD + "=" + build,
               "--restart", "unless-stopped", *flags, IMAGE, "-g", "daemon off;")
        probe(args, owner)
    except BaseException:
        if inspect(NAME, owner):
            docker("rm", "-f", NAME)
        restore_backup(owner)
        raise
    print("Gateway started. Verify peer identity, source filtering and service authorization from ACA.")


def rollback(owner):
    current, previous = inspect(NAME, owner), inspect(BACKUP, owner)
    if current is None or previous is None:
        raise ValueError("A managed active release and retained previous release are required.")
    docker("stop", NAME)
    docker("rename", NAME, SWAP)
    try:
        docker("rename", BACKUP, NAME)
        docker("start", NAME)
        if not running(inspect(NAME, owner)):
            raise ValueError("Previous release failed to start.")
    except BaseException:
        if inspect(NAME, owner):
            docker("stop", NAME)
            docker("rename", NAME, BACKUP)
        docker("rename", SWAP, NAME)
        docker("start", NAME)
        raise
    docker("rename", SWAP, BACKUP)
    print("Previous release restored. Run private client verification before accepting traffic.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    for name in ("render", "deploy", "rollback", "retire", "stop"):
        cmd = commands.add_parser(name)
        if name in ("render", "deploy"):
            cmd.add_argument("--overlay-ip", required=True)
            for option, default in (("port", 18443), ("apertus-port", 8008), ("oblique-port", 8081),
                                    ("voice-port", 18082)):
                cmd.add_argument("--" + option, type=int, default=default)
        if name != "render":
            cmd.add_argument("--state-dir", type=Path, required=True)
        if name == "deploy":
            for field in ("server-cert", "server-key", "client-ca"):
                cmd.add_argument("--" + field, type=Path, required=True)
    args = cli.parse_args()
    if args.action == "render":
        sys.stdout.buffer.write(render(args))
        return
    if os.getuid() == 0:
        raise ValueError("Run with an unprivileged operator UID and Docker access.")
    os.umask(0o077)
    with locked(args.state_dir) as owner:
        if args.action == "stop":
            # Closure is safe even after a deployment was interrupted.
            for name in (NAME, BACKUP, SWAP):
                if inspect(name, owner):
                    docker("rm", "-f", name)
            print("Managed gateway releases removed.")
            return
        restore_backup(owner)
        if args.action == "rollback":
            rollback(owner)
        elif args.action == "retire":
            if not running(inspect(NAME, owner)):
                raise ValueError("Verify the active release before retiring the previous container.")
            if inspect(BACKUP, owner):
                docker("rm", BACKUP)
            print("Retired the previous container. Remove its credentials only after verification.")
        else:
            deploy(args, owner)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
