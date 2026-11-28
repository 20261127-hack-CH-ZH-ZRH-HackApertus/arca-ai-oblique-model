"""Validate the fixed proxy inputs and prepare an immutable per-release configuration."""
import grp
import hashlib
import ipaddress
import os
from pathlib import Path
import pwd
import re
import ssl
import stat
import subprocess
import time

IMAGE = "nginx@sha256:8eb04fe3b385090e9aa02961f77398ad09b6bf33ab07f6669a5bb7acce22c0d3"
SERVER_NAME = "arca-model.internal"
PRIVATE_NETS = tuple(map(ipaddress.ip_network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10")))


def render(args):
    address = ipaddress.IPv4Address(args.overlay_ip)
    if not any(address in network for network in PRIVATE_NETS):
        raise ValueError("Choose an assigned RFC 1918 or RFC 6598 unicast overlay address.")
    ports = (args.port, args.apertus_port, args.oblique_port, args.voice_port)
    if len(set(ports)) != len(ports) or any(not 1024 <= port <= 65535 for port in ports):
        raise ValueError("The four ports must be distinct integers between 1024 and 65535.")
    text = Path(__file__).with_name("nginx.conf.tpl").read_text()
    for marker, val in zip(("OVERLAY", "PORT", "APERTUS", "OBLIQUE", "VOICE"), (address, *ports), strict=True):
        text = text.replace("@@" + marker + "@@", str(val))
    if "@@" in text:
        raise ValueError("Unresolved configuration token.")
    return text.encode()


def trusted_parent(info):
    """Allow ordinary safe directories, sticky shared roots, or the operator's private group."""
    uid = os.getuid()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid not in {0, uid}:
        return False
    if info.st_mode & stat.S_IWOTH:
        return bool(info.st_mode & stat.S_ISVTX)
    if not info.st_mode & stat.S_IWGRP:
        return True
    try:
        account = pwd.getpwuid(uid)
        group = grp.getgrgid(info.st_gid)
        # Primary group membership is recorded in passwd and omitted from gr_mem.
        primary_members = {user.pw_name for user in pwd.getpwall() if user.pw_gid == info.st_gid}
    except (KeyError, OSError):
        return False
    return (info.st_gid == os.getgid() == account.pw_gid
            and group.gr_name == account.pw_name
            and primary_members == {account.pw_name}
            and set(group.gr_mem) <= {account.pw_name})


def trusted_file(path, label, key=False):
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError(f"{label} requires a canonical absolute path without symlinks.")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid not in {0, os.getuid()}:
        raise ValueError(f"{label} must be a regular file owned by the operator or root.")
    if info.st_mode & (0o077 if key else 0o022):
        raise ValueError(f"Unsafe permissions on {label}. Use 0600 on keys and 0644 or stricter on certificates.")
    for parent in path.parents:
        if not trusted_parent(parent.stat()):
            raise ValueError(f"An ancestor of {label} permits untrusted writes.")
    if info.st_size > 131072 or ',' in str(path) or '\n' in str(path) or '"' in str(path):
        raise ValueError(f"Unsupported size or mount path for {label}.")
    return info


def certificate_only(path):
    pem = path.read_bytes()
    bodies = re.findall(rb"-----BEGIN CERTIFICATE-----[A-Za-z0-9+/=\s]+-----END CERTIFICATE-----", pem)
    if not bodies or b"".join(pem.split()) != b"".join(b"".join(bodies).split()):
        raise ValueError("A certificate mount must contain only public X.509 certificates.")
    return pem


def release(args, state):
    config = render(args)
    paths = [args.server_cert, args.server_key, args.client_ca]
    if len(set(paths)) != 3:
        raise ValueError("Use separate immutable server certificate, server key and public client CA files.")
    trusted_file(paths[0], "server certificate")
    key_stat = trusted_file(paths[1], "server key", key=True)
    trusted_file(paths[2], "client CA")
    if os.getuid() != key_stat.st_uid or key_stat.st_uid == 0:
        raise ValueError("Run as the unprivileged owner of the key so the same UID can read its mount.")
    if not os.access(paths[0], os.R_OK) or not os.access(paths[2], os.R_OK):
        raise ValueError("The operator UID needs read access to both public certificate files.")
    cert, ca = certificate_only(paths[0]), certificate_only(paths[2])
    if cert == ca:
        raise ValueError("The server leaf and client CA must be separate certificates.")
    # Decode only public fields. Inspect the first certificate when an intermediary is present.
    inspection = subprocess.run(
        ["openssl", "x509", "-in", str(paths[0]), "-noout", "-ext", "subjectAltName", "-dates"],
        check=True, capture_output=True, text=True,
    ).stdout
    if SERVER_NAME not in re.findall(r"DNS:([^,\s]+)", inspection):
        raise ValueError("Server leaf requires the gateway DNS subject alternative name.")
    dates = dict(re.findall(r"^(notBefore|notAfter)=(.+)$", inspection, flags=re.MULTILINE))
    if not ssl.cert_time_to_seconds(dates["notBefore"]) <= time.time() < ssl.cert_time_to_seconds(dates["notAfter"]):
        raise ValueError("Server certificate falls outside its validity window.")
    raw_key = paths[1].read_bytes()
    if not re.fullmatch(rb"\s*-----BEGIN (PRIVATE KEY|RSA PRIVATE KEY|EC PRIVATE KEY)-----[A-Za-z0-9+/=\s]+-----END \1-----\s*", raw_key):
        raise ValueError("The server key mount must contain one unencrypted TLS private key.")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_verify_locations(cafile=paths[2])
    context.load_cert_chain(paths[0], paths[1], password=lambda: "")
    digest = hashlib.sha256(config + cert + ca + raw_key + os.fsencode(str(state)))
    for path in paths:
        digest.update(os.fsencode(path))
        digest.update(b"\0")
    return digest.hexdigest(), config
