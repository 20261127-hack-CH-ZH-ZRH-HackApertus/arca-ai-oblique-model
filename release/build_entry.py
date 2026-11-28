"""Build a reproducible private ZIP overlay for the official Galaxus GitHub template."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import quote, urlsplit


TEMPLATE = "69fee9ad161fadb6a274c00c1791c31d2bce293d"
TEAM = "ARCA ( Oblique Model )"
REPORT = TEAM + "_Report.pdf"
DECK = TEAM + "_PitchDeck.pdf"
MODEL_REPO = "project-arca/arca-ai/models/arca-ai-oblique-model"
DATA_REPO = "project-arca/arca-data/galaxus-dataset"
VAULT = "knowledge-graph/project/project-knowledge-graph"
DELIVERY = "challenges/galaxus/delivery"
SOURCE = (
    "app.py", "batch.py", "config.py", "contract.py", "features.py", "native_batch.py",
    "pyproject.toml", "services.py", "train.py", "uv.lock", "native-requirements.txt",
    "Dockerfile", ".dockerignore", ".gitignore", "test_batch.py", "test_service.py", "test_native.py",
    "test_native_batch.py", "test_training.py", "native/__init__.py", "native/data.py",
    "native/lora.py", "native/named_checkpoint.py", "native/predictor.py", "native/protocol.py",
    "native/rows.py", "native/test_data.py", "native/test_named_checkpoint.py", "native/train.py",
    "evidence/visual-probe-384.json", "evidence/native-pilot-384/augmented.json",
    "evidence/native-pilot-384/original.json", "evidence/native-pilot-384/training.json",
    "evidence/native-pilot-384/throughput.json",
    "experiments/contender/README.md", "experiments/contender/cache_train.py", "experiments/contender/fit_head.py",
    "experiments/contender/run.py", "experiments/contender/test_fit_head.py",
    "experiments/contender/pilot-ridge.json", "experiments/contender/pilot-lora.json",
    "experiments/contender/compare.py", "experiments/contender/test_compare.py",
    "experiments/contender/augment_cache.py", "experiments/contender/test_augment_cache.py",
    "experiments/contender/ridge-3072.json", "experiments/contender/ridge-3212.json",
    "experiments/contender/ridge-384-vs-3072.json",
    "experiments/contender/ridge-3072-flip-comparison.json",
    "experiments/contender/per_head.py", "experiments/contender/test_per_head.py",
    "experiments/contender/refit_all.py", "experiments/contender/ridge-11869.json",
    "experiments/contender/ridge-9487.json", "experiments/contender/ridge-9891.json",
    "experiments/contender/ridge-3072-vs-9487.json",
    "experiments/contender/ridge-9487-flip-comparison.json",
    "experiments/contender/ridge-9487-field-comparison.json",
)
OPTIONAL_SOURCE = (
    "native/progress.py", "native/test_progress.py", "native/project_report.py",
    "test_project_report.py",
    "evidence/native-full-holdout/original.json", "evidence/native-full-holdout/augmented.json",
    "evidence/native-full-holdout/training.json",
)
DATA = (".gitignore", "curation/build.py", "curation/benchmark.py", "curation/test_build.py",
        "reports/dataset-comparison.json")
OPTIONAL_DATA = ("curation/proposals.py", "curation/test_proposals.py",
                 "reports/label-proposal-audit.json")
RELEASE = Path(__file__).resolve().parent


def contained(base, local):
    resolved = (base / local).resolve()
    if not resolved.is_relative_to(base) or resolved == base:
        raise ValueError(f"path must stay within {base.name}")
    return resolved


class Revision:
    def __init__(self, root, path, sha):
        self.path = contained(root, path)
        if not re.fullmatch(r"[a-f0-9]{40}", sha) or self.git("cat-file", "-t", sha) != b"commit\n":
            raise ValueError("select an immutable 40-character Git commit")
        self.sha = sha
        self.files = set(self.git("ls-tree", "-rz", "--name-only", sha).decode().split("\0"))

    def git(self, *args):
        return subprocess.check_output(["git", "-C", self.path, *args])

    def blob(self, name):
        if name not in self.files:
            raise ValueError(f"release requires {name} at {self.sha}")
        mode = self.git("ls-tree", self.sha, "--", name).split(b" ", 1)[0]
        if mode not in {b"100644", b"100755"}:
            raise ValueError(f"expected a regular file at {name}")
        return self.git("cat-file", "blob", f"{self.sha}:{name}")


def scoped_report(source, lang, demo):
    """Relocate vault-only navigation to the corresponding public evidence in the overlay."""
    other = "es" if lang == "en" else "en"
    inferred = f"technical-report-{other}.md"
    data = "src/galaxus-dataset/reports/dataset-comparison.json"
    preview = "src/oblique/evidence/native-pilot-384/training.json"
    replacements = {
        f"../../canvas/architecture/architecture-{lang}.md": "docs/architecture.md",
        f"../../operations/operations-{lang}.md": "RUN.md",
        f"../../deepsearch/data-contract/data-contract-{lang}.md": data,
        f"../../evidence/evidence-{lang}.md": "EVIDENCE.md",
        f"../../deepsearch/decision-training/decision-training-{lang}.md": "EVIDENCE.md",
        f"../pitch-deck/pitch-deck-{lang}.md": quote(DECK, safe=""),
        inferred: "technical_report-es.md" if other == "es" else "technical_report.md",
        f"../../deepsearch/benchmark/benchmark-{lang}.md": preview,
    }
    text = source.decode()
    for original, public in replacements.items():
        text = text.replace("](" + original + ")", "](" + public + ")")
    if "](../" in text:
        raise ValueError("review new relative report links before redistributing")
    org_url = "https://github.com/20261127-hack-CH-ZH-ZRH-HackApertus/"
    public_repo = "arca-galaxus-entry"
    def public_reference(match):
        path = match.group(3)
        repo = match.group(1)
        if repo == "arca-ai-oblique-model" and path in SOURCE + OPTIONAL_SOURCE:
            target = "src/oblique/" + path
        elif repo == "arca-ai-oblique-model" and path == "experiments/contender":
            target = "src/oblique/experiments/contender/ridge-384-vs-3072.json"
        elif repo == "galaxus-dataset" and path in DATA + OPTIONAL_DATA:
            target = "src/galaxus-dataset/" + path
        elif repo == "project-knowledge-graph" and "release-inventory/" in path:
            target = "technical_report.md#2-architecture" if lang == "en" else "technical_report-es.md"
        elif repo == "arca-ai-apertus-70B-model" and path == "verification/b200-offload-20261128.json":
            target = "https://huggingface.co/swiss-ai/Apertus-v1.5-70B/tree/d17c94bd367c1a9757eadcda634e560a5a8a77f6"
        else:
            raise ValueError("review unfamiliar internal report link before redistributing")
        return target
    text = re.sub(re.escape(org_url) + rf"(?!{public_repo}/)([\w-]+)/(blob|tree)/[a-f0-9]{{40}}/([^\s)#]+)(?:#[^\s)]+)?",
                  public_reference, text)
    if re.search(re.escape(org_url) + rf"(?!{public_repo}(?=[/#)\s]|$))", text):
        raise ValueError("remove unreviewed private repository URL from public report")
    if re.search(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", text, re.I):
        raise ValueError("remove personal email from public report before packaging")
    title, body = text.split("\n", 1)
    if not demo:
        state = "Viewable URL pending." if lang == "en" else "URL pública pendiente."
    else:
        state = demo
    pattern = r"(?im)^(?:[-*] )?\*\*(?:demo|vídeo|video)(?:\*\*:|:\*\*|\*\*)[^\n]*"
    if not re.search(pattern, text):
        text = f"{title}\n\n**Demo** {state}\n{body}"
    elif demo:
        text = re.sub(pattern, lambda _: "**Demo** " + demo, text, count=1)
    guide = ("[Reproduction commands for this repository](RUN.md)" if lang == "en"
             else "[Instrucciones para reproducir este repositorio](RUN.md)")
    return text.replace(title + "\n", title + "\n\n" + guide + "\n", 1).encode()


def public_demo(value):
    if value is not None:
        uri = urlsplit(value)
        video_query = (uri.hostname in {"www.youtube.com", "youtube.com"} and uri.path == "/watch"
                       and re.fullmatch(r"v=[A-Za-z0-9_-]{11}", uri.query))
        if (not value.isascii() or any(c.isspace() for c in value) or uri.scheme != "https"
                or not uri.hostname or uri.username or uri.password or (uri.query and not video_query)
                or uri.fragment):
            raise ValueError("use a stable public HTTPS demo URL without credentials or access tokens")
    return value


def records(root, args):
    model = Revision(root, MODEL_REPO, args.model)
    data = Revision(root, DATA_REPO, args.data)
    vault = Revision(root, VAULT, args.documents)
    package = {}
    for repo, prefix, required, optional in (
        (model, "src/oblique/", SOURCE, OPTIONAL_SOURCE),
        (data, "src/galaxus-dataset/", DATA, OPTIONAL_DATA),
    ):
        for name in (*required, *(f for f in optional if f in repo.files)):
            package[prefix + name] = repo.blob(name)
    for source, target in (
        ("template-readme.md", "README.md"),
        ("prepare.py", "src/galaxus-dataset/prepare.py"),
        ("entry.md", "RUN.md"),
        ("architecture.md", "docs/architecture.md"),
        ("evidence.md", "EVIDENCE.md"),
        ("upstream-license.txt", "docs/template-LICENSE.txt"),
        ("verify_entry.py", "verify_entry.py"),
    ):
        package[target] = model.blob("release/" + source)
    if hashlib.sha256(package["docs/template-LICENSE.txt"]).hexdigest() != (
        "3266fb7d3671008bdd9a543710e8cc7317e595513976f28ec9fbfd2e16d98944"
    ):
        raise ValueError("template license differs from pinned upstream")
    for lang, dest in (("en", "technical_report.md"), ("es", "technical_report-es.md")):
        raw = vault.blob(f"{DELIVERY}/technical-report/technical-report-{lang}.md")
        package[dest] = scoped_report(raw, lang, args.demo)
    for dest, path in ((REPORT, f"technical-report/{REPORT}"),
                       (DECK, f"pitch-deck/{TEAM}_PitchDeck-en.pdf")):
        pdf = vault.blob(f"{DELIVERY}/{path}")
        if not pdf.startswith(b"%PDF-"):
            raise ValueError(f"invalid PDF at {path}")
        package[dest] = pdf
    return package


def write_archive(files, destination):
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".entry-", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as out:
            for name in sorted(files):
                member = zipfile.ZipInfo(name, (2026, 11, 28, 0, 0, 0))
                member.create_system = 3
                member.external_attr = 0o100644 << 16
                out.writestr(member, files[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        with zipfile.ZipFile(tmp_path) as result:
            if result.testzip() or set(result.namelist()) != set(files):
                raise ValueError("ZIP integrity check failed")
        if destination.exists():
            if destination.read_bytes() != tmp_path.read_bytes():
                raise ValueError("output differs; choose a new private filename")
        else:
            os.link(tmp_path, destination)
    finally:
        tmp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    for name in ("model", "data", "documents"):
        parser.add_argument("--" + name, required=True, help="immutable source SHA")
    parser.add_argument("--name", default="ARCA-entry-overlay.zip", help="new filename in project tmp/arca-handin")
    parser.add_argument("--demo", type=public_demo, help="already verified public movie or video page")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+\.zip", args.name):
        parser.error("choose a simple .zip filename")
    root = args.project.resolve(strict=True)
    if contained(root, MODEL_REPO + "/release") != RELEASE:
        parser.error("use the ARCA checkout containing this builder")
    try:
        files = records(root, args)
        manifest = {
            "type": "organizer_template_overlay",
            "template_repository": "https://github.com/HackApertus/zurich-galaxus",
            "template_commit": TEMPLATE,
            "source_commits": {"oblique": args.model, "galaxus_dataset": args.data,
                               "project_knowledge_graph": args.documents},
            "team": TEAM, "demo": args.demo, "files_sha256": {
                name: hashlib.sha256(content).hexdigest() for name, content in sorted(files.items())
            },
        }
        files["entry-manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
        target = contained(root, f"tmp/arca-handin/{args.name}")
        write_archive(files, target)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"{exc}\n")
    print(hashlib.sha256(target.read_bytes()).hexdigest(), target)


if __name__ == "__main__":
    main()
