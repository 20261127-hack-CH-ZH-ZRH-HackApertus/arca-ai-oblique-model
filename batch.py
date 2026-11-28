"""Classify the private Galaxus splits and assemble a complete Kaggle submission."""

import argparse
import base64
import csv
import ipaddress
import json
import os
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from config import batch_token
from contract import CATALOG_FIELDS as METADATA, CLASSES, validate_labels


FIELDS = ("image_id", *CLASSES)
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_REPLY_BYTES = 64 * 1024


@dataclass(frozen=True)
class Photo:
    image_id: str
    image: Path
    metadata: dict[str, str]


def read_csv(path, required, *, exact=False):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        headers = reader.fieldnames or []
        if len(set(headers)) != len(headers) or not set(required) <= set(headers):
            raise ValueError(f"{path.name}: missing or duplicate columns")
        if exact and list(required) != headers:
            raise ValueError(f"{path.name}: expected the official header and column order")
        ids = set()
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path.name}: malformed CSV row {reader.line_num}")
            image_id = row["image_id"]
            if not image_id or image_id != image_id.strip() or image_id in ids:
                raise ValueError(f"{path.name}: invalid or duplicate image ID at row {reader.line_num}")
            ids.add(image_id)
            yield row
        if not ids:
            raise ValueError(f"{path.name}: no rows")


def read_predictions(path):
    return {row["image_id"]: validate_labels({key: row[key] for key in CLASSES})
            for row in read_csv(path, FIELDS, exact=True)}


def local_image(manifest, image_path, split):
    base = manifest.resolve(strict=True).parent
    split_dir = base / f"{split}_images"
    relative = Path(image_path)
    if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != (split_dir.name,):
        raise ValueError(f"{split} image path is outside its split")
    resolved = (base / relative).resolve(strict=True)
    if not resolved.is_relative_to(split_dir) or not resolved.is_file():
        raise ValueError(f"{split} image path is outside its split or missing")
    if resolved.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError(f"{split} image is not a JPEG or PNG")
    return resolved


def read_photos(manifest, split):
    result = {}
    for row in read_csv(manifest, ("image_id", "image_path")):
        image = local_image(manifest, row["image_path"], split)
        metadata = {field: row[field] for field in METADATA if row.get(field)}
        result[row["image_id"]] = Photo(row["image_id"], image, metadata)
    return result


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def classify_endpoint(base):
    parts = urlsplit(base)
    if not parts.hostname or parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise ValueError("endpoint must be a base URL without credentials, query or fragment")
    try:
        loopback = ipaddress.ip_address(parts.hostname).is_loopback
    except ValueError:
        loopback = parts.hostname == "localhost"
    if parts.scheme != "https" and not (loopback and parts.scheme == "http"):
        raise ValueError("use HTTPS for private image uploads, or HTTP on loopback")
    return base.rstrip("/") + "/v1/classify"


def request_prediction(request, timeout):
    opener = build_opener(NoRedirect)
    for attempt in range(3):
        try:
            with opener.open(request, timeout=timeout) as reply:
                return reply.read(MAX_REPLY_BYTES + 1)
        except HTTPError as exc:
            status = exc.code
            exc.close()
            if status not in {429, 502, 503, 504} or attempt == 2:
                raise RuntimeError(f"classifier returned HTTP {status}") from None
        except (TimeoutError, URLError) as exc:
            if attempt == 2:
                raise RuntimeError(f"classifier connection failed ({type(exc).__name__})") from None
        time.sleep(2 ** attempt)
    raise RuntimeError("classifier retries exhausted")


def classify(photo, endpoint, token, timeout):
    with photo.image.open("rb") as stream:
        data = stream.read(MAX_IMAGE_BYTES + 1)
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("image is empty or exceeds the upload limit")
    payload = {"image_base64": base64.b64encode(data).decode("ascii"), "metadata": photo.metadata}
    req = Request(endpoint, data=json.dumps(payload).encode(), method="POST",
                  headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
    raw = request_prediction(req, timeout)
    if len(raw) > MAX_REPLY_BYTES:
        raise ValueError("classifier response exceeds size limit")
    response = json.loads(raw)
    if not isinstance(response, dict):
        raise ValueError("expected a classifier response object")
    return validate_labels(response.get("labels"))


def infer(photos, predict, workers):
    predictions = {}
    photos = iter(photos)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        try:
            while True:
                while len(pending) < workers:
                    photo = next(photos, None)
                    if photo is None:
                        break
                    pending[pool.submit(predict, photo)] = photo.image_id
                if not pending:
                    break
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    predictions[pending.pop(future)] = validate_labels(future.result())
        finally:
            for future in pending:
                future.cancel()
    return predictions


def publish(output, sample, predictions):
    if predictions.keys() != sample.keys():
        raise ValueError("predictions do not cover the exact sample IDs")
    stream = tempfile.NamedTemporaryFile(dir=output.parent, prefix=".oblique-", delete=False,
                                         mode="w", newline="", encoding="utf-8")
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for image_id in sample:
                writer.writerow({"image_id": image_id, **validate_labels(predictions[image_id])})
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def dev_predictions(previous, dev_ids, sample):
    prior = read_predictions(previous)
    if prior.keys() != dev_ids and prior.keys() != sample.keys():
        raise ValueError("reused CSV must cover exactly the dev IDs or the full sample")
    return {key: prior[key] for key in dev_ids}


def run(args, predict):
    if not 1 <= args.workers <= 32:
        raise ValueError("workers must be between 1 and 32")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError("choose a new submission path")
    sample = read_predictions(args.sample)
    dev_ids = {row["image_id"] for row in read_csv(args.dev, ("image_id",))}
    final_ids = sample.keys() - dev_ids
    if not dev_ids <= sample.keys() or not final_ids:
        raise ValueError("dev IDs must form a proper subset of the sample")
    photos = {}
    if args.reuse_dev:
        predictions = dev_predictions(args.reuse_dev, dev_ids, sample)
    else:
        predictions = {}
        photos = read_photos(args.dev, "dev")
        if photos.keys() != dev_ids:
            raise ValueError("dev manifest changed during preparation")
    if args.final:
        final = read_photos(args.final, "final")
        if final.keys() != final_ids:
            raise ValueError("final manifest must match the sample IDs outside dev")
        photos.update(final)
    else:
        predictions.update({key: sample[key] for key in final_ids})
    predictions.update(infer(photos.values(), predict, args.workers))
    publish(args.output, sample, predictions)
    return len(dev_ids), len(final_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True, help="official sample_submission.csv")
    parser.add_argument("--dev", type=Path, required=True, help="official dev.csv")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--final", type=Path, help="released final.csv")
    mode.add_argument("--dev-only", action="store_true", help="copy the sample's final placeholders")
    parser.add_argument("--reuse-dev", type=Path, help="reuse earlier valid dev predictions")
    parser.add_argument("--endpoint", required=True, help="private Oblique service base URL")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=120, help="request timeout in seconds")
    parser.add_argument("--output", type=Path, required=True, help="new file in a private directory")
    args = parser.parse_args()
    try:
        if args.timeout <= 0:
            raise ValueError("timeout must be positive")
        endpoint = classify_endpoint(args.endpoint)
        token = batch_token()
        dev, final = run(args, lambda photo: classify(photo, endpoint, token, args.timeout))
    except (ValueError, TypeError, RuntimeError, OSError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    status = "final_predictions" if args.final else "dev_only_final_placeholders"
    print(f"mode={status} dev_rows={dev} final_rows={final} total_rows={dev + final}")


if __name__ == "__main__":
    main()
