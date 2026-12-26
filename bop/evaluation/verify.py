"""Compare BOP test CSVs with public Auto-6DPose submissions and reported metrics.

By default this is entirely offline. --online checks only the fixed list of
public submissions credited to the Auto-6DPose account. No login is used.
"""

import argparse
import csv
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import struct
from urllib.request import build_opener, HTTPRedirectHandler

from .__main__ import HEADER, sha, table

ROOT = Path(__file__).resolve().parent
SITE = "https://bop.felk.cvut.cz"
OWNER = "zhaoshouzhi2004"


def pose_digest(payload):
    """Canonical numeric equality in file order with the measured runtime excluded."""
    reader = csv.reader(io.StringIO(payload.decode("utf-8-sig")))
    if next(reader, []) != HEADER:
        raise ValueError("Unknown BOP header")
    digest = hashlib.sha256()
    for scene, image, oid, score, rotation, translation, seconds in reader:
        r, t = rotation.split(), translation.split()
        if len(r) != 9 or len(t) != 3:
            raise ValueError("Malformed BOP pose")
        digest.update(
            struct.pack(
                ">3q13d", int(scene), int(image), int(oid), float(score), *map(float, r + t)
            )
        )
    return digest.hexdigest()


class Direct(HTTPRedirectHandler):
    """Never follow links to a different host, sign-in page or account."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class PublicPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.fields = {}
        self.cells = []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.append(dict(attrs).get("href", ""))
        if tag == "tr":
            self.cells = []
        if tag in ("th", "td"):
            self.cell = []

    def handle_endtag(self, tag):
        if tag in ("th", "td") and self.cell is not None:
            self.cells.append(" ".join("".join(self.cell).split()))
            self.cell = None
        if tag == "tr" and len(self.cells) == 2:
            self.fields[self.cells[0].rstrip(":")] = self.cells[1]

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def refresh(record):
    """Stream a public CSV into SHA-256 only after matching owner, method and task."""
    direct = build_opener(Direct)
    submission = int(record["submission"])
    method = int(record["method"])
    dataset = record["dataset"]
    if not re.fullmatch("[a-z]+", dataset):
        raise ValueError("Invalid dataset name")
    with direct.open(f"{SITE}/sub_info/{submission}/", timeout=60) as response:
        page = PublicPage()
        page.feed(response.read().decode("utf-8"))
    if (
        page.fields.get("User") != OWNER
        or "/profile/1819/" not in page.links
        or f"/method_info/{method}/" not in page.links
        or page.fields.get("Dataset", "").lower().replace("-", "") != dataset
        or record["task"].lower() not in page.fields.get("Task", "").lower()
    ):
        raise ValueError(f"Owner, method or task mismatch for submission {submission}")
    for key, value in record["public_scores"].items():
        if key not in page.fields or float(page.fields[key]) != value:
            raise ValueError(f"Reported {key} changed for submission {submission}")
    pattern = rf"/media/subs/auto-6dpose[a-zA-Z0-9.-]*_{dataset}-test_[0-9a-fA-F-]+\.csv"
    links = [href for href in page.links if re.fullmatch(pattern, href)]
    if len(links) != 1:
        raise ValueError(f"No unambiguous public Auto-6DPose CSV for submission {submission}")
    digest = hashlib.sha256()
    with direct.open(SITE + links[0], timeout=100) as stream:
        first = stream.read(4096)
        if not first.startswith(",".join(HEADER).encode()):
            raise ValueError("Invalid BOP CSV response")
        digest.update(first)
        for part in iter(lambda: stream.read(1 << 20), b""):
            digest.update(part)
    if digest.hexdigest() != record["csv_sha256"]:
        raise ValueError(f"Remote checksum changed for submission {submission}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Configuration name from submissions.json")
    parser.add_argument("--task", choices=["detection", "localization"], required=True)
    parser.add_argument("--sets", nargs="+", help="Restrict to these datasets, e.g. lmo tless")
    parser.add_argument("--results", type=Path, help="Task ZIP, CSV or directory")
    parser.add_argument(
        "--online", action="store_true", help="Check the publisher's public pages and CSV digests"
    )
    parser.add_argument(
        "--ignore-time",
        action="store_true",
        help="Require numeric pose and score equality in original order",
    )
    args = parser.parse_args()
    available = json.loads((ROOT / "submissions.json").read_text())
    records = [
        r for r in available if r["config"] == args.config and r["task"].lower() == args.task
    ]
    if not records:
        parser.error("No verified submissions for the requested method and task")
    if args.ignore_time and args.results is None:
        parser.error("--ignore-time requires --results")
    requested = set(args.sets or [r["dataset"] for r in records])
    if requested - {r["dataset"] for r in records}:
        parser.error("Some requested submissions are absent from the verified manifest")
    failed = False
    for record in records:
        ds = record["dataset"]
        if ds not in requested:
            continue
        item = dict(dataset=ds, url=record["url"], public_scores=record["public_scores"])
        if args.online:
            refresh(record)
            item["remote_verified"] = True
        if args.results is not None:
            raw = table(args.results, ds)
            item["byte_identical"] = sha(raw) == record["csv_sha256"]
            item["numeric_pose_identical"] = pose_digest(raw) == record["pose_sha256"]
            failed |= not item["numeric_pose_identical" if args.ignore_time else "byte_identical"]
        print(json.dumps(item, sort_keys=True), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
