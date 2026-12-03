"""Check the release documentation's links, local anchors and screenshot files.

External requests are opt-in. Inaccessible/rate-limited sites are reported as
unverified, never successful; confirmed missing pages and local defects fail.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen


LINK = re.compile(r"!?\[[^\]\n]*\]\(<?([^\s)>]+)>?(?:\s+\"[^\"]*\")?\)")


def prose_lines(text):
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            kind = marker.group(1)[0]
            fence = None if fence == kind else kind if fence is None else fence
            continue
        if fence is None:
            yield number, line


def anchors(path):
    found, counts = set(), {}
    text = path.read_text(encoding="utf-8")
    for _, line in prose_lines(text):
        heading = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if heading:
            title = re.sub(r"<[^>]*>", "", heading.group(1)).lower()
            slug = re.sub(r"[^\w\- ]", "", title).replace(" ", "-")
            count = counts.get(slug, 0)
            found.add(slug if count == 0 else f"{slug}-{count}")
            counts[slug] = count + 1
        found.update(re.findall(r"\b(?:id|name)=[\"']([^\"']+)[\"']", line))
    return found


def documentation_files(root):
    return [p for p in [root / "README.md", root / "CONTRIBUTING.md",
                       *sorted((root / "docs").rglob("*.md")),
                       root / "tests/browser/README.md"] if p.is_file()]


def local_links(root):
    root = Path(root).resolve()
    records = []
    for source in documentation_files(root):
        for number, line in prose_lines(source.read_text(encoding="utf-8")):
            for match in LINK.finditer(line):
                url = match.group(1)
                record = {"file": str(source.relative_to(root)), "line": number, "url": url}
                parsed = urlsplit(url)
                if parsed.scheme in ("https", "http"):
                    record.update(kind="external", status="not_checked")
                elif parsed.scheme == "mailto":
                    record.update(kind="email", status="not_checked")
                elif parsed.scheme:
                    record.update(kind="unsupported", status="unverified")
                else:
                    path = (source.parent / unquote(parsed.path)).resolve() if parsed.path else source
                    record.update(kind="local", status="passed")
                    if not path.exists():
                        record.update(status="failed", reason="Missing local file or image")
                    elif parsed.fragment and path.suffix.lower() == ".md":
                        if unquote(parsed.fragment) not in anchors(path):
                            record.update(status="failed", reason="Missing Markdown heading anchor")
                    if match.group(0).startswith("![") and path.is_file():
                        signature = path.read_bytes()[:16]
                        if path.suffix.lower() == ".png" and not signature.startswith(b"\x89PNG\r\n\x1a\n"):
                            record.update(status="failed", reason="Invalid PNG screenshot")
                records.append(record)
    return records


def check_external(url):
    parsed = urlsplit(url)
    if parsed.hostname in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        return {"status": "not_checked", "reason": "Local service example"}
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 Chameleon-Documentation-Check"})
    try:
        with urlopen(request, timeout=15) as response:
            # A GET verifies the document endpoint; external HTML fragment
            # behavior may depend on JavaScript and is not asserted here.
            response.read(1)
            result = {"status": "passed", "http_status": response.status, "final_url": response.url}
            if parsed.fragment:
                result["fragment_status"] = "not_checked"
            return result
    except HTTPError as exc:
        return {"status": "failed" if exc.code in (404, 410) else "unverified",
                "http_status": exc.code, "reason": "HTTP request rejected"}
    except (URLError, TimeoutError, OSError) as exc:
        return {"status": "unverified", "reason": type(exc).__name__}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--strict-external", action="store_true", help="Also fail on unverified external links")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    records = local_links(args.root)
    if args.external:
        urls = sorted({row["url"] for row in records if row["kind"] == "external"})
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = dict(zip(urls, pool.map(check_external, urls)))
        for record in records:
            if record["kind"] == "external":
                record.update(results[record["url"]])
    counts = {status: sum(row["status"] == status for row in records)
              for status in ("passed", "failed", "unverified", "not_checked")}
    report = {"checked_at": datetime.now(timezone.utc).isoformat(), "external_enabled": args.external,
              "counts": counts, "links": records}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(bool(counts["failed"] or (args.strict_external and counts["unverified"])))


if __name__ == "__main__":
    raise SystemExit(main())
