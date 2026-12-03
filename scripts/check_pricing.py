"""Verify live public pricing catalogs without making any model requests."""

import argparse
import json
from pathlib import Path
import time

from chameleon.models.pricing import load_catalog, lookup_price


def refresh_catalog(name, cache_dir):
    """Retry only this public read, retaining every observed failure in evidence."""
    attempts = []
    for attempt in range(1, 4):
        catalog = load_catalog(name, cache_dir, refresh=True)
        data = catalog.get("data", {})
        entries = data.get("data", []) if name == "openrouter" else data
        attempts.append({"attempt": attempt, "refresh_error": catalog.get("refresh_error"),
                         "model_entries": len(entries), "stale": catalog.get("stale")})
        if not catalog.get("refresh_error") and entries and not catalog.get("stale"):
            break
        if attempt < 3:
            time.sleep(1)
    return catalog, attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".release-test/evidence/pricing-probe.json"))
    args = parser.parse_args()
    report = {"model_requests": 0, "catalogs": [], "lookups": []}
    for name in ("openrouter", "litellm"):
        catalog, attempts = refresh_catalog(name, args.output.parent / "pricing-cache")
        data = catalog.get("data", {})
        entries = data.get("data", []) if name == "openrouter" else data
        report["catalogs"].append({key: catalog.get(key) for key in
                                   ("catalog", "source_url", "retrieved_at", "refresh_error", "stale")})
        report["catalogs"][-1]["model_entries"] = len(entries)
        report["catalogs"][-1]["attempts"] = attempts
        if catalog.get("refresh_error") or not entries:
            continue
        providers = ("openrouter",) if name == "openrouter" else ("openai", "anthropic", "gemini", "xai", "mistral")
        for provider in providers:
            # These are catalog contract examples, not a claim that a retired
            # model can still serve requests or that the catalog is an invoice.
            models = [entry["id"] for entry in entries if isinstance(entry, dict) and "id" in entry] if name == "openrouter" else [
                key for key, entry in entries.items() if isinstance(entry, dict) and entry.get("litellm_provider") == provider]
            matched = next((price for model in sorted(models)
                            if (price := lookup_price(provider, model, catalog)).get("status") == "catalog"), None)
            report["lookups"].append({"provider": provider, "matched": matched})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    passed = (len(report["lookups"]) == 6
              and all(row["matched"] is not None for row in report["lookups"])
              and all(row["refresh_error"] is None and not row["stale"] for row in report["catalogs"]))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
