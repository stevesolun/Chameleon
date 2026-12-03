"""Verify live public pricing catalogs without making any model requests."""

import argparse
import json
from pathlib import Path

from chameleon.models.pricing import load_catalog, lookup_price


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".release-test/evidence/pricing-probe.json"))
    args = parser.parse_args()
    report = {"model_requests": 0, "catalogs": [], "lookups": []}
    for name in ("openrouter", "litellm"):
        catalog = load_catalog(name, args.output.parent / "pricing-cache", refresh=True)
        data = catalog.get("data", {})
        entries = data.get("data", []) if name == "openrouter" else data
        report["catalogs"].append({key: catalog.get(key) for key in
                                   ("catalog", "source_url", "retrieved_at", "refresh_error", "stale")})
        report["catalogs"][-1]["model_entries"] = len(entries)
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
