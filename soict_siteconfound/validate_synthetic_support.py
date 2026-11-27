"""Known-truth validation cases for CABV support decisions."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

try:
    from .identifiability_certificate import support_certificate
except ImportError:  # pragma: no cover
    from identifiability_certificate import support_certificate


def registry(cells):
    rows = []
    for site, label, count in cells:
        for index in range(count):
            token = f"{site}-{label}-{index}"
            rows.append({"slide_id": token, "patient_id": token,
                         "tss": site, "label": label})
    return pd.DataFrame(rows)


SCENARIOS = {
    "full_2x3": {
        "cells": [(site, label, 5) for site in "ABC" for label in (0, 1)],
        "expected": {"positivity_coverage": 1.0,
                     "any_within_site_contrast_identifiable": True,
                     "full_site_label_target_support_complete": True},
    },
    "perfectly_nested": {
        "cells": [("A", 0, 5), ("B", 0, 5), ("C", 1, 5), ("D", 1, 5)],
        "expected": {"positivity_coverage": 0.5,
                     "normalized_site_label_information": 1.0,
                     "any_within_site_contrast_identifiable": False,
                     "full_site_label_target_support_complete": False},
    },
    "partial_overlap": {
        "cells": [("A", 0, 5), ("A", 1, 5), ("B", 0, 5), ("C", 1, 5)],
        "expected": {"positivity_coverage": 2 / 3,
                     "any_within_site_contrast_identifiable": True,
                     "full_site_label_target_support_complete": False},
    },
    "three_class_nested": {
        "cells": [("A", 0, 5), ("B", 1, 5), ("C", 2, 5)],
        "expected": {"positivity_coverage": 1 / 3,
                     "normalized_site_label_information": 1.0,
                     "any_within_site_contrast_identifiable": False},
    },
}


def main(out="soict_siteconfound/results/synthetic_certificate_validation.json"):
    report = {}
    for name, scenario in SCENARIOS.items():
        result = support_certificate(registry(scenario["cells"]))
        checks = {}
        for key, expected in scenario["expected"].items():
            actual = result[key]
            passed = abs(actual - expected) < 1e-12 if isinstance(expected, float) else actual == expected
            checks[key] = {"expected": expected, "actual": actual, "passed": passed}
        report[name] = {"passed": all(item["passed"] for item in checks.values()),
                        "checks": checks}
    report["all_passed"] = all(item["passed"] for key, item in report.items()
                                  if key != "all_passed")
    destination = Path(out); destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
