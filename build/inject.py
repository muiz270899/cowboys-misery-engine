#!/usr/bin/env python3
"""
inject.py — Cowboys Misery Engine build step 5 (reconstruction).

Inlines the computed data from build/sample-output.json (produced by
compute.py) into the app template and writes the deployable index.html.

How the shipped app is put together (verified by inspection): all data the
page renders lives in a single JSON blob inside

    <script id="data" type="application/json"> ... </script>

and the page's script does
`JSON.parse(document.getElementById('data').textContent)` and renders
everything (hero stats, tables, charts) from it. The template used here,
build/template.html, is the shipped project-root index.html with exactly
that blob factored out and replaced by the placeholder
`__MISERY_DATA_JSON__` (one occurrence). inject.py substitutes the computed
JSON for the placeholder.

What inject.py does NOT regenerate: the static prose around the app —
it is template text, exactly as in the original build (whose template
originally carried a stale 19,165-unit figure in its og:description from
an earlier draft, long after the data had settled at 18,284). The prose
figure "18,284 misery units" in the Fan Ledger paragraph is likewise
static. After writing, inject.py verifies the injected blob against
sample-output.json and warns if the static prose figure disagrees with
the computed Dallas total (i.e. the prose would need a manual edit).

Provenance note (2026-12-03): build/sample-output.json now holds the
shipped dataset itself, extracted verbatim from the published page's
data blob, so template + sample-output reproduce the shipped index.html
byte for byte. compute.py remains a reconstruction of the methodology
from the published description; its independent re-fit of the
win-probability curve lands about 0.2% off the shipped totals (Dallas
18,249 vs 18,284), because the original build's exact fitting sample is
not available. The shipped dataset is canonical.

Usage:
    python3 inject.py [--data sample-output.json] [--template template.html]
                      [--output index.html]

Defaults: data/template are read from this script's directory; output
defaults to build/index.html so the shipped project-root index.html is
never overwritten unless explicitly requested with --output.
"""

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLACEHOLDER = "__MISERY_DATA_JSON__"
DATA_TAG = '<script id="data" type="application/json">'


def extract_blob(html):
    i = html.index(DATA_TAG) + len(DATA_TAG)
    j = html.index("</script>", i)
    return html[i:j]


def fmt(n):
    return f"{int(round(n)):,}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=os.path.join(HERE, "sample-output.json"))
    ap.add_argument("--template", default=os.path.join(HERE, "template.html"))
    ap.add_argument("--output", default=os.path.join(HERE, "index.html"))
    args = ap.parse_args()

    with open(args.data) as f:
        data = json.load(f)
    with open(args.template) as f:
        template = f.read()
    if template.count(PLACEHOLDER) != 1:
        print(f"ERROR: template must contain exactly one {PLACEHOLDER}")
        return 1

    html = template.replace(PLACEHOLDER, json.dumps(data, separators=(",", ":")))
    with open(args.output, "w") as f:
        f.write(html)
    print(f"wrote {args.output} ({len(html)} chars)")

    # ---- verification: re-read the written file and check the headlines --
    written = open(args.output).read()
    blob = json.loads(extract_blob(written))
    dal = blob["teams"]["DAL"]
    checks = [
        ("wp_params", blob["wp_params"], data["wp_params"]),
        ("meta.dallas_games", blob["meta"]["dallas_games"],
         data["meta"]["dallas_games"]),
        ("DAL record", (dal["wins"], dal["losses"], dal["ties"]),
         (data["teams"]["DAL"]["wins"], data["teams"]["DAL"]["losses"],
          data["teams"]["DAL"]["ties"])),
        ("DAL pain", round(dal["pain"], 1),
         round(data["teams"]["DAL"]["pain"], 1)),
        ("DAL lost_after_90", dal["lost_after_90"],
         data["teams"]["DAL"]["lost_after_90"]),
        ("DAL national", dal["national"], data["teams"]["DAL"]["national"]),
        ("DAL CMI", dal["CMI"], data["teams"]["DAL"]["CMI"]),
        ("DAL CMI_rank", dal["CMI_rank"], data["teams"]["DAL"]["CMI_rank"]),
        ("worst loss #1", (blob["dal_worst"][0]["opp"],
                           blob["dal_worst"][0]["pain"]),
         (data["dal_worst"][0]["opp"], data["dal_worst"][0]["pain"])),
        ("dal_seasons rows", len(blob["dal_seasons"]),
         len(data["dal_seasons"])),
        ("teams", len(blob["teams"]), len(data["teams"])),
    ]
    ok = True
    for name, got, want in checks:
        status = "OK " if got == want else "MISMATCH"
        ok = ok and got == want
        print(f"  [{status}] {name}: {got}")
    prose = re.search(r"([\d,]+) misery units", written)
    if prose:
        agree = prose.group(1) == fmt(dal["pain"])
        print(f"  [{'OK ' if agree else 'STALE'}] static prose figure: "
              f"{prose.group(1)} misery units (computed Dallas total: "
              f"{fmt(dal['pain'])}; prose is static template text and is "
              f"not regenerated)")
    print("verification:", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
