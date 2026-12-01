#!/usr/bin/env python3
"""Plot papers citing AutoPhOT per year and the running total.

Uses the ADS/SciX API when ADS_API_TOKEN (or SCIX_API_TOKEN) is exported,
otherwise falls back to OpenAlex, matching update_readme_citations.py.
When a citing paper has an arXiv identifier, the identifier's YYMM prefix
is used as the first-submission month; otherwise the publication month is
used.  Writes figures/citations_over_time.{png,pdf} and a JSON record of
the yearly counts so the figure can be audited without re-querying.
"""

import json
import os
import re
import sys
import urllib.request
from collections import Counter
from datetime import date

try:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import AutoMinorLocator
except ImportError:
    # The conda build env does not carry matplotlib; skip rather than
    # block a release over a README figure.
    print("[citations] WARNING: matplotlib/numpy missing; figure skipped.")
    sys.exit(0)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(REPO_ROOT, "figures")

BIBCODE = "2022A&A...667A..62B"
OPENALEX_ID = "W4308595501"


def _publication_month(pub):
    """Parse YYYY-MM-DD/YYYY-MM-00/YYYY to a (year, month) pair."""
    parts = str(pub or "").split("-")
    if not parts or not parts[0]:
        return None
    try:
        year = int(parts[0])
    except ValueError:
        return None
    month = 1
    if len(parts) >= 2 and parts[1] not in ("", "0", "00"):
        try:
            month = int(parts[1])
        except ValueError:
            month = 1
    if not 1 <= month <= 12:
        month = 1
    return year, month


def _arxiv_month(identifier):
    """Return the first-submission month encoded in an arXiv identifier.

    New-style identifiers (YYMM.NNNNN) and old-style identifiers
    (archive/YYMMNNN) are assigned when version 1 is submitted.  The day
    is not encoded, but the annual figure only needs the month/year.
    """
    if not identifier:
        return None
    text = str(identifier).strip()

    # New style: arXiv:2510.00135 or https://arxiv.org/abs/2510.00135.
    m = re.search(r"(?<!\d)(\d{2})(0[1-9]|1[0-2])\.\d{4,5}(?:v\d+)?\b", text)
    if m:
        return 2000 + int(m.group(1)), int(m.group(2))

    # Old style: arXiv:astro-ph/0601023.  Years 91-99 are 1991-1999;
    # 00-07 are 2000-2007; the new style replaced them during 2007.
    m = re.search(
        r"[a-z-]+(?:\.[a-z]{2})?/(\d{2})(0[1-9]|1[0-2])\d{3}(?:v\d+)?\b",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        yy = int(m.group(1))
        year = 1900 + yy if yy >= 91 else 2000 + yy
        return year, int(m.group(2))

    # ADS alternate bibcode form: 2025arXiv251000135C.
    m = re.search(r"arxiv(\d{2})(0[1-9]|1[0-2])\d{5}", text, flags=re.IGNORECASE)
    if m:
        return 2000 + int(m.group(1)), int(m.group(2))
    return None


def _submission_or_publication_month(identifiers, pubdate):
    """Prefer the arXiv first-submission month; fall back to publication."""
    if isinstance(identifiers, str):
        identifiers = [identifiers]
    for ident in identifiers or []:
        if "arxiv" not in str(ident).lower():
            continue
        arxiv_month = _arxiv_month(ident)
        if arxiv_month is not None:
            return arxiv_month[0], arxiv_month[1], "arxiv_submission"
    pub_month = _publication_month(pubdate)
    if pub_month is None:
        return None
    return pub_month[0], pub_month[1], "publication"


def _get_json(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _months_from_ads(token, api_base):
    months = []
    start = 0
    while True:
        q = f"citations(bibcode:{BIBCODE})"
        url = (
            f"{api_base}/v1/search/query"
            f"?q={urllib.request.quote(q)}&rows=200&start={start}"
            "&fl=pubdate,identifier"
        )
        data = _get_json(url, {"Authorization": f"Bearer {token}"})
        docs = data["response"]["docs"]
        if not docs:
            break
        for d in docs:
            month = _submission_or_publication_month(
                d.get("identifier"), d.get("pubdate", "")
            )
            if month is not None:
                months.append(month)
        start += len(docs)
        if start >= int(data["response"]["numFound"]):
            break
    return months


def _months_from_openalex():
    months = []
    cursor = "*"
    while cursor:
        url = (
            "https://api.openalex.org/works"
            f"?filter=cites:{OPENALEX_ID}"
            "&select=publication_date,ids&per-page=200"
            f"&cursor={cursor}"
        )
        data = _get_json(url)
        for w in data["results"]:
            ids = w.get("ids") or {}
            month = _submission_or_publication_month(
                [ids.get("arxiv")], w.get("publication_date", "")
            )
            if month is not None:
                months.append(month)
        cursor = data["meta"].get("next_cursor")
    return months


def fetch_citing_months():
    if os.environ.get("SCIX_API_TOKEN"):
        return _months_from_ads(
            os.environ["SCIX_API_TOKEN"], "https://api.scixplorer.org"
        ), "SciX"
    if os.environ.get("ADS_API_TOKEN"):
        return _months_from_ads(
            os.environ["ADS_API_TOKEN"], "https://api.adsabs.harvard.edu"
        ), "ADS"
    return _months_from_openalex(), "OpenAlex"


def make_figure(months, out_base):
    # Monthly first-submission/publication dates are fetched so the same
    # data can drive finer binning later; the figure reports yearly totals.
    counts = Counter(y for y, _, _ in months)
    year_axis = list(range(min(counts), max(counts) + 1))
    per_year = [counts.get(y, 0) for y in year_axis]
    cumulative = np.cumsum(per_year)

    plt.rcParams.update(
        {
            "font.size": 7,
            "font.family": "sans-serif",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.plot(
        year_axis,
        cumulative,
        color="#1f78b4",
        marker="o",
        markersize=3.5,
        linewidth=1.4,
        zorder=3,
    )
    ax.annotate(
        str(int(cumulative[-1])),
        (year_axis[-1], cumulative[-1]),
        textcoords="offset points",
        xytext=(-4, 8),
        ha="right",
        fontsize=7,
        color="#1f78b4",
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Papers using AutoPhOT")
    ax.set_xticks(year_axis)
    ax.set_ylim(0, cumulative[-1] * 1.15)
    ax.xaxis.set_minor_locator(AutoMinorLocator(12))
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(which="minor", length=2)
    ax.text(
        0.98,
        0.03,
        f"Updated: {date.today().strftime('%d-%m-%Y')}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5,
        color="0.4",
    )
    fig.tight_layout()
    fig.savefig(out_base + ".png", dpi=300)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    return year_axis, per_year


def main():
    try:
        months, source = fetch_citing_months()
    except Exception as exc:
        print(f"[citations] WARNING: lookup failed ({exc}); figure unchanged.")
        return 0
    if not months:
        print(f"[citations] WARNING: {source} returned no citing papers.")
        return 0

    os.makedirs(FIG_DIR, exist_ok=True)
    out_base = os.path.join(FIG_DIR, "citations_over_time")
    year_axis, per_year = make_figure(months, out_base)

    basis_counts = Counter(basis for _, _, basis in months)
    record = {
        "source": source,
        "fetched": date.today().isoformat(),
        "total": len(months),
        "date_basis": (
            "arXiv first-submission month when an arXiv identifier is "
            "available; publication month otherwise"
        ),
        "date_basis_counts": dict(sorted(basis_counts.items())),
        "per_year": dict(zip(year_axis, per_year)),
    }
    with open(out_base + ".json", "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)

    print(
        f"[citations] {len(months)} citing papers ({source}; "
        f"{basis_counts.get('arxiv_submission', 0)} arXiv-dated), "
        f"figure written to {out_base}.png/.pdf"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
