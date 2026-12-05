"""Targeted public literature access for Phase 002B;not an experiment."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lidar_debias.literature.sources import retrieve, verify_seed

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_002b/literature"
PDFS = {
    "B001": "https://proceedings.mlr.press/v155/frossard21a/frossard21a.pdf",
    "B002": "https://arxiv.org/pdf/2210.05896",
    "B003": "https://arxiv.org/pdf/2301.00970",
    "B004": "https://openreview.net/pdf/b40dee0214a4ff04cbcdfb95e9e8c675cea7941f.pdf",
    "B007": "https://arxiv.org/pdf/2503.15087",
    "B009": "https://openaccess.thecvf.com/content/WACV2025/papers/Kong_Calib3D_Calibrating_Model_Preferences_for_Reliable_3D_Scene_Understanding_WACV_2025_paper.pdf",
    "B010": "https://arxiv.org/pdf/2512.08653",
    "B011": "https://arxiv.org/pdf/2512.12410",
    "B012": "https://arxiv.org/pdf/2106.07545",
}


def process(seed):
    import pymupdf

    row = verify_seed(seed, OUT / "metadata")
    pdf = PDFS.get(seed["id"], row["metadata"].get("pdf_url", ""))
    if pdf:
        pdf = pdf.replace("http://", "https://", 1)
        try:
            content, access = retrieve(pdf, OUT / f"{seed['id']}.pdf", limit=32 * 1024 * 1024)
            if content.startswith(b"%PDF"):
                doc = pymupdf.open(stream=content, filetype="pdf")
                text = "\n\n".join(
                    f"=== PDF PAGE {i + 1} ===\n{page.get_text()}" for i, page in enumerate(doc)
                )
                (OUT / f"{seed['id']}.txt").write_text(text, encoding="utf-8")
                row["fulltext_access"] = {
                    **access,
                    "format": "PDF",
                    "pages": len(doc),
                    "reading_status": "RETRIEVED_NOT_AUTOMATICALLY_REVIEWED",
                }
            else:
                row["fulltext_access"] = {**access, "format": "ACCESS_RESPONSE_NOT_FULL_TEXT"}
        except (RuntimeError, ValueError) as exc:
            row["fulltext_access"] = {"url": pdf, "error": str(exc)}
    (OUT / f"{seed['id']}_record.json").write_text(
        json.dumps(row, indent=2) + "\n", encoding="utf-8"
    )
    return row


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if (ROOT / "reports/phase_002b/ACCEPTANCE.json").exists():
        raise FileExistsError("Preserve completed review")
    seeds = json.loads(
        (ROOT / "configs/phase_002b_reference_seeds.json").read_text(encoding="utf-8")
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(process, seeds))
    (OUT / "verification.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        meta = row["metadata"]
        print(
            row["id"],
            row["bibliography_verified"],
            meta.get("year"),
            meta.get("title"),
            meta.get("doi"),
            meta.get("venue"),
            flush=True,
        )
