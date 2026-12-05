"""Retrieve public documentation/source text for inspection;never import or execute it."""

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

from lidar_debias.literature.sources import retrieve

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "outputs/phase_002b/sources"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if (ROOT / "reports/phase_002b/ACCEPTANCE.json").exists():
        raise FileExistsError("Preserve completed review")
    commit = "4a098f4474320f103f14cdc08a13ac69ea20862f"
    url = (
        "https://raw.githubusercontent.com/Soufnex/WorkLiDAR201/"
        + commit
        + "/WorkLiDAR-201%20Collection.zip"
    )
    data, meta = retrieve(url, DEST / "acquisition_source_container.zip")
    entries = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if archive.testzip():
            raise ValueError("Source container CRC failure")
        for item in archive.infolist():
            path = Path(item.filename)
            if item.is_dir() or path.is_absolute() or ".." in path.parts:
                continue
            if path.suffix.lower() not in {".js", ".py", ".md", ".json", ".txt", ".cff"}:
                continue
            if item.file_size > 2 * 1024 * 1024:
                raise ValueError("Unexpectedly large source member")
            content = archive.read(item)
            target = DEST / "acquisition" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            entries.append(
                {
                    "member": item.filename,
                    "bytes": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
    manual_url = "https://cdn.robosense.cn/20220629181832_42540.pdf"
    manual, manual_meta = retrieve(manual_url, DEST / "RS_HELIOS_16P_manual.pdf")
    import pymupdf

    document = pymupdf.open(stream=manual, filetype="pdf")
    text = "\n\n".join(
        f"=== PDF PAGE {i + 1} ===\n{page.get_text()}" for i, page in enumerate(document)
    )
    (DEST / "RS_HELIOS_16P_manual.txt").write_text(text, encoding="utf-8")
    provenance = {
        "acquisition": meta,
        "members": entries,
        "manual": manual_meta,
        "third_party_code_executed": False,
        "dataset_reconstruction_executed": False,
    }
    (DEST / "retrieval_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"source_members": entries, "manual_pages": len(document)}, indent=2))


if __name__ == "__main__":
    main()
