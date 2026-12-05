"""Bounded public-source retrieval and primary bibliographic metadata extraction."""

import hashlib
import html
import json
import re
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import UTC, datetime
from difflib import SequenceMatcher
from html.parser import HTMLParser
from pathlib import Path

from lidar_debias.literature.review import cutoff_status, date_parts


def normalized_title(value):
    return re.sub(r"[^a-z0-9]", "", html.unescape(re.sub(r"<[^>]+>", "", value)).lower())


def retrieve(url: str, destination: Path, limit=16 * 1024 * 1024):
    if not url.startswith("https://"):
        raise ValueError("Only HTTPS public source requests are accepted")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        content = destination.read_bytes()
        return content, {
            "url": url,
            "cached": True,
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
        }
    error = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "LiDAR-Debias-Literature-Review/phase002 (public metadata only)"
                },
            )
            with urllib.request.urlopen(request, timeout=35) as response:
                content = response.read(limit + 1)
                status = response.status
                mime = response.headers.get("Content-Type", "")
            if len(content) > limit:
                raise ValueError("Source exceeds retrieval size limit")
            destination.write_bytes(content)
            return content, {
                "url": url,
                "cached": False,
                "status": status,
                "mime": mime,
                "retrieved_utc": datetime.now(UTC).isoformat(),
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        except (OSError, ValueError) as exc:
            error = exc
            if attempt < 2:
                time.sleep(1 + attempt)
    raise RuntimeError(f"{url}: {error}")


class CitationHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.meta = defaultdict(list)

    def handle_starttag(self, tag, attributes):
        fields = dict(attributes)
        if tag.lower() == "meta":
            key = fields.get("name", fields.get("property", "")).lower()
            if "content" in fields:
                self.meta[key].append(html.unescape(fields["content"]))


def bib_fields(source):
    """Parse braced/quoted fields without executing TeX or third-party code."""
    values = {}
    for match in re.finditer(r"(?:^|[,\n])\s*(\w+)\s*=\s*([\{\"])", source):
        name, opening = match.groups()
        start, depth, index = match.end(), 1, match.end()
        while index < len(source):
            char = source[index]
            if index and source[index - 1] == "\\":
                index += 1
                continue
            if opening == "{" and char == "{":
                depth += 1
            if (opening == "{" and char == "}") or (opening == '"' and char == '"'):
                depth -= 1
                if depth == 0:
                    values[name.lower()] = html.unescape(source[start:index])
                    break
            index += 1
    return values


def parse_primary_html(content, url):
    source = content.decode("utf-8", errors="replace")
    parser = CitationHTML()
    parser.feed(source)
    meta = parser.meta

    def first(*keys):
        return next((meta[key][0] for key in keys if meta.get(key)), "")

    bib = bib_fields(html.unescape(re.sub(r"<[^>]+>", "\n", source)))
    title = first("citation_title", "dc.title") or bib.get("title", "")
    authors = meta.get("citation_author", []) or meta.get("dc.creator", [])
    if not authors and bib.get("author"):
        authors = re.split(r"\s+and\s+", bib["author"])
    date = first("citation_publication_date", "citation_date", "dc.date") or bib.get("year", "")
    year_match = re.search(r"(?:19|20)\d{2}", date)
    venue = first("citation_journal_title", "citation_conference_title", "citation_inbook_title")
    venue = venue or bib.get("booktitle", bib.get("journal", ""))
    if "arxiv.org" in url and not venue:
        venue = "arXiv preprint (publication venue not inferred)"
    abstract_match = re.search(
        r'<blockquote[^>]*class="abstract[^>]*>(.*?)</blockquote>', source, re.S
    )
    if not abstract_match:
        abstract_match = re.search(r'<div[^>]*id="abstract"[^>]*>(.*?)</div>', source, re.S)
    abstract = (
        html.unescape(re.sub(r"<[^>]+>", " ", abstract_match.group(1))).strip()
        if abstract_match
        else ""
    )
    return {
        "title": re.sub(r"[{}]", "", title).strip(),
        "authors": authors,
        "year": int(year_match.group()) if year_match else None,
        "publication_date_source": date,
        "venue": venue,
        "doi": first("citation_doi") or bib.get("doi", ""),
        "official_url": url,
        "abstract": re.sub(r"\s+", " ", abstract),
        "pdf_url": first("citation_pdf_url"),
    }


def crossref_metadata(message):
    dates = {
        key: message.get(key, {}).get("date-parts", [])
        for key in ("published-online", "published-print", "published", "issued")
    }
    date = next((v[0] for v in dates.values() if v), [])
    title = html.unescape(message.get("title", [""])[0])
    if message.get("subtitle"):
        title += ": " + html.unescape(message["subtitle"][0])
    return {
        "title": title,
        "authors": [
            " ".join(filter(None, (a.get("given"), a.get("family")))) or a.get("name", "")
            for a in message.get("author", [])
        ],
        "year": date[0] if date else None,
        "publication_date_source": dates,
        "venue": message.get("container-title", [""])[0] if message.get("container-title") else "",
        "doi": message.get("DOI", ""),
        "official_url": message.get("URL", ""),
        "abstract": html.unescape(re.sub(r"<[^>]+>", " ", message.get("abstract", ""))),
        "pdf_url": next(
            (
                link["URL"]
                for link in message.get("link", [])
                if link.get("content-type") == "application/pdf"
            ),
            "",
        ),
    }


def verify_seed(seed, cache):
    identifier = seed["id"]
    evidence = []
    queries = []
    if seed.get("url"):
        try:
            content, record = retrieve(seed["url"], cache / f"{identifier}_primary.html")
            evidence.append(record)
            metadata = parse_primary_html(content, seed["url"])
            if seed.get("doi") and not metadata["doi"]:
                metadata["doi"] = seed["doi"]
        except RuntimeError as exc:
            metadata = {}
            evidence.append({"url": seed["url"], "error": str(exc)})
    else:
        metadata = {}
    if not metadata.get("title") or not metadata.get("authors") or not metadata.get("year"):
        if seed.get("doi"):
            url = "https://api.crossref.org/works/" + urllib.parse.quote(seed["doi"], safe="")
        else:
            url = "https://api.crossref.org/works?" + urllib.parse.urlencode(
                {"query.title": seed["title"], "rows": 5}
            )
        try:
            content, record = retrieve(url, cache / f"{identifier}_crossref.json")
            evidence.append(record)
            response = json.loads(content)["message"]
            if "items" in response:
                queries.append(
                    {
                        "source": "Crossref",
                        "query": seed["title"],
                        "available_result_count": response.get("total-results"),
                        "visible_results": len(response["items"]),
                        "url": url,
                    }
                )
                options = sorted(
                    response["items"],
                    key=lambda row: SequenceMatcher(
                        None,
                        normalized_title(seed["title"]),
                        normalized_title(row.get("title", [""])[0]),
                    ).ratio(),
                    reverse=True,
                )
                response = options[0] if options else {}
            else:
                queries.append(
                    {
                        "source": "Crossref DOI lookup",
                        "query": seed["doi"],
                        "available_result_count": 1,
                        "visible_results": 1,
                        "url": url,
                    }
                )
            candidate = crossref_metadata(response)
            if candidate["title"]:
                metadata = candidate
        except (RuntimeError, ValueError) as exc:
            evidence.append({"url": url, "error": str(exc)})
    similarity = SequenceMatcher(
        None, normalized_title(seed["title"]), normalized_title(metadata.get("title", ""))
    ).ratio()
    cutoff = cutoff_status(date_parts(metadata.get("publication_date_source", "")))
    verified = bool(
        metadata.get("title")
        and metadata.get("authors")
        and metadata.get("year")
        and metadata.get("venue")
        and similarity >= 0.86
        and cutoff == "WITHIN_CUTOFF"
    )
    return {
        **seed,
        "metadata": metadata,
        "title_similarity": similarity,
        "bibliography_verified": verified,
        "cutoff_status": cutoff,
        "evidence": evidence,
        "search_queries": queries,
        "verification_status": "VERIFIED_METADATA_REQUIRES_CONTENT_SCREENING"
        if verified
        else "MANUAL_RESOLUTION_REQUIRED",
    }
