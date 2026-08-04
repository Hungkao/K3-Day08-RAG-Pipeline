"""Task 8 — PageIndex vectorless retrieval fallback.

Before using this module, create an API key at https://dash.pageindex.ai/api-keys
and put it in ``.env`` as ``PAGEINDEX_API_KEY=...``.  Document IDs are cached so
that the same corpus is not uploaded again on every application restart.
"""

import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "")
STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"
DOC_IDS_FILE = Path(__file__).parent.parent / "data" / "pageindex_doc_ids.json"
POLL_INTERVAL_SECONDS = 2
POLL_TIMEOUT_SECONDS = 60


def _get_client():
    """Create the cloud client only when PageIndex is actually needed."""
    if not PAGEINDEX_API_KEY:
        return None

    try:
        from pageindex import PageIndexClient
    except ImportError as exc:
        raise RuntimeError("Missing dependency: run `pip install pageindex`.") from exc

    return PageIndexClient(api_key=PAGEINDEX_API_KEY)


def _load_doc_ids() -> dict[str, str]:
    if not DOC_IDS_FILE.exists():
        return {}
    try:
        data = json.loads(DOC_IDS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_doc_ids(doc_ids: dict[str, str]) -> None:
    DOC_IDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    DOC_IDS_FILE.write_text(
        json.dumps(doc_ids, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _wait_until_ready(client: Any, doc_id: str) -> bool:
    """Wait until PageIndex finishes building the document tree."""
    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if client.is_retrieval_ready(doc_id):
            return True
        time.sleep(POLL_INTERVAL_SECONDS)
    return False


def upload_documents() -> dict[str, str]:
    """Upload standardized documents and return ``{path: doc_id}``.

    PageIndex's current Python SDK accepts Markdown files, which lets us retain
    the headings that form its document tree. Existing cached IDs are reused.
    """
    client = _get_client()
    if client is None:
        print("PageIndex skipped: PAGEINDEX_API_KEY is not configured.")
        return {}

    markdown_files = sorted(STANDARDIZED_DIR.rglob("*.md"))
    if not markdown_files:
        print(f"PageIndex skipped: no Markdown documents in {STANDARDIZED_DIR}.")
        return {}

    doc_ids = _load_doc_ids()
    for markdown_file in markdown_files:
        key = str(markdown_file.relative_to(STANDARDIZED_DIR)).replace("\\", "/")
        if key in doc_ids:
            continue

        response = client.submit_document(str(markdown_file))
        doc_id = response.get("doc_id") or response.get("id")
        if not doc_id:
            raise RuntimeError(f"PageIndex did not return a doc_id for {markdown_file.name}.")
        doc_ids[key] = str(doc_id)
        _save_doc_ids(doc_ids)
        print(f"Uploaded: {key} -> {doc_id}")

    return doc_ids


def _poll_retrieval(client: Any, retrieval_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        response = client.get_retrieval(retrieval_id)
        status = response.get("status")
        if status == "completed":
            return response
        if status in {"failed", "error", "cancelled"}:
            raise RuntimeError(f"PageIndex retrieval {status}: {response}")
        time.sleep(POLL_INTERVAL_SECONDS)
    raise TimeoutError("PageIndex retrieval did not finish within 60 seconds.")


def _parse_retrieval(response: dict[str, Any], top_k: int) -> list[dict]:
    results: list[dict] = []
    seen: set[str] = set()
    for node in response.get("retrieved_nodes", []):
        for group in node.get("relevant_contents", []):
            for item in group:
                content = (item.get("relevant_content") or "").strip()
                if not content or content in seen:
                    continue
                seen.add(content)
                results.append(
                    {
                        "content": content,
                        # The legacy retrieval endpoint has no relevance score.
                        "score": 1.0 / (len(results) + 1),
                        "metadata": {
                            "section": item.get("section_title", ""),
                            "node_id": node.get("node_id", ""),
                        },
                        "source": "pageindex",
                    }
                )
                if len(results) >= top_k:
                    return results
    return results


def pageindex_search(query: str, top_k: int = 5) -> list[dict]:
    """Retrieve structured document passages from PageIndex.

    Returns an empty list when PageIndex is not configured or when no uploaded
    documents are available. This keeps Task 9's fallback non-fatal.
    """
    if not query.strip() or top_k <= 0:
        return []

    client = _get_client()
    if client is None:
        return []

    doc_ids = _load_doc_ids()
    if not doc_ids:
        print("PageIndex has no cached documents. Run upload_documents() first.")
        return []

    results: list[dict] = []
    try:
        for doc_id in doc_ids.values():
            if not _wait_until_ready(client, doc_id):
                print(f"PageIndex document {doc_id} is not ready yet; skipping it.")
                continue
            submitted = client.submit_query(doc_id=doc_id, query=query)
            retrieval_id = submitted.get("retrieval_id") or submitted.get("id")
            if not retrieval_id:
                continue
            results.extend(_parse_retrieval(_poll_retrieval(client, str(retrieval_id)), top_k))
            if len(results) >= top_k:
                break
    except (OSError, RuntimeError, TimeoutError) as exc:
        print(f"PageIndex search unavailable: {exc}")
        return []

    return results[:top_k]


if __name__ == "__main__":
    if not PAGEINDEX_API_KEY:
        print("Set PAGEINDEX_API_KEY in .env (https://dash.pageindex.ai/api-keys).")
    else:
        upload_documents()
        for result in pageindex_search("tuition fee payment methods", top_k=3):
            print(f"[{result['score']:.3f}] {result['content'][:100]}...")
