"""Split a game narrative into retrieval chunks.

Structure-aware: one chunk per section (summary, each period, overtime,
shootout), so a chunk never mixes two periods. A section longer than
MAX_WORDS is split at line boundaries, never mid-sentence.

Every chunk starts with a context header ("VGK at MTL, 2026-12-08 - Period 2")
so it still says which game it belongs to once it's retrieved on its own.

Bump CHUNKER_VERSION whenever this logic changes; the pipeline then
re-chunks every document (and only re-embeds chunks whose text changed).
"""

from nhl_rag.narrative import content_hash

CHUNKER_VERSION = "v1"
# bge-small reads up to 512 tokens; 250 words stays well under that.
MAX_WORDS = 250


def _words(text: str) -> int:
    return len(text.split())


def chunk_document(doc_id: str, context: str, sections: list[dict]) -> list[dict]:
    chunks = []
    for section in sections:
        header = f"{context} - {section['title']}"
        parts, current = [], []
        for line in section["lines"]:
            if current and _words(" ".join(current + [line])) + _words(header) > MAX_WORDS:
                parts.append(current)
                current = []
            current.append(line)
        if current:
            parts.append(current)

        for part_no, lines in enumerate(parts):
            label = header if len(parts) == 1 else f"{header} (part {part_no + 1} of {len(parts)})"
            text = label + "\n" + "\n".join(lines)
            # ID from section + part (not position), so a correction to one
            # period never shifts the IDs of the others: only the chunks whose
            # text actually changed get re-embedded.
            chunks.append({
                "chunk_id": f"{doc_id}:{section['key']}:{part_no}",
                "chunk_index": len(chunks),
                "section": section["key"],
                "text": text,
                "content_hash": content_hash(text),
                "word_count": _words(text),
                "chunker_version": CHUNKER_VERSION,
            })
    return chunks
