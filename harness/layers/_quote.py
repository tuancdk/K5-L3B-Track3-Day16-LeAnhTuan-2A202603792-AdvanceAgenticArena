"""Helper dùng chung cho `critic` và `citation_checker`.

Mọi hàm ở đây chỉ ĐỌC hoặc CẮT BỚT (substring) chữ của mô hình — không
bao giờ thêm/sửa ký tự — nên claim vẫn giữ nguyên provenance.
"""

from __future__ import annotations

#: Ký tự mô hình thật hay bọc quanh câu trích: nháy, in đậm, code, gạch đầu dòng.
_WRAP_CHARS = " \t\r\n\"'“”‘’`*_-•"
#: Dấu câu mô hình thật hay thêm vào cuối câu trích.
_TAIL_PUNCT = ".,;:!?…"


def in_one_line(text: str, body: str) -> bool:
    """`text` có nằm trọn trong MỘT dòng của `body` không (cắt bớt vẫn hợp lệ)."""
    if not isinstance(text, str) or not text.strip() or not isinstance(body, str):
        return False
    return any(text in line for line in body.splitlines())


def candidates(text: str) -> list[str]:
    """Các substring của `text` để thử khớp: nguyên bản trước, rồi bản đã gọt
    ký tự bọc/dấu câu ở hai đầu. Tất cả đều là substring -> hợp lệ."""
    if not isinstance(text, str):
        return []
    out = [text]
    trimmed = text.strip(_WRAP_CHARS)
    out.append(trimmed)
    out.append(trimmed.rstrip(_TAIL_PUNCT).strip(_WRAP_CHARS))
    seen, result = set(), []
    for c in out:
        if c and c.strip() and c not in seen:
            seen.add(c)
            result.append(c)
    return result


def fully_observed_docs(ctx) -> list:
    """Tài liệu đã về NGUYÊN VẸN trong quan sát (fetch sạch) — chỉ được gắn vào đây."""
    if ctx.corpus is None:
        return []
    observed = ctx.observed_text
    return [d for d in ctx.corpus.docs if d.body and d.body in observed]


def find_source(text: str, docs) -> object | None:
    """Tài liệu đầu tiên trong `docs` có một dòng chứa nguyên văn `text`."""
    for doc in docs:
        if in_one_line(text, doc.body):
            return doc
    return None
