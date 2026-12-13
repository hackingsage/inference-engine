"""Check the book for broken relative links and broken {{#include}}s. Standard library only.

    python book/check_links.py        (from the repo root; exits 1 on any problem)

mdBook warns about a missing include file but happily renders a missing *anchor* as an empty code
block, and it never checks links between pages. This script catches both before a reader does.
"""

import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
FENCE = re.compile(r"^(```|~~~).*?^\1", re.S | re.M)  # links inside code blocks aren't links
LINK = re.compile(r"\]\(([^)\s]*)\)")
INCLUDE = re.compile(r"(?<!\\)\{\{#(?:include|rustdoc_include)\s+([^}\s]+)\s*\}\}")


# ANCHOR: check_page
def check_page(page: Path) -> list[str]:
    text = page.read_text(encoding="utf-8")
    errors = []
    for target in LINK.findall(FENCE.sub("", text)):
        path = target.split("#")[0]
        if not path or re.match(r"[a-z]+:", path):  # draft chapter "()", in-page "#x", http:, mailto:
            continue
        if not (page.parent / path).exists():
            errors.append(f"{page.relative_to(SRC)}: broken link {target}")
    for spec in INCLUDE.findall(text):
        path, _, anchor = spec.partition(":")
        file = page.parent / path
        if not file.is_file():
            errors.append(f"{page.relative_to(SRC)}: include of missing file {path}")
        elif anchor and not re.fullmatch(r"[\d:]*", anchor):  # line ranges like :10:20 need no anchor
            body = file.read_text(encoding="utf-8")
            for marker in ("ANCHOR", "ANCHOR_END"):
                if not re.search(rf"\b{marker}:\s*{re.escape(anchor)}\b", body):
                    errors.append(f"{page.relative_to(SRC)}: {path} has no {marker}: {anchor}")
    return errors
# ANCHOR_END: check_page


def main() -> int:
    pages = sorted(SRC.rglob("*.md"))
    errors = [e for p in pages for e in check_page(p)]
    for e in errors:
        print(e)
    print(f"checked {len(pages)} pages: {len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
