"""Documentation integrity: every relative link in the committed Markdown resolves, and the
public docs keep the research-only framing."""
import re
from pathlib import Path

import pytest

from mritrust.config import REPO_ROOT

DOCS = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md")), REPO_ROOT / "reports" / "results" / "RESULTS.md",
        REPO_ROOT / "reports" / "audit" / "AUDIT_REPORT.md"]
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


@pytest.mark.parametrize("doc", [d for d in DOCS if d.exists()], ids=lambda d: str(d.relative_to(REPO_ROOT)))
def test_relative_links_resolve(doc):
    text = re.sub(r"```.*?```", "", doc.read_text(), flags=re.S)  # ignore code blocks
    broken = []
    for target in LINK.findall(text):
        if re.match(r"^[a-z]+:", target) or target.startswith("#"):
            continue
        path = target.split("#", 1)[0]
        if path and not (doc.parent / path).exists():
            broken.append(target)
    assert not broken, broken


def test_public_docs_keep_research_only_framing():
    readme = (REPO_ROOT / "README.md").read_text()
    assert "Not a medical device" in readme and "educational research prototype" in readme
    assert "{{" not in readme
    for d in DOCS:
        if d.exists():
            t = d.read_text().lower()
            assert "clinically validated model" not in t and "fda" not in t.replace("fda-", ""), d.name
