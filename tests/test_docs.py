"""Documentation integrity: every relative link in the committed Markdown resolves, and the
public docs keep the research-only framing."""
import re

import pytest

from mritrust.config import REPO_ROOT

DOCS = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md")), REPO_ROOT / "reports" / "results" / "RESULTS.md",
        REPO_ROOT / "reports" / "audit" / "AUDIT_REPORT.md",
        *(REPO_ROOT / n for n in ("CONTRIBUTING.md", "SECURITY.md", "CODE_OF_CONDUCT.md", "CHANGELOG.md", "PORTFOLIO_READINESS.md",
                                  "FINAL_ENGINEERING_REPORT.md")),
        REPO_ROOT / "reports" / "dataset_audit.md",
        *(REPO_ROOT / "reports" / d / f for d, f in (("selection", "MODEL_SELECTION.md"), ("reliability", "RELIABILITY.md"),
                                                    ("errors", "ERROR_ANALYSIS.md"), ("explainability", "EXPLAINABILITY.md")))]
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


def test_release_material_never_claims_clinical_readiness():
    """Community/release files describe a research release, never a clinical or validated one."""
    for name in ("CHANGELOG.md", "CITATION.cff", "docs/RELEASE_CHECKLIST.md", "PORTFOLIO_READINESS.md", "docs/DEMO.md",
                 "FINAL_ENGINEERING_REPORT.md"):
        p = REPO_ROOT / name
        if not p.exists():
            continue
        t = " ".join(p.read_text().lower().split())  # ignore line wrapping
        assert "medical device" in t, name  # every such file states that this is not one
        for bad in ("clinically validated model", "ready for clinical use", "externally validated", "100/100"):
            assert bad not in t, (name, bad)
