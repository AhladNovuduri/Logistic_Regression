"""Static checks of curated source only; not a comprehensive security audit."""
import ast
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {"inputs", "data", ".venv", "artifacts", "models", "__pycache__", ".git"}
PATTERNS = [
    re.compile(r"(?i)\b(?:api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*['\"][A-Za-z0-9_./+-]{16,}['\"]"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"(?i)\b(?:ghp_|github_pat_|sk-proj-)[A-Za-z0-9_\-]{20,}"),
]
required = ["README.md", "requirements.txt", "requirements-dev.txt", ".gitignore",
            ".github/workflows/ci.yml", "data/README.md", "src/loan_model.py",
            "app.py", "tests/test_model.py", "tests/test_app.py",
            "notebooks/logistic_regression.ipynb"]
issues = [f"Missing: {p}" for p in required if not (ROOT / p).is_file()]
count = 0
for p in ROOT.rglob("*"):
    rel = p.relative_to(ROOT)
    if not p.is_file() or any(part in EXCLUDED or part.startswith(".venv") for part in rel.parts):
        continue
    if p.name in {".env", "secrets.toml"} or p.suffix in {".pkl", ".joblib", ".pem", ".key"}:
        issues.append(f"Sensitive file: {rel}")
    if p.suffix not in {".py", ".ipynb", ".md", ".txt", ".toml", ".yml", ".yaml"}:
        continue
    if p.name == "quality.py":
        # Compile the scanner itself but avoid scanning its detection patterns.
        compile(p.read_text(), str(rel), "exec")
        count += 1
        continue
    try:
        source = p.read_text(encoding="utf-8")
        if p.suffix == ".py":
            compile(source, str(rel), "exec")
        elif p.suffix == ".ipynb":
            for i, c in enumerate(json.loads(source)["cells"]):
                if c["cell_type"] == "code":
                    ast.parse("".join(c["source"]), filename=f"{rel}:cell {i}")
                    if c.get("outputs") or c.get("execution_count") is not None:
                        issues.append(f"Notebook outputs/execution count at {rel}:cell {i}")
        if any(pattern.search(source) for pattern in PATTERNS):
            issues.append(f"Possible credential pattern in {rel}")
        count += 1
    except (OSError, ValueError, SyntaxError) as exc:
        issues.append(f"Invalid source {rel}: {type(exc).__name__}")
print(f"Checked {count} curated text/source files.")
for issue in issues:
    print(issue, file=sys.stderr)
sys.exit(bool(issues))
