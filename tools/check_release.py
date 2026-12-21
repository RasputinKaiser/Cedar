"""Heuristic preventive check: scan Git index and every reachable commit.

Reports commit/blob identifiers, section and rule categories, not matched values.
Run from a clone fetched with all heads and tags. Binary data and unknown types
fail closed; add a reviewed exception only after deciding the publication scope.
"""
import argparse
import ast
from collections import Counter
import io
from pathlib import PurePosixPath
import re
import subprocess
import sys
import tokenize

SAFE_SUFFIXES = {".py", ".json", ".md", ".js", ".mjs", ".sql", ".html", ".svg",
                 ".toml", ".txt", ".yaml", ".yml"}
SAFE_EXACT = {".gitattributes", ".gitignore", "LICENSE", "NOTICE"}
PRIVATE_SEGMENTS = {".venv", "__pycache__", ".ssh", ".aws", ".codex",
                    "userdata", "data", "models", "checkpoints", "artifacts",
                    "private", "outputs", "runs", "run"}
RULES = {
    "absolute-home": r'(?i)(?:/Users/[^/\s"\']+|[A-Z]:[\\/]+Users[\\/]+[^\\/\s"\']+|/home/(?!runner\b)[^/\s"\']+)',
    "private-network": r'\b(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b',
    "known-token-shape": r'(?i)(?:-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-(?:proj-)?[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[0-9a-z-]{20,}|AIza[0-9A-Za-z_-]{35}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})',
    "credential-literal": r'(?i)\b(?:api[_-]?key|access[_-]?token|bearer|client[_-]?secret|password|secret[_-]?key)\s*[=:]\s*["\'][^"\'\n]{12,}["\']',
    "private-attachment-or-conversation": r'(?i)codex://|chatgpt\.com/(?:c|dots|scheduled)/|file_[0-9a-f]{20,}|libfile_',
    "file-url": r'(?i)file://',
    "url-auth-or-signature": r'https?://[^\s/@]+:[^\s/@]+@|https?://[^\s<>"]+[?&](?:sig|token|key|access_token|signature)=',
}
EMAIL = re.compile(r'(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b')
NOREPLY = re.compile(r'(?i)^[^@]+@users\.noreply\.github\.com$')
CODE_PATHS = {"tools/check_release.py"}  # Scanner rules describe path/token shapes, not real credentials.


def git(*args):
    return subprocess.check_output(["git", *args])


def tree_entries(tree):
    for record in git("ls-tree", "-rz", tree).split(b"\0"):
        if not record:
            continue
        info, path = record.split(b"\t", 1)
        mode, kind, oid = info.decode().split()
        yield mode, kind, oid, path.decode("utf-8", "replace")


def index_entries():
    for record in git("ls-files", "-sz").split(b"\0"):
        if not record:
            continue
        info, path = record.split(b"\t", 1)
        mode, oid, stage = info.decode().split()
        if stage != "0":
            yield mode, "conflict", oid, path.decode("utf-8", "replace")
        else:
            yield mode, "blob", oid, path.decode("utf-8", "replace")


def email_text(path, body):
    # Python infix matrix multiplication is not an email address.
    # Inspect string literals and comments instead of operators.
    if not path.endswith(".py"):
        return body
    try:
        tokens = tokenize.generate_tokens(io.StringIO(body).readline)
        return "\n".join(t.string for t in tokens if t.type in (tokenize.STRING, tokenize.COMMENT))
    except (tokenize.TokenError, IndentationError):
        return body


def inspect(mode, kind, oid, path, data):
    p = PurePosixPath(path)
    if mode not in ("100644", "100755") or kind != "blob":
        return {"nonregular-file"}
    categories = set()
    if p.name not in SAFE_EXACT and p.suffix.lower() not in SAFE_SUFFIXES:
        categories.add("unexpected-file-type")
    if PRIVATE_SEGMENTS.intersection(p.parts) or any(x.startswith(".env") for x in p.parts):
        categories.add("private-artifact-path")
    if len(data) > 512 * 1024:
        categories.add("large-file")
    try:
        body = data.decode("utf-8")
    except UnicodeDecodeError:
        return categories | {"binary-file"}
    if "\x00" in body:
        categories.add("binary-file")
    # Scan the scanner too, but strip only its static rule declaration; all
    # executable logic and comments remain in scope. This avoids self-matches
    # for the rule strings that describe credential/path formats.
    if path in CODE_PATHS:
        src = ast.parse(body)
        ranges = [(n.lineno, n.end_lineno) for n in src.body
                  if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id in {"RULES", "EMAIL", "NOREPLY"}
                          for t in n.targets)]
        body = "\n".join(l for i, l in enumerate(body.splitlines(), 1)
                         if not any(a <= i <= b for a, b in ranges))
    for label, pattern in RULES.items():
        if re.search(pattern, body):
            categories.add(label)
    if EMAIL.search(email_text(path, body)):
        categories.add("email-review")
    return categories


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-only", action="store_true", help="skip historical commits")
    opt = ap.parse_args()
    checked = set()
    flags = []
    commits = [] if opt.index_only else git("rev-list", "--all").decode().splitlines()
    sources = [("INDEX", index_entries())] + [(c, tree_entries(c)) for c in commits]
    for section, entries in sources:
        for mode, kind, oid, path in entries:
            key = (mode, kind, oid, path)
            if key in checked:
                continue
            checked.add(key)
            data = git("cat-file", "blob", oid) if kind == "blob" else b""
            for category in sorted(inspect(mode, kind, oid, path, data)):
                # Path omitted on flags because a filename itself can contain
                # private information. Investigate the indicated blob offline.
                flags.append((section, oid, category))
    for c in commits:
        fields = git("show", "-s", "--format=%ae%x00%ce%x00%B", c).decode("utf-8", "replace").split("\x00", 2)
        if len(fields) != 3 or not all(NOREPLY.fullmatch(x) for x in fields[:2]):
            flags.append((c, c, "author-email-review"))
        if len(fields) == 3:
            for label, pattern in RULES.items():
                if re.search(pattern, fields[2]):
                    flags.append((c,c,"commit-message-"+label))
            if EMAIL.search(fields[2]):
                flags.append((c,c,"commit-message-email-review"))
    for section, oid, category in flags:
        print(f"REVIEW {section[:12]} {oid[:12]} {category}")
    print(f"Checked {len(checked)} distinct path/blob pairs across index and {len(commits)} reachable commits")
    print("Flag counts:", dict(Counter(row[2] for row in flags)))
    if flags:
        print("Review flags locally before publication. No matching values shown.")
        return 1
    print("No configured rule matches. Human privacy and rights review remains necessary.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
