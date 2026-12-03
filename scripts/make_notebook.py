"""Builds final_project.ipynb and the src/*.py modules from the notebook_src/*.nbsrc parts.

Why this exists: the notebook is the single source of truth. Cells marked `write=src/x.py` are
written into the notebook as `%%writefile` cells, and the same text is also written to src/x.py
here, so the long-running background scripts can import the exact code that the notebook shows.

Block syntax inside a .nbsrc file:
    #@@ md                      a markdown cell (the plain-English note)
    #@@ code                    a normal code cell
    #@@ code write=src/x.py     a code cell whose text is also written to src/x.py
Rule enforced here: every code block must come directly after a markdown block.
"""
import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent
PARTS = sorted((ROOT / "notebook_src").glob("*.nbsrc"))
HEADER = re.compile(r"^#@@ (md|code)(?: write=(\S+))?\s*$")


def parse(text):
    blocks, cur = [], None
    for line in text.splitlines(keepends=True):
        m = HEADER.match(line)
        if m:
            cur = {"kind": m.group(1), "write": m.group(2), "lines": []}
            blocks.append(cur)
        elif cur is not None:
            cur["lines"].append(line)
    return blocks


def main():
    cells, files, started, prev_kind = [], {}, set(), None
    for part in PARTS:
        for b in parse(part.read_text(encoding="utf-8")):
            body = "".join(b["lines"]).strip("\n") + "\n"
            if b["kind"] == "md":
                cells.append(new_markdown_cell(body.strip()))
            else:
                if prev_kind != "md":
                    sys.exit(f"{part.name}: a code block has no markdown note directly above it:\n{body[:200]}")
                if b["write"]:
                    first = b["write"] not in started
                    started.add(b["write"])
                    files.setdefault(b["write"], []).append(body)
                    magic = f"%%writefile {'' if first else '-a '}{b['write']}\n"
                    cells.append(new_code_cell(magic + body.rstrip("\n")))
                else:
                    cells.append(new_code_cell(body.rstrip("\n")))
            prev_kind = b["kind"]
    for path, chunks in files.items():
        out = ROOT / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(chunks), encoding="utf-8")
    (ROOT / "src").mkdir(exist_ok=True)
    (ROOT / "src" / "__init__.py").write_text("", encoding="utf-8")
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbformat.write(nb, ROOT / "final_project.ipynb")
    n_code = sum(c.cell_type == "code" for c in cells)
    print(f"built final_project.ipynb: {len(cells)} cells ({n_code} code), modules: {sorted(files)}")


if __name__ == "__main__":
    main()
