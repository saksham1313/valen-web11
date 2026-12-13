"""Builds valen_bayesian_recovery.ipynb from nb_source.py.

Cells in nb_source.py are separated by lines that start with '# %%'.
'# %% [markdown]' cells hold markdown in a triple-quoted string.
Run:  python build_notebook.py && jupyter nbconvert --execute --inplace valen_bayesian_recovery.ipynb
"""
import re
import nbformat

src = open("nb_source.py", encoding="utf-8").read()
parts = re.split(r"^# %%(.*)$", src, flags=re.M)
cells = []
# parts = [preamble, tag1, body1, tag2, body2, ...]
for tag, body in zip(parts[1::2], parts[2::2]):
    body = body.strip("\n")
    if "[markdown]" in tag:
        m = re.match(r'^\s*r?"""(.*)"""\s*$', body, flags=re.S)
        cells.append(nbformat.v4.new_markdown_cell(m.group(1).strip("\n") if m else body))
    else:
        cells.append(nbformat.v4.new_code_cell(body))
nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "valen-research", "display_name": "Python 3 (valen-research)", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbformat.write(nb, "valen_bayesian_recovery.ipynb")
print(f"wrote {len(cells)} cells")
