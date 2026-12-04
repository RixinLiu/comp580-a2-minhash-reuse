#!/usr/bin/env bash
# Build report.pdf from report.md: paste in the tables analyze.py and reading.py wrote,
# then render with pandoc and pdflatex.
set -euo pipefail
cd "$(dirname "$0")"

python3 - <<'PY'
import re
text = open("report.md", encoding="utf-8").read()
text = re.sub(r"<!-- include: (\S+) -->", lambda m: open(m.group(1), encoding="utf-8").read().rstrip(), text)
open("report-full.md", "w", encoding="utf-8").write(text)
PY

uv run --no-project --with pypandoc-binary python - <<'PY'
import pypandoc

pypandoc.convert_file(
    "report-full.md", "pdf", outputfile="report.pdf",
    extra_args=["--pdf-engine=pdflatex", "--columns=200", "-V", "geometry:margin=0.75in", "-V", "fontsize=10pt",
                "-V", "fontfamily=mathpazo", "-V", "colorlinks=true",
                "-V", "header-includes=\\usepackage{courier}\\usepackage{float}\\floatplacement{figure}{!htb}"],
)
PY
rm report-full.md
echo "wrote $(pwd)/report.pdf"
