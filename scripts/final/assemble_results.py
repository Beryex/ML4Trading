"""Assemble a round's results file from the per-task sections.

    python scripts/final/assemble_results.py [--round 2]

Each task script (or its author) writes results/final/sections/<task id>.md. Round 1
(RESULTS.md): sections/_header.md (the running trial count and the shared assumptions) first,
then every task P<p>-<n> in task order (P0-0, P0-1, ..., P1-1, ..., P2-4; a supplement such as
P1-2-controls right after its task). Round 2 (RESULTS_round2.md): sections/_header_round2.md,
then R0, R1, ..., R10. Round 3 (RESULTS_round3.md): sections/_header_round3.md, then R11-0, ...,
R11-5. Each ends with the figures and tables that exist. Rerun it whenever a section changes.
"""

from __future__ import annotations

import argparse
import re

from common import OUT

#: round -> (header section, task-id pattern, output file)
ROUNDS = {
    1: ("_header", r"P(\d)-(\d+)(-[a-z]+)?", "RESULTS.md"),
    2: ("_header_round2", r"R()(\d+)(-[a-z]+)?", "RESULTS_round2.md"),
    3: ("_header_round3", r"R(11)-(\d+)()", "RESULTS_round3.md"),
}


def task_key(name: str, pattern: str = ROUNDS[1][1]) -> tuple[int, int, int]:
    """(priority, task, 0) of a task id such as "P<p>-<n>" or "R<n>"; (p, n, 1) of a supplement
    to it, e.g. P1-2-controls right after P1-2; (99, 99, 0) of anything else."""
    m = re.fullmatch(pattern, name)
    if not m:
        return (99, 99, 0)
    return (int(m.group(1) or 0), int(m.group(2)), int(bool(m.group(3))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--round", type=int, choices=sorted(ROUNDS), default=1)
    header, pattern, output = ROUNDS[ap.parse_args().round]
    sections = OUT / "sections"
    tasks = sorted(
        (p for p in sections.glob("*.md") if task_key(p.stem, pattern)[0] != 99),
        key=lambda p: task_key(p.stem, pattern),
    )
    parts = [(sections / f"{header}.md").read_text().rstrip()]
    parts += [p.read_text().rstrip() for p in tasks]
    files = ["## Files", ""]
    for sub in ("figures", "figures/slides", "tables"):
        for p in sorted((OUT / sub).glob("*")):
            if p.is_file():
                files.append(f"- `{sub}/{p.name}`")
    parts.append("\n".join(files))
    (OUT / output).write_text("\n\n".join(parts) + "\n")
    print(f"{output}: {len(tasks)} task sections ({', '.join(p.stem for p in tasks)})")


if __name__ == "__main__":
    main()
