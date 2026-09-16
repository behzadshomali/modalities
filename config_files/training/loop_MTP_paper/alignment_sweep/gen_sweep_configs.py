"""Generate alignment sweep configs from the seed YAMLs in this directory.

For each value in ALIGNMENT_WEIGHTS and each seed config {3,5,7,9,11}MTP.yaml,
replace `loss_fn.config.hidden_state_alignment_weight` with the new value and
save a copy named like `3MTP_align0.3.yaml`.

A targeted line-based replacement is used (instead of round-tripping through a
YAML parser) so that all comments and formatting in the seed files are kept.
"""

import re
from pathlib import Path

# ---- Edit these -------------------------------------------------------------
ALIGNMENT_WEIGHTS = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
SEEDS = [3, 5, 7, 9, 11]
# -----------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
KEY = "hidden_state_alignment_weight"

# Matches e.g. "    hidden_state_alignment_weight: 0.3  # some comment"
pattern = re.compile(
    rf"^(?P<indent>\s*){KEY}:\s*\S+(?P<comment>\s*#.*)?$",
    flags=re.MULTILINE,
)

NEW_TAG = "alignment_sweep"
# Matches the inline tags list, e.g. "    tags: [3loop, MTP_align_ablation]"
tags_pattern = re.compile(
    r"^(?P<indent>\s*)tags:\s*\[(?P<items>[^\]]*)\]\s*$",
    flags=re.MULTILINE,
)


def add_tag(text):
    """Append NEW_TAG to the evaluation_subscriber tags list if not present."""
    def repl(m):
        items = [t.strip() for t in m.group("items").split(",") if t.strip()]
        if NEW_TAG not in items:
            items.append(NEW_TAG)
        return f"{m.group('indent')}tags: [{', '.join(items)}]"

    return tags_pattern.sub(repl, text)


def fmt_weight(w):
    """Format a weight for use in filenames (e.g. 0.3 -> '0.3', 1.0 -> '1.0')."""
    return str(w)


def main():
    for seed in SEEDS:
        src = HERE / f"{seed}MTP.yaml"
        if not src.exists():
            print(f"[skip] missing seed file: {src.name}")
            continue

        text = src.read_text()
        if not pattern.search(text):
            print(f"[warn] no '{KEY}' line found in {src.name}, skipping")
            continue

        for weight in ALIGNMENT_WEIGHTS:
            new_text, n = pattern.subn(
                rf"\g<indent>{KEY}: {weight}\g<comment>", text
            )
            if n != 1:
                print(f"[warn] replaced {n} occurrences in {src.name} "
                      f"(expected 1)")

            new_text = add_tag(new_text)

            out = HERE / f"{seed}MTP_align{fmt_weight(weight)}.yaml"
            out.write_text(new_text)
            print(f"[ok] wrote {out.name}")


if __name__ == "__main__":
    main()
