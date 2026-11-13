"""Collect the per-checkpoint rebuttal perplexity results into one table.

`perplexity_rebuttal.py` writes one JSON per checkpoint (so sharded GPU workers
never race). This gathers them into `rebuttal_results/summary.{json,csv,md}`.

Usage:
    python collect_rebuttal_results.py
"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_ROOT = HERE / 'rebuttal_results'

DATASETS = [
    ('fineweb_edu', 'FineWeb-Edu'),
    ('openwebtext', 'OpenWebText'),
    ('nemotron_math', 'Nemotron-Math'),
]


def main() -> None:
    records = []
    for p in sorted(RESULTS_ROOT.glob('*/*.json')):
        if p.name == 'summary.json':
            continue
        rec = json.loads(p.read_text())
        # task3 holds pass@k downstream evals, not perplexity, and writes its own
        # summary. Its records carry no 'task'/'slug', so skip anything that is
        # not shaped like a perplexity result rather than crashing on the sort.
        if 'task' not in rec or 'slug' not in rec:
            continue
        records.append(rec)
    records.sort(key=lambda r: (r['task'], r['slug']))

    (RESULTS_ROOT / 'summary.json').write_text(json.dumps(records, indent=2) + '\n')

    rows = []
    for r in records:
        row = {
            'task': r['task'],
            'run': r['slug'],
            'experiment_id': r['experiment_id'],
            # each_recurrence_logits is [combined, r1..rT], so T = len - 1.
            'loops_T': max(r.get('n_recurrences', 0) - 1, 0),
            'logit_heads': r.get('n_recurrences', 0),
            'math_only_mix': r.get('math_only_training_mix', False),
        }
        for key, _ in DATASETS:
            block = r.get(key)
            row[f'{key}_ppl'] = round(block['ppl'], 3) if block else ''
            row[f'{key}_nll'] = round(block['nll_per_token'], 4) if block else ''
        rows.append(row)

    if rows:
        with open(RESULTS_ROOT / 'summary.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    lines = ['# Rebuttal perplexity summary', '',
             'Perplexity on 5M held-out tokens per corpus (2048-token windows, seed 42). '
             'Nemotron-Math is reported only for the math-only "expert" runs, for which it '
             'is the in-domain set.', '',
             '`T` is the number of recurrences. For looped models the per-recurrence '
             'perplexities are in each run\'s `.json` and `.log`: `combined[0]` is the gated '
             'combination that this table reports, and `recurrence[r]` are the auxiliary MTP heads.',
             '',
             '| task | run | T | FineWeb-Edu | OpenWebText | Nemotron-Math |',
             '|---|---|---|---|---|---|']
    for r in records:
        def cell(key):
            b = r.get(key)
            return f"{b['ppl']:.3f}" if b else '—'
        t = max(r.get('n_recurrences', 0) - 1, 0)
        lines.append(
            f"| {r['task']} | {r['slug']} | {t if t else '—'} | "
            f"{cell('fineweb_edu')} | {cell('openwebtext')} | {cell('nemotron_math')} |"
        )
    lines.append('')
    (RESULTS_ROOT / 'summary.md').write_text('\n'.join(lines))

    print(f'{len(records)} checkpoints -> summary.json / summary.csv / summary.md')


if __name__ == '__main__':
    main()
