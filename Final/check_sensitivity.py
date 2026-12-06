#!/usr/bin/env python3
"""Compare nested Monte Carlo sample counts on the development architectures."""
import argparse
from functools import lru_cache, partial
import json
from pathlib import Path

from evaluate import evaluate_scores
from student_score import DRAWS, SEED, architecture_score, branch_samples


def run_sensitivity():
    """Reuse the same draws per shape so only the sample count changes."""
    counts = (DRAWS // 2, DRAWS, DRAWS * 2)
    methods = ('student', 'ablation')
    panels = {}

    @lru_cache(maxsize=None)
    def samples(d, f):
        return branch_samples(d, f, draws=counts[-1], seed=SEED)

    @lru_cache(maxsize=None)
    def capacity(d, f, draws):
        return tuple(float(value) for value in samples(d, f)[:draws].mean(axis=0))

    for draws in counts:
        current = partial(capacity, draws=draws)
        panel = evaluate_scores('development',
                                partial(architecture_score, component=0, capacity=current),
                                partial(architecture_score, component=1, capacity=current))
        panels[str(draws)] = {
            'ranking': {name: panel['ranking'][name] for name in methods},
            'selection': [
                {**row, 'methods': {name: row['methods'][name] for name in methods}}
                for row in panel['selection']
            ],
        }
        values = panels[str(draws)]['ranking']
        print(f"{draws:2} draws: RA rho={values['student']['spearman_rho']:.6f}, "
              f"ablation rho={values['ablation']['spearman_rho']:.6f}", flush=True)
    return {'split': 'development', 'label': panel['label'], 'architectures': panel['architectures'],
            'seed': SEED, 'production_draws': DRAWS, 'panels': panels}


def main():
    """Run the development-only analysis and save the metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    payload = json.dumps(run_sensitivity(), indent=2, allow_nan=False)
    args.output.write_text(payload + '\n')


if __name__ == '__main__':
    main()
