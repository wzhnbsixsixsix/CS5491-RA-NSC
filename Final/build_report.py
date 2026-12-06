#!/usr/bin/env python3
"""Export archived metrics to LaTeX and build the final CS5491 report."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REPORT = HERE / 'report'
METHODS = {
    'original_nsc': 'Original NSC',
    'nsc_shortcut_bonus': 'NSC+',
    'position_example': 'Positional',
    'student': 'Residual-aware (RA)',
    'ablation': 'Shared-branch ablation',
    'reported_parameters': 'Reported parameters',
    'reference_flops': 'Reference FLOPs',
}


def read_json(directory, name):
    """Read a named experiment output."""
    return json.loads((directory / f'{name}.json').read_text())


def table_row(values):
    """Format numeric values and TeX-safe labels as one table row."""
    return ' & '.join(map(str, values)) + r' \\'


def macro(name, values):
    """Put a block of generated TeX behind a named command."""
    if isinstance(values, str):
        return rf'\newcommand{{\{name}}}{{{values}}}'
    return rf'\newcommand{{\{name}}}{{%' + '\n' + '\n'.join(values) + '\n}'


def make_data(directory, freeze):
    """Derive tables, plot coordinates and in-text measurements from the JSONs."""
    dev = read_json(directory, 'development')
    final = read_json(directory, 'final')
    sensitivity = read_json(directory, 'development_sensitivity')
    mechanism = read_json(directory, 'mechanism')
    pilot = read_json(directory, 'decoder_pilot')
    if (dev['label'], final['label']) != ('valid_ppl', 'test_ppl'):
        raise ValueError('Expected separate validation- and test-PPL archives')
    if len(final['selection']) != 8 or set(final['ranking']) != set(METHODS):
        raise ValueError('Final archive is missing the required methods or budget settings')

    ranking = []
    for method, label in METHODS.items():
        test = final['ranking'][method]
        pairs = test['all_pairs']
        values = [label, f"{dev['ranking'][method]['spearman_rho']:.5f}",
                  f"{test['spearman_rho']:.5f}", f"{pairs['tau_b']:.4f}",
                  f"{test['size_controlled_pairs']['tau_b']:.4f}",
                  pairs['score_only_ties'] + pairs['both_ties']]
        if method == 'student':
            values = [rf'\textbf{{{value}}}' for value in values]
        ranking.append(table_row(values))

    budget_rows = []
    for row in final['selection']:
        cells = [f"{row['parameter_cap'] // 1_000_000}M", row['k'],
                 row['eligible'], f"{row['oracle_ppl']:.2f}"]
        for key in (*METHODS, 'random'):
            stats = row['methods'][key]
            cells.append(rf"\shortstack[r]{{{stats['mean_best_ppl']:.2f}\\{stats['mean_regret']:.2f}}}")
        budget_rows.append(table_row(cells) + '[2pt]')

    sensitivity_rows = []
    for draws, report in sorted(sensitivity['panels'].items(), key=lambda item: int(item[0])):
        ra = report['ranking']['student']
        ablation = report['ranking']['ablation']
        sensitivity_rows.append(table_row([
            draws, f"{ra['spearman_rho']:.5f}", f"{ablation['spearman_rho']:.5f}",
            f"{ra['size_controlled_pairs']['tau_b']:.4f}",
            f"{ablation['size_controlled_pairs']['tau_b']:.4f}",
        ]))

    plots = []
    for k, style in [(1, 'solid'), (3, 'densely dashed')]:
        points = [f"({row['parameter_cap'] // 1_000_000},{row['methods']['student']['mean_regret']:.8f})"
                  for row in final['selection'] if row['k'] == k]
        plots.append(rf"\draw[ink,line width=0.75pt,{style}] plot coordinates {{{' '.join(points)}}};")
        for point in points:
            if k == 1:
                plots.append(rf'\fill[ink] {point} circle[radius=1.5pt];')
            else:
                plots.append(rf'\filldraw[draw=ink,fill=white] {point} '
                             r'++(-1.5pt,-1.5pt) rectangle ++(3pt,3pt);')

    ra = final['ranking']['student']
    ablation = final['ranking']['ablation']
    ra_pairs, abl_pairs = (method['size_controlled_pairs'] for method in (ra, ablation))
    max_error = max(result['relative_error'] for row in mechanism['comparisons']
                    if row['hidden_width'] > 8 for result in row['scores'].values())
    ties = sum(
        all(abs(row['methods'][name]['mean_regret'] - row['methods']['student']['mean_regret']) < 1e-9
            for name in ('ablation', 'original_nsc'))
        for row in final['selection']
    )
    values = {
        'RankingRows': ranking, 'BudgetRows': budget_rows, 'SensitivityRows': sensitivity_rows,
        'RegretPlots': plots, 'RhoRA': f"{ra['spearman_rho']:.5f}",
        'RhoAbl': f"{ablation['spearman_rho']:.5f}",
        'RhoNSC': f"{final['ranking']['original_nsc']['spearman_rho']:.5f}",
        'RhoBonus': f"{final['ranking']['nsc_shortcut_bonus']['spearman_rho']:.5f}",
        'MatchedPairs': str(ra_pairs['pairs']), 'MatchedRA': str(ra_pairs['concordant']),
        'MatchedAbl': str(abl_pairs['concordant']), 'TauRA': f"{ra_pairs['tau_b']:.4f}",
        'TauAbl': f"{abl_pairs['tau_b']:.4f}", 'BudgetTies': str(ties),
        'EstimateError': f'{100 * max_error:.2f}' + r'\%',
        'SecondsRA': f"{final['scoring_seconds']['student']:.1f}",
        'SecondsNSC': f"{final['scoring_seconds']['original_nsc']:.2f}",
        'PilotThroughput': f"{pilot['tokens_per_second']:,.0f}",
        'PilotMemory': f"{pilot['peak_process_rss_mib']:.0f}",
        'EvaluatorRevision': freeze['source_revision'],
    }
    return '% Generated by Final/build_report.py from the archived JSONs.\n' + '\n'.join(
        macro(name, value) for name, value in values.items()
    ) + '\n'


def compile_pdf(data, output, xelatex, freeze):
    """Resolve references in two offline XeLaTeX passes in a scratch directory."""
    env = os.environ.copy()
    env.setdefault('SOURCE_DATE_EPOCH', str(int(datetime.fromisoformat(freeze['frozen_at']).timestamp())))
    with tempfile.TemporaryDirectory(prefix='cs5491-report-') as scratch:
        work = Path(scratch)
        shutil.copyfile(REPORT / 'report.tex', work / 'report.tex')
        (work / 'results.tex').write_text(data, encoding='utf-8')
        for _ in range(2):
            run = subprocess.run([xelatex, '-no-shell-escape', '-interaction=nonstopmode',
                                  '-halt-on-error', '-file-line-error', 'report.tex'],
                                 cwd=work, env=env, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT)
            if run.returncode:
                raise SystemExit(run.stdout)
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / 'report.pdf', output)


def main():
    """Generate the data include or produce the full report PDF."""
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument('--output', type=Path)
    destination.add_argument('--tex-data', type=Path, help='write the standalone report data include')
    parser.add_argument('--results-dir', type=Path, default=HERE / 'results')
    parser.add_argument('--xelatex', default='xelatex')
    args = parser.parse_args()
    freeze = read_json(HERE, 'freeze')
    data = make_data(args.results_dir, freeze)
    if args.tex_data:
        args.tex_data.write_text(data, encoding='utf-8')
    else:
        compile_pdf(data, args.output, args.xelatex, freeze)


if __name__ == '__main__':
    main()
