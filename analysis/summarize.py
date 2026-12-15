"""Recompute the six main first-branch tables from the frozen seed-level export."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PAIRS = {'burgers': ('FNO+DeepONet', 'FNO'), 'darcy': ('FNO+DeepONet', 'FNO'),
         'cifar10': ('CNN+MLP', 'CNN'), 'cifar100': ('CNN+MLP', 'CNN'),
         'ETTh1': ('PatchTST+TSMixer', 'PatchTST'), 'Weather': ('PatchTST+TSMixer', 'PatchTST')}

def summarize():
    data = pd.read_csv(ROOT / 'final_results/current/per_run.csv')
    data = data[data.role == 'main']
    summaries, comparisons = [], []
    for dataset, (pair, arch) in PAIRS.items():
        groups = {}
        for method in ('solo', 'dml', 'ssml'):
            rows = data[(data.dataset == dataset) & (data.method == method) &
                        (data.pair == (arch if method == 'solo' else pair)) & (data.branch == 1)]
            rows = rows.set_index('seed').sort_index()
            if list(rows.index) != list(range(5)):
                raise ValueError(f'Expected five unique matched seeds: {dataset}/{method}')
            groups[method] = rows
            summaries.append(dict(dataset=dataset, architecture=arch, method=method, n=5,
                                  mean=rows.metric_scaled.mean(), sample_sd=rows.metric_scaled.std(ddof=1)))
        x = groups['ssml'].metric_scaled.to_numpy()
        for method in ('solo', 'dml'):
            if not (groups['ssml'].initial_state_sha256 == groups[method].initial_state_sha256).all():
                raise ValueError(f'Initialization mismatch: {dataset}/{method}')
            y = groups[method].metric_scaled.to_numpy()
            delta = x-y if dataset.startswith('cifar') else y-x
            comparisons.append(dict(dataset=dataset, comparison='SSML vs '+method,
                paired_p=stats.ttest_rel(x, y).pvalue, welch_p=stats.ttest_ind(x, y, equal_var=False).pvalue,
                paired_dz=delta.mean()/delta.std(ddof=1)))
    summary, tests = pd.DataFrame(summaries), pd.DataFrame(comparisons)
    frozen = pd.read_csv(ROOT / 'final_results/current/main_first_branch.csv')
    keys = ['dataset', 'architecture', 'method']
    actual = summary.set_index(keys).sort_index()
    expected = frozen.set_index(keys).sort_index()
    np.testing.assert_allclose(actual[['n', 'mean', 'sample_sd']], expected[['n', 'mean', 'sample_sd']], rtol=1e-10, atol=1e-12)
    frozen_tests = pd.read_csv(ROOT / 'final_results/current/comparisons.csv')
    for row in comparisons:
        pair = PAIRS[row['dataset']][0]
        expected = frozen_tests[(frozen_tests.dataset == row['dataset']) &
                                (frozen_tests.comparison == row['comparison']) &
                                (frozen_tests.pair == pair) & (frozen_tests.branch == 1)]
        if len(expected) != 1:
            raise ValueError('Missing or duplicate frozen comparison')
        for key in ('paired_p', 'welch_p', 'paired_dz'):
            np.testing.assert_allclose(row[key], expected.iloc[0][key], rtol=1e-9, atol=1e-12)
    return summary, tests

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    summary, tests = summarize()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets = [args.output_dir/'main_first_branch.csv', args.output_dir/'main_comparisons.csv']
    if any(path.exists() for path in targets):
        raise FileExistsError('Use an output directory without existing summary files')
    summary.to_csv(targets[0], index=False)
    tests.to_csv(targets[1], index=False)
    print('Verified 18 main summary rows and 12 matched statistical comparisons against frozen exports.')
    print(tests.to_string(index=False))

if __name__ == '__main__':
    main()
