"""Recreate the revised Stat Figure 1 with 95% Monte Carlo intervals."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE / 'results' / 'simulation.csv'
OUT_PDF = HERE / 'Figure1_EBC.pdf'
OUT_TIF = HERE / 'Figure1_EBC.tif'
REGIMES = ['localized', 'bypass', 'concentrated', 'diffuse', 'feedback']
LABELS = {
    'localized': 'Single local hub',
    'bypass': 'Bypass',
    'concentrated': 'Four local hubs',
    'diffuse': 'Diffuse',
    'feedback': 'Feedback',
}
BUDGETS = [0, 48, 96, 192]
CRIT = t.ppf(.975, 29)

def mean_ci(values):
    values = np.asarray(values, dtype=float)
    se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return values.mean(), CRIT * se

def main():
    df = pd.read_csv(DATA)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for regime in REGIMES:
        xs, ys, es = [], [], []
        for p in BUDGETS:
            g = df[(df.regime == regime) & (df.added == p)]
            m, e = mean_ci(g['BC_profile_shift'])
            xs.append(p / 48); ys.append(m); es.append(e)
        axes[0].errorbar(xs, ys, yerr=es, marker='o', capsize=2,
                         linewidth=1.5, label=LABELS[regime])
    for regime, style, label in [('localized', '--', 'EBC, removable'),
                                 ('feedback', ':', 'EBC, feedback')]:
        xs, ys, es = [], [], []
        for p in BUDGETS:
            g = df[(df.regime == regime) & (df.added == p)]
            m, e = mean_ci(g['EBC_profile_shift'])
            xs.append(p / 48); ys.append(m); es.append(e)
        axes[0].errorbar(xs, ys, yerr=es, marker=None, linestyle=style,
                         color='black', linewidth=1.5, label=label)
    axes[0].set_title('(a) Score-profile shift')
    axes[0].set_xlabel('Added vertices / initial vertices')
    axes[0].set_ylabel('Mean profile shift')
    axes[0].set_ylim(-0.02, 0.42)
    axes[0].grid(alpha=.25)

    for regime in REGIMES:
        xs, ys, es = [], [], []
        for p in BUDGETS:
            g = df[(df.regime == regime) & (df.added == p)]
            m, e = mean_ci(g['BC_recall'])
            xs.append(p / 48); ys.append(m); es.append(e)
        axes[1].errorbar(xs, ys, yerr=es, marker='o', capsize=2,
                         linewidth=1.5, label=LABELS[regime])
    axes[1].axhline(1, linestyle='--', color='black', linewidth=1.5,
                    label='EBC (all regimes)')
    axes[1].set_title('(b) Planted-gateway recall')
    axes[1].set_xlabel('Added vertices / initial vertices')
    axes[1].set_ylabel('Mean recall')
    axes[1].set_ylim(.64, 1.04)
    axes[1].grid(alpha=.25)
    axes[0].legend(fontsize=7, loc='upper left', ncol=2)
    axes[1].legend(fontsize=7, loc='lower left')
    fig.suptitle('Exact BC and EBC under peripheral additions', fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_PDF, bbox_inches='tight')
    raw_tif = HERE / 'Figure1_EBC_raw.tif'
    fig.savefig(raw_tif, dpi=800, bbox_inches='tight')
    with Image.open(raw_tif) as im:
        im.save(OUT_TIF, compression='tiff_lzw', dpi=(800, 800))
    raw_tif.unlink(missing_ok=True)
    print(f'Wrote {OUT_PDF} and {OUT_TIF}')

if __name__ == '__main__':
    main()
