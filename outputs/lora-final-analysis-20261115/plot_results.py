"""Plot the registered contrasts without changing the original analysis."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
summary = json.loads((root / 'final_summary.json').read_text())
models = ['0.6B', '1.7B', '4B', '8B']
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), sharey=True)
fig.patch.set_facecolor('white')
for ax, right, title in zip(axes, ['shuffled', 'empty'],
        ['Identity matching: own − stranger', 'Overall benefit: own − base']):
    ax.axvline(0, color='#8993a1', lw=1, ls='--', zorder=0)
    for i, model in enumerate(models):
        report = summary['evaluations']['Qwen/Qwen3-' + model]['report']
        contrast = next(c for c in report['paired_contrasts'] if c['right'] == right)
        mean, lo, hi = (contrast[k] for k in ['delta_pp', 'ci95_low_pp', 'ci95_high_pp'])
        color = '#007f78' if model == '8B' else '#365c94'
        ax.errorbar(mean, i, xerr=[[mean-lo], [hi-mean]], fmt='o', color=color,
                    markersize=7, capsize=4, lw=2)
        ax.text(5.45, i, f'{mean:+.2f}', ha='right', va='center', fontsize=10, color=color)
    ax.set_xlim(-2.8, 5.7)
    ax.set_xticks([-2, -1, 0, 1, 2, 3, 4])
    ax.set_xlabel('Difference in composite score (percentage points)', fontsize=10)
    ax.set_title(title, loc='left', fontsize=12, fontweight='bold', pad=16)
    ax.set_yticks(np.arange(4), labels=['Qwen3-' + m for m in models])
    ax.grid(axis='y', color='#edf0f3', lw=.8)
    ax.tick_params(axis='both', length=0, labelsize=10, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
axes[0].invert_yaxis()
axes[0].set_ylim(3.6, -.6)
fig.suptitle('Personal LoRA: identity matching and overall performance',
             x=.08, ha='left', fontsize=15, fontweight='bold', y=.98)
fig.text(.08, .035, '200 matched participants · 10,000 paired participant bootstraps · 95% pointwise intervals\n'
         'One training seed and one fixed stranger assignment; intervals are not adjusted for multiple comparisons.',
         fontsize=9, color='#56616e', va='bottom')
fig.subplots_adjust(left=.12, right=.98, top=.80, bottom=.23, wspace=.27)
fig.savefig(root / 'lora_contrasts.png', dpi=180, facecolor='white')
fig.savefig(root / 'lora_contrasts.pdf', facecolor='white')
print(root / 'lora_contrasts.png')
