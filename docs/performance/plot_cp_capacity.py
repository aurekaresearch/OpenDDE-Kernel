"""Reproduce experimental CP capacity, strong scaling and memory figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
data = json.loads((root/'cp-capacity.json').read_text())
rows = data['measurements']
assert all(row['finite_outputs'] == 10 for row in rows)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
    'pdf.fonttype': 42, 'svg.fonttype': 'none',
    'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
fig.subplots_adjust(left=.065,right=.985,top=.82,bottom=.16,wspace=.40)
colors = {'H200':'#6D50A4','A800':'#9AA6B3'}
for device in ('H200','A800'):
    selected = [x for x in rows if x['device']==device]
    largest = {}
    for row in selected:
        largest[row['cp']] = max(largest.get(row['cp'],0), row['input_tokens'])
    points = sorted(largest.items())
    budget='139.79 GiB' if device=='H200' else '79.25 GiB'
    axes[0].plot(*zip(*points), 'o-', color=colors[device], lw=2, label=f'{device}, {budget}')
    for p,n in points:
        axes[0].annotate(f'{n:,}', (p,n), xytext=(0,7), textcoords='offset points',
                         ha='center', fontsize=11, color=colors[device])
    n = 3001 if device=='H200' else 1834
    common = sorted([x for x in selected if x['input_tokens']==n],key=lambda x:x['cp'])
    label = f'{device}, N={n}'
    axes[1].plot([x['cp'] for x in common],[x['resident_seconds'] for x in common],
                 'o-',color=colors[device],lw=2,label=label)
    axes[2].plot([x['cp'] for x in common],[x['allocated_GiB'] for x in common],
                 'o-',color=colors[device],lw=2,label=label)
for ax,title in zip(axes,('Demonstrated capacity','Same-input resident latency','Same-input allocated peak')):
    ax.set_title(title,fontsize=12,pad=15,fontweight='bold')
    ax.set_xscale('log',base=2)
    ax.set_xticks([2,4,8],['2','4','8'])
    ax.set_xlim(1.75,9.2)
    ax.set_xlabel('CP group size P')
    ax.grid(axis='y',color='#E3E4E8',lw=.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False,fontsize=10.5,loc='best')
axes[0].set_ylabel('Input tokens N (completed lower bound)')
axes[0].set_ylim(0,4800)
axes[1].set_ylabel('Seconds / seed (five samples)')
axes[1].set_ylim(bottom=0)
axes[2].set_ylabel('Maximum per-rank PyTorch allocated (GiB)')
axes[2].set_ylim(bottom=0)
fig.suptitle('Context-parallel capacity and performance (25 steps)',fontsize=16,fontweight='bold',y=.98)
out = root.parent/'assets'
for extension in ('svg','pdf','png'):
    fig.savefig(out/f'cp-capacity-scaling.{extension}',dpi=240,bbox_inches='tight')
plt.close(fig)
