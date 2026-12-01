"""Reproduce the bounded native-command candidate figures from public aggregates."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--data', type=Path, default=Path(__file__).with_name('native-entry.json'))
p.add_argument('--output', type=Path, default=Path(__file__).parents[1]/'assets')
a = p.parse_args()
d = json.loads(a.data.read_text())
a.output.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,
    'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
purple, gray = '#6D50A4', '#9AA6B3'
rows = d['performance']
labels = [f"CP{r['cp']} / N{r['n']}" for r in rows]
x = np.arange(len(rows))
fig, axes = plt.subplots(1,3,figsize=(13.5,4.6),layout='constrained')
for ax, key, title in zip(axes, ['cold_s','resident_s','allocated_GiB'],
        ['Cold first result (s)','Resident next result (s)','Peak allocated per rank (GiB)']):
    own = [r['own_'+key] for r in rows]
    baseline = [r['bioir_'+key] for r in rows]
    first = ax.bar(x-.19,own,width=.36,color=purple,label='OpenDDE-Kernel')
    second = ax.bar(x+.19,baseline,width=.36,color=gray,label='BioIR 0.2.1 integration')
    ax.bar_label(first,fmt='%.1f',padding=3,fontsize=9)
    ax.bar_label(second,fmt='%.1f',padding=3,fontsize=9)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_title(title, fontsize=12,pad=12)
    ax.set_ylim(0,max(own+baseline)*1.18)
    ax.grid(axis='y',color='#E4E5E8',linewidth=.6)
    ax.set_axisbelow(True)
fig.suptitle('Hopper inference: 25 steps, 10 recycles, five samples per seed',fontsize=14)
axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,frameon=False,fontsize=10)
for extension in ('svg','pdf','png'):
    fig.savefig(a.output/f'native-entry-performance.{extension}',dpi=220,bbox_inches='tight')
plt.close(fig)

groups = {}
for r in d['numerical']:
    groups.setdefault((r['cp'],r['n']),[]).append(r)
keys = sorted(groups)
labels = [f'CP{cp} / N{n}' for cp,n in keys]
fig, axes = plt.subplots(1,2,figsize=(12.5,4.6),layout='constrained')
for index,key in enumerate(keys):
    rows = groups[key]
    for shift,metric,color,legend in [(-.08,'s_relative_l2',purple,'s'),(.08,'z_relative_l2',gray,'z')]:
        axes[0].scatter([index+shift]*len(rows),[r[metric]*100 for r in rows],
            color=color,s=35,label=legend if index==0 else None,zorder=3)
    values = [v for r in rows for v in r['global_rmsd_A']]
    axes[1].scatter(index+np.linspace(-.12,.12,len(values)),values,color=purple,s=22,zorder=3)
axes[0].set_title('Trunk discrepancy versus matched Torch')
axes[0].set_ylabel('Full-tensor relative L2 difference (%)')
axes[0].legend(frameon=False)
axes[1].set_title('Final output discrepancy versus matched Torch')
axes[1].set_ylabel('Global aligned all-atom RMSD (angstrom)')
for ax in axes:
    ax.set_xticks(range(len(keys)),labels,rotation=15,fontsize=9)
    ax.grid(axis='y',color='#E4E5E8',linewidth=.6)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)
fig.suptitle('25-step numerical checks: two seeds, five generated samples each; not biological accuracy',fontsize=13)
for extension in ('svg','pdf','png'):
    fig.savefig(a.output/f'native-entry-numerics.{extension}',dpi=220,bbox_inches='tight')
plt.close(fig)
