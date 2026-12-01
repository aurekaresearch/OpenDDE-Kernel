"""Reproduce the latest-runtime H200 N1094 comparison (not historical P1 data)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,default=Path(__file__).with_name('h200-backends.json'))
p.add_argument('--output',type=Path,default=Path(__file__).parents[1]/'assets')
a=p.parse_args();d=json.loads(a.data.read_text());a.output.mkdir(parents=True,exist_ok=True)
assert d['protocol']['diffusion_steps']==25 and d['protocol']['samples_per_seed']==5
rows=[r for r in d['performance'] if r['n']==1094]
assert [r['cp'] for r in rows]==[1,2,4,8]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,
    'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
colors={'own':'#6D50A4','bioir':'#9AA6B3'}
labels={'own':'OpenDDE-Kernel','bioir':'BioIR 0.2.1 integration'}
x=np.arange(4)
fig=plt.figure(figsize=(11,4.7),layout='constrained')
grid=fig.add_gridspec(2,2,height_ratios=[1,.12])
axes=[fig.add_subplot(grid[0,i]) for i in range(2)]
footer=fig.add_subplot(grid[1,:]);footer.set_axis_off()
for ax,key,title in ((axes[0],'resident_seconds','Resident prediction (s)'),
                     (axes[1],'allocated_gib','Peak allocated per rank (GiB)')):
    values=[]
    for role,shift in (('own',-.19),('bioir',.19)):
        y=[r['arms'][role][key] for r in rows];values.extend(y)
        bars=ax.bar(x+shift,y,width=.36,color=colors[role],label=labels[role])
        ax.bar_label(bars,fmt='%.1f',padding=4,fontsize=10)
    ax.set_ylim(0,max(values)*1.23);ax.set_title(title,pad=12,fontsize=12)
for ax in axes:
    ax.set_xticks(x,['CP1','CP2','CP4','CP8']);ax.set_axisbelow(True)
    ax.grid(axis='y',color='#E4E5E8',linewidth=.6)
fig.suptitle('25-step inference on H200 (N = 1094)',fontsize=15)
footer.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
for ext in ('svg','pdf','png'):
    fig.savefig(a.output/f'h200-backend-comparison.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)
