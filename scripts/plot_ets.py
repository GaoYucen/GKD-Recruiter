"""Draw curves from measured outputs. Reference values are never plotted."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

OUT = Path(__file__).resolve().parents[1]/'reports'/'paper'


def main():
    with (OUT/'results.csv').open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 100 or not all(row['pass']=='True' for row in rows):
        raise ValueError('The benchmark check is incomplete. Inspect results.csv.')
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1), sharey=True)
    methods = ['GKD-Recruiter','CELF','TSIM','MAIM','DQNSelector',
               'DegGreedy','NDD','FastSelector','ComGreedy']
    colors = ['#0d314b','#bf4b12','#938015','#136a4e','#824483','#396ad1',
              '#d44272','#55857d','#83878d']
    for ax, n in zip(axes,['3000','5000']):
        for i, method in enumerate(methods):
            points = sorted((int(r['budget']),float(r['computed'])) for r in rows
                            if r['nodes']==n and r['stage']!='inference' and r['method']==method)
            if len(points)!=5:
                raise ValueError(f'Incomplete curve for {method}')
            ax.plot(*zip(*points), color=colors[i], lw=2.4 if not i else 1.6,
                    ls=['-','--','-.'][i%3], marker='o^sDvXP<>'[i], ms=5,
                    label=method)
        ax.set(title=f'{int(n):,} nodes', xlabel='Seed budget K',
               xticks=[25,50,75,100,150], ylim=(0,.45))
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y',alpha=.22)
    axes[0].set_ylabel('Effective task satisfaction')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=5,loc='lower center',
               frameon=False,fontsize=9,bbox_to_anchor=(.5,.03))
    fig.tight_layout(rect=[0,.12,1,1])
    fig.savefig(OUT/'ets.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
