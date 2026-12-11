"""Generate publication figures from saved CSV data (no retraining required)."""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS={'qlearning':'Q-Learning','sarsa':'SARSA','dqn':'DQN','ppo':'PPO','heuristic':'Reactive','predictive':'Predictive','greedy':'Greedy','random':'Random'}
ORDER=['random','greedy','heuristic','predictive','sarsa','qlearning','dqn','ppo']

def read(p):
    with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def plot_all(root):
    root=Path(root); figures=root/'figures'; figures.mkdir(exist_ok=True)
    summary=read(root/'summary.csv'); per_run=read(root/'per_run.csv'); histories=read(root/'learning_curves.csv')
    rows=sorted([r for r in summary if r['kind']!='legacy'],key=lambda r:ORDER.index(r['model']))
    plt.rcParams.update({'figure.dpi':140,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for metric,title,ylabel,file in [('adjusted_time_s','Adjusted race time','Seconds (lower is better)','adjusted_time'),('collisions','Barrier collisions','Collisions per lap (lower is better)','collisions'),('completion_pct','Completion rate','Finished scenarios (%)','completion'),('reward','Episode return','Undiscounted reward','reward')]:
        fig,ax=plt.subplots(figsize=(9,4.6)); x=np.arange(len(rows)); vals=[float(r[metric+'_mean']) for r in rows]
        colors=['#8d98a4' if r['kind']=='baseline' else '#3a76ab' for r in rows]
        ax.bar(x,vals,color=colors,width=.67,zorder=2)
        for i,r in enumerate(rows):
            if r[metric+'_sd']!='':
                ax.errorbar(i,vals[i],yerr=float(r[metric+'_sd']),fmt='none',color='#182a3a',capsize=4,zorder=3)
                points=[float(p[metric]) for p in per_run if p['model']==r['model'] and p['kind']==r['kind']]
                ax.scatter(i+np.linspace(-.11,.11,len(points)),points,color='#182a3a',s=16,zorder=4)
        ax.set_xticks(x,[LABELS[r['model']] for r in rows],rotation=25,ha='right'); ax.set_ylabel(ylabel); ax.set_title(title,loc='left',weight='bold'); ax.grid(axis='y',alpha=.2,zorder=0)
        fig.text(.1,.01,'Blue: independently trained RL (mean ± sample SD; dots = training seeds). Gray: fixed baseline, no training-seed SD.',fontsize=8)
        fig.tight_layout(rect=(0,.045,1,1)); fig.savefig(figures/f'{file}.png',dpi=180); plt.close(fig)
    for metric,ylabel in [('reward','Training return'),('completion','Training completion fraction'),('collisions','Training collisions per episode')]:
        fig,ax=plt.subplots(figsize=(9,4.8))
        for model in ORDER:
            group=[r for r in histories if r['model']==model]
            if not group:continue
            seeds=sorted({r['train_seed'] for r in group}); by_seed=[sorted([r for r in group if r['train_seed']==s],key=lambda r:int(r['episode'])) for s in seeds]
            ep=np.array([int(r['episode']) for r in by_seed[0]]); values=np.array([[float(r[metric]) for r in rr] for rr in by_seed]); mean=values.mean(axis=0); sd=values.std(axis=0,ddof=1)
            line,=ax.plot(ep,mean,label=LABELS[model]); ax.fill_between(ep,mean-sd,mean+sd,color=line.get_color(),alpha=.13)
        ax.set_xlabel('Training episodes'); ax.set_ylabel(ylabel); ax.set_title('Learning curves: '+ylabel.lower(),loc='left',weight='bold'); ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(figures/f'learning_{metric}.png',dpi=180); plt.close(fig)
    surface=read(root/'surface_summary.csv'); fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(len(rows))
    for j,s in enumerate(('dry','wet','ice')):
        rr=[next(r for r in surface if r['model']==base['model'] and r['kind']==base['kind'] and r['surface']==s) for base in rows]
        vals=[float(r['adjusted_time_s_mean']) for r in rr]; sd=[float(r['adjusted_time_s_sd']) if r['adjusted_time_s_sd']!='' else 0 for r in rr]
        ax.bar(x+(j-1)*.25,vals,.24,label=s,yerr=sd,capsize=2)
    ax.set_xticks(x,[LABELS[r['model']] for r in rows],rotation=25,ha='right'); ax.set_ylabel('Adjusted seconds'); ax.set_title('Performance by road surface',loc='left',weight='bold'); ax.legend(); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(figures/'surface_comparison.png',dpi=180); plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[2]/'results'); plot_all(p.parse_args().output)
