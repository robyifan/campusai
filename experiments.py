"""Paired ablation experiment; same environmental seeds in every method.
Run: python experiments.py --seeds 5 6 7 8
"""
import argparse,csv,json
from pathlib import Path
from statistics import mean
from mission_v2 import run,OUT
MODES=['full','no_bayes','no_nn','no_coord','no_replan','no_safety']
FIELDS=['mode','seed','success','ticks','delivery_steps','support_steps','travel_time','replans','collisions','conflicts','waits','manual_takeovers']

def main(seeds):
    results=[run(mode,seed) for seed in seeds for mode in MODES]
    with (OUT/'ablation_runs.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows({k:r[k] for k in FIELDS} for r in results)
    rows=[]
    for mode in MODES:
        data=[r for r in results if r['mode']==mode]
        rows.append({'mode':mode,'success_rate':round(mean(r['success'] for r in data),3),
                     'mean_ticks_all':round(mean(r['ticks'] for r in data),2),
                     'mean_collisions':round(mean(r['collisions'] for r in data),2),
                     'mean_manual_takeovers':round(mean(r['manual_takeovers'] for r in data),2)})
    (OUT/'ablation_summary.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
    print('环境种子:',seeds,'\n注意: 各组使用相同种子，失败任务的步数不能直接用于效率比较。')
    for row in rows:print(row)
    try:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(10,4.2))
        ax.bar([r['mode'] for r in rows],[r['success_rate'] for r in rows]);ax.set_ylim(0,1.05)
        ax.set_title('Paired ablation: mission success rate');ax.set_ylabel('Success rate')
        fig.tight_layout();fig.savefig(OUT/'ablation_chart.png',dpi=160);plt.close(fig)
        print('图表:',OUT/'ablation_chart.png')
    except ImportError: print('Matplotlib not installed: CSV and JSON generated, optional chart skipped.')
    print('结果文件:',OUT/'ablation_runs.csv',OUT/'ablation_summary.json')
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[5,6,7,8]);a=p.parse_args();main(a.seeds)
