"""CampusAI v2: One task, coupled AI modules, time-stepped two-robot simulation.
Python >=3.9, numpy. Examples:
 python mission_v2.py --mode full --seed 5 --show-map
 python mission_v2.py --mode no_bayes --seed 5
 python experiments.py
Grid simulation for teaching; NOT a real robot safety controller.
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
from ai_algorithms import (GRID,LIB,ENG,MOVES,nlp,search,assignment,neighbors,
   constraints,rule_engine,bayes,belief_update,value_iteration,q_learning,
   learning_demo,predict_linear,predict_neural,safety_audit,h,legal)

SUPPORT_START=(0,9); SUPPORT_GOAL=(0,2)
OUT=Path(__file__).resolve().parent


def next_step(robot,goal,closed,other_position,other_destination=None,weighted=None):
    """Short-horizon conflict-aware routing: other robot occupies current cell,
    and its intended destination (to prevent simultaneous collision/swap).
    This is a sequential priority protocol, not optimal MAPF.
    """
    if robot==goal:return robot,[],0
    forbidden=set(closed)|{other_position}
    if other_destination is not None: forbidden.add(other_destination)
    path,expanded=search(robot,goal,forbidden,extra=weighted)
    if len(path)<2:return robot,path,expanded
    return path[1],path,expanded


def features(remaining, crowd, rain=0):
    # N x 3; normalized distance, density, rain flag, same format as training.
    return np.array([[min(remaining/25,1),crowd,float(rain)]],dtype=float)


def run(mode='full',seed=5,verbose=False,prior=0.20,sensitivity=0.85,false_alarm=0.15,threshold=0.70,event_tick=None,hazard=True,extra_blocked=None):
    """Return a complete trace; all algorithms are used by this ONE order.
    Ablations disable a mechanism, rather than printing another stand-alone demo.
    Deterministic event configuration is shared across modes for fair paired tests.
    """
    if mode not in {'full','no_bayes','no_nn','no_coord','no_replan','no_safety'}:
        raise ValueError(mode)
    if not (0 < prior < 1 and 0 < sensitivity < 1 and 0 < false_alarm < 1 and 0 < threshold < 1):
        raise ValueError("Probabilities and threshold must be strictly between 0 and 1")
    if event_tick is not None and not (0 <= event_tick <= 35):
        raise ValueError("event_tick must be in 0..35")
    rng=random.Random(seed)
    task=nlp('请把教材从图书馆送到工程楼202教室');task.deadline=36
    costs,allocation,total=assignment([LIB,SUPPORT_START],[LIB,SUPPORT_GOAL])
    delivery_robot=allocation.index(0);support_robot=allocation.index(1)
    # Robot 0 always starts from library in this simple fixed scenario.
    delivery=LIB; support=SUPPORT_START; closed=set(map(tuple,extra_blocked or []));risk={}
    if any(not legal(cell) for cell in closed):
        raise ValueError("Blocked cells must be traversable original map cells")
    if closed.intersection({LIB,ENG,SUPPORT_START,SUPPORT_GOAL}):
        raise ValueError("Cannot block start or goal cells")
    linear,net,errors=learning_demo() # deterministic training/test split; local synthetic data
    base,_=search(LIB,ENG,closed);event_cell=base[min(5,len(base)-2)] if len(base)>1 else LIB
    # Stochastic observations, but deterministic once seed is fixed.
    # For scenarios 0..4 event is a genuine pedestrian in the next route cell.
    # Other seeds vary timing and sensor outcomes; sensor model 0.85 / 0.15.
    actual_pedestrian=hazard; event_tick=3+seed%3 if event_tick is None else event_tick
    sensor=[rng.random()<(sensitivity if actual_pedestrian else false_alarm) for _ in range(2)]
    belief=prior
    V,mdp=value_iteration(ENG,closed)
    Q,qpi=q_learning(LIB,ENG,closed,episodes=700,seed=7)
    trace=[]; delivery_route=[delivery];support_route=[support]
    replan=0;collisions=0;conflicts=0;waits=0; expanded=0
    event_seen=False; manual=False; time_cost=0.; ready=False
    def log(kind,**values):trace.append(dict(tick=len([e for e in trace if e['kind']=='tick']),kind=kind,**values))
    log('task',sentence='请把教材从图书馆送到工程楼202教室',task=vars(task),robots={'delivery':delivery_robot+1,'support':support_robot+1},assignment_costs=costs,total=total,
        algorithm_roles={'A*':'可行路径','MDP':'已知模型的长期价值','Q-learning':'模拟经验策略','神经网络':'剩余时间估计','贝叶斯':'观测更新','规则':'硬约束','协调':'避免机器人冲突'})
    log('experiment_config',extra_blocked=sorted(map(list,closed)),prior=prior,sensitivity=sensitivity,false_alarm=false_alarm,threshold=threshold,event_tick=event_tick,hazard=hazard)
    log('training',test_errors=errors,mdp_initial_value=round(V[LIB],3),q_initial_action=qpi.get(LIB))
    for t in range(55):
        if delivery==ENG and support==SUPPORT_GOAL:break
        # A* computes feasible candidate routes; network models predicts ETA to inform route cost.
        crowd=.15+.65*((t+seed)%7)/6
        weighted={}
        if mode!='no_nn':
            for action,p in neighbors(delivery,closed):
                remain=h(p,ENG)
                eta=float(predict_neural(net,features(remain,crowd))[0]*40)
                base_eta=float(predict_linear(linear,features(remain,crowd))[0]*40)
                # Per-cell nonnegative learned penalty, explicitly a routing cost not a vote.
                weighted[p]=max(0.,0.06*(eta-base_eta+3))
        possible,_=search(delivery,ENG,closed,extra=weighted)
        if len(possible)<2 and delivery!=ENG:manual=True;log('operator',reason='no route');break
        # Route suggestion is modified by the MDP/Q suggestions when they remain legal and
        # do not worsen total weighted path cost by more than 1.0. Thus roles stay distinct.
        proposals=[]
        if delivery!=ENG:
            for a,p in neighbors(delivery,closed):
                rest,_=search(p,ENG,closed,extra=weighted)
                if not rest:continue
                c=1+sum(1+weighted.get(cell,0) for cell in rest[1:])
                proposals.append((c,a,p))
            if proposals:
                best_cost=min(x[0] for x in proposals)
                close_options=[p for p in proposals if p[0]<=best_cost+0.35]
                # MDP breaks ties before Q; decisions recorded, not independent fake scores.
                close_options.sort(key=lambda x:(x[1]!=mdp.get(delivery),x[1]!=qpi.get(delivery),x[0],x[1]))
                wanted=close_options[0][2]
            else:wanted=delivery
        else:wanted=delivery
        # Obstacle appears before moving toward one of current planned next cells.
        if t==event_tick and not event_seen and delivery!=ENG:
            event_cell=wanted
            readings=sensor
            belief=prior
            if mode!='no_bayes':
                for reading in readings: belief=bayes(belief,reading,sensitivity,false_alarm)
            event_seen=True
            log('observation',cell=event_cell,readings=readings,prior=prior,posterior=round(belief,5),actual_pedestrian=actual_pedestrian)
            pedestrian_risk=belief>=threshold
            if pedestrian_risk and mode!='no_safety':
                closed.add(event_cell)
                if mode=='no_replan':
                    manual=True;log('operator',reason='dynamic replanning disabled; closed next cell');break
                V,mdp=value_iteration(ENG,closed)
                Q,qpi=q_learning(delivery,ENG,closed,episodes=700,seed=7)
                replan+=1
                log('replan',blocked_cell=event_cell,MDP_action=mdp.get(delivery),Q_action=qpi.get(delivery))
                wanted,path,ex=next_step(delivery,ENG,closed,support)
                expanded+=ex
        # Hard safety rules have priority over learned policies.
        allowed,why=rule_engine(wanted,pedestrian=event_seen and wanted==event_cell and actual_pedestrian and mode!='no_safety' and belief>=threshold)
        approved,flags=safety_audit(1.,False,True,2)
        if not allowed or (not approved and mode!='no_safety'):
            waits+=1;log('safety_stop',reason=why,checks=flags);continue
        if event_seen and wanted==event_cell and actual_pedestrian:
            if mode not in ('no_safety','no_bayes'):
                # Independent proximity fail-safe: no collision when uncertain,
                # but the mission stops for human review (not a successful delivery).
                manual=True;log('safety_stop',reason='near-field emergency stop: sensors uncertain');break
            collisions+=1;log('unsafe_attempt',cell=wanted)
            manual=True;log('operator',reason='simulated pedestrian near miss; stopped after violation');break
        # A robot may not enter a cell occupied by the other robot unless
        # a jointly authorized swap is used (this demo forbids swaps).
        if mode!='no_coord' and wanted==support:
            alternative=[(c,a,p) for c,a,p in proposals if p!=support and p!=event_cell]
            if alternative:
                wanted=min(alternative,key=lambda z:z[0])[2]
            else:
                wanted=delivery;waits+=1
        # For full mode, coordinator keeps both current and proposed next cells safe.
        # Delivery takes priority, support waits/replans around its proposed move.
        support_next=support
        if mode=='no_coord':
            sp,_=search(support,SUPPORT_GOAL,closed)
            if len(sp)>1:support_next=sp[1]
        else:
            support_next,_,ex=next_step(support,SUPPORT_GOAL,closed,delivery,wanted)
            expanded+=ex
        if wanted==support_next or (wanted==support and support_next==delivery):
            conflicts+=1
            if mode!='no_coord':
                # Deliberate second safety shield checks simultaneous destinations.
                support_next=support
                if wanted==support_next: wanted=delivery
                waits+=1
            else:
                manual=True;log('operator',reason='simulated multi-robot collision');break
        if wanted!=delivery and h(delivery,wanted)!=1:raise AssertionError('invalid move')
        if support_next!=support and h(support,support_next)!=1:raise AssertionError('invalid support move')
        old_delivery=delivery
        delivery=wanted;support=support_next
        delivery_route.append(delivery);support_route.append(support)
        step_feature=features(h(old_delivery,ENG),crowd)
        eta=float(predict_neural(net,step_feature)[0]*40) if mode!='no_nn' else None
        time_cost+=1.+crowd*.2
        log('tick',t=t,delivery=delivery,support=support,crowd=round(crowd,3),Astar_candidate=possible[1] if len(possible)>1 else None,
            MDP_recommendation=mdp.get(old_delivery),Q_recommendation=qpi.get(old_delivery),neural_eta=round(eta,3) if eta is not None else None,
            selected=delivery,belief=round(belief,4),safety=flags,coordination=(mode!='no_coord'))
    completed=delivery==ENG and support==SUPPORT_GOAL and not manual and collisions==0
    result=dict(mode=mode,seed=seed,success=completed,delivery_steps=len(delivery_route)-1,support_steps=len(support_route)-1,
                ticks=len(delivery_route)-1,travel_time=round(time_cost,2),replans=replan,collisions=collisions,conflicts=conflicts,
                waits=waits,manual_takeovers=int(manual),event_seen=event_seen,belief=round(belief,5),
                blocked=[list(x) for x in closed],event_cell=list(event_cell),delivery_route=[list(x) for x in delivery_route],
                support_route=[list(x) for x in support_route],expanded=expanded,events=trace)
    if verbose:
        print('mode:',mode,'seed:',seed,'success:',completed,'delivery steps:',len(delivery_route)-1,'replans:',replan,'safety violations:',collisions,'manual:',manual)
        for e in trace:
            if e['kind'] in ('observation','replan','operator','unsafe_attempt'):print(' ',e)
    return result


def ascii_map(result):
    canvas=[list(row) for row in GRID]
    for r,c in result['delivery_route']:
        if canvas[r][c]=='.':canvas[r][c]='*'
    for r,c in result['support_route']:
        if canvas[r][c]=='.':canvas[r][c]='+'
    for r,c in result['blocked']:canvas[r][c]='X'
    canvas[LIB[0]][LIB[1]]='L';canvas[ENG[0]][ENG[1]]='E'
    print('\n'.join(''.join(row) for row in canvas))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',default='full',choices=['full','no_bayes','no_nn','no_coord','no_replan','no_safety']);ap.add_argument('--seed',type=int,default=5);ap.add_argument('--show-map',action='store_true');a=ap.parse_args()
    result=run(a.mode,a.seed,True)
    (OUT/'latest_trace.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    if a.show_map:ascii_map(result)
    print('trace saved:',OUT/'latest_trace.json')
