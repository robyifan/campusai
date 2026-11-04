"""V6 single-task teaching demo: NLP -> CSP -> game -> learning/MDP/RL ->
MAPF -> observation/Bayes/rules -> dynamic MAPF -> Kalman state estimates -> P control.
Run: python mission_v6.py --seed 5; saves trace_v6.json.
No claim of real-world robot safety."""
import argparse,json,random
from pathlib import Path
from ai_algorithms import (GRID,LIB,ENG,legal,nlp,search,bayes,learning_demo,predict_neural,
                           value_iteration,q_learning,h,rule_engine,safety_audit)
from advanced_algorithms import (allocate_slots,minimax_priority,plan_two_robots,
                                  Localization2D,proportional_control)
import numpy as np
STARTS={'D':LIB,'S':(0,9)}
GOALS={'D':ENG,'S':(0,2)}

def run(seed=5,prior=.2,sensitivity=.85,false_alarm=.15,threshold=.70,
        hazard=True,pedestrian_tick=4,added_walls=(),max_time=95):
    rng=random.Random(seed);walls=set(map(tuple,added_walls))
    if any(not legal(p) or p in list(STARTS.values())+list(GOALS.values()) for p in walls):
        raise ValueError('extra walls must be ordinary traversable grid cells')
    open_cell=lambda p:legal(p,walls)
    task=nlp('请把教材从图书馆送到工程楼202教室')
    agenda,csp_stats=allocate_slots(['D','S'],['pickup','dropoff','escort'],range(5))
    if agenda is None:raise RuntimeError('no feasible CSP schedule')
    # A finite adversarial zero-sum decision about who gets right of way first.
    priority,game=minimax_priority({'mild':11,'severe':21},{'mild':14,'severe':23})
    model,net,errors=learning_demo()
    feature=np.array([[min(h(LIB,ENG)/25,1),.4,0.]])
    estimated_eta=float(predict_neural(net,feature)[0])*40
    V,mdp=value_iteration(ENG,walls)
    Q,qpolicy=q_learning(LIB,ENG,walls,episodes=450,seed=seed)
    routes,metrics=plan_two_robots(STARTS,GOALS,open_cell,priority)
    if routes is None:raise RuntimeError('initial time-space path infeasible '+str(metrics))
    # Real continuous (simulated) position, and noisy position sensors. Discrete MAPF
    # grid reservations are obeyed at each tick; continuous controller is instructional.
    position={r:tuple(map(float,STARTS[r])) for r in STARTS}
    localizers={r:Localization2D(STARTS[r]) for r in STARTS}
    events=[];observed=False;posterior=prior;replans=0;operator=False
    for t in range(max_time):
        if all(position[r]==tuple(map(float,GOALS[r])) for r in STARTS):break
        # Each time step t reads the next waypoint from a time-indexed reservation.
        desired={r:routes[r][min(t+1,len(routes[r])-1)] for r in routes}
        observation=None
        if t==pedestrian_tick and not observed:
            observed=True
            cell=desired['D']
            readings=[rng.random()<(sensitivity if hazard else false_alarm) for _ in range(2)]
            posterior=prior
            for sample in readings:posterior=bayes(posterior,sample,sensitivity,false_alarm)
            observation={'cell':cell,'measurements':readings,'posterior':round(posterior,5),'actual':hazard}
            if posterior>=threshold:
                walls.add(cell)
                if not open_cell(STARTS['D']) or any(tuple(round(v) for v in position[r]) in walls for r in STARTS):
                    raise RuntimeError('obstacle covers robot position')
                # Recompute actual MDP and RL policies using the observed hazard map.
                V,mdp=value_iteration(ENG,walls)
                Q,qpolicy=q_learning(tuple(map(round,position['D'])),ENG,walls,episodes=450,seed=seed)
                current={r:tuple(map(round,position[r])) for r in STARTS}
                routes,metrics=plan_two_robots(current,GOALS,open_cell,priority)
                replans+=1
                if routes is None:
                    operator=True
                    events.append({'tick':t,'type':'operator','reason':'dynamic MAPF infeasible','observation':observation})
                    break
                # Reset local reservation time to 0 at replan, and use updated step target.
                desired={r:routes[r][min(1,len(routes[r])-1)] for r in routes}
                route_start=t
            else:
                route_start=0
        if not observed:route_start=0
        if observed and posterior>=threshold:
            idx=t-route_start+1
            desired={r:routes[r][min(idx,len(routes[r])-1)] for r in routes}
        # Rule engine hard-gates desired moves; conservative independent true hazard
        # proximity safeguard stops after a false-negative observation.
        allowed,reason=rule_engine(desired['D'],pedestrian=bool(observed and hazard and desired['D'] in walls))
        audit_ok,audit_checks=safety_audit(1.,False,True,2)
        if not allowed or not audit_ok:
            operator=True;events.append({'tick':t,'type':'operator','reason':reason});break
        if observed and hazard and desired['D']==observation_cell(observation,events):
            operator=True;events.append({'tick':t,'type':'operator','reason':'unrecognized pedestrian / fail-safe stop'});break
        old={r:tuple(map(round,position[r])) for r in STARTS}
        if desired['D']==desired['S'] or (desired['D']==old['S'] and desired['S']==old['D']):
            raise AssertionError('joint collision in planner')
        row={'tick':t,'type':'move','waypoints':desired,'observed':observation,'belief':round(posterior,5),
             'mdp_action':mdp.get(old['D']),'q_action':qpolicy.get(old['D']), 'neural_eta':round(estimated_eta,3),
             'safety':audit_checks,'robots':{}}
        for r in STARTS:
            target=desired[r]
            velocity=proportional_control(position[r],target,kp=1,max_speed=1)
            # Grid action executes the reference move exactly in this discrete simulator;
            # separate noisy encoder/GPS observation is used for state estimation.
            position[r]=tuple(position[r][k]+velocity[k] for k in range(2))
            z=tuple(position[r][k]+rng.gauss(0,.17) for k in range(2))
            estimate,detail=localizers[r].step(velocity,z)
            row['robots'][r]={'true_pos':position[r],'sensor':z,'estimate':estimate,
                               'control':velocity,'kalman_gain':[d['gain'] for d in detail]}
        events.append(row)
    success=all(tuple(map(round,position[r]))==GOALS[r] for r in GOALS) and not operator
    result={'success':success,'seed':seed,'task':vars(task),'csp_agenda':agenda,'csp_statistics':csp_stats,
            'game_priority':priority,'minimax':game,'learning_test_errors':errors,
            'initial_neural_eta':round(estimated_eta,3),'initial_mdp_value':round(float(V[LIB]),3),
            'initial_q_action':qpolicy.get(LIB), 'replans':replans,'posterior':round(posterior,5),
            'final_position':position,'number_of_steps':len([e for e in events if e['type']=='move']),
            'mapf_statistics':metrics,'events':events,'educational_limitations':
            ['CSP full generic solver, tiny teaching instance',
             'Minimax zero-sum 2x2 adversarial traffic game, simplified payoff table',
             'Prioritized time-expanded MAPF, not globally optimal or complete CBS',
             'Kalman assumes linear Gaussian measurement noise',
             'Controller uses simulated ideal grid motion, not a physical robot',
             'Neural/MDP/Q outputs computed and logged; time-space path remains safety authority']}
    return result

def observation_cell(current,events):
    if current is not None:return tuple(current['cell'])
    for e in events:
        ob=e.get('observed')
        if ob is not None:return tuple(ob['cell'])
    return None

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=5);p.add_argument('--tick',type=int,default=4)
    args=p.parse_args();result=run(seed=args.seed,pedestrian_tick=args.tick)
    path=Path(__file__).with_name('trace_v6.json');path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('success:',result['success'],'steps:',result['number_of_steps'],'replans:',result['replans'])
    print('CSP:',result['csp_agenda'],'Minimax priority:',result['game_priority'])
    print('trace:',path)
