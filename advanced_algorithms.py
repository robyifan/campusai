"""CampusAI V6: teachable, actual small-problem solvers (no external dependencies)."""
from collections import deque
from heapq import heappop,heappush
from itertools import count
import math


def csp_solve(variables, domains, constraints):
    """Generic binary/partial CSP solver: MRV + forward checking + backtracking.
    constraints: list of (scope_tuple, predicate(*values)); predicates checked when all assigned.
    """
    domains={v:list(domains[v]) for v in variables}; statistics={'expanded':0,'backtracks':0}
    def valid(assignment):
        return all(not all(v in assignment for v in scope) or pred(*(assignment[v] for v in scope))
                   for scope,pred in constraints)
    def dfs(assignment,remaining):
        statistics['expanded']+=1
        if not remaining:return assignment.copy()
        v=min(remaining,key=lambda k:(len(remaining[k]),str(k)))
        for value in remaining[v]:
            candidate={**assignment,v:value}
            if not valid(candidate):continue
            nd={k:[x for x in vs if valid({**candidate,k:x})] for k,vs in remaining.items() if k!=v}
            if any(not vs for vs in nd.values()):continue
            res=dfs(candidate,nd)
            if res is not None:return res
        statistics['backtracks']+=1
        return None
    return dfs({},domains),statistics


def allocate_slots(robot_names, tasks, times):
    """CSP assign all named tasks to (robot, slot); no robot can do two tasks in same slot.
    'pickup' must happen before 'dropoff'. The support task must be at different slot from pickup.
    """
    variables=list(tasks)
    ds={task:[(r,t) for r in robot_names for t in times] for task in variables}
    cons=[]
    for i,a in enumerate(variables):
        for b in variables[i+1:]:
            cons.append(((a,b),lambda x,y: x!=y))
    if 'pickup' in variables and 'dropoff' in variables:
        cons.append((('pickup','dropoff'), lambda a,b:a[0]==b[0] and a[1]<b[1]))
    if 'escort' in variables and 'pickup' in variables:
        cons.append((('escort','pickup'),lambda a,b:a[0]!=b[0]))
    return csp_solve(variables,ds,cons)


def minimax_priority(cost_first, cost_second):
    """Finite zero-sum game: scheduler MAX chooses first mover (D or S);
    disturbance MIN chooses mild/severe congestion. Utilities are negative total delay.
    Cost arrays: {first_robot: {scenario: delay}}.
    """
    tree={who:{scenario:-float(delay) for scenario,delay in outcomes.items()}
          for who,outcomes in {'D':cost_first,'S':cost_second}.items()}
    worst={who:min(outcomes.items(),key=lambda x:x[1]) for who,outcomes in tree.items()}
    priority=max(worst,key=lambda r:(worst[r][1],r=='D'))
    return priority,{'tree':tree,'worst_case':worst,'value':worst[priority][1]}


def temporal_astar(start,goal,open_cell,other_trajectory=None,max_t=90,start_t=0):
    """Space-time A*: each state is (cell, time). Wait allowed.
    Avoid vertex collision and same-edge reverse swaps with already reserved robot route.
    Goal can only be accepted if it stays non-colliding during reservation horizon.
    """
    other_trajectory=other_trajectory or []
    def reserved(t):return other_trajectory[min(t,len(other_trajectory)-1)] if other_trajectory else None
    def safe_goal(p,t):
        return p==goal and all(reserved(k)!=p for k in range(t,max_t+1))
    seq=count();start_state=(start,start_t)
    pq=[(abs(start[0]-goal[0])+abs(start[1]-goal[1]),next(seq),start_state)]
    g={start_state:0};parent={start_state:None};expanded=0
    while pq:
        f,_,(pos,t)=heappop(pq)
        if f>g[(pos,t)]+abs(pos[0]-goal[0])+abs(pos[1]-goal[1])+1e-8:continue
        expanded+=1
        if safe_goal(pos,t):
            out=[];cur=(pos,t)
            while cur is not None:out.append(cur[0]);cur=parent[cur]
            return out[::-1],expanded
        if t>=max_t:continue
        candidates=[pos]+[(pos[0]+dx,pos[1]+dy) for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]]
        for nxt in candidates:
            if not open_cell(nxt):continue
            if reserved(t+1)==nxt:continue
            if reserved(t)==nxt and reserved(t+1)==pos:continue
            ns=(nxt,t+1);ng=g[(pos,t)]+1
            if ng<g.get(ns,float('inf')):
                parent[ns]=(pos,t);g[ns]=ng
                heappush(pq,(ng+abs(nxt[0]-goal[0])+abs(nxt[1]-goal[1]),next(seq),ns))
    return [],expanded


def plan_two_robots(starts,goals,open_cell,priority='D',horizon=90):
    """Prioritized space-time A*. Exact time-space search for each robot, but not
    globally optimal / complete multi-agent path finding for arbitrary maps.
    """
    first=priority;second='S' if first=='D' else 'D'
    p1,e1=temporal_astar(starts[first],goals[first],open_cell,max_t=horizon)
    if not p1:return None,{'expanded':e1,'reason':'first robot infeasible'}
    p2,e2=temporal_astar(starts[second],goals[second],open_cell,p1,max_t=horizon)
    if not p2:return None,{'expanded':e1+e2,'reason':'second robot infeasible'}
    routes={first:p1,second:p2};length=max(len(p1),len(p2))
    padded={r:route+[route[-1]]*(length-len(route)) for r,route in routes.items()}
    for t in range(length):
        assert padded['D'][t]!=padded['S'][t],('vertex',t)
        if t:
            assert not (padded['D'][t]==padded['S'][t-1] and padded['S'][t]==padded['D'][t-1]),('swap',t)
    return padded,{'expanded':e1+e2,'makespan':length-1,'waits':sum(a==b for p in routes.values() for a,b in zip(p,p[1:]))}


class Kalman1D:
    """Scalar linear Gaussian filter for x_{k+1}=x_k+u+w, z=x+v."""
    def __init__(self,estimate,variance=0.25,process_variance=0.02,measurement_variance=0.09):
        self.x=float(estimate);self.P=float(variance)
        self.Q=process_variance;self.R=measurement_variance
    def step(self,command,measurement):
        predicted=self.x+command;prior_var=self.P+self.Q
        gain=prior_var/(prior_var+self.R)
        self.x=predicted+gain*(measurement-predicted)
        self.P=(1-gain)*prior_var
        return {'prediction':predicted,'measurement':measurement,'gain':gain,'estimate':self.x,'variance':self.P}


class Localization2D:
    def __init__(self,position):self.axes=[Kalman1D(x) for x in position]
    def step(self,command,measurement):
        info=[f.step(u,z) for f,u,z in zip(self.axes,command,measurement)]
        return (info[0]['estimate'],info[1]['estimate']),info


def proportional_control(position,target,kp=1,max_speed=1):
    """P controller: velocity limited per step; simulated actuator movement."""
    out=[]
    for x,t in zip(position,target):out.append(max(-max_speed,min(max_speed,kp*(t-x))))
    return tuple(out)
