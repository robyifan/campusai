"""CampusAI 简化完整AI闭环。Python 3.9+，依赖 numpy（神经网络部分）。
运行 python campus_ai_complete.py； --demo all / --demo search / --demo learning
此代码是教学网格仿真，不是实物机器人控制程序。
"""
from dataclasses import dataclass
from collections import deque
import argparse, heapq, itertools, math, random, re
import numpy as np

GRID = [
'..........',
'..##......',
'......#...',
'.###......',
'......#...',
'..........',
'...#......',
'..........',
]
H,W=len(GRID),len(GRID[0]); LIB=(0,0); ENG=(7,9)
MOVES={'上':(-1,0),'下':(1,0),'左':(0,-1),'右':(0,1)}
RNG=np.random.default_rng(42)

@dataclass
class Task:
    item:str
    pickup:str
    dropoff:str
    deadline:int=30

def nlp(sentence):
    """规则式语言理解：有限句式与地点词典，不能替代真实NLU。"""
    pattern=r'把(?P<item>.*?)从(?P<start>图书馆)送到(?P<end>工程楼)(?:.*)?'
    m=re.search(pattern,sentence)
    if not m: raise ValueError('请使用“把教材从图书馆送到工程楼”句式')
    return Task(m.group('item') or '物品',m.group('start'),m.group('end'))

def legal(pos,blocked=()):
    r,c=pos
    return 0<=r<H and 0<=c<W and GRID[r][c]!='#' and pos not in blocked

def neighbors(pos,blocked=()):
    for act,(dr,dc) in MOVES.items():
        nxt=(pos[0]+dr,pos[1]+dc)
        if legal(nxt,blocked): yield act,nxt

def h(s,g):return abs(s[0]-g[0])+abs(s[1]-g[1])

def restore(parent,g):
    if g not in parent:return []
    route=[]
    while g is not None:route.append(g);g=parent[g]
    return route[::-1]

def search(start,goal,blocked=(),mode='astar',extra=None):
    """BFS求最少格数；A*可加入非负进入代价。"""
    extra=extra or {};seq=itertools.count();heap=[(h(start,goal) if mode=='astar' else 0,next(seq),start)]
    dist={start:0.};parent={start:None};expansions=0
    while heap:
        f,_,cur=heapq.heappop(heap)
        if f>dist[cur]+(h(cur,goal) if mode=='astar' else 0)+1e-9:continue
        expansions+=1
        if cur==goal:break
        for _,nxt in neighbors(cur,blocked):
            nd=dist[cur]+1+(extra.get(nxt,0) if mode=='astar' else 0)
            if nd<dist.get(nxt,float('inf')):
                parent[nxt]=cur;dist[nxt]=nd
                heapq.heappush(heap,(nd+(h(nxt,goal) if mode=='astar' else 0),next(seq),nxt))
    return restore(parent,goal),expansions

def constraints(path,blocked=(),deadline=30):
    return bool(path) and len(path)-1<=deadline and all(legal(p,blocked) and (i==0 or h(path[i-1],p)==1) for i,p in enumerate(path))

def rule_engine(pos,pedestrian=False,storm=False,reserved=()):
    if pedestrian:return False,'行人优先，禁止前进'
    if storm:return False,'极端天气，暂停'
    if pos in reserved:return False,'狭窄通道被预留'
    return True,'规则允许通行'

def bayes(prior,positive,sensitivity=.85,false_alarm=.15):
    """P(有障碍|读数)，假定给定真实障碍时读数条件独立。"""
    lik1=sensitivity if positive else 1-sensitivity
    lik0=false_alarm if positive else 1-false_alarm
    return prior*lik1/(prior*lik1+(1-prior)*lik0)

def belief_update(prior,readings):
    for value in readings:prior=bayes(prior,value)
    return prior

def value_iteration(goal,blocked=(),risk=None,gamma=.9):
    """已知确定性转移模型的MDP，价值迭代。"""
    risk=risk or {};states=[(r,c) for r in range(H) for c in range(W) if legal((r,c),blocked)]
    V={s:0. for s in states};policy={}
    for _ in range(250):
        old=V.copy();delta=0
        for s in states:
            if s==goal:continue
            options=[]
            for a,nxt in neighbors(s,blocked):
                val=-1-3*risk.get(nxt,0)+(20 if nxt==goal else gamma*old[nxt])
                options.append((val,a))
            if options:
                V[s],policy[s]=max(options);delta=max(delta,abs(V[s]-old[s]))
        if delta<1e-8:break
    return V,policy

def q_learning(start,goal,blocked=(),episodes=1800,seed=7):
    """无已知价值函数：试错学习Q(s,a)，训练中使用模拟器提供奖励。"""
    rng=random.Random(seed);Q={};gamma=.92;alpha=.25
    states=[(r,c) for r in range(H) for c in range(W) if legal((r,c),blocked)]
    for ep in range(episodes):
        s=rng.choice(states);eps=max(.05,.8*(1-ep/episodes))
        for step in range(100):
            if s==goal:break
            opts=list(neighbors(s,blocked))
            if not opts:break
            a,nxt=(rng.choice(opts) if rng.random()<eps else max(opts,key=lambda x:Q.get((s,x[0]),0)))
            reward=20 if nxt==goal else -1
            nxtopts=list(neighbors(nxt,blocked))
            best=0 if nxt==goal else max((Q.get((nxt,act),0) for act,_ in nxtopts),default=0)
            old=Q.get((s,a),0);Q[s,a]=old+alpha*(reward+gamma*best-old)
            s=nxt
    policy={s:max(neighbors(s,blocked),key=lambda x:Q.get((s,x[0]),0))[0] for s in states if s!=goal and list(neighbors(s,blocked))}
    return Q,policy

def rollout(start,goal,policy,blocked=(),limit=80):
    s=start;route=[s]
    for _ in range(limit):
        if s==goal:break
        action=policy.get(s)
        opts=dict(neighbors(s,blocked))
        if action not in opts:break
        s=opts[action];route.append(s)
    return route

def make_dataset(n=320):
    """模拟历史日志；标签由隐藏生成规则得到，并非真实采集数据。"""
    rng=np.random.default_rng(13)
    distance=rng.uniform(2,25,n);crowd=rng.uniform(0,1,n);rain=rng.integers(0,2,n)
    X=np.column_stack((distance/25,crowd,rain))
    y=(2+distance*1.1+7*crowd+4*rain+2.0*crowd**2+rng.normal(0,.5,n))/40
    return X,y

def train_linear(X,y):
    return np.linalg.lstsq(np.column_stack((np.ones(len(X)),X)),y,rcond=None)[0]

def predict_linear(w,X):return np.column_stack((np.ones(len(X)),X))@w

def train_neural(X,y,epochs=2500):
    """NumPy手写 3-12-1 网络：前向、MSE、反向传播、梯度下降。"""
    rng=np.random.default_rng(21)
    W1=rng.normal(0,.3,(3,12));b1=np.zeros(12);W2=rng.normal(0,.3,(12,1));b2=np.zeros(1)
    for _ in range(epochs):
        Z=X@W1+b1;A=np.tanh(Z);P=(A@W2+b2).ravel()
        dP=(2/len(X))*(P-y)[:,None]
        dW2=A.T@dP;db2=dP.sum(axis=0)
        dZ=(dP@W2.T)*(1-A*A);dW1=X.T@dZ;db1=dZ.sum(axis=0)
        W1-=.13*dW1;b1-=.13*db1;W2-=.13*dW2;b2-=.13*db2
    return W1,b1,W2,b2

def predict_neural(model,X):
    W1,b1,W2,b2=model
    return (np.tanh(X@W1+b1)@W2+b2).ravel()

def learning_demo():
    X,y=make_dataset();tr=np.arange(0,240);te=np.arange(240,len(X))
    linear=train_linear(X[tr],y[tr]);net=train_neural(X[tr],y[tr]);
    lerr=float(np.mean(abs((predict_linear(linear,X[te])-y[te])*40)))
    nerr=float(np.mean(abs((predict_neural(net,X[te])-y[te])*40)))
    return linear,net,{'线性回归测试MAE(分钟)':round(lerr,3),'神经网络测试MAE(分钟)':round(nerr,3)}

def assignment(robots,tasks):
    """有限机器人/任务的枚举优化；代价由A*路程估计。"""
    cost=[]
    for robot in robots:
        row=[]
        for target in tasks:
            route,_=search(robot,target)
            row.append(len(route)-1 if route else 999)
        cost.append(row)
    n=len(robots);m=len(tasks)
    if n>m:raise ValueError('此简化例子要求任务数不少于机器人数量')
    value,p=min(((sum(cost[i][p[i]] for i in range(n)),p) for p in itertools.permutations(range(m),n)),key=lambda item:item[0])
    return cost,p,value

def safety_audit(speed,save_faces,operator_can_stop,wait_gap):
    flags={'限速':speed<=1.5,'隐私':not save_faces,'人工接管':operator_can_stop,'服务公平':wait_gap<=5}
    return all(flags.values()),flags

def print_map(path=(),closed=(),robots=()):
    board=[list(row) for row in GRID]
    for r,c in path:
        if board[r][c]=='.':board[r][c]='*'
    for r,c in closed:board[r][c]='X'
    for i,(r,c) in enumerate(robots):board[r][c]=str(i+1)
    board[LIB[0]][LIB[1]]='L';board[ENG[0]][ENG[1]]='E'
    print('\n'.join(''.join(row) for row in board))

def full_mission():
    print('=== CampusAI : 单任务，多AI方法协同 ===')
    task=nlp('请把教材从图书馆送到工程楼202教室')
    print('① NLP结构化任务:',task)
    robots=[LIB,(7,0)];targets=[LIB,(0,9)]
    cost,which,total=assignment(robots,targets)
    print('② 多智能体任务分配:',cost,'分配:',which,'总代价:',total)
    linear,network,metrics=learning_demo()
    print('③ 机器学习与神经网络测试:',metrics)
    features=np.array([[h(LIB,ENG)/25,.4,0]])
    eta_linear=float(predict_linear(linear,features)[0])*40
    eta_neural=float(predict_neural(network,features)[0])*40
    print('   预计完成时间(线性/神经网络,分钟):',round(eta_linear,1),round(eta_neural,1))
    print('   预计完成时间是否满足30分钟时限:',eta_neural<=30)
    if eta_neural>30: raise RuntimeError('预测可能超时，请更改任务或人工确认')
    first,exp=search(LIB,ENG)
    V,policy=value_iteration(ENG)
    print('④ A*初始路线:',len(first)-1,'步；MDP首动作:',policy.get(LIB))
    print('   逻辑计划: 取货 -> 行驶 -> 交付；CSP检查:',constraints(first,deadline=task.deadline))
    # 模拟器设定：动态行人突然出现在初始路线上一个格子，机器人停在其前方。
    event_idx=min(5,len(first)-2);blocked_cell=first[event_idx]
    pos=LIB;history=[pos];closed=set();replans=0
    for t in range(80):
        if pos==ENG:break
        route,_=search(pos,ENG,closed)
        if not route:raise RuntimeError('无可达路线，需要人工介入')
        next_cell=route[1]
        if next_cell==blocked_cell and blocked_cell not in closed:
            readings=(True,True)
            belief=belief_update(.20,readings)
            allow,reason=rule_engine(next_cell,pedestrian=belief>=.75)
            print(f'⑤ 第{t+1}步传感器{readings}, P(障碍|读数)={belief:.3f}；规则结论:{reason}')
            if not allow:
                closed.add(next_cell);replans+=1
                newpath,_=search(pos,ENG,closed)
                print('⑥ 更新道路约束并A*重规划：剩余',len(newpath)-1,'步')
                if not constraints(newpath,closed):raise RuntimeError('重规划失败')
                V,policy=value_iteration(ENG,closed)
                print('⑦ 新地图上MDP推荐下一步:',policy.get(pos))
                continue
        approved,checks=safety_audit(1.0,False,True,2)
        if not approved:raise RuntimeError('安全审查拒绝执行')
        pos=next_cell;history.append(pos)
    print('⑧ 到达终点:',pos==ENG,'实际移动步数:',len(history)-1,'重规划:',replans)
    print('⑨ 安全与伦理审查:',checks)
    print_map(history,closed)
    return pos==ENG,replans,history

def demonstrations():
    a,ca=search(LIB,ENG,mode='astar');b,cb=search(LIB,ENG,mode='bfs')
    print('搜索 BFS:',len(b)-1,'展开',cb,' A*:',len(a)-1,'展开',ca)
    print('约束检查:',constraints(a))
    print('贝叶斯例子:两个阳性读数',round(belief_update(.2,[True,True]),3))
    V,pi=value_iteration(ENG)
    print('MDP 价值迭代:起点价值',round(V[LIB],2),'首动作',pi[LIB])
    Q,qp=q_learning(LIB,ENG)
    learnt=rollout(LIB,ENG,qp)
    print('Q-learning:起点Q值', {a:round(Q.get((LIB,a),0),2) for a,_ in neighbors(LIB)},'策略路径',len(learnt)-1 if learnt[-1]==ENG else '未到达')
    print('学习:',learning_demo()[2])

if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--demo',choices=['all','mission','algorithms'],default='all');args=arg.parse_args()
    if args.demo in ('all','algorithms'):demonstrations()
    if args.demo in ('all','mission'):full_mission()
