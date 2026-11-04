from mission_v2 import run,LIB,ENG,SUPPORT_START,SUPPORT_GOAL
from ai_algorithms import belief_update,search

def test_full():
    a=run('full',5)
    assert a['success'] and a['replans']>=1 and a['collisions']==0
    assert tuple(a['delivery_route'][0])==LIB and tuple(a['delivery_route'][-1])==ENG
    assert tuple(a['support_route'][0])==SUPPORT_START and tuple(a['support_route'][-1])==SUPPORT_GOAL
    for delivery,support in zip(a['delivery_route'],a['support_route']): assert delivery!=support
    for t in range(1,len(a['delivery_route'])):
        assert not (a['delivery_route'][t]==a['support_route'][t-1] and a['support_route'][t]==a['delivery_route'][t-1])
    assert any(e['kind']=='observation' for e in a['events'])
    assert any(e['kind']=='tick' and e['neural_eta'] is not None for e in a['events'])

def test_ablation():
    assert not run('no_bayes',5)['success']
    assert not run('no_coord',5)['success']
    assert not run('no_replan',5)['success']
    assert not run('no_safety',5)['success']
    assert run('no_nn',5)['success']

def test_math():
    assert abs(belief_update(.2,[True,True])-.8892307692307693)<1e-7
    assert search(LIB,ENG)[0][0]==LIB

if __name__=='__main__':
    test_full();test_ablation();test_math();print('PASS: full mission, coordination, ablations, Bayes and search')
