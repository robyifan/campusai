"""Fast regression + correctness checks for actual advanced AI solvers."""
import unittest
from advanced_algorithms import (csp_solve,allocate_slots,minimax_priority,temporal_astar,
                                  plan_two_robots,Kalman1D,proportional_control)
from mission_v6 import run,STARTS,GOALS
from ai_algorithms import legal
class TestAdvanced(unittest.TestCase):
    def test_csp_sat_unsat(self):
        solution,stat=csp_solve(['x','y'],{'x':[1,2],'y':[1,2]},[(('x','y'),lambda x,y:x!=y)])
        self.assertNotEqual(solution['x'],solution['y'])
        no,_=csp_solve(['x','y'],{'x':[1],'y':[1]},[(('x','y'),lambda x,y:x!=y)])
        self.assertIsNone(no)
        agenda,_=allocate_slots(['D','S'],['pickup','dropoff','escort'],range(3))
        self.assertEqual(agenda['pickup'][0],agenda['dropoff'][0]);self.assertLess(agenda['pickup'][1],agenda['dropoff'][1])
    def test_game(self):
        move,proof=minimax_priority({'mild':1,'severe':2},{'mild':0,'severe':8})
        self.assertEqual(move,'D');self.assertEqual(proof['value'],-2)
    def test_time_aware_path(self):
        cells=lambda p:0<=p[0]<3 and 0<=p[1]<3
        routes,info=plan_two_robots({'D':(0,0),'S':(0,2)},{'D':(0,2),'S':(0,0)},cells)
        self.assertIsNotNone(routes)
        for t in range(len(routes['D'])):
            self.assertNotEqual(routes['D'][t],routes['S'][t])
            if t:
                self.assertFalse(routes['D'][t]==routes['S'][t-1] and routes['S'][t]==routes['D'][t-1])
    def test_kalman_controller(self):
        f=Kalman1D(0,variance=.5,measurement_variance=.1)
        info=f.step(1,1.1)
        self.assertGreater(info['gain'],0)
        self.assertLess(info['gain'],1)
        self.assertAlmostEqual(proportional_control((0,0),(2,0))[0],1)
    def test_mission(self):
        result=run(seed=5)
        self.assertTrue(result['success'])
        self.assertGreaterEqual(result['replans'],1)
        self.assertTrue(any('estimate' in e['robots']['D'] for e in result['events'] if e['type']=='move'))
        self.assertIn('pickup',result['csp_agenda'])
    def test_determinism(self):
        a,b=run(seed=5),run(seed=5)
        self.assertEqual(a['number_of_steps'],b['number_of_steps'])
        self.assertEqual(a['posterior'],b['posterior'])
if __name__=='__main__':unittest.main()
