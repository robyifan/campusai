"""V5 regression tests: python test_v5.py"""
import unittest
from mission_v2 import run
from server import param
class V5Tests(unittest.TestCase):
    def test_route_changes_with_wall(self):
        baseline=run(seed=5)
        modified=run(seed=5,extra_blocked=[[0,4]])
        self.assertTrue(baseline['success'])
        self.assertTrue(modified['success'])
        self.assertNotEqual(baseline['delivery_route'],modified['delivery_route'])
        self.assertNotIn([0,4],modified['delivery_route'])
    def test_param_validation(self):
        cfg=param({'extra_blocked':[[0,4]]})
        self.assertEqual(cfg['extra_blocked'],[[0,4]])
        for cells in ([[0,0]], [[0,99]], [[1,2]], [[0,4]]*36):
            with self.assertRaises(ValueError):param({'extra_blocked':cells})
    def test_same_config_deterministic(self):
        a=run(seed=5,extra_blocked=[[0,4]],mode='full')
        b=run(seed=5,extra_blocked=[[0,4]],mode='full')
        self.assertEqual(a['delivery_route'],b['delivery_route'])
        self.assertEqual(a['events'],b['events'])
if __name__=='__main__':unittest.main()
