import sys
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'study'/'drive_src'),str(ROOT/'study'/'independent_figures')]
from stage1_charge import calculate_transformation_ratio
from recompute_dijkstra import source_selection, impl
compute_dijkstra_shortest_distance=impl.compute_dijkstra_shortest_distance

class TestesNumericos(unittest.TestCase):
    def test_maturidade_limites_e_prioridade(self):
        self.assertEqual(calculate_transformation_ratio(420,formation='Muribeca'),0.)
        self.assertEqual(calculate_transformation_ratio(455,formation='Muribeca'),1.)
        self.assertEqual(calculate_transformation_ratio(435,formation='Coqueiro Seco'),0.)
        self.assertEqual(calculate_transformation_ratio(470,formation='Coqueiro Seco'),1.)
        self.assertAlmostEqual(calculate_transformation_ratio(455,ro=0.5,s2=0.1,formation='Muribeca'),0.)
        self.assertAlmostEqual(calculate_transformation_ratio(455,ro=0.5,s2=1.0,formation='Muribeca'),1.)
    def test_dijkstra_conexoes_ortogonais_e_diagonais(self):
        grid=np.ones((3,3),dtype=float)
        distance=compute_dijkstra_shortest_distance(grid,[0],res_m=250.)[0].reshape(3,3)
        self.assertAlmostEqual(distance[0,0],0)
        self.assertAlmostEqual(distance[0,1],250.)
        self.assertAlmostEqual(distance[1,1],250*np.sqrt(2))
        self.assertAlmostEqual(distance[2,2],500*np.sqrt(2))
    def test_subconjunto_fonte_conserva_soma_do_indicador(self):
        charge=np.arange(1,101,dtype=float).reshape(10,10)
        active,picked,stride,scale=source_selection(charge)
        self.assertLessEqual(len(picked),25)
        self.assertGreater(stride,1)
        self.assertAlmostEqual(charge[picked[:,0],picked[:,1]].sum()*scale,
                               charge[active[:,0],active[:,1]].sum())

if __name__=='__main__':unittest.main()
