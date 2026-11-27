"""Behavioral checks of bounded XYZ diagnostics, using isolated retained stores."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import anyio
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from workbench.repair_analysis import analyze


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

        # One control moves a fit point in X AND a neighboring layer in Y.
        # Another control can independently preserve that neighbor.
        matrix = sparse.csr_matrix([[1., 0.], [0., 0.], [0., 0.],
                                    [0., 0.], [2., 1.], [0., 0.]])
        np.savez(self.root/'response.npz', data=matrix.data, indices=matrix.indices, indptr=matrix.indptr,
                 shape=matrix.shape, baseline_xyz=np.zeros((2, 3)), lower_delta=[-2., -3.], upper_delta=[2., 3.])
        np.savez(self.root/'native.npz', co=np.zeros((2, 3)))
        def ref(name):
            p=self.root/name
            return dict(path=name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        domain=dict(source_state_id='fixture-state', pose={'blink':1.}, frame='world', units='scene units', dependency_fingerprint='fixture-dependencies')
        support=dict(status='qualified', correspondence='qualified', visibility='visible',
                     registration=dict(status='qualified', error_bound=0.), evidence=['inert qualified fixture'])
        self.case=dict(schema_version=1, question='Fit the point while preserving its coupled neighbor', state=domain,
            outputs=[dict(object='face', native_vertex=0, layer='skin'),dict(object='face',native_vertex=1,layer='skin')],
            controls=[dict(id='shape-X',meaning='fixture shape displacement'),dict(id='neighbor-Y',meaning='independent preservation control')],
            response=dict(domain,kind='exact_linear',validity_status='validated',validation_evidence=['inert exact fixture'],arrays=ref('response.npz')),
            native_baselines=[dict(object='face',frame='world',source_state_id='fixture-state',file=ref('native.npz'),xyz_key='co')],
            required_layers=['skin'], layers=[dict(name='skin',complete_for_controls=['shape-X','neighbor-Y'],missing=[],evidence=['fixture complete influence'])],
            targets=[dict(id='fit-X',region='target',terms=[dict(output=0,direction=[1,0,0])],lower=.999,upper=1.001,scale=.001,support=support)],
            preservation=[dict(id='preserve-Y',region='neighbor',terms=[dict(output=1,direction=[0,1,0])],lower=-.001,upper=.001,scale=.001,reason='preserve neighbor',evidence=['fixture preservation'])])

    def run_case(self, delta=None):
        path=self.root/'case.json'; path.write_text(json.dumps(self.case))
        full=analyze(path,delta,output=self.root/'report.json')
        return full,full

    def test_coupled_candidate_preserves_neighbor_and_retains_arrays(self):
        result,full=self.run_case()
        self.assertEqual(result['disposition'],'candidate')

        with np.load(full['prediction']['path']) as data:
            self.assertAlmostEqual(data['predicted_xyz'][0,0],1.,places=5)
            self.assertLess(abs(data['predicted_xyz'][1,1]),.00101)
            self.assertAlmostEqual(data['control_delta'][1],-2.,places=2)
        self.assertEqual(full['layer_effects'][0]['outputs'],2)
