"""Scientific controls: band reconstruction, fixed masks, and dev-only selection."""
import unittest
import numpy as np
import torch
from run import aggregate, conditions, decompose, masks


class DiagnosisTests(unittest.TestCase):
    def test_frequency_components_and_grid_controls(self):
        torch.manual_seed(3)
        rgb, tir = torch.randn(1,256,3), torch.randn(1,256,3)
        parts = decompose(rgb,tir)
        torch.testing.assert_close(sum(parts),rgb+tir)
        # Uniform mixing must equal spatial mixing for every allowed diagonal.
        for _, weights, family in conditions():
            if family == 'uniform':
                actual=sum(w*c for w,c in zip(weights,parts))
                torch.testing.assert_close(actual,weights[0]*rgb+weights[2]*tir)
        self.assertEqual(len(conditions()),5)
        self.assertEqual(sum(r[2]=='uniform' for r in conditions()),1)

    def test_constant_and_checkerboard_separation(self):
        axis=torch.arange(16)
        checker=((axis[:,None]+axis[None,:])%2*2-1).float().reshape(1,256,1)
        rl,rh,tl,th=decompose(torch.ones_like(checker),checker)
        torch.testing.assert_close(rl,torch.ones_like(checker))
        self.assertLess(float(rh.abs().max()),1e-6)
        self.assertLess(float(tl.abs().max()),1e-6)
        torch.testing.assert_close(th,checker)

    def test_small_target_and_empty_background(self):
        target,bg,fallback=masks([.499,.499,.002,.002])
        self.assertTrue(fallback)
        self.assertEqual(int(target.sum()),1)
        self.assertFalse((target & bg).any())
        self.assertEqual(np.flatnonzero(target)[0],119)  # tie uses row-major index
        target,bg,fallback=masks([0.,0.,1.,1.])
        self.assertFalse(fallback)
        self.assertFalse(bg.any())

    def test_complete_triplets_and_prespecified_interaction(self):
        rows=[]
        for seq in ['a','b']:
            for mode in ['direct','rms']:
                for shift in [-.15,0.,.15]:
                    for name,_,_ in conditions():
                        gain=0. if name=='original' else (.02 if shift else .01)
                        rows.append(dict(sequence=seq,frame=1,mode=mode,condition=name,shift=shift,
                                         iou=.7+gain,raw_margin=.2,hann_margin=.2))
        # An incomplete frame must not influence the matched interaction.
        rows.append(dict(sequence='a',frame=2,mode='direct',condition='original',shift=0.,
                         iou=0.,raw_margin=.2,hann_margin=.2))
        result=aggregate(rows)
        self.assertEqual(result['complete_triplet_frames'],2)
        for entry in result['interaction']:
            self.assertAlmostEqual(entry['shift_minus_center_effect']['mean'],.01)


if __name__ == '__main__':
    unittest.main(verbosity=2)
