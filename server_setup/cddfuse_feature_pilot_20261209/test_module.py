import unittest
import torch
from module import Adapter,auxiliary,correlation


class ScientificControls(unittest.TestCase):
    def test_capacity_initialization_and_gradient(self):
        torch.set_num_threads(1);r=torch.randn(2,12,8,8);t=torch.randn_like(r)
        arms=[]
        for kind in ['ordinary','split','correlation']:
            torch.manual_seed(10);a=Adapter(kind,12,4);arms.append(a)
        self.assertEqual(len({sum(p.numel() for p in a.parameters()) for a in arms}),1)
        outputs=[a(r,t)[0] for a in arms]
        self.assertTrue(all(torch.equal(outputs[0],f) for f in outputs))
        for a in arms:
            f,parts=a(r,t);rec,cc,cb,cd=auxiliary(parts,r,t)
            loss=f.square().mean()+rec+(cc if a.kind=='correlation' else 0)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in a.parameters() if p.grad is not None),0)

    def test_correlation_not_energy(self):
        torch.manual_seed(1);x=torch.randn(2,12,8,8)
        self.assertAlmostEqual(float(correlation(x,x)),1.,places=5)
        self.assertAlmostEqual(float(correlation(x,3*x+2)),1.,places=5)
        self.assertTrue(torch.isfinite(correlation(torch.zeros_like(x),x)))

if __name__=='__main__':unittest.main()
