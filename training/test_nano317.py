import tempfile, pathlib, unittest, json
import torch
from nano317 import Nano, load, scores, fixture, export, kv4, rope
class Test(unittest.TestCase):
    def test_contract(self):
        m=Nano()
        self.assertEqual(sum(p.numel() for p in m.parameters()),317088)
        self.assertEqual(2*4*256*(12+4),32768)
        x=torch.randn(2,1,8,24)
        self.assertTrue(torch.allclose(x.norm(dim=-1),rope(x).norm(dim=-1),atol=1e-5))
        self.assertTrue(torch.isfinite(kv4(torch.zeros_like(x))).all())
    def test_train_export(self):
        m=Nano(); m.trit(True);m.cache4=True
        s=scores(m,fixture()[0],'cpu');s.sum().backward()
        self.assertTrue(torch.isfinite(s).all())
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(export(m,pathlib.Path(d)),185568)
    def test_leakage(self):
        rows=fixture();rows[-1]['group']=rows[0]['group']
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'data.jsonl';p.write_text('\n'.join(map(json.dumps,rows)))
            with self.assertRaises(ValueError):load(p)
if __name__=='__main__':
    torch.set_num_threads(2);unittest.main()
