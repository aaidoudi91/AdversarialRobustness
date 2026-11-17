"""Controlled CPU regression tests, no dataset download or model training."""
import importlib.util,sys,tempfile,unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import model
spec=importlib.util.spec_from_file_location('local_test_project',ROOT/'test_project.py');local_test=importlib.util.module_from_spec(spec);spec.loader.exec_module(local_test)
class ContractTests(unittest.TestCase):
 def test_shape_and_gradients(self):
  net=model.Net().cpu();x=torch.rand(2,3,32,32,requires_grad=True);out=net(x)
  self.assertEqual(tuple(out.shape),(2,10));out[:,0].sum().backward();self.assertTrue(x.grad.isfinite().all())
 def test_checkpoint_and_foreign_project_path(self):
  net=model.Net()
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/model.Net.model_file;net.save(str(path));copy=model.Net();copy.load_for_testing(tmp)
   for a,b in zip(net.parameters(),copy.parameters()):self.assertTrue(torch.equal(a,b))
 def test_all_batches_including_short_last_batch(self):
  class Fixed(torch.nn.Module):
   def forward(self,x):return x
  net=Fixed();x=torch.zeros(5,10);x[:,0]=1;y=torch.tensor([0,0,1,1,1])
  loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x,y),batch_size=2)
  local_test.device=torch.device('cpu');self.assertEqual(local_test.test_natural(net,loader,5),40)
  self.assertFalse(net.training)
  with self.assertRaises(ValueError):local_test.test_natural(net,loader,0)
if __name__=='__main__':unittest.main()
