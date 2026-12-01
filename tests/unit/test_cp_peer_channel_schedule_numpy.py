"""CPU transport scheduling properties; not a substitute for native NCCL tests."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import os

import numpy as np

class Tensor:
    def __init__(self, value, channel=0, row=0):
        self.value=value;self.channel=channel;self.row=row
    @property
    def shape(self):return self.value.shape
    @property
    def dtype(self):return self.value.dtype
    @property
    def ndim(self):return self.value.ndim
    @property
    def device(self):return SimpleNamespace(type='cpu')
    @property
    def requires_grad(self):return False
    def numel(self):return self.value.size
    def __getitem__(self,index):return Tensor(self.value[index],self.channel,self.row)
    def to(self,device=None):return Tensor(self.value.copy(),self.channel,self.row)
    def new_empty(self,*shape):return Tensor(np.empty(shape,dtype=self.value.dtype))
    def element_size(self):return self.value.dtype.itemsize
    def narrow(self,dim,start,count):
        dim%=3;index=[slice(None)]*3;index[dim]=slice(start,start+count)
        return Tensor(self.value[tuple(index)],self.channel+(start if dim==0 else 0),self.row+(start if dim==1 else 0))
    def contiguous(self):return Tensor(np.ascontiguousarray(self.value),self.channel,self.row)
    def copy_(self,other):self.value[...] = other.value

class Pending:
    def __init__(self,output,work,channels):self.output=output;self.channels=channels
    def wait(self):return self.output.value[:self.channels]

class ScheduleTests(unittest.TestCase):
    def test_exact_owned_rows_with_ragged_channels_and_subgroups(self):
        path=Path(__file__).parents[2]/'src/opendde_kernel/_vendor/opendde_foldcp/pairformer.py'
        tree=ast.parse(path.read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_redistribute_contraction_channels_to_rows_low_memory')
        # Avoid importing Torch: execute the real transport function against a
        # deterministic model of peer receives, including non-default rank IDs.
        node.returns=None
        for argument in node.args.args+node.args.kwonlyargs:argument.annotation=None
        checks=0
        for cp in (1,2,3,4,8):
          for n,channels in ((1,3),(7,5),(17,11),(31,32)):
            rows=(n+cp-1)//cp;local_c=(channels+cp-1)//cp
            full=np.arange(cp*local_c*cp*rows*n,dtype=np.float32).reshape(cp*local_c,cp*rows,n)
            full[channels:]=0;full[:,n:]=0
            for budget in (0,1,rows*n*4,2*rows*n*4+1):
              for rank in range(cp):
                sends=[]
                def exchange(operations):
                    send,recv=operations;value=send.tensor
                    peer=(send.peer-7)//2
                    expected=full[value.channel:value.channel+value.shape[0],peer*rows:(peer+1)*rows,:]
                    np.testing.assert_array_equal(value.value,expected)
                    assert value.value.flags.c_contiguous and recv.tensor.value.flags.c_contiguous
                    if budget:assert value.value.nbytes<=max(budget,rows*n*4)
                    target=recv.tensor;start=target.channel
                    target.value[...] = full[start:start+target.shape[0],rank*rows:(rank+1)*rows,:]
                    sends.append(send)
                    return [SimpleNamespace(wait=lambda:None),SimpleNamespace(wait=lambda:None)]
                dist=SimpleNamespace(get_world_size=lambda group:cp,get_rank=lambda group:rank,
                    get_global_rank=lambda group,peer:2*peer+7,isend='send',irecv='recv',
                    P2POp=lambda op,tensor,peer,*rest:SimpleNamespace(op=op,tensor=tensor,peer=peer),
                    batch_isend_irecv=exchange)
                scope={'dist':dist,'os':os,'_PendingContractionRowRedistribution':Pending}
                exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
                source=Tensor(full[rank*local_c:(rank+1)*local_c],channel=rank*local_c)
                with patch.dict(os.environ,{'FOLDCP_ROW_REDISTRIBUTION_CHUNK_BYTES':str(budget)}):
                    actual=scope[node.name](source,channels=channels,spec=SimpleNamespace(local_size=rows),group=None).wait()
                np.testing.assert_array_equal(actual,full[:channels,rank*rows:(rank+1)*rows,:])
                checks+=1
        self.assertEqual(checks,288)

if __name__=='__main__':unittest.main()
