"""CPU model of the real host-to-owned-row transport, including padding."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from test_cp_peer_channel_schedule_numpy import Tensor,Pending

class HostRowsTests(unittest.TestCase):
    def test_transport_and_accounting(self):
        path=Path(__file__).parents[2]/'src/opendde_kernel/integrations/_capacity/v040_host_product_rows.py'
        spec=importlib.util.spec_from_file_location('host_rows_cpu_model',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        checks=0
        for cp in (2,3,4,8):
          for n,channels in ((1,3),(7,5),(17,11),(31,32)):
            rows=(n+cp-1)//cp;cc=(channels+cp-1)//cp
            full=np.arange(cp*cc*cp*rows*n,dtype=np.float32).reshape(cp*cc,cp*rows,n)
            full[channels:]=0;full[:,n:]=0
            for budget in (0,1,rows*n*4,2*rows*n*4+1):
              for rank in range(cp):
                offsets={}
                def exchange(ops):
                    send,recv=ops;peer=(send.peer-7)//2;first=offsets.get(peer,0)
                    count=send.tensor.shape[0];offsets[peer]=first+count
                    expected=full[rank*cc+first:rank*cc+first+count,peer*rows:(peer+1)*rows,:]
                    np.testing.assert_array_equal(send.tensor.value,expected)
                    self.assertTrue(send.tensor.value.flags.c_contiguous)
                    self.assertTrue(recv.tensor.value.flags.c_contiguous)
                    c=recv.tensor.channel
                    recv.tensor.value[...] = full[c:c+count,rank*rows:(rank+1)*rows,:]
                    return [SimpleNamespace(wait=lambda:None),SimpleNamespace(wait=lambda:None)]
                dist=SimpleNamespace(get_world_size=lambda group:cp,get_rank=lambda group:rank,
                    get_global_rank=lambda group,peer:peer*2+7,isend='send',irecv='recv',
                    P2POp=lambda op,tensor,peer,*args:SimpleNamespace(op=op,tensor=tensor,peer=peer),batch_isend_irecv=exchange)
                torch=SimpleNamespace(distributed=dist,is_grad_enabled=lambda:False,
                    cuda=SimpleNamespace(current_device=lambda:0,is_current_stream_capturing=lambda:False),
                    device=lambda *args:'cuda:0',empty=lambda shape,dtype,device:Tensor(np.empty(shape,dtype=dtype)),
                    zeros=lambda shape,dtype,device:Tensor(np.zeros(shape,dtype=dtype)))
                source=Tensor(full[rank*cc:(rank+1)*cc,:n,:],channel=rank*cc)
                with patch.dict('sys.modules',{'torch':torch}),patch.dict(os.environ,{'FOLDCP_ROW_REDISTRIBUTION_CHUNK_BYTES':str(budget)}):
                    output=module.redistribute(SimpleNamespace(_PendingContractionRowRedistribution=Pending),source,
                        channels=channels,spec=SimpleNamespace(original_size=n,padded_size=cp*rows,local_size=rows),group=None).wait()
                np.testing.assert_array_equal(output,full[:channels,rank*rows:(rank+1)*rows,:])
                checks+=1
        self.assertEqual(checks,272)
        self.assertEqual(module.report()['calls'],checks)
        self.assertGreater(module.report()['h2d_bytes'],module.report()['host_input_bytes'])

if __name__=='__main__':unittest.main()
