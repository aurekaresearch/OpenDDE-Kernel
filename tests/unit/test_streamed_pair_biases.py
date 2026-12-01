import gc
import weakref
import pytest
from opendde_kernel.integrations.opendde_bioir_modules import _LazyPairBiases


def test_sequence_does_not_retain_previously_yielded_layers():
    class Value: pass
    references=[]
    def project(index):
        value=Value();value.index=index;references.append(weakref.ref(value));return value
    sequence=_LazyPairBiases(24,project)
    assert len(sequence)==24
    for index,value in enumerate(sequence):
        assert value.index==index
    del value
    gc.collect()
    assert all(reference() is None for reference in references)
    assert sequence[-1].index==23
    with pytest.raises(IndexError):sequence[24]
    with pytest.raises(TypeError):sequence[:2]


def test_each_iteration_projects_each_layer_in_order_without_hidden_cache():
    calls=[]
    sequence=_LazyPairBiases(3,lambda i:(calls.append(i),i)[1])
    assert list(sequence)==list(sequence)==[0,1,2]
    assert calls==[0,1,2,0,1,2]
