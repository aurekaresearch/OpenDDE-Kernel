"""CUDA launch bounds are independent of GPU model and CP count."""
import ast
from pathlib import Path
import pytest


def load_chunks():
    path=Path(__file__).parents[2]/'src/opendde_kernel/ops/cp_channel_trimul.py'
    node=next(n for n in ast.parse(path.read_text()).body
              if isinstance(n,ast.FunctionDef) and n.name=='output_row_chunks')
    namespace={}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),namespace)
    return namespace['output_row_chunks']


@pytest.mark.parametrize('total',[0,1,65535*32,65535*32+1,1000*7998,3333*9999])
@pytest.mark.parametrize('block',[16,32,64,128])
def test_every_point_covered_once_without_axis1_overflow(total,block):
    chunks=list(load_chunks()(total,block))
    cursor=0
    for first,length in chunks:
        assert first==cursor and first%block==0
        assert 0<length<=block*65535
        assert (length+block-1)//block<=65535
        cursor+=length
    assert cursor==total


def test_invalid_extent_is_rejected():
    with pytest.raises(ValueError):list(load_chunks()(-1,32))
