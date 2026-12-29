"""CPU-only dispatch test. Accept a materialized SM80 tree, not the original CUDA source."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def cut(text, start, end):
    if text.count(start) != 1:
        raise ValueError(start)
    i = text.index(start)
    return text[i:text.index(end, i)]


def verify(tree, tmp, cp=None, expected=None, mutations=False):
    raw = (tree/'target.json').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected and expected != digest:
        raise ValueError('target.json does not match the requested tree')
    print('target', digest, flush=True)
    manifest = json.loads(raw)
    if manifest['target_sm'] != 80:
        raise ValueError('host test uses SM80 launch metadata')
    for rel, pin in manifest['sources'].items():
        if hashlib.sha256((tree / rel).read_bytes()).hexdigest() != pin:
            raise ValueError(rel)
    core = tree / 'core'
    eng, ops = core / 'engine', core / 'operators'
    pair, common = eng / 'large-medium', ops / 'large-medium'
    parallel = ops / 'parallel'
    if cp is not None:
        for name in ('partition.hpp','context.hpp','collectives.hpp','projection.inc','attention.inc','gemm.inc'):
            source = (cp/name).read_bytes()
            if name == "attention.inc" and manifest["target_sm"] == 80:
                # Only kernel selection differs. Keep the actual emitted code in the test.
                assert source.count(b"functions.at(231)") == 1
                source = source.replace(b"functions.at(231)", b"functions.at(mixed?246:231)")
            if (parallel/name).read_bytes() != source:
                raise ValueError(name)
        for code, unit in [('local.inc','pair_program.cpp'), ('sizes.inc','arena.cpp')]:
            if (pair/unit).read_bytes().count((cp/code).read_bytes()) != 1:
                raise ValueError(code)
    for family in ('large', 'medium'):
        src = (ops/family/'ta_driver.cpp').read_text()
        if src.count('#include "gemm.inc"') != 1:
            raise ValueError(family)
        front = cut(src, 'namespace front {', '#include "context.hpp"')
        if family == 'medium':
            front = front.replace('front', 'midfront').replace('jointsites', 'midjointsites')
        (tmp/(family+'.hpp')).write_text(front)
    launch = (common/'range_driver.inc').read_text()
    emit = cut(launch, '    void quant117(', '    void end117()')
    att = cut(launch, '            auto p=args[dir23];', '            ++use23[dir23++]')
    if '#include "projection.inc"' not in emit or '#include "attention.inc"' not in att:
        raise ValueError('unexpected production wiring')
    (tmp/'emit.inc').write_text(emit)
    (tmp/'dispatch.inc').write_text(att)
    paths = [tmp, eng/'shared', pair, ops/'shared', common, parallel,
             core/'model/shared', core/'adapter/shared']
    cmd = [os.getenv('CXX', 'c++'), '-std=c++20', '-O1', '-DB47_LIBRARY', '-DB49_NO_ARCHIVE']
    cmd += ['-I'+str(p) for p in paths]
    cmd += [Path(__file__).with_name('cp_bands.cpp'), eng/'shared/b47.cpp']
    cmd += [pair/(unit+'.cpp') for unit in ('b48','b49','b50b','arena','pair_launch','pair_program')]
    cmd += [common/'ta_launch.cpp','-o',tmp/'proof']
    if sys.platform.startswith('linux'):
        cmd.append('-lcrypto')
    def run():
        subprocess.run(cmd, check=True)
        return subprocess.run([tmp/'proof', tree/'assets'], text=True, stderr=subprocess.PIPE)
    result = run()
    if result.returncode:
        raise AssertionError(result.stderr[-1200:])
    print(result.stderr.splitlines()[0], flush=True)
    if mutations:
        # Shadow only one include at a time in the temporary include directory.
        # Neither a compile error nor a crash is a successful negative test.
        for name, old, new in [
            ('context.hpp', 'Axis::Channels?128u:', 'Axis::Channels?64u:'),
            ('projection.inc', 'band.base/cp.size()', 'std::size_t(0)'),
            ('attention.inc', '?part.start:packed', '?part.start:part.start'),
            ('gemm.inc', 'g.b+=2*packed*g.ldb', 'g.b+=2*part.start*g.ldb'),
            ('context.hpp', 'cuStreamWaitEvent(link_,ready_,0)', 'cuStreamWaitEvent(link_,done_,0)'),
            ('context.hpp', 'if(last)driver(cuStreamWaitEvent(nullptr,done_,0));', ''),
            ('context.hpp', 'part.count*pitch,Collectives::byte_type,peer', 'part.count*pitch-1,Collectives::byte_type,peer'),
        ]:
            src = (parallel/name).read_text()
            if src.count(old) != 1:
                raise ValueError(old)
            path = tmp/name
            path.write_text(src.replace(old, new))
            result = run()
            path.unlink()
            if result.returncode != 1 or 'mismatch=' not in result.stderr:
                raise AssertionError((name, old, result.stderr[-500:]))
            print('rejected', name, old, result.stderr.splitlines()[-2], flush=True)


def test_cp_bands(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    native = repo/'portable/native'
    import runpy
    runpy.run_path(str(native/'materialize.py'))['materialize'](
        repo/'a800/native', native/'images', 80, tmp_path/'sm80')
    verify(tmp_path/'sm80', tmp_path, native/'cp')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tree', type=Path)
    parser.add_argument('--cp', type=Path)
    parser.add_argument('--expected')
    parser.add_argument('--mutations', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        verify(args.tree.resolve(), Path(tmp), args.cp, args.expected, args.mutations)
