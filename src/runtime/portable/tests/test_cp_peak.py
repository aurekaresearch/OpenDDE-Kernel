"""Check CP and wide single-device scope, build anchors and fail-closed rematerialization."""
from pathlib import Path
import re
import runpy
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
BUILD = runpy.run_path(str(ROOT / "portable/native/materialize.py"))
PATCH = runpy.run_path(str(ROOT / "portable/native/cp_peak.py"))
HEADS = "core/model/large/b111_heads.hpp"
PLAN = "core/model/large/b111_launch.hpp"
CALL = "core/model/large-medium/a99_result.inc"
CYCLE = "core/model/large/a105_cycle.hpp"
RECYCLE = "core/operators/large/a88_recycle.hpp"
MSA = {
    RECYCLE,
    CYCLE,
    "core/engine/large-medium/a72_device.hpp",
    "core/model/large-medium/prediction.inc",
    "core/model/large/b106.hpp",
    "core/operators/large/a105_tm.hpp",
}


def test_independent_peak_windows():
    stock = BUILD["snapshot"](ROOT / "a800/native")
    staged = stock.copy()
    PATCH["confidence"](staged)
    assert {k for k in staged if stock[k] != staged[k]} == {HEADS, CALL, PLAN}
    PATCH["msa"](staged)
    assert {k for k in staged if stock[k] != staged[k]} == {HEADS, CALL, PLAN} | MSA
    for path, owner in ((HEADS, "launch.stack.refiner_link()"),
                        ("core/engine/large-medium/a72_device.hpp", "driver")):
        assert staged[path].count(PATCH["_bound_peak"](owner).encode()) == 1
    assert b"slots=" in staged[CYCLE]
    with pytest.raises(ValueError):
        PATCH["apply"](staged)
    for bad in (b"", stock[CYCLE] * 2):
        with pytest.raises(ValueError):
            PATCH["apply"]({**stock, CYCLE: bad})
    for bad in (b"", stock[CALL] * 2):
        with pytest.raises(ValueError):
            PATCH["confidence"]({**stock, CALL: bad})
    for bad in (b"", stock[PLAN] * 2):
        with pytest.raises(ValueError):
            PATCH["confidence"]({**stock, PLAN: bad})


@pytest.mark.parametrize("sm", [80, 90, 100, 120])
def test_peak_in_materialized_worker(sm, tmp_path):
    tree = tmp_path / "worker"
    meta = BUILD["materialize"](ROOT / "a800/native", ROOT / "portable/native/images", sm, tree)
    for name, key in ((CYCLE, b"CP_MSA_LEASE"), (HEADS, b"CP_SCORE")):
        source = (tree / name).read_bytes()
        assert source.count(key) == 1
        assert BUILD["sha"](source) == meta["sources"][name]
    # The caller must stop reading z; a late read would see an empty handle.
    call = (tree / CALL).read_text()
    take = "confidence.run(fields,embedded,s,std::move(z),coordinates,*head_driver)"
    assert call.count(take) == 1
    before_else, after_else = call.split(take)[1].split("#else", 1)
    assert not re.search(r"\bz\b", before_else + after_else.split("#endif", 1)[1])
    assert not re.search(r"\bz\b", (tree / "core/model/shared/a100.inc").read_text())
    assert "const T& s,const T& z,const T& coords" in (tree / "core/model/medium/b111_heads.hpp").read_text()
    source = (tree / HEADS).read_text()
    assert "const T& s,T z,const T& coords" in source
    body = source[source.index('pred.emplace("contact_probs"'):source.index("return pred;")]
    assert body.index("contact(w,z,op.arena)") < body.index("auto base=(l+r)+z;") < body.index("if(striped)z.reset();")
    assert source.count("op.arena.reserve(") == source.count("HEAD_ARENA ") == 1
    tm = source[source.index("    T tm("):source.index("    T ta(")]
    assert 'need(plan.replay==arena.ab.defined()' in tm
    assert 'plan.replay?xin.view({512,p,p}):at::empty(' in tm
    replay = tm.index("xin=arena.plane(xin,1);")
    assert tm.count('issue({ptr(z),affine("in.weight"),affine("in.bias"),ptr(xin)});') == 2
    assert tm.rindex("at::matmul_out(") < replay < tm.rindex('affine("in.weight")')
    assert tm.rindex('affine("in.weight")') < tm.index('affine("out.weight")') < tm.index("out=x.view(")
    assert BUILD["sha"]((tree / PLAN).read_bytes()) == meta["sources"][PLAN]
    assert "arena.plane(base,1)" in source and "delta._version()-initial" in source
    release = source.index("op.arena.ab.reset();")
    assert source.index("pair_scores(post,zi,ae,de,op.arena)") < release < source.index("at::stack(ae)")
    assert 'HEAD_ARENA' not in (tree / "core/model/medium/b111_heads.hpp").read_text()
    assert not re.search(r"\bz\b", body.split("if(striped)z.reset();")[1])
    assert body.index("sample<5;") < body.index("auto zi=base+") < body.index("if(striped && sample+1==5)base.reset();")
    assert not re.search(r"\bbase\b", body.split("base.reset();")[1])
    assert (tree / RECYCLE).read_text().count("std::tie(s,z)=stack(s,std::move(z));") == 1


def test_confidence_arena_policy(tmp_path):
    """Compile the generated P1/CP gate and diagnostic, without a device."""
    files = BUILD["snapshot"](ROOT / "a800/native")
    for anchor in (b"auto ab=at::empty({1024,p,p}", b"delta=at::empty_like(flat)", b"auto joined=at::empty_like(base)"):
        with pytest.raises(ValueError):
            PATCH["confidence"]({**files, HEADS: files[HEADS].replace(anchor, b"")})
    PATCH["confidence"](files)
    text = files[HEADS].decode()
    gate = text[text.index("const bool striped="):text.index('pred.emplace("contact_probs"')]
    code = """
    #include <cassert>
    #include <cstdio>
    #include <initializer_list>
    struct Z { long long n; long long numel(){return n*n*512;} };
    struct Plan {
        struct { long long p; bool split; bool split_confidence(){return split;} } tm;
    };
    struct Link {
        int degree;
        Link& refiner_link(){return *this;}
        int refiner_degree(){return degree;}
    };
    struct Launcher {Link stack;};
    struct Host {};
    struct Arena {
        struct {long long bytes=0; long long nbytes(){return bytes;}} ab;
        void reserve(Z, long long p){assert(ab.bytes==0);ab.bytes=2048*p*p;}
    };
    template<class F> struct Steps { F& launch; Plan plan; Arena arena{}; };
    void need(bool ok,const char*){if(!ok)throw 1;}
    template<class F> bool trial(F launch, long long n,bool split=true){
        Z z{n}; Plan plan{{(n+15)/16*16,split}};
    """ + gate + """
        return op.arena.ab.bytes!=0;
    }
    int main(){
        assert(!trial(Host{},2049));
        for(int d: {1,2,4,8}){
            Launcher l{{d}};
            assert(!trial(l,2048));
            assert(trial(l,2049));
            try{trial(l,2049,false);assert(false);}catch(int e){assert(e==1);}
        }
    }
    """
    exe = tmp_path / "arena"
    subprocess.run(["c++", "-std=c++20", "-x", "c++", "-", "-o", str(exe)],
                   input=code, text=True, check=True, cwd=tmp_path)
    result = subprocess.run([str(exe)], capture_output=True, text=True, check=True, cwd=tmp_path)
    assert not result.stdout
    assert result.stderr.splitlines() == [f"HEAD_ARENA n=2049 bytes={2048*2064**2}"] * 4


def test_last_read_ownership(tmp_path):
    """Exercise generated handle transfers, including a separate live owner."""
    stock = BUILD["snapshot"](ROOT / "a800/native")
    patched = stock.copy()
    PATCH["apply"](patched)

    def once(text, pattern):
        match, = re.findall(pattern, text)
        return match

    def model(files, name):
        body = files[HEADS].decode().split('pred.emplace("contact_probs"')[1]
        arg = once(files[HEADS].decode(), r"Weights run\(const Weights& f,const T& embedded,const T& s,([^,]+),")
        call = once(files[CALL].decode(), r"confidence\.run\(fields,embedded,s,(.*),coordinates,")
        step = once(files[RECYCLE].decode(), r"std::tie\(s,z\)=stack\(.+;")
        def releases(var):
            return "".join(re.findall(r"if\(striped[^;]*\)" + var + r"\.reset\(\);", body))
        return f"""
        struct {name} {{
            void run({arg},bool striped,bool expect) {{
                assert(z && *z==48);
                auto base=std::make_shared<int>(*z+1);
                {releases('z')}
                for(int sample=0;sample<5;++sample){{
                    auto zi=*base+sample;
                    {releases('base')}
                    assert(zi==49+sample && input.expired()==expect);
                    assert(!base==(striped && sample==4 && patched));
                }}
            }}
            static constexpr bool patched={str(files is patched).lower()};
            std::weak_ptr<int> input;
            void trial(bool striped,bool alias){{
                int s=1;
                T z=std::make_shared<int>(0);
                std::weak_ptr<int> old=z;
                auto stack=[&](int s,T x){{
                    for(int i=0;i<48;++i){{
                        x=std::make_shared<int>(*x+1);
                        assert(old.expired()==patched);
                    }}
                    return std::make_pair(s,x);
                }};
                {step}
                input=z;
                auto keep=alias?z:T{{}};
                run({call},striped,patched && striped && !alias);
                if(alias)assert(*keep==48);
                assert(input.expired()==(patched && !alias));
            }}
        }};
        """

    code = """
    #include <cassert>
    #include <tuple>
    #include <memory>
    using T=std::shared_ptr<int>;
    """ + model(stock, "Old") + model(patched, "New") + """
    int main(){
        for(bool s:{false,true})for(bool a:{false,true}){
            Old{}.trial(s,a);
            New{}.trial(s,a);
        }
    }
    """
    exe = tmp_path / "ownership"
    subprocess.run(["c++", "-std=c++20", "-x", "c++", "-", "-o", str(exe)],
                   input=code, text=True, check=True, cwd=tmp_path)
    subprocess.run([str(exe)], check=True, cwd=tmp_path)


def test_peak_selection(tmp_path):
    expr = PATCH["_bound_peak"]("driver")
    source = """
    struct Driver { int p; constexpr int refiner_degree() const {return p;} };
    struct Plane { long long elements; constexpr long long numel() const {return elements;} };
    constexpr bool bounded(Driver driver, Plane z) {
        return """ + expr + """;
    }
    static_assert(!bounded({1},{2147483647LL}));
    static_assert(!bounded({1},{2147483648LL}));
    static_assert(bounded({1},{2147483649LL}));
    static_assert(bounded({2},{1}) && bounded({4},{1}) && bounded({8},{1}));
    static_assert(bounded({2},{4294967296LL}));
    """
    subprocess.run(["c++", "-std=c++20", "-fsyntax-only", "-x", "c++", "-"],
                   input=source, text=True, check=True, cwd=tmp_path)


def test_cp_activation_allocation_owners(tmp_path):
    """Run generated allocation and retirement blocks against two disjoint allocators."""
    stock = BUILD["snapshot"](ROOT / "a800/native")
    files = stock.copy()
    PATCH["activation_pool"](files)
    driver = "core/operators/large/ta_driver.cpp"
    body = "core/operators/large-medium/range_driver.inc"
    assert {p for p in files if files[p] != stock[p]} == {driver, body}
    assert b'#define ODE_CP_POOL\n#include "range_driver.inc"\n#undef ODE_CP_POOL' in files[driver]
    with pytest.raises(ValueError):
        PATCH["activation_pool"](files)

    src = files[body].decode()
    blocks = re.findall(r"#ifdef ODE_CP_POOL\n.*?#endif", src, re.S)
    assert len(blocks) == 5
    cleanup = src[src.index("    void cleanup117"):src.index("    void start117")]
    reserve = src[src.index(blocks[2]):src.index("temp117=fresh;")+len("temp117=fresh;")]
    early = src[src.index("const auto old_x=temp117;"):src.index("const auto old_w=cache117;")]
    normal = src[src.rindex(blocks[4]):].split("if(blocks23==", 1)[0]
    assert src.index("cu(cuStreamSynchronize(nullptr));") < src.index(early) < src.index(normal)
    shim = r"""
    #include <cassert>
    #include <cstdint>
    #include <initializer_list>
    #include <cstdio>
    #define ODE_CP_POOL
    using CUdeviceptr=uintptr_t;
    constexpr size_t tempBytes117=4188269568ull;
    size_t available_bytes=0;
    int queried=0,allocated=0,freed=0,reset_count=0,fences=0;
    bool synced=false,fail=false;
    void ensure(bool b,const char*){assert(b);}
    void cu(int rc){assert(!rc);}
    int cuMemGetInfo(size_t* a,size_t*){*a=available_bytes; ++queried; return 0;}
    int cuMemAlloc(CUdeviceptr* x,size_t n){
        assert(n==tempBytes117); *x=256; ++allocated; return 0;
    }
    int cuMemFree(CUdeviceptr x){assert(x==256); ++freed; return 0;}
    int cuStreamSynchronize(void*){synced=true; ++fences; return 0;}
    namespace at {
        constexpr int kCUDA=9,kByte=1;
        struct TensorOptions {
            auto device(int d,int i){assert(d==9 && !i); return *this;}
            auto dtype(int t){assert(t==1);return *this;}
        };
        struct Tensor {
            bool live=false;
            bool defined(){return live;}
            void* data_ptr(){assert(live); return reinterpret_cast<void*>(512);}
            void reset(){assert(synced && live);live=false;++reset_count;}
        };
        Tensor empty(std::initializer_list<int64_t> n,TensorOptions){
            assert(n.size()==1 && *n.begin()==tempBytes117); if(fail)throw 1; return {true};
        }
    }
    struct Worker {
        struct CP {
            bool enabled=true;
            bool active()const{return enabled;}
            unsigned rank()const{return 0;}
        } cp;
        CUdeviceptr temp117=0,cache117=0;
    """ + blocks[0] + "\n" + cleanup + """
        void start(){CUdeviceptr fresh=0;
    """ + reserve + """
        }
        void retire(bool four){
            cuStreamSynchronize(nullptr);
            if(four){
    """ + early + """
            }else{
    """ + normal + """
            }
        }
    };
    int main(){
        for(int path=0;path<3;++path){
            for(bool cp: {false,true}){
                Worker w;
                w.cp.enabled=cp;
                for(bool tight: {false,true}){
                    synced=false;
                    available_bytes=tight?tempBytes117-1:tempBytes117;
                    w.start();assert(w.temp117==(tight?512:256));
                    if(path!=2)w.retire(path==0);
                    w.cleanup117();
                    if(path!=2 || tight)assert(!w.temp117);
                    assert(!w.activation_pool.defined());
                    w.temp117=0;
                }
            }
        }
        assert(queried==12 && allocated==6 && freed==6 && reset_count==6 && fences==10);
        fail=true;
        for(bool cp: {false,true}){
            Worker w;
            w.cp.enabled=cp;
            try{w.start();assert(false);}catch(int){w.cleanup117();}
            assert(!w.temp117 && !w.activation_pool.defined() && allocated==6 && freed==6);
        }
    }
    """
    exe = tmp_path / "cp_scratch"
    subprocess.run(["c++", "-std=c++20", "-x", "c++", "-", "-o", str(exe)],
                   input=shim, text=True, check=True, cwd=tmp_path)
    subprocess.run([str(exe)], check=True, cwd=tmp_path)
