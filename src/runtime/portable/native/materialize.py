"""Materialize a complete Linux native worker tree for a single SM, without CUDA.

Input is the reviewed a800/native checkout plus the output of rebuild.py.
Build this tree on the intended CPU architecture with build_runtime.py, not
on the generation host. Never mix workers, launchers or assets across targets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import runpy
import struct
import tempfile
from pathlib import Path

SMS = (80, 90, 100, 120)
BASE = "3b690c9de9b1e6adddb50c401a198d431417d064"
TREE = "ef3377e3a3387d46097450133035e9f02234b0f32d9ee7732f6d59a02a35c697"
BANK = "afc9a4f1245a6ea33b48be347f2f133a0b2664d7b9f8a3537d01dee5f3824feb"
ARRAY = re.compile(r"(unsigned char (\w+)\[\]\s*=\s*\{)([\d\s,]+)\}")
SHA = re.compile(r'"([a-f0-9]{64})"')
SMEM = 99328  # 98304 dynamic in IDs 10/20 + up to 1024 bytes ELF shared prefix.


def sha(data):
    return hashlib.sha256(data).hexdigest()


def need(ok, where):
    if not ok:
        raise ValueError(str(where))


def once(text, before, after):
    need(text.count(before) == 1, ("anchor", before))
    return text.replace(before, after)


def dump(obj):
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()


def localized_workspace(files):
    """Lower only the private, fully projected CP pair graph, after ABI binding."""
    root = Path(__file__).parent / "cp"

    def edit(path, *pairs):
        key = "core/" + path
        text = files[key].decode()
        for before, after in pairs:
            text = once(text, before, after)
        files[key] = text.encode()

    engine = "engine/large-medium/"
    operators = "operators/large-medium/"
    edit(engine+"arena.hpp",
         ("Layout private_result(const b48::Plan&,const b48::Route&);",
          "U projection_bytes(const b48::Buffer&,const b48::Plan&,unsigned);\n"
          "Layout private_result(const b48::Plan&,const b48::Route&,unsigned world=1);"))
    edit(engine+"arena.cpp",
         ("static Layout allocate(", (root/"sizes.inc").read_text()+"\nstatic Layout allocate("),
         ("vector<b48::Region>* early){","vector<b48::Region>* early,unsigned world=1){"),
         ("U bytes=aligned(b.bytes);","U bytes=aligned(projection_bytes(b,p,world));"),
         ("Layout private_result(const b48::Plan& p,const b48::Route& r){",
          "Layout private_result(const b48::Plan& p,const b48::Route& r,unsigned world){"),
         ("allocate(p,r,&early);","allocate(p,r,&early,world);"))
    edit(engine+"pair_program.hpp",
         ("unsigned base; U offset;","unsigned base; U offset; std::size_t command;"),
         ("    void relocate(", "    unsigned physical_world=1;\n"
          "    void localize(unsigned n,unsigned world);\n    void relocate("),
         ("    U workspace_bytes()", "    unsigned degree()const{return physical_world;}\n    U workspace_bytes()"))
    edit(engine+"pair_program.cpp",
         ("auto patch=[&](U& field){","size_t command=0;\n    auto patch=[&](U& field){"),
         ("field-origin[1]-extents[1]});","field-origin[1]-extents[1],command});"),
         ("field-origin[i]});","field-origin[i],command});"),
         ("else patch(get<b50b::Zero2D>(item.payload).dst);",
          "else patch(get<b50b::Zero2D>(item.payload).dst);\n        ++command;"),
         ("void Program::relocate(", (root/"local.inc").read_text()+"\nvoid Program::relocate("))
    edit(operators+"f116.hpp",
         ("const Pair& p,U flags){","const Pair& p,U flags,unsigned world=1){"),
         ("4096*m,1024*m", "4096ull*p.n*((p.n+world-1)/world),1024*m"),
         ("    const U m=U(p.n)*p.n;",'    need(world==1 || world==2 || world==4 || world==8,"CP width");\n'
          "    const U m=U(p.n)*p.n;"),
         ("unsigned direction,U flags){","unsigned direction,U flags,unsigned world=1){"),
         ("disjoint(p,flags);","disjoint(p,flags,world);"),
         ("unsigned d,U flags)const{","unsigned d,U flags,unsigned world=1)const{"),
         ("payload),n,d,flags);","payload),n,d,flags,world);"))
    key = "core/"+operators+"range_driver.inc"
    text = files[key].decode()
    for old, new in (
        ("pair23->get(cmds,length23,0,0),pair23->get(cmds,length23,1,0)",
         "pair23->get(cmds,length23,0,0,program->degree()),pair23->get(cmds,length23,1,0,program->degree())"),
        ("jointsites::read(cmds,length23,args,input117);","jointsites::read(cmds,length23,args,input117,program->degree());"),
    ):
        need(text.count(old)==2,old)
        text = text.replace(old,new)
    files[key] = text.encode()
    edit(operators+"range_driver.inc",
         ("site.y==U117(tm?p*p:rows)*(tm?2048:4096)",
          "site.y==front::written(j,a.rows,n,program->degree())"))
    for family in ("medium","large"):
        path = f"operators/{family}/ta_driver.cpp"
        edit(path,
             ("inline List decode(const pair52::Commands& cmds,U n,U sm=",
              r"""inline L written(U j,U rows,U n,U world){
    if(world!=1 && world!=2 && world!=4 && world!=8)throw std::invalid_argument("CP degree");
    if(j<2)return L(rows)*2048/world;
    if(j<4)return L(n)*4096*((n+world-1)/world);
    return L(4096)*((rows+world-1)/world);
}
inline List decode(const pair52::Commands& cmds,U n,U world,U sm="""),
             ("L(rows)*perrow};","written(U(v.size()),rows,n,world)};\n"
              "            need(bytes[2] && bytes[2]<=L(rows)*perrow);"),
             ("const pair53::Inputs& args){","const pair53::Inputs& args,U world=1){"),
             ("auto calls=front::decode(cmds,n);","auto calls=front::decode(cmds,n,world);"),
             ("L(a.rows)*(pg?2048:4096),a.at+1","front::written(j,a.rows,n,world),a.at+1"),
             ("g.a==g.b+pad &&","g.a==g.b+pad/world &&"),
             ("    d.start117(n,destination);",r"""    d.start117(n,destination);
    if(d.cp.active() && d.mode117){
        ensure(d.mode117==5 && d.guarded_tail207 && !d.full_recycles220 &&
               !recycle36::options(),"CP requires all projection replacements");
        const auto full=d.program->workspace_bytes();
        d.program->localize(n,d.cp.size());
        std::fprintf(stderr,"CP_ARENA rank=%u world=%u n=%u full=%zu local=%zu\n",
                     d.cp.rank(),d.cp.size(),n,size_t(full),size_t(d.program->workspace_bytes()));
    }"""))


def snapshot(source):
    files = {}
    for p in sorted(source.rglob("*")):
        need(not p.is_symlink(), p)
        if p.is_file() and "__pycache__" not in p.parts:
            files[p.relative_to(source).as_posix()] = p.read_bytes()
    digest = sha("".join(k+":"+sha(v)+"\n" for k,v in files.items()).encode())
    # Public exports omit the superseded x86 adapter wheel. It is never
    # referenced by the generated workers. Pin both complete file sets.
    exported = "e7c9d46fe94fbc45d3e2026693eef9654f6a96e276467a1f8c3c398f4f25fd5b"
    need(digest in (TREE, exported), ("not the reviewed native tree", BASE, digest))
    return files


def inspect_image(data, row):
    # CUDA 13 ELF64 objects record real SM in e_flags byte 1. The old
    # b49 reader only recognizes byte 0 of the earlier CUDA ELF encoding.
    sm = row["sm"]
    need(sha(data) == row["sha256"] and len(data) == row["size"], row["file"])
    flags = bytes([4 if sm < 100 else 2, sm, 0, 6])
    if sm == 80:
        need(row["sha256"] == row["original"] and row["kind"] == "pinned", "SM80 identity")
        if data[48:52] == bytes([80,5,80,0]):
            flags = data[48:52]
    need(data[:7] == b"\x7fELF\2\1\1" and data[16:20] == b"\2\0\xbe\0"
         and data[48:52] == flags, ("target", row["file"]))
    base = struct.unpack_from("<Q", data, 40)[0]
    stride, count, names = struct.unpack_from("<HHH", data, 58)
    need(stride == 64 and 0 < names < count and base+count*64 <= len(data), "sections")

    def section(i):
        return struct.unpack_from("<IIQQQQIIQQ", data, base+i*64)

    strs = section(names)[4]
    sections = {}
    for i in range(count):
        s = section(i)
        name = data[strs+s[0]:data.index(0, strs+s[0])].decode()
        sections[name] = (s[4], s[5])

    def records(section_name):
        start, length = sections[section_name]
        while length:
            fmt, tag, n = struct.unpack_from("<BBH", data, start)
            size = n if fmt == 4 else 0
            need(1 <= fmt <= 4 and length >= size + 4, section_name)
            yield tag, n, data[start+4:start+4+size]
            length -= size + 4
            start += size + 4

    entry = row["entry"]
    need(sections[".text."+entry][1] > 0, entry)
    need(sections.get(".nv.shared."+entry, (0,0))[1] == row["static_shared"], entry)
    abi = sorted([k, n, v.hex()] for k,n,v in records(".nv.info."+entry) if k in (16,23,25))
    need(abi == row["abi"], ("parameter ABI", entry))
    if row["file"].startswith("img"):
        # EIATTR_REGCOUNT, not sh_info (zero on recent targets).
        regs = [int.from_bytes(v[4:], "little") for k,n,v in records(".nv.info")
                if k == 47 and n == 8]
        need(len(regs) == 1 and 0 < regs[0] <= 255, entry)
        need(row["static_shared"] == (1024 if sm >= 90 and entry != "quant25" else 0), entry)
        return regs[0]


def images(bank, sm):
    manifest = (bank/"images.json").read_bytes()
    need(sha(manifest) == BANK, "not the reviewed four-target inventory")
    rows = [r for r in json.loads(manifest)["rows"] if r["sm"] == sm]
    new, regs = {}, {}
    for r in rows:
        key = r["file"]
        data = (bank/str(sm)/key).read_bytes()
        actual = inspect_image(data, r)
        if actual:
            regs[r["entry"]] = actual
        need(key not in new, key)
        new[key] = (r, data)
    need(len(new) == 86 and len(regs) == 4, "image count")
    return new, [regs[k] for k in ("quant25","tm115","mm115_512","pt25")]


def replace_bindings(files, new):
    assets = json.loads(files["core/assets.json"])
    old, refs, seen = {}, {}, set()
    for name, h in assets.items():
        data = files["assets/"+name]
        need(sha(data) == h, name)
        if name.endswith(".cubin"):
            r, blob = new[name]
            need(r["original"] == h, name)
            old[name] = (h, len(data))
            files["assets/"+name] = blob
            assets[name] = r["sha256"]
            pair = (len(data), r["size"], r["sha256"])
            need(refs.setdefault(h, pair) == pair, "duplicate alias")
    need(len(old) == 72, "standalone count")
    files["core/assets.json"] = dump(assets)
    embedded = {}

    def array(m):
        b = bytes(map(int, re.findall(r"\d+", m[3])))
        h = sha(b)
        key = m[2]+"_"+h[:12]+".cubin"
        r, data = new[key]
        need(h == r["original"] and key not in embedded, key)
        embedded[key] = r
        # Some conditional branches use the same array name twice.
        lines = [",".join(map(str, data[i:i+24]))+"," for i in range(0,len(data),24)]
        return m[1]+"\n"+"\n".join(lines)+"\n}"

    for path in ("core/operators/large-medium/range_images.inc",
                 "core/operators/large-medium/range_driver.inc",
                 "core/engine/large-medium/pair_add_image.inc"):
        files[path] = ARRAY.sub(array, files[path].decode()).encode()
    need(len(embedded) == 14 and set(new) == set(old) | set(embedded), "embedded count")
    for r in embedded.values():
        refs[r["original"]] = (None, None, r["sha256"])

    def size(i):
        return new[f"ta_{i}.cubin"][0]["size"]

    def line(name, s):
        # Recipe keys and PTX source hashes stay fixed. Replace only the
        # extent bound to the digest on this particular source line.
        if name == "b49_extra.inc" and s.startswith("{"):
            idx = int(s[1:s.index(",")])
            key = f"ta_{idx}.cubin"
            need(52 <= idx <= 60, key)
            h, n = old[key]
            seen.add(h)
            s = once(s, f",0,{n},", f",0,{size(idx)},")
            # Upgrade debug_line masking to full-object identity.
            return s[:s.index(',"",')] + ',"' + new[key][0]["sha256"] + '"},\n'
        for h in SHA.findall(s):
            if h not in refs:
                continue
            n, z, digest = refs[h]
            if n is not None and name != "a84_device.hpp":
                s, c = re.subn(r"\b"+str(n)+r"\b", str(z), s)
                need(c == 1, (name,h,n))
            seen.add(h)
            s = once(s, h, digest)
        return s

    for path,b in list(files.items()):
        if not path.startswith("core/") or path.endswith(".json"):
            continue
        name = Path(path).name
        s = b.decode()
        if name == "a84_device.hpp":
            s = once(s, "norm?64944:112608", f"norm?{size(9)}:{size(2)}")
        if name == "pair_launch.cpp":
            n = next(r["size"] for r in embedded.values() if r["entry"] == "pair_add")
            s = once(s, "sizeof(add_image)==3368", f"sizeof(add_image)=={n}")
        files[path] = "".join(line(name,t) for t in s.splitlines(True)).encode()
    need(seen == set(refs), ("unbound payloads", set(refs)-seen))

    key = "kernels/attention/identity.json"
    ident = json.loads(files[key])
    for k in ident["kernels"].values():
        r = next(row for row in embedded.values() if row["original"] == k["cubin"])
        need(r["source"] == k["source"], "attention source")
        k.update(cubin=r["sha256"], bytes=r["size"])
    ident["header_sha256"] = sha(files["core/operators/large-medium/range_images.inc"])
    ident["options"] = [f'--gpu-architecture=sm_{r["sm"]}',"--std=c++17"]
    files[key] = dump(ident)


def capacity_code(files):
    """Bound the tall refiner and denoiser working sets after source verification."""
    def edit(path, *changes):
        key = "core/model/" + path
        code = files[key].decode()
        for before, after in changes:
            code = once(code, before, after)
        files[key] = code.encode()

    # The row projection has a dynamic NKT with a negative div16 attribute.
    # A wholly masked last tile makes that ABI usable on aligned band grids.
    # The flattened image (when available) already handles aligned widths.
    path = "core/operators/shared/plane_tiles.hpp"
    code = once(files[path].decode(), "    RowBands projection_bands()const{",
                r"""    unsigned projection_stride()const{
        // _k_proj14 uses NKT for pid division only. For kt*group >= width
        // both input loads and output stores are masked. Keep pitch, the
        // inner extent and all subsequent reductions unchanged.
        return tiles+unsigned(band_projection() && tiles%16==0);
    }
    RowBands projection_bands()const{
        const unsigned stride=projection_stride();""")
    code = once(code, "!tiles || tiles%16==0", "!stride || stride%16==0 || stride>65535")
    code = once(code, "65535u/tiles", "65535u/stride")
    code = once(code, "if(band_projection())return tiles && tiles%16!=0 && tiles<=65535;",
                """if(band_projection()){
            const unsigned stride=projection_stride();
            return stride && stride%16!=0 && stride<=65535;
        }""")
    files[path] = code.encode()

    edit("large-medium/expanded_launch.hpp",
         ('    bool replay,warp;',
          r'''    bool replay,warp,stream_tm;
    // The lead doubles as normalization storage. Retain the 32-channel
    // schedule on tall planes; use four complete batches on shorter ones.
    unsigned channels_per_batch=32;
    U lead()const{return stream_tm?U(channels_per_batch)*pitch*pitch:0;}
    U data_offset()const{
        // TM is complete before TA/PT use the bank. Preserve the old
        // offset when possible, else lend the lead to KVQG + core.
        const U plane=U(pitch)*pitch*512;
        const U low=std::max(U(slab)*5*m,U(3)*flat_limit)*512;
        require(stream_tm && low<=plane+lead(),"refiner split bank");
        return std::max(plane,low);
    }'''),
         ('        if(shape.band_projection()) shape.projection_bands().visit(visit);',
          r'''        if(stream_tm)tile_geometry::RowBands(m,16,(flat_limit/m)/16,16).visit(visit);
        else if(shape.band_projection()) shape.projection_bands().visit(visit);'''),
         ('    tile_geometry::RowBands output_bands() const {',
          r'''    tile_geometry::RowBands output_bands() const {
        if(stream_tm)return {rows,64,flat_limit/64,16};'''),
         ('        replay=U(rows)*1024>=(512ull<<20);',
          r'''        replay=U(rows)*1024>=(512ull<<20);
        if(!layout.band_projection())channels_per_batch=128;
        // The flattened span image cannot consume row slices. Preserve
        // that path. A row producer accepts a whole number of true rows.
        stream_tm=requires_packed_core && (!layout.use_span() || layout.band_projection()) &&
                  U(channels_per_batch)*pitch*pitch>=U(flat_limit)*512;'''),
         ('            steps.push_back({Role::in,14,rows});',
          '            if(!stream_tm)steps.push_back({Role::in,14,rows});'),
         (r'''                steps.push_back({Role::project,span_layout?span:(m%16?15u:56u),count});
            });
            if(replay) steps.push_back({Role::in,14,rows});
            steps.push_back({Role::cols,jt%16?(m%16?16u:55u):(m%16?59u:60u),m});
            output_bands().visit([&](unsigned,unsigned count){''',
          r'''                if(stream_tm){
                    require(U(count)*layout.projection_stride()<=65535 && U(count)*m<=flat_limit,"stream projection grid");
                    steps.push_back({Role::in,(count*m)%16?14u:35u,count*m});
                }
                steps.push_back({Role::project,span_layout?span:(m%16?15u:56u),count});
            });
            if(replay && !stream_tm) steps.push_back({Role::in,14,rows});
            steps.push_back({Role::cols,jt%16?(m%16?16u:55u):(m%16?59u:60u),m});
            output_bands().visit([&](unsigned,unsigned count){
                if(stream_tm)steps.push_back({Role::in,count%16?14u:35u,count});'''),
         ('        const unsigned kt=(m+127)/128,jt=(m+63)/64,blocks=(rows+63)/64;',
          '        const unsigned kt=tile_geometry::Square(m,128,64).projection_stride(),jt=(m+63)/64;'),
         (r'''            check({plane,2048,2048,padded});
            return emit(256,2048,blocks,1,1,{rows,512,eps});''',
          r'''            require(r>1 && (id==35)==(r%16==0),"normalization band");
            check({U(r)*1024,2048,2048,stream_tm?U(r)*1024:padded});
            return emit(256,2048,(r+63)/64,1,1,{r,512,eps});'''))

    edit("large-medium/expanded_refine.hpp",
         ('using b88::need;',
          r'''using b88::need;
// Three contiguous regions [lead, A, B]. Each batched GEMM writes to the
// interval just before its A operand. The previous batch, if any, has
// already consumed those A channels on this stream. No K splitting or copy.
inline void contract_channels(T& x,const T& ab,I group,bool incoming){
    const I c=x.size(0),side=x.size(1);
    need(group>0 && c%group==0 && x.is_contiguous() && ab.is_contiguous() &&
         x.sizes().equals({c,side,side}) && ab.sizes().equals({2*c,side,side}) &&
         x.scalar_type()==bf && ab.scalar_type()==bf && x.is_alias_of(ab) &&
         ptr(x)+U(group)*side*side*2==ptr(ab),"refiner channel lead");
    for(I first=0;first<c;first+=group){
        auto dst=x.narrow(0,first,group);
        auto a=ab.narrow(0,first,group),b=ab.narrow(0,c+first,group);
        if(incoming)at::matmul_out(dst,a.transpose(-1,-2),b);
        else at::matmul_out(dst,a,b.transpose(-1,-2));
        need(ptr(dst)+dst.nbytes()==ptr(a),"refiner product write");
    }
}'''),
         (r'''    // Default-stream temporaries, private to one complete refinement. Two
    // allocations keep disjoint version counters for data and work views.''',
          r'''    // The streamed layout lends the retired second plane to TA/PT. This
    // shares a version counter, but never overlaps their scratch slices.'''),
         ('        auto affine=[&](const K& key){return ptr(g.get("layer_norm_"+key,{512}));};',
          r'''        auto affine=[&](const K& key){return ptr(g.get("layer_norm_"+key,{512}));};
        if(p.stream_tm){
            const I plane_size=pad*pad*512;
            auto bank=range(work,0,{2*plane_size+I(p.lead())},z);
            auto ab=range(bank,p.lead(),{1024,pad,pad},z);
            ab.narrow(1,n,pad-n).zero_();
            ab.narrow(2,n,pad-n).zero_();
            auto normalize_band=[&](U first,U rows,I start){
                need(rows==p.step(count).size && rows*512<=p.lead() &&
                     first+rows<=p.rows,"refiner norm rows");
                auto out=range(bank,start,{I(rows),512},z);
                issue(p,Role::in,{ptr(z)+first*1024,affine("in.weight"),affine("in.bias"),ptr(out)});
                return ptr(out);
            };
            p.visit_project([&](unsigned first,unsigned rows){
                auto in=normalize_band(U(first)*n,U(rows)*n,0);
                need(p.step(count).size==rows && first+rows<=p.m,"refiner projection rows");
                issue(p,Role::project,{in,ptr(packed),ptr(z),ptr(ab)+U(first)*pad*2});
            });
            auto product=range(bank,0,{512,pad,pad},z);
            contract_channels(product,ab,p.channels_per_batch,incoming);
            // Both projections are dead. Reuse the high plane for the
            // normalized output and the tail for the replayed input rows.
            auto xo=range(bank,plane_size,{pad*pad,512},z);
            issue(p,Role::cols,{ptr(product),affine("out.weight"),affine("out.bias"),ptr(xo)});
            auto update=range(bank,0,{n,n,512},z);
            p.output_bands().visit([&](unsigned first,unsigned rows){
                auto in=normalize_band(first,rows,2*plane_size);
                need(p.step(count).size==rows,"refiner output rows");
                const U offset=U(first)*1024;
                issue(p,Role::out,{ptr(xo)+offset,in,ptr(z)+offset,ptr(wo),ptr(wg),ptr(update)+offset});
            });
            ++reused_tm;
            return update;
        }'''),
         ('        need(dest._version()==before+(n+p.slab-1)/p.slab,"refiner slab residual writes");',
          r'''        // Two out-GEMMs per slab also advance the shared counter.
        const I writes=p.stream_tm && work.defined()?3:1;
        need(dest._version()==before+writes*((n+p.slab-1)/p.slab),"refiner slab residual writes");'''),
         (r'''            work=at::empty({plane*2},z.options());
            data=at::empty({plane},z.options());
            need(!data.is_alias_of(work) && !data.is_alias_of(z) && !work.is_alias_of(z),"scratch overlap");''',
          r'''            work=at::empty({plane*2+I(p.lead())},z.options());
            if(p.stream_tm){
                data=range(work,I(p.data_offset()),{plane},z);
            }else data=at::empty({plane},z.options());
            need(data.is_alias_of(work)==p.stream_tm && !data.is_alias_of(z) &&
                 !work.is_alias_of(z),"scratch overlap");'''),
         ('                     projections,(long long)plane*6,active?unsigned(z._version()-entry):0u);',
          r'''                     projections,(long long)(work.defined()?work.nbytes()+(p.stream_tm?0:data.nbytes()):0),
                     active?unsigned(z._version()-entry):0u);'''))

    edit("shared/b94_token.hpp",
         ('struct Ada {T gamma,w,b;};',
          r'''// Preserve the original FP32 per-token LN and the single BF16 GEMM. Only
// the preparation of its RHS is tiled. This avoids simultaneously retaining
// the full FP32 conversion, normalized tensor and its transposed copy.
inline T pair_columns(const T& pair,I row_limit){
    need(row_limit>0 && pair.dim()==3 && pair.size(0)==pair.size(1) &&
         pair.size(0)>0 && pair.size(2)==256 && pair.scalar_type()==bf &&
         pair.is_contiguous() && !pair.requires_grad(),"B94 column packing");
    auto flat=pair.view({-1,256});
    const I rows=flat.size(0);
    auto rhs=at::empty({256,rows},pair.options());
    for(I first=0;first<rows;first+=row_limit){
        const I count=std::min(row_limit,rows-first);
        auto normalized=at::layer_norm(flat.narrow(0,first,count).to(fp),{256});
        rhs.narrow(1,first,count).copy_(normalized.to(bf).transpose(0,1));
    }
    return rhs;
}
struct Ada {T gamma,w,b;};'''),
         ('        auto norm=at::layer_norm(pair.to(fp),{256}).permute({2,0,1}).contiguous();',
          r'''        // Tile whenever a full FP32 conversion would exceed
        // 2 GiB. Cap each FP32 slab at 256 MiB as in conditioning.
        // The transposed BF16 RHS and the single GEMM remain unchanged.
        auto norm=pair.numel()>INT32_MAX/4 ? detail::pair_columns(pair,262144) :
            at::layer_norm(pair.to(fp),{256}).permute({2,0,1}).contiguous();'''))

    # At the end of the first seed the refinement owners are gone. Return
    # idle allocator blocks before the trunk rebuilds its transient buffers.
    # This include is shared; the medium worker keeps its original lifetime.
    cleanup = '        clock304.mark("cleanup");'
    edit("large-medium/prediction.inc", (cleanup, cleanup + r"""
#ifdef ODE91_CUDA
        if(ordinal==0 && std::string_view(worker_family)=="large"){
            at::accelerator::emptyCache();
            std::fprintf(stderr,"BETWEEN_SEEDS_TRIM %u\n",ordinal);
        }
#endif
"""))



def row_projection_code(files):
    """Use the flattened, padded projection when the row image cannot bind KT."""
    def edit(file, *changes):
        key = "core/" + file
        code = files[key].decode()
        for a, b in changes:
            code = once(code, a, b)
        files[key] = code.encode()

    edit("adapter/shared/geometry.hpp",
         ("return pitch*pitch*512<=INT32_MAX;",
          """// The dense row count above stays signed. Padding is storage
    // only: the kernel forms a zero-based per-side element index.
    // No one-past extent is passed as an i32.
    return pitch*pitch*512-1<=INT32_MAX;"""),
         ('// Structural attention uses independent slabs.',
          '''// The row image specializes on ceil(n/128) not divisible by 16.
// The span image uses the actual n, padded pitch and flattened group count.
inline bool spatial_span(unsigned n){return (n+127)/128%16==0;}
inline bool spatial_projection(unsigned n){
    if(!residue_capacity(n))return false;
    if(!spatial_span(n))return true;
    const tile_geometry::Square q(n,128,64);
    return !q.band_projection() && q.supports_projection() &&
           q.spans<=65535 && 2*q.spans>=q.pitch*q.pitch/128;
}
// Structural attention uses independent slabs.'''),
         ('domain(((n+127)/128)%16,"large TM projection layout");',
          '''domain(spatial_projection(n),"large TM projection layout");'''))
    edit("engine/large/b114_plan.hpp",
         ("U(p)*p*512<=INT32_MAX", "U(p)*p*512-1<=INT32_MAX"),
         ('require(ceildiv(n,128)%16!=0,"missing projection specialization");',
          '''require(ode_request::spatial_projection(n),"missing projection specialization");'''),
         ('            spans({{v[0],a},{v[1],2048*1024},{v[2],e},{v[3],2*a}});',
          '''            if(ode_request::spatial_span(n)){
                const unsigned groups=ceildiv(n*p,128);
                require(v[0]==v[2],"spatial no-mask pointer");
                spans({{v[0],a},{v[1],2048*1024},{v[3],2*a}});
                return {groups%16?(n%16?4u:54u):(n%16?58u:57u),128,65536,{16,groups,1},
                        {v[0],v[1],v[2],v[3],n,p/8,groups,0,0}};
            }
            spans({{v[0],a},{v[1],2048*1024},{v[2],e},{v[3],2*a}});'''))
    edit("engine/large/b114_schedule.hpp",
         ('if(i>=41 && i<=61 && i!=53)', 'if(i==4 || (i>=41 && i<=61 && i!=53))'),
         ('add(geo.tm(1,{x,w,b,y}));',
          'add(geo.tm(1,{x,w,ode_request::spatial_span(n)?x:b,y}));'),
         ('        if(v.index==0){',
          '''        if(v.index==4 || v.index==54 || v.index==57 || v.index==58){
            const auto& a=v.args;
            require(v==b114::Geo(n).tm(1,{a[0],a[1],a[2],a[3]}),"MSA projection span");
        }else if(v.index==0){'''))
    edit("operators/large/a105_tm.hpp",
         ('issue(shape.tm(1,{ptr(xin),ptr(weight),ptr(z),ptr(ab)}));',
          'issue(shape.tm(1,{ptr(xin),ptr(weight),ptr(ode_request::spatial_span(n)?xin:z),ptr(ab)}));'))
    edit("model/large/b111_launch.hpp",
         ('span(100*groups<=96*n*((n+127)/128))',
          'span(ode_request::spatial_span(n) || 100*groups<=96*n*((n+127)/128))'))



    # The pack image takes a tile-count argument, but the core only takes
    # aligned physical strides. Copy tiles locally when the pack cannot bind.
    edit("adapter/shared/geometry.hpp",
         ('if(t%16 || n%2)return false;',
          'if(t%16 || (n%2 && uint64_t(n)*n*2048<=INT32_MAX))return false;'))
    edit("engine/large/b114_plan.hpp",
         ('guarded_confidence() && t%16 && rows>1',
          'guarded_confidence() && (t%16 || split_confidence()) && rows>1'))
    edit("model/large/b111_launch.hpp",
         ('const unsigned span=3+2*tm.parts();',
          'const unsigned span=3+2*tm.parts()-unsigned(local_tiles);'),
         ('const unsigned j=(k-8)%span;', 'const unsigned j=lane(pos);'),
         ('!j?0:j+1==span?3:j==1||!(j%2)?1:2',
          '!j?0:j==2+2*tm.parts()?3:j==1||!(j%2)?1:2'),
         ('// split_confidence implies n>1024, so 17<=t<=24; t==16 stays unsplit.',
          '// The physical program omits lane 1 when packing via local copies.'),
         ('''        const unsigned k=pos%per_block,d=3+2*tm.parts();
        return tm.split_confidence() && k>=8 && k<8+2*d ? (k-8)%d : 0;''',
          '''        const unsigned k=pos%per_block,d=3+2*tm.parts()-unsigned(local_tiles);
        if(!tm.split_confidence() || k<8 || k>=8+2*d)return 0;
        const unsigned j=(k-8)%d;
        return j+unsigned(local_tiles && j!=0);'''))
    edit("model/large/b111_heads.hpp",
         ('''                issue({ptr(bias),ptr(tiled)});
                plan.tm.bands''',
          '''                if(plan.local_tiles){
                    need(plan.logical_slot(count)==(ending?13u:9u) &&
                         plan.lane(count)==2 && local_packs==2*(count/plan.per_block)+unsigned(ending),
                         "split confidence local tiles");
                    pack_tiles(plan,bias,tiled);
                    ++local_packs;
                }else issue({ptr(bias),ptr(tiled)});
                plan.tm.bands'''))


def target_code(files, sm, regs):
    def edit(path, *pairs):
        s = files[path].decode()
        for a,b in pairs:
            s = once(s,a,b)
        files[path] = s.encode()

    # Some drivers exclude the reserved ELF prefix from the public static
    # resource count. Bound both conventions to this fixed, verified image.
    shared = "(!s || (k && s==1024))" if sm >= 90 else "!s"
    edit("core/operators/large-medium/range_driver.inc",
         ("regs[]={27,250,252,239}", "regs[]={"+",".join(map(str,regs))+"}"),
         ("r==regs[k] && !s && !l", f"r==regs[k] && {shared} && !l"))
    edit("core/model/small/b97_device.hpp", ("img.shared>49152","img.shared>=49152"))
    flags = 0x06000000 | (sm<<8) | (4 if sm < 100 else 2)
    if sm == 80:
        flags = 0x00500550  # Original B49 members use the pre-CUDA-13 ELF encoding.
    edit("core/engine/large-medium/b49.cpp",
         ("get(48,1)==80", f"get(48,4)==0x{flags:08x}u"),
         ("tgt.sm==80",f"tgt.sm=={sm}"),
         ("tgt.optin_bytes>=160*1024", f"tgt.optin_bytes>={SMEM}"))
    for unit in ("large-medium/prediction.inc", "small/prefix91.cpp",
                 "small/b97_device.hpp", "shared/b94_device.hpp"):
        edit("core/model/"+unit, ("major==8 && minor==0", f"major=={sm//10} && minor==0"))
    device_checks = [
        ("COMPUTE_CAPABILITY_MAJOR)==8", f"COMPUTE_CAPABILITY_MAJOR)=={sm//10}"),
        ("MULTIPROCESSOR_COUNT)==108", "MULTIPROCESSOR_COUNT)>0"),
    ]
    edit("core/operators/small/b83b_driver.cpp", *device_checks,
         ("BLOCK_OPTIN)>=81920", f"BLOCK_OPTIN)>={SMEM}"))
    for fam in ("medium", "large"):
        edit(f"core/operators/{fam}/ta_driver.cpp", *device_checks,
             ("BLOCK_OPTIN)>=49152", f"BLOCK_OPTIN)>={SMEM}"),
             ("U sm=80", f"U sm={sm}"), ("sm==80", f"sm=={sm}"),
             ("target={80,", "target={"+str(sm)+","),
             ("expected A800 geometry", f"expected SM{sm} geometry"))
    for path in ("core/model/small/b97_device.hpp","core/model/shared/b94_device.hpp",
                 "core/operators/small/b83b_driver.cpp"):
        edit(path, ("SM80", f"SM{sm}"))
    edit("runtime/device.py", ('p["major"]==8',f'p["major"]=={sm//10}'),
         ('p["sm_count"]==108','p["sm_count"]>0'),
         ('p["shared"]>=163840',f'p["shared"]>={SMEM}'))
    # No bundled x86-only adapter in a portable worker. Preserve the public
    # reference path for pre-execution declines and fail closed after launch.
    path = "runtime/cli.py"
    s = files[path].decode()
    begin = s.index('            if args.backend=="auto" and args.plan:')
    end = s.index('        else:\n            require(p.returncode==0',begin)
    s = s[:begin]+s[end:]
    s = s[:s.index(',"runtime/adapter_fallback.py"')] + s[s.index('}, "wrong launcher inventory"'):]
    s = once(s, '    binaries = payload["binaries"]',
             f'    require(payload["target_sm"]=={sm} and payload["image_bank"]=="{BANK}", "native build target")\n'
             '    binaries = payload["binaries"]')
    files[path] = s.encode()
    for k in list(files):
        if k.startswith("fallback/") or k in ("runtime/adapter_fallback.py","runtime/bootstrap.py"):
            del files[k]
    path = "build_runtime.py"
    s = files[path].decode()
    s = s[:s.index(',"runtime/bootstrap.py"')] + s[s.index(')\nMAIN = '):]
    files[path] = s.encode()
    edit(path,
         ('platform.machine()!="x86_64"', 'platform.machine() not in ("x86_64","aarch64")'),
         ('needs Linux x86_64','needs Linux x86_64 or aarch64'),
         ('"/usr/lib/x86_64-linux-gnu/libcuda.so.1"', 'f"/usr/lib/{platform.machine()}-linux-gnu/libcuda.so.1"'),
         ('    (stage/"fallback").mkdir()\n',''),
         ('dict(schema=1,compiler=compiler',f'dict(schema=1,target_sm={sm},image_bank="{BANK}",host=platform.machine(),compiler=compiler'),
         ('    commands=[]', '    common.append("-fsigned-char")\n    commands=[]'),
         ('"-O2","-ffp-contract=off"', '"-O2","-fsigned-char","-ffp-contract=off"'))

    # The compact worker destroys its CUDA graphs after each request.
    # Reclaim their idle pools after the stream fence, keeping the resident
    # weights live. Single jobs and the last request do no extra cleanup.
    edit("core/model/small/prefix91.cpp",
         ('if(more && std::string_view(worker_family)=="large")', 'if(more)'))

    # Workspace sizes depend on MSA, atom and expanded-token shapes. A family
    # boundary changes the execution plan, not the required device capacity.
    # Keep the real driver/allocator checks and propagate allocation failures.
    for family, floor in (("medium", 24), ("large", 65)):
        edit(f"core/model/{family}/prefix91.cpp",
             (f"static constexpr auto worker_min_free_bytes={floor}ull<<30;", ""))
    for path, old in (
        ("small/prefix91.cpp", "free>=(12ull<<30)"),
        ("large-medium/prediction.inc", "free>=worker_min_free_bytes"),
    ):
        edit("core/model/" + path,
             ('total>=(76ull<<30) && ' + old + ',"device headroom"',
              'total>0 && free<=total,"invalid CUDA memory report"'))
    edit("runtime/device.py",
         ("def supports(p):", "def supports(p, n=None):"),
         ('p["capacity"] >= 76<<30', 'p["capacity"] > 0'))
    edit("runtime/cli.py",
         ("if not reason and not device.supports(info):",
          "if not reason and not device.supports(info, req.n):"),
         ("if not device.supports(info):", 'if not device.supports(info, status["n"]):'),
         ('    binaries = payload["binaries"]',
          '    require(payload["capacity_policy"]=="cuda-allocator-v1", "native capacity contract")\n'
          '    binaries = payload["binaries"]'))
    edit("build_runtime.py",
         (f"dict(schema=1,target_sm={sm},", f'dict(schema=1,target_sm={sm},capacity_policy="cuda-allocator-v1",'))
    for path,b in files.items():
        if path.endswith(".py"):
            compile(b,path,"exec")



# Pinned CUDA 13 images, no online PTX assembler or external dependency.
LEAF_BANK = '238639ecec0ddf1ba8262904ab37ef00f3f49d643912761c2134ec4e608549b2'
LEAF_PTX = {'b83_leaf': '777c4280bd39b7f204809667014e1006510ef72fed932ac1081c414aebdf4fbe', 'tm19_swap': 'a440d856041c940d42e8e7da3c39219f44a75053ad811113ced2499300a1b33e'}
LEAF_IMAGES = {(80, 'b83_leaf'): ('32bb6df479217403a727e0deaeaac4eb0e4452aeaf7bfd741b1f513708212751', 'eNrtVk+IG2UUf5OZZKab7E62triL/2YhCyl005TYNV4k/WPXBVuXIqVKSzqbzDbrzmbCzGxMFsEsBUWQ4sGD5548eOi1F/VUZPGwSA/iScSD9bToVZ2+982XzL9siwhSxAeT973f9/5/f/K9/+rr51OCcFoBn1LwJQgQ0GCSDyZ8Jq1ApgZVEKEGU6RZclqOa7v6Ko6GvL8Z4nWn1W72oNS2XKPU7pbcjfX2mhXIjS0ud0v+wDV6bmm1Wqmbhr42wqOI09JtoxnFGlbbcfW2Ww7BtmEeNNU0Vrdu1NdsfdPw9eKAHkXIjW6aN2y902JSx7Zcy+13/DnyoDfcdav9xPTkEcX/6z0ZxXgMHcNPhHQCf5nhmQR+ieGTCfw2w3MJ/C7DpQT+gOGHEnhaIHwigR9B/HA+FFf0mYdUgGBMhPHeI67mdgaDIijezqCosKGv8+JBzeA+JUpXOoI/vgPJDFSowk/x25MBLl5ePrd8Wjtr2R08xz7RWZ7Gr4bfOwR03J7uLKyaemPjXcM04exWU9ca1mZn3dRppTTXskznuIZrZ+iOoZ2slE4e1y4TK1XLcGZr3WxqDTSqM8im3xO+vWGXKovVymKlWq6XYaGraQu63Whpzma9Wtb8XOme+UWM57oCN6nEEwqbz9J42h+z+g+Hxi9JTFc4heMJha3kdWEGxNkZkJ7O8bZhr/anR3IK8hFZIG/7cyOZEcriMx6IdfT7bA4zAriDzcungrUk/hfnf3L+B+dO4Gl6HtKL50b3KYxy/5+ePCp0BY+Otwe3ZPhZhdk+n5jHrziFMj+Ec6Q8BYVtfjRTqL/7AuRIvorH6vq+CD+ocGF0hQxE+FWleQ+u4fwKzv+kQsFNe7QnWDyU727jDj7P/1/vqTDfxdkreO/Q/J4KSx/hHhQCf/Nd1H+bz3+rwk5fYtcDHH0+B7cxv67C4jH/uxi/BwpVwOJ/48sCk12A71BWhvJvIqu/l5HylB9dtbtvwJwk42jwFSsJ/SkpWeb1SZS/VpQzxY32RXbDoLyE9X8Sqj+/7dfj/fg762/Whgw7MHuYD9Zb6IoevEXxbjF7uZf2+PtDongf9CGVZvdBPkfzF/rR/p7CflL9zOh+rD+71B/Z788s9qcpwCu27FEBXp7VkyL/JEtHx/tfQnmf3eI3RfhahZl+aPP8B+R/SkLwNxWhWuh/Mq4fpuwB9m9yxeceY/8Uv2Pj1OPg97F7eHgXz4TeA8IY+xWeVAceHZ/eK3IQImgtt/8ipi+NedfIY1ybXFEbvkMOsF8enyZ8zBUL0adEwl7n9rUYfocruiH7yTH2D/zEE/EL6Wj+8fhK6H2VHWP/GrfPx3Alxu/hdyi034Z0JWYv8thDuyH+IW/8mZh9i9v3Qqsyrv5L3D7xMpWjhYt+7OwgppbhazuYHH++Po9xJbQP06E84/SZFOVxu78b7yF4ZMB4'), (80, 'tm19_swap'): ('a9dea98852df2520ef4d27110ec99a1f5e95fe670bcc9326ed92cce1e48cd234', 'eNrtV81vG0UUf7s7Xq8dx7t2UIhFSbfgVEFqnITQkF6Q0/SDSCmEClWAAGdju3Vax7bWm9Q2SDgqQggh4MCRA0KIUw+9cql6qCIkEMqfUEU+RAhVVs+AeTM7u16vnSCEhEDwpPHs+/jNe/PmzYffO79yQRSERQVsEuEuCNCltGb3zYjdk1WQ07AABNKgUstUtVC1TMtYxy+nr296+ky1UMrVIFUqW/lUaTtl3dgoXS13+ewW57dT9oeVr1kpa3P2TKZ606i4Cp+oWjDMfM4nzJZLVcsoWTNeuZkvHqrL5de3rmWumsZm3jb0C4xeCR3HKBavmUalwLiKWbbKVr1i6+gIRtbaKJf+SYk5KgF/f2K6To6iZ7BJEOiTn2FyuU9+mcmH++RbTB7tk3/D5JE++V0mJ33yh0we6pOHBSoP98kTKI9rnnj4VDpISeh+U0J/79Jejew0m5OgdHaakwr7tG2eOyxJfExCwyUr+GMPQG53TegMP8e2FwR46cryueVFfalsVnCf20T3eozuc2zXqaBi1Yzq1HrRyN64mS8WYWkrZ+jZ8mZlo2jQ9dOtcrlYPaXjiuaNal6fnUvNntKv0C61MANntzaKOT2LoAwTmfR32sbnzdTc/MLc/NzCTGYGprZ1fcowswW9uplZmNHtWOk5dCD5Y12FW3SK0wpbgVH6HVPc1SBxz/fzhNkKp/E7rLAUrQk6SAkdyOP2ehM4BtCOubwEYz28CHjotU+4vECj8vCMkJee6IC4IoCUwTGPKbCKcbexES1CR2CN5peMd+uJriftf+P9r7z/hffVrofYBATmz7nnMgyovv/p305iAyuEHh8qtpYKiTpXPEVbFL5tYO1cANtmX4XzdVaw9EaWbHt+CJzENhlFntfaBLYC5SWbP4HtqyjETJEBOvonQdg/DsmaTNgVLyK/Ow2JWlCkNduR7XhiJiGSa/8y2gcC1F6i9hhPpAFBeBuPjTWsfOSTNVGmtdoBW5+oEeKOx/SBgKvfZXgCuH8quQrzh7zI+LVHEnzH+AAbP/cI4EcVLuImaAt8/j8xfQfeRP2q7f+0Ndxh4wvcX4ME6XiExtvi9m+h7hW0x/EmtmUCbwDeHKj/AXk5TOh4jEf/Ew1lmOJlYHiyU5dlluHEeAS+jsJEOML0YVsPO/WQ4uoPorATCoddfhL1oUjE5ddViCtRmZ0K91h+SVIhMj013Pwpakhz8nf/U7TXQq59i+JHwl28GkgqsXAvPh5x8buqqIuExOyXHctPXAlGPHjQxZHoiKNvUV5V4z28pgU9+BdEeYTOp6M56xtk9wmrj12qD2mqo8d8jtaIrL3Kz7KW+thoTZaf3eY82n9YhSDLz4v0IhAYL6eJzbcEWHT2B1//J9+B7k32swqXEr36ZA2kmFPfGH/SGuq49Xef1oco0voK8Hp+v27Pjvk7OY71gfrXAIbA0WOkTjzXcf0bZIjiRa7/oA4iHYEk8BI4OE55EnL4/Wm45Iv/IvJt9gq4JcE9FcbqnsPhP8D/VRKc49BHac87zG/vpaFD8K9zw6f/AD/C72Y/Nbmw7bu/nf9ZY573pjAAX+FBVeBo//SdHOy6cOkBx9/22ZMB7+nggKE/5oZ671OzD788OEy4zQ2dt650CH6d49M++R43/MKDHx6Af2gH3ue/GOiN3+9f8bzfhwbgP+N4zSdXfP33fF398X/pw0vct4Nz5B/xxJ/14e9wfNOzKoPmf5nj/f+ImsHehZPsOEebA/4f0ZiW/Hj+1G0qvf79+ZC5i7Q2eH8+8PWKp44Dnnn6aU/u7b042RPfYeTE7ff3Z+P8HWqJG34='), (90, 'b83_leaf'): ('391fc40dab03140ca406d1a810510e99e0bef8b8b957639279a4a3c7e5e19387', 'eNrtFl1rHFX0zMfuTLLrziZaTLDoRBJYIZlsCaTpi6RfxoBJg0IfhDLOZifdmNkPZiZxV4NuWgn2JQ/iDxCf+uAP0Bc/EEooRUqfik8SfAjSh6A+Vsdz79zZnZ2ZbaqI9KEH7px7vs8998y996OLb7zGc9xZGXzg4RvgoAuHOR8XMj4W34b0PMxBCuZBIZqaU3Fc2zVKOAtwqxrCulOplZug1equqdW2NHdjvbZW79Krm4ze0jqT1Xq1YbiguWbT1UpzM7plGmsdlV6OUzFss5zIs03HtLdwUgStbJY2r+prtlE1AQVWjGH0ckgWhmVdtY1GhVINu+7W3VaDyeo1xzVqbrEb+LHhiSxZUKu3qmZVq6+tOaZb7FNLXa9t6R39pYtLuq+vF3XDWjec/7TYPUn+86q/gkPAbo3CGcpPx/hXKD8b43+KYyxEiwx/j0P9/JmY/gH1I8b4wxzhD8Z7AvnD+VBcwUenqX4upu8hjIfmBDDeNsFKdqfdLoDs7bQLMp36OpP9isRiiSp+fFvRZSKS0Wc47koAy5cXLyyeVc/X7QaeEz6Qs2IIxzyOdwmj4TYNZ6pkGasb75mWBec3y4ZKmnPdMtz1ek1163XLmVSxCUzDMdVTM9qpSfUyQdpcEc5trltldRWNdMqyyXfatzdtbWZ2bmZ2Zq6oF2FqS1WnDHu1ojpV/UxR9XMl59ihEM11Ba6T9U3LVE6OMnHIn9N1D3fn/AAOngNB4jge/YgZubvnp0Xfz/NZVrbnAI6GOjQP+R6aI16Pxjo0BaSFFbR9wQNB5zjxZBYahI2FXMGiCqMjIA7KgGlAnsf5rNjJjewhwX8x/CfDDxFf6JzfAPLjH0Vw7QPOo+1IjF7OwWiLCUiz13LwQ4v18ATZ2xzqSzQm1S/nYHxbkqgGv6fAwTR8/T5SnzD5vgLZbaDyxjtHGfhJgaWBIHJbgF8V9Cd7cIPpl3K+/TWck5x+JHLeg48Z/UUOsjb2NfG3ciSQeBNNXuLpuvckuH8JFm68HvEverDL7DHfiaZI9UWif2cadlqiSPM/8WKW+m+CLAT+Sf5Ic5TGP+Ie0nJA/4bxFRhvkp+cA4/4278EYyI5U9rf0hRuKyDz6bR/n7ZFOHgJ1EIaChu1ZfrHoP3CQKGb7wMF14/2wXpRnrFx34n4LubziwL5bV4iEbyff1cILTVTHhccSbcwnw8FTyLy9J5M4u+2gE/RfsfDBf0tteDY+ohBfW6T+qT9+oxifcoCvGqnPRo/T9fHE/+EFk8k+19oPaT96XnXBfhOgZFWqPmeAPopPIX/A7juNdsD8wxnuLh+GDJ97B2muHyM/bPsbojCPmMehe6PwdAdMsLwzQSfBL5iSVXg0fHJO0zqhuiAyq6XLyP6YsJ7TfLr1eP6DlNUGZ1iuUftF33UiOb/gCmO9z6FYvZv4thNsM+zp+XJY/K3WPz5CH+S2W+H4mcT7O/7NY3Fv5nqXX80/2AfbzFeNP5+qnefBaYX3f8rbE9jL+Z0b2CB2bYT3s9yUg8P9P9fwvAH453rY18IdVVS/dKMd5hLjjfC9WI5lMe/tUtBUsEiGyXE7dKPqEsUonn2swvqE+DA7m+9ENRv'), (90, 'tm19_swap'): ('902493f5f81c7f66073e47c96d5f85338591608b38d2749f442bc876ba732af6', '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'), (100, 'b83_leaf'): ('55d3e7be664e2622621eff369890f8790260bced6cc6a82ef5b82c09fc106370', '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'), (100, 'tm19_swap'): ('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'), (120, 'b83_leaf'): ('d913cd98b862ece23277495916d9be924181c6a5f251f32c2281241fcb3a08e2', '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'), (120, 'tm19_swap'): ('b498babaebd2979c45be63df58e05be599d3f9dd0d121f76a4df18557b4241d9', 'eNrtGVuIG9f13JnZ0ZU01khax1m1rj12160b1lrZLu76I0Ub2zEOcWziEELAKLO72uzWejGS1xIOVLtOgykhJpB+BkxxIB/5CeQ72VCTtjSUfOSjfwnLJjihH65LqVvSTM+9c2c0z9hJIYTiA7N3zvvce849d672l8cefVgiZJaCAxK8DQRGcON7zvj6VsHvg1qFGRiDKpSYZLm71O1ZPXMO39xx0PSNte5Sa6EP5Va7Vy+3Vsq9c8utxfYInz8v8JWy9zLfbnbMHpR79X6v3GvuP1zrXjA7nkyI1F0yrfpCPNGqd+vWCr5UAN8bEYtIMyPEhfrc+Wdri5bZrDtaYYIZpLCIzUbjWcvsLHGsY7V77d6gI3jtVrdntnqVUIjzZqdZt+bjZsnpYR+c6F8mPyHOQOzkAswkFzGr53JFdu8KvqvF4c7rTLPeLLcXF7v1XiWhamq11krNkz957GTNka9VamZj2exG7c2LuvrWay1UXTFVlww/wUfGXR2Gw5yuRuhnOX1LhD7k9FyE/ht8duFTFbgixuv4GFd1j+7CJ0LeFXTlf0iYfSVi/wynZyL0NtKL+VGcQzHFAZfPR+RthEnfOwP09xwbdW11ONwL1F4d7qX81ZGZSlhT15fyBP5xdJX3BU/D5xV8PkgBPPbkiaMnZo0jbauD/dcB1oMLYr1+wQidXt/s7ptrmPPnLtQbDThyfsE02FZYbpi95XbL6LXbje6UgRVTN7t1Y//B8v4p40k2lGcq8ND55caCMY9KNU6y2N9pR79ulQ8emjl46OBMpVaBfSuGsc+05peMbrO2/0DF4LGy8+GGHI71NFxi85umfOW3sfcC9bKgFEfvUhofiYCcIkRCO0qWoraQ+5ni2LlfE7neDnCz4OEyTARwieXt5i4PJyw6H84BcRkdyN+3QXoU/dbQ7yNoezuFq+h/iCWk5DVeAXmx3soOp67kkgFKhkKW5VDG90NKoD7Y+KUY/yPGL8R41DtHIaYao7B2kdjwkVjgDR1KA+FrN2ufOeRLNnwqjM3l4I0Lqg3nOE7htzk4NsAakZnDoezopxz9HzEbOcTF3t3D7DNcFCXbXLt1mOxDis1fkV5KwfWdiFPVw9+7AqV+lq+Nzcxs6lCwVJVZsA3kb+gE9Smbqw2II1+zIMvwzjM3MZ5ptJfi9sckLo/2VNWzt8HlQebyt2Smz+Q9e9c5X+X8Bexe73Gc8zsLtwA+1OF4+kV3t8nwuY7rpdmwKdYL5z9pZbNMX2X+/8z41IaN0XqiPY0lrnP6b+h/J+zpUx4/Zf7/Mg17qMZxjeF/0JGfkT3+pq6sDijlK1zaocG1x1A+J3vyOJ/VQTbj8W/kYDWtaR6+F/npXM7D53T4nZufy078a33F1yx1eNlSxhhqr7+kw8ZOKFGZ5r38nMItp1JepeuO/yItZD1844oySfNZVu18fVk+aFEb6etjRZrW/PolOp7Lj/KlGpIsF3kwVZ6/Is3kRvZ1MCRVTfv4k/20UnDzf53x8/lxH9+QCoWMD/+5RHm+7byot+fSaT7fPM53k/GzhbzLx3xs6+P8sb+yvYr8rdv6lB5YETjWy+UupJk9p4ERjtOq4uCbBGYH7oZl9XMKfnARRh34rzqcLEGgvgL5mQvlh89XGSu4+4fVs5XivSAl6j+Qv/encX6q4p/f2kXFho9FfS7m4PlB2tnALN69OxDPquDGj/t/T1/h+0Hh9Yn12pckD0d/LwxAYflQS9jsbuxkuJR18Y1TcHIQnN/xwRe8l9n2JRnWdZgY+JrV/yF+D+7BPfjuwhanE68/wr7T7NqX+L31jweRQLJK5jZvvLO8/45w/M7DBijtzqm34XHEL+HJIgVsTjCpbC7zb37fuUQOB/TfJWOSH18lSgCfRQd++7Icts+OJh9fCvNZ657NWxmSVTEGx+YU83H86W23xWFCeIxBvs8mCdvkR9hM7sBtqBb4O8EDZI1UpQT+GnD+up//QSr+9kO+8vbz04TMPSM+RBX+OcnCFVegqv+WeTd3B+9+8LQBv35197U3X93ahLce+Ps/n5Jf+/HUrsofd/z+iq6daGSmv707xMc4idOp5DuEJj67cfUg5Zvvi3I83b03PIj0u7k3fLP7euFr39ch9r5+f0T+kwR5575e/Jr39UKkiv5XIODcM8Lg/u7wLxKV90M2Qf+s2EAv30F/XNwJw3BTGDXI6N7o3rfdXsXgwxibvNeIEliCr/bP6iU1cuFBX+i/EZJXYuoq5axXwPSkKDVD4GMi9rD+CWeI/AR1VOi7XUdO8M+63gsx+ktCf/sd4m8K/+HfmZ4X+q/7/G+J0VcIn3jE/1QqOP9w/G4e3xG0sP/Tofp2/Yfzf+sO+hM+fSVG/6yoiXBnGKaCv1XJ4uoxjOkTzOaRuAOa8bUgKR/TT2jcHtoS3IdJ9Ws46w8PJehflYOkcP5mCD9jOuHQrgqsRUbrlYmJ/wzxYgqwcsX4wg7Hv0TYl0jU/7AYrP+JhPodCP1qSP+a0H/Lp1+I0X+FsDM/qv+UcxmHSkg/XD9vJuhfHg/KsbEYo/8n1L8P9eXw+o8n92s/fIaEX8XlT+hTEvzdLexfFWvi/j8rDBMkOFJfHN9Ub8y3v5J+G3ZHv57qq+skWNfi40zSc/eHO7p6/wXtZyHg')}


def prebuilt_leaves(files, sm):
    import base64
    import zlib

    def image(name, text):
        digest, payload = LEAF_IMAGES[sm, name]
        need(sha(text.encode()) == LEAF_PTX[name], name + " PTX changed")
        data = zlib.decompress(base64.b64decode(payload, validate=True))
        need(sha(data) == digest and data[48:52] == bytes([4 if sm < 100 else 2,sm,0,6]), name)
        lines = [",".join(map(str, data[i:i+24])) + "," for i in range(0,len(data),24)]
        return "{\n" + "\n".join(lines) + "\n}"

    d = "core/operators/small/b83b_driver.cpp"
    l = "core/operators/small/b83b_leaf.inc"
    h = "core/engine/small/a84_device.hpp"
    leaf = files[l].decode().split('R"ptx(')[1].split(')ptx"')[0]
    files[l] = (image("b83_leaf", leaf) + "\n").encode()
    s = once(files[d].decode(), "constexpr char ptx[]=", "alignas(16) constexpr unsigned char leaf_image[]=")
    files[d] = once(s, 'ptx),"assemble static leaves"', 'leaf_image),"load b83_leaf CUBIN"').encode()
    t = files[h].decode()
    marker = 'static constexpr char code[]=R"tm19('
    source = t.split(marker)[1].split(')tm19";')[0]
    t = once(t, marker + source + ')tm19";',
             'alignas(16) static constexpr unsigned char code[]=' + image("tm19_swap", source) + ';')
    files[h] = once(t, '"TM19 PTX"', '"TM19 CUBIN"').encode()
    need(not any(b".target sm_" in v for k,v in files.items()
                 if k.endswith((".inc",".cpp",".hpp"))), "residual PTX")


def include_parallel_workers(files, sm):
    """Use one parallel implementation for all generated GPU targets."""
    prefix = "operators/parallel/"
    units = json.loads(files["core/units.json"])
    for file in ("collectives.hpp", "partition.hpp", "context.hpp",
                 "attention.inc", "projection.inc", "gemm.inc"):
        name = prefix + file
        files["core/" + name] = (Path(__file__).parent/"cp"/file).read_bytes()
        for family in ("small", "medium", "large"):
            units[family].append(name)
    files["core/units.json"] = dump(units)
    for family in ("medium", "large"):
        key = f"core/operators/{family}/ta_driver.cpp"
        code = once(files[key].decode(), "namespace ta50 {",
                    '#include "context.hpp"\nnamespace ta50 {')
        code = once(code, "    void submit(const b50b::Gemm& g){",
                    '#include "gemm.inc"\n    void submit_full(const b50b::Gemm& g){')
        files[key] = code.encode()

    key = "core/operators/large-medium/range_driver.inc"
    code = files[key].decode()
    anchor = "    void configure23(unsigned n) {"
    need(code.count(anchor) == 2, "worker configuration")
    code = code.replace(anchor, "    ode_cp::Context cp;\n" + anchor + "\n        cp.open();")
    launch = "            cu(cuLaunchKernel(functions.at(231),p.nt,p.n*4,active375/4,128,1,1,0,nullptr,b,nullptr));"
    code = once(code, launch, '#include "attention.inc"')
    code = once(code, '        report23=true;',
                '        cp.close(blocks23*2,length23,mode117!=0);\n        report23=true;')
    anchor = "        void* args[]={&q,&wq,&s,&sw,&h,tm?&n:&rows,&p};"
    # projection.inc rebases each TM side independently at the u32 count
    # boundary, including on one device. Keep the unpadded signed bound.
    code = once(code, "pitch381*pitch381<=4294967295ull/1024",
                "pitch381*pitch381*512-1<=2147483647ull")
    code = once(code, "&& site.x==U117(rows)*1024",
                "&& (!tm || (p==(n+15)/16*16 && a.rows==U117(p)*p && U117(a.rows)*512-1<=INT32_MAX))\n"
                "            && site.x==U117(rows)*1024")
    code = once(code, anchor, '#include "projection.inc"\n' + anchor)
    code = once(code, "pt?128:64,(a.rows+511)/512", "pt?128:64,((tm?a.rows:rows)+511)/512")
    files[key] = code.encode()

    def change(path, *replacements):
        name = "core/model/" + path
        text = files[name].decode()
        for old, new in replacements:
            text = once(text, old, new)
        files[name] = text.encode()

    # The Hopper cuDNN selector can override the verified B94 SDPA provider.
    # This is a private worker process. Keep the provider check at submission.
    if sm == 90:
        for path in ("large-medium/prediction.inc", "small/prefix91.cpp"):
            change(path,
                   ("    at::set_num_threads(4);",
                    "    at::globalContext().setSDPUseCuDNN(false);\n    at::set_num_threads(4);"))
            name = "core/model/" + path
            files[name] = b"#include <ATen/Context.h>\n" + files[name]


def certify_recycle_stop(files):
    runpy.run_path(str(Path(__file__).with_name("recycle_stop.py")))["apply"](files, once)


def configure_recycles(files):
    """Keep native execution and its independent receipt check in sync."""
    certify_recycle_stop(files)
    key = "core/model/shared/recycle.hpp"
    header = files[key].decode()
    # Give initial pair features and slow-converging trajectories full heads.
    files[key] = once(header, "!compress() || r+1==cap",
                      "!compress() || r<2 || r+3>=10 || r+1==cap").encode()
    key = "runtime/cli.py"
    wrapper = files[key].decode()
    # Each seed uses two initial full cycles and a full final cycle.
    # Cycles 8 and 9 are also full whenever followed by another cycle.
    files[key] = once(wrapper,
        "full=sum(bool(mask & (1 << r))",
        "full=sum(bool(mask & (1 << r)) or r<2 or r+3>=10",
    ).encode()


def hopper_output(files, identity):
    """Dual BF16 output + gate + residual, only in SM90 medium/large pair drivers.

    Original NVRTC 13.0 program name o128_3.cu, --gpu-architecture=sm_90a
    --ptxas-options=-v. The separate wide-row launch keeps its existing image.
    """
    here = Path(__file__).resolve().parent
    source = (here / "hopper_output.cu").read_bytes()
    image = (here / "hopper_output.cubin").read_bytes()
    need(sha(source) == "8972c4474fa110ca80c3782df44cb715c0a5c0b897fcc04468bff45a0e154ebd",
         "Hopper output source")
    # Six pointers and one u32; no implicit workspace parameters in this image.
    abi = [[23, 12, struct.pack("<IHHI", 0, i, i*8, 0x21f000 if i<6 else 0x11f000).hex()]
           for i in range(7)] + [[25, 52, ""]]
    row = dict(file="img_dual", sm=90, entry="dual", size=28824, static_shared=1024, abi=abi,
               sha256="903a8cb96e2ffc7f4980b4bc8ff356801fa54c4d221f312b95dd43d245888318")
    need(inspect_image(image, row) == 158 and 73728 + row["static_shared"] <= SMEM,
         "Hopper output resources")
    binding = dict(source=sha(source), cubin=sha(image), bytes=len(image), target="sm_90a",
                   families=["medium","large"], entry="dual", threads=128, dynamic_shared=73728)
    files["kernels/attention/hopper_output.cu"] = source
    identity["kernels"]["hopper_output"] = binding
    path = "core/operators/large-medium/range_images.inc"
    lines = [",".join(map(str, image[i:i+24])) + "," for i in range(0, len(image), 24)]
    # The small worker also compiles the medium driver. Do not reroute it.
    files[path] += ('\n#ifndef COMPACT22\ninline static constexpr char dual_sha[]="' + sha(image) + '";\n'
                    'alignas(16) inline static constexpr unsigned char dual_image[]={\n' +
                    "\n".join(lines) + "\n};\n#endif\n").encode()
    for family in binding["families"]:
        key = f"core/operators/{family}/ta_driver.cpp"
        text = files[key].decode()
        prepare = "        if(functions.contains(index))return;"
        text = once(text, prepare, prepare + """
#ifndef COMPACT22
        if((index==39 || index==52) && !functions.contains(245)){
            register23(245,"dual",dual_image,sizeof(dual_image),dual_sha,
                       {{0,8},{8,8},{16,8},{24,8},{32,8},{40,8},{48,4}});
            cu(cuFuncSetAttribute(functions.at(245),CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,73728));
        }
#endif""")
        launch = "                cu(cuLaunchKernel(functions.at(op.index),m,n,k,obj.threads,1,1,obj.shared,"
        if family == "large":
            need(text.index("tile_geometry::split_output(") < text.index(launch), "wide output precedence")
        text = once(text, launch, """#ifndef COMPACT22
                if(op.index==39 || op.index==52){
                    // B49 already checked specialization, relocation and the 9-slot old ABI.
                    // Do not reinterpret a nonempty hidden scratch or a different row layout.
                    ensure(obj.name=="_k_out9" && a.size()==9 && !a[7].bits && !a[8].bits &&
                           a[6].type==Argument::i32 && a[6].bits && a[6].bits<=65535ull*64 &&
                           m==4 && n==(a[6].bits+63)/64 && k==1,"dual output ABI");
                    std::array<void*,7> args{};
                    for(unsigned i=0;i<6;++i){
                        ensure(a[i].type==Argument::ptr && a[i].bits && a[i].bits%16==0,"dual pointer");
                        args[i]=fields[i];
                    }
                    args[6]=fields[6];
                    cu(cuLaunchKernel(functions.at(245),m,n,k,128,1,1,73728,nullptr,args.data(),nullptr));
                    break;
                }
#endif
""" + launch)
        files[key] = text.encode()
    return binding


def hopper_attention(files):
    """Share the full-page warpgroup kernel across medium and large workers.

    The small worker retains its original image. The image bank keeps
    its original large-family identity. Only the large worker streams bias.
    The partial-first-page variant and the kernel ABI are unchanged.
    Rebuild with nvcc -arch=sm_90a --cubin hopper_attention.cu -o hopper_attention.cubin.
    """
    here = Path(__file__).resolve().parent
    source = (here / "hopper_attention.cu").read_bytes()
    image = (here / "hopper_attention.cubin").read_bytes()
    need(sha(source) == "1c63158894597de9c55d0cfa419733936e5fb78d36b62aa70f1efe814b03fe37",
         "Hopper attention source")
    need(sha(image) == "f089242075f0691904d33481e0b8ea4526fba50833ec9b8080633f4cc10afa13",
         "Hopper attention image")
    path = "core/operators/large-medium/range_images.inc"
    meta = "kernels/attention/identity.json"
    identity = json.loads(files[meta])
    header = files[path]
    need(identity["header_sha256"] == sha(header), "attention header")
    marker = b"inline static constexpr char coresha23[]"
    need(header.count(marker) == 1, "attention binding")
    start = header.index(marker)
    end = header.index(b"\n};", start) + 3
    old = header[start:end]
    decl = b"core23[]={"
    prefix = old[:old.index(decl) + len(decl)]
    digest = identity["kernels"]["core"]["cubin"].encode()
    need(prefix.count(digest) == 1, "full-page image identity")
    prefix = prefix.replace(digest, sha(image).encode())
    lines = [",".join(map(str, image[i:i+24])) + "," for i in range(0, len(image), 24)]
    new = prefix + b"\n" + "\n".join(lines).encode() + b"\n};"
    files[path] = (header[:start] + b"#ifdef ODE_HOPPER_LARGE\n" + new +
                   b"\n#else\n" + old + b"\n#endif" + header[end:])
    files["kernels/attention/hopper.cu"] = source
    binding = dict(source=sha(source), cubin=sha(image), bytes=len(image),
                   target="sm_90a", family="large")
    identity["kernels"]["hopper"] = binding
    dual = hopper_output(files, identity)
    identity["header_sha256"] = sha(files[path])
    files[meta] = dump(identity)
    bank = sha(dump(dict(parent=BANK, large=binding, dual=dual, header=identity["header_sha256"])))
    key = "build_runtime.py"
    script = once(files[key].decode(), '("core","pack")', '("core","pack","hopper","hopper_output")')
    files[key] = once(script, '["-DSTREAM_PAIR_BIAS"]',
                      '["-DSTREAM_PAIR_BIAS","-DODE_HOPPER_LARGE"]\n'
                      '    if family=="medium":common+=["-DODE_HOPPER_LARGE"]').encode()
    for path in (key, "runtime/cli.py"):
        files[path] = once(files[path].decode(), BANK, bank).encode()
    return bank


def materialize(source, bank, sm, out):
    source, bank = (Path(p).resolve(strict=True) for p in (source,bank))
    out = Path(out).absolute()
    need(sm in SMS and not out.exists() and not out.is_symlink(), ("target",sm,out))
    need(all(not out.resolve().is_relative_to(p) for p in (source,bank)), "separate output required")
    files = snapshot(source)
    capacity_code(files)
    row_projection_code(files)
    new, regs = images(bank, sm)
    replace_bindings(files, new)
    target_code(files, sm, regs)
    prebuilt_leaves(files, sm)
    include_parallel_workers(files, sm)
    localized_workspace(files)
    runpy.run_path(str(Path(__file__).with_name("refiner_cp.py")))["apply"](files)
    runpy.run_path(str(Path(__file__).with_name("cp_peak.py")))["apply"](files)
    if sm == 120:
        # Match the three-page INT8 images in both single- and multi-GPU launches.
        for key in ("core/operators/large-medium/range_driver.inc",
                    "core/operators/parallel/projection.inc"):
            need(files[key].count(b"65536") == 2, key)
            files[key] = files[key].replace(b"65536", b"49152")
    configure_recycles(files)
    runpy.run_path(str(Path(__file__).with_name("recycle_stop.py")))["chain_drift"](files, once)
    for patch in ("multichain.py", "atom_extent.py", "terminal_rows.py",
                  "wide_rows.py", "input_lifetime.py", "auxiliary_storage.py"):
        runpy.run_path(str(Path(__file__).with_name(patch)))["apply"](files)
    runpy.run_path(str(Path(__file__).with_name("extended_ranges.py")))["apply"](files, once)
    files["runtime/cli.py"] = once(
        files["runtime/cli.py"].decode(), '        env.setdefault("ODE_JOINT117","all5")',
        '        env["ODE_RANK_PYTHON"] = sys.executable\n        env.setdefault("ODE_JOINT117","all5")'
    ).encode()
    # Keep the generated CLI aligned with the input index and TM grid constraints.
    # The separately packaged legacy worker retains its original restriction.
    files["runtime/cli.py"] = once(
        files["runtime/cli.py"].decode(), "req.n*req.n<=2**21",
        "(req.n*req.n*48<=(512<<20))",
    ).encode()
    # Bind each build to the complete generated source tree, including its CLI.
    path = "build_runtime.py"
    build = once(files[path].decode(), "    os.umask(0o077)", '''    target = (BASE/"target.json").read_bytes()
    for rel, expected in json.loads(target)["sources"].items():
        if digest((BASE/rel).read_bytes()) != expected:
            raise ValueError(f"modified native source: {rel}")
    os.umask(0o077)''')
    files[path] = once(build, 'capacity_policy="cuda-allocator-v1",',
                       'capacity_policy="cuda-allocator-v1",target_sha256=digest(target),').encode()
    bank_id = hopper_attention(files) if sm == 90 else BANK
    if sm == 80:
        module = Path(__file__).with_name("ampere") / "ampere.py"
        bank_id = runpy.run_path(str(module))["apply"](files, BANK, dump)
    bank_id = runpy.run_path(str(Path(__file__).with_name("selected") / "selected.py"))["apply"](files, sm, bank_id, dump)
    runpy.run_path(str(Path(__file__).with_name("motion_policy.py")))["apply"](files, once)
    runpy.run_path(str(Path(__file__).with_name("multimodal.py")))["apply"](files)
    meta = dict(base=BASE, source_tree=TREE, image_bank=bank_id, target_sm=sm,
                standalone=72, embedded={80: 20, 90: 18}.get(sm, 17), leaf_bank=LEAF_BANK, int8_regs=regs, min_shared=SMEM,
                gpu_executed=False, sources={k:sha(v) for k,v in files.items()})
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"tree"
        for name,data in files.items():
            p = stage/name
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(data)
        (stage/"target.json").write_bytes(dump(meta))
        stage.rename(out)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source","--base",type=Path,default=Path(__file__).resolve().parents[2]/"a800/native")
    p.add_argument("--bank","--images",type=Path,required=True)
    p.add_argument("--sm",type=int,choices=SMS,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    info = materialize(a.source, a.bank, a.sm, a.out)
    print(json.dumps({k:v for k,v in info.items() if k!="sources"},sort_keys=True))


if __name__ == "__main__":
    main()
