"""Specialize only the large row-banded refiner for an existing CP session.

Projection outputs and channel contractions are independent. Exchange the
contracted channels before the first cross-channel consumer (column LN).
Sizes and decisions depend only on the common plan, never on free memory.
"""


def apply(files):
    def transform(path, *changes):
        key = "core/" + path
        code = files[key].decode()
        for old, new, *expected in changes:
            if code.count(old) != (expected[0] if expected else 1):
                raise ValueError((key, old, code.count(old)))
            code = code.replace(old, new)
        files[key] = code.encode()

    transform("model/large-medium/expanded_launch.hpp",
              ("    unsigned channels_per_batch=32;", """    unsigned channels_per_batch=32, degree=1;
    U bank_elements() const {
        const U plane=U(pitch)*pitch*512;
        if(degree==1)return 2*plane+lead();
        // The same low/high split is used in opposite order by TM and TA.
        const U available=plane+data_offset();
        require(available>=lead()+2*(plane/degree),"refiner CP channel scratch");
        return available;
    }"""),
              ("return std::max(plane,low);", "return degree==1?std::max(plane,low):low;"),
              ("explicit Plan(unsigned n):m(n){", """explicit Plan(unsigned n,unsigned world=1):m(n){
        require(world==1 || world==2 || world==4 || world==8,"refiner CP degree");"""),
              ("        auto lim=", """        if(stream_tm && layout.band_projection())degree=world;
        auto lim="""),
              ("            if(replay && !stream_tm)", """            if(degree>1){
                visit_project([&](unsigned,unsigned r){
                    require(r<m && r*m<=flat_limit,"refiner CP band");
                    steps.push_back({Role::cols,jt%16?(m%16?16u:55u):(m%16?59u:60u),r});
                    steps.push_back({Role::in,(r*m)%16?14u:35u,r*m});
                    steps.push_back({Role::out,(r*m)%16?17u:36u,r*m});
                });
                continue;
            }
            if(replay && !stream_tm)"""),
              ("2048*1024,plane,U(1023)", "2048*1024/degree,plane,U(1024/degree-1)"),
              ("32768,16,r*kt", "32768,16/degree,r*kt"),
              ("            check({padded,2048,2048,padded});", """            if(degree>1){
                check({U(511)*pitch*pitch*2+U(r)*pitch*2,2048,2048,U(r)*m*1024});
                return emit(256,32768,r*jt,1,1,{m,pitch,512,jt,eps});
            }
            check({padded,2048,2048,padded});"""))

    transform("model/large-medium/expanded_refine.hpp",
              ("#include <geometry.hpp>", "#include <geometry.hpp>\n#include <functional>"),
              ("    Launch& launch;", """    Launch& launch;
    unsigned degree=1, rank=0, exchanges=0;
    std::function<void(U,unsigned)> gather{};"""),
              ("            auto bank=range(work,0,{2*plane_size+I(p.lead())},z);\n"
               "            auto ab=range(bank,p.lead(),{1024,pad,pad},z);", """            const I c=512/p.degree;
            if(p.degree>1){
                // Select the same complete P/G pairs from both halves.
                packed=packed.view({2,512,2,512}).narrow(1,rank*c,c).contiguous().view({4*c,512});
            }
            auto bank=range(work,0,{I(p.bank_elements())},z);
            auto ab=range(bank,p.lead(),{2*c,pad,pad},z);"""),
              ("            auto product=range(bank,0,{512,pad,pad},z);",
               "            auto product=range(bank,0,{c,pad,pad},z);"),
              ("            // Both projections are dead.", """            if(p.degree>1){
                // Local product precedes the first dead channel. Copy only
                // when its NCCL in-place slot does not start at zero.
                if(rank){
                    auto slot=range(bank,rank*c*pad*pad,{c,pad,pad},z);
                    need(ptr(product)+product.nbytes()<=ptr(slot),"refiner CP slot");
                    slot.copy_(product);
                }
                gather(ptr(bank),p.pitch);
                ++exchanges;
                // LN needs all 512 channels but only the current rows.
                // All A/B reads completed before any residual writes. The
                // replay and gate only consume these same original rows.
                const I scratch=I(flat_limit)*512;
                p.visit_project([&](unsigned row,unsigned height){
                    const I first=I(row)*n, rows=I(height)*n;
                    need(height==p.step(count).size && rows<=flat_limit,"refiner CP cols");
                    auto xo=range(bank,plane_size,{rows,512},z);
                    auto update=range(bank,plane_size+2*scratch,{rows,512},z);
                    issue(p,Role::cols,{ptr(product)+U(row)*pad*2,affine("out.weight"),
                                        affine("out.bias"),ptr(xo)});
                    auto in=normalize_band(first,rows,plane_size+scratch);
                    auto target=z.view({-1,512}).narrow(0,first,rows);
                    need(rows==p.step(count).size,"refiner CP output");
                    issue(p,Role::out,{ptr(xo),in,ptr(target),ptr(wo),ptr(wg),ptr(update)});
                    target.add_(update);
                });
                ++reused_tm;
                return T{};
            }
            // Both projections are dead."""),
              ("const Plan p{unsigned(n)};", "const Plan p{unsigned(n),degree};"),
              ("        const auto entry=z._version();", """        unsigned writes=1;
        if(p.degree>1){
            need(active && degree==p.degree && rank<degree && gather,"refiner CP ownership");
            writes=0;
            p.visit_project([&](unsigned,unsigned){++writes;});
        }
        const auto entry=z._version();"""),
              ("at::empty({plane*2+I(p.lead())}", "at::empty({I(p.bank_elements())}"),
              ("        auto residual=[&](T update){", """        auto residual=[&](T update,bool is_tm=false){
            if(is_tm && p.degree>1){need(!update.defined(),"refiner CP duplicate update");return;}"""),
              ('"tri_mul_out"),z,false));', '"tri_mul_out"),z,false),true);'),
              ('"tri_mul_in"),z,true));', '"tri_mul_in"),z,true),true);'),
              ("z._version()==entry+20", "z._version()==entry+12+8*writes"),
              ("        data.reset();", r"""        need(exchanges==(p.degree>1?8u:0u),"refiner CP exchange count");
        if(exchanges)std::fprintf(stderr,"CP_REFINER rank=%u world=%u m=%u pitch=%u gathers=%u bands=%u bank=%llu\n",
            rank,p.degree,p.m,p.pitch,exchanges,writes,(unsigned long long)work.nbytes());
        data.reset();"""))

    transform("operators/large-medium/ta_driver.hpp",
              ("    unsigned compression()const;", """    unsigned refiner_degree()const;
    unsigned refiner_rank()const;
    void gather_refiner(std::uint64_t base,unsigned pitch);
    unsigned compression()const;"""),
              ("#include <memory>", "#include <memory>\n#include <cstdint>"))
    transform("operators/large/ta_driver.cpp",
              ("unsigned Driver::compression()", """unsigned Driver::refiner_degree()const{return impl->cp.size();}
unsigned Driver::refiner_rank()const{return impl->cp.rank();}
void Driver::gather_refiner(std::uint64_t base,unsigned pitch){
    auto& d=*impl;
    d.begin();
    static_assert(sizeof(std::size_t)>=sizeof(std::uint64_t),"refiner exchange requires 64-bit counts");
    const auto bytes=tile_geometry::expanded_channel_bytes(pitch);
    const std::uint64_t total=512*bytes;
    ensure(d.cp.active() && !d.cp.pending() && !d.report23 && base && base%16==0 &&
           base<=UINT64_MAX-total,"invalid refiner exchange");
    d.range({base,total});
    d.cp.exchange(reinterpret_cast<void*>(base),512,bytes,nullptr);
    d.failed=false;
}
unsigned Driver::compression()"""))
    transform("engine/large-medium/a72_device.hpp",
              ("    void release_workspace(){", """    ta50::Driver& refiner_link(){device();return driver;}
    void release_workspace(){"""))
    transform("engine/large/device.inc",
              ("    const a105::Schedule plan;", "    const a105::Schedule plan;\n    const b109::Plan refinement;"),
              ("plan(n,depth),", """plan(n,depth),
        refinement(ode_request::active().m,stack.refiner_link().refiner_degree()),"""),
              ("        b115::register_images(", """        if(refinement.degree>1)for(unsigned i=0;i<refinement.steps.size();++i){
            auto op=b115::refiner(refinement,i);
            refinement.check(op,i);
            b115::check_image(op);
            add(path,b115::member(op.index));
        }
        b115::register_images("""),
              ("b109::commands(expanded)", "refinement.count()", 3),
              ("b109::validate(v,expanded,refine_count%per);", "refinement.check(v,refine_count%per);"))
    transform("model/large/post92.inc",
              ("runner{send};", """runner{send};
    if(owner->refinement.degree>1){
        auto& link=owner->stack.refiner_link();
        runner.degree=owner->refinement.degree;
        runner.rank=link.refiner_rank();
        runner.gather=[&link](std::uint64_t base,unsigned pitch){link.gather_refiner(base,pitch);};
    }"""),
              ("b109::commands(ode_request::active().m)", "owner->refinement.count()"))
