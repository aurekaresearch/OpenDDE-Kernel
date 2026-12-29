#pragma once
// Read-only host pass for the strict B48 plan. No CUDA, weights or device pointers
// are dereferenced. A match is not permission to change a kernel or skip a guard.
#include "b48.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

namespace graph322 {
using b48::Plan; using b48::Route; using b48::U;
using Regions=std::vector<b48::Region>;
using Index=std::size_t;
using List=std::vector<Index>;
enum class Feed { native_ln, reuse_update_for_norm, projected_bias };
#if defined(COMPACT22)
inline constexpr Feed feed=Feed::native_ln;
#elif defined(STREAM_PAIR_BIAS)
inline constexpr Feed feed=Feed::projected_bias;
#else
inline constexpr Feed feed=Feed::reuse_update_for_norm;
#endif
struct TA {
    bool transposed;
    Index ln,bias,heads,selector,pack,core,residual;
};
struct TM { Index ln,pg,residual; };
struct Match {
    std::array<TA,2> ta;
    TM first_tm;
    List pt_outputs;
    Index add,apb,ff,handoff;
    std::optional<TM> next_tm;
    // B48 op index -> pair52 command. Selectors and opaque suffix have none.
    std::vector<std::optional<Index>> command;
    List op;
    Index cmd(Index i) const { return command.at(i).value(); }
    template<class Commands> void require_order(const Commands& c)const {
        if(c.size()!=op.size())throw std::invalid_argument("graph: command count");
        for(Index i=0;i<op.size();++i)
            if(c[i].op!=op[i])throw std::invalid_argument("graph: command origin");
    }
};
namespace detail {
inline void need(bool ok,const char* why){if(!ok)throw std::invalid_argument(why);}
struct Edge {
    List writers,readers; // per operand: Q,K,V,G are four reads of one storage
    int first=-1,last=-1;
};
struct Graph {
    const Plan& p;
    std::map<std::string,const b48::View*> view;
    std::map<std::string,const b48::Buffer*> buf;
    std::map<std::string,Edge> edges;
    const b48::Op& op(Index i) const {return p.ops.at(i);}
    const b48::View& in(Index i,Index a=0)const{return *view.at(op(i).reads.at(a));}
    const b48::View& out(Index i)const{return *view.at(op(i).writes.at(0));}
    const Edge& use(const b48::View& v)const{return edges.at(v.base);}
    explicit Graph(const Plan& plan):p(plan){
        for(const auto& b:p.buffers)need(buf.emplace(b.id,&b).second,"graph: duplicate base");
        for(const auto& v:p.views){
            need(view.emplace(v.id,&v).second,"graph: duplicate view");
            b48::end_bytes(v,*buf.at(v.base));
        }
        for(Index i=0;i<p.ops.size();++i){
            for(bool write:{false,true})for(const auto& id:write?op(i).writes:op(i).reads){
                const auto& v=*view.at(id);
                auto& e=edges[v.base];
                if(write)need(e.readers.empty() || e.readers.back()!=i,"graph: in-place alias");
                if(e.first<0)e.first=int(i);
                e.last=int(i);
                (write?e.writers:e.readers).push_back(i);
            }
        }
        for(const auto& b:p.buffers){
            auto& e=edges.at(b.id);
            need(e.first==b.first && e.last==b.last,"graph: inclusive lifetime");
        }
    }
    Index unique(const std::string& kind,const List& ids)const{
        std::optional<Index> found;
        for(auto i:ids)if(op(i).member==kind){
            need(!found,"graph: ambiguous producer/consumer");found=i;
        }
        need(found.has_value(),"graph: missing producer/consumer");return *found;
    }
    void exact(const b48::View& v,const List& w,const List& r)const{
        const auto& e=use(v);
        need(e.writers==w && e.readers==r,"graph: unexpected producer/consumer");
    }
    Index writer(const b48::View& v,const std::string& kind)const{
        const auto& w=use(v).writers;
        need(w.size()==1 && op(w.front()).member==kind,"graph: producer");
        return w.front();
    }
    TA attention(Index core)const{
        const auto pack=writer(in(core,4),"packwarp");
        const auto heads=writer(in(core,1),"F.linear");
        const auto bias=writer(in(pack),"torch.mm");
        const auto ln=writer(in(bias,1),"_row_ln_kernel");
        const auto residual=unique("proj",use(out(core)).readers);
        const auto& z=in(ln);
        const auto mask=unique("selector",between(heads,pack));
        const auto fill=writer(in(mask),"fill_true");
        exact(out(fill),{fill},{mask});
        exact(out(ln),{ln},{bias,heads});
        exact(out(bias),{bias},{pack});
        exact(out(pack),{pack},{core});
        exact(out(heads),{heads},{core,core,core,core});
        exact(out(core),{core},{residual});
        need(in(heads).base==out(ln).base && in(residual,2)==z,"graph: residual source");
        const U c=z.shape.at(2);
        const bool tr=z.stride==b48::Dims{c,p.n*c,1};
        need(z.offset==0 && (tr || z.stride==b48::Dims{p.n*c,c,1}),"graph: TA orientation");
        need(out(ln).offset==0 && in(bias,1).offset==0 && in(heads).offset==0 &&
             in(bias,1).stride==b48::Dims{1,c} && in(heads).stride==b48::Dims{c,1},
             "graph: TA normalized layout");
        need(out(bias).offset==0 && in(pack).offset==0 && out(pack).offset==0 &&
             in(core,4)==out(pack),"graph: tile origin");
        return {tr,ln,bias,heads,mask,pack,core,residual};
    }
    List between(Index first,Index end)const{
        List r;for(auto i=first;i<end;++i)r.push_back(i);return r;
    }
    TM entry()const{
        const auto& z=edges.at("z.in");
        auto ln=unique("_k_ln_rows",z.readers);
        auto res=unique("_k_out9",z.readers);
        auto pg=unique(p.span?"_k_span14":"_k_proj14",use(out(ln)).readers);
        exact(in(ln),{},{ln,res});
        exact(out(ln),{ln},{pg,res});
        for(Index i=0;i<ln;++i)need(op(i).member=="zero","graph: unsupported prefix");
        need(in(res,2)==in(ln) && in(res,1)==out(ln) && in(pg)==out(ln) &&
             out(ln).offset==0 && out(ln).shape==b48::Dims{p.n*p.n,512},
             "graph: TM handoff layout");
        return {ln,pg,res};
    }
    Match scan()const{
        Match m{};
        const auto all=between(0,p.ops.size());
        m.handoff=unique("export",all);
        m.ff=writer(in(m.handoff),"required.single_transition");
        m.apb=writer(in(m.ff),"required.attention_pair_bias");
        m.add=writer(in(m.apb,1),"torch.add");
        exact(out(m.add),{m.add},{m.apb,m.handoff});
        exact(out(m.apb),{m.apb},{m.ff});
        exact(out(m.ff),{m.ff},{m.handoff});
        need(in(m.handoff,1)==out(m.add) && in(m.apb,1)==out(m.add),"graph: z identity");
        m.pt_outputs=use(in(m.add,1)).writers;
        exact(in(m.add,1),m.pt_outputs,{m.add});
        U pos=0;
        for(auto i:m.pt_outputs){
            const auto& v=out(i);
            need(op(i).member=="torch.mm_out" && v.offset==pos &&
                 v.stride==b48::Dims{512,1} && v.shape.at(1)==512 && i<m.add,"graph: PT slice");
            pos+=v.shape.at(0)*512;
        }
        need(pos==p.n*p.n*512,"graph: PT coverage");
        m.first_tm=entry();
        m.command.resize(p.ops.size());
        Index directions=0;
        for(auto i:all){
            if(i<=m.add && op(i).member!="selector"){
                m.command[i]=m.op.size(); m.op.push_back(i);
            }
            if(op(i).member=="direct61"){
                auto x=attention(i);
                need(directions<m.ta.size() && x.transposed==(directions!=0),"graph: direction");
                m.ta[directions++]=x;
            }
        }
        need(directions==m.ta.size(),"graph: incomplete TA");
        for(auto& x:m.ta){
            need(m.cmd(x.ln)+1==m.cmd(x.bias) && m.cmd(x.bias)+1==m.cmd(x.heads) &&
                 m.cmd(x.heads)+1==m.cmd(x.pack) && m.cmd(x.pack)+1==m.cmd(x.core),
                 "graph: incompatible lowered order");
        }
        need(in(m.ta.back().ln).base==out(m.ta.front().residual).base &&
             in(m.add).base==out(m.ta.back().residual).base,"graph: pair chain");
        return m;
    }
};
} // detail

inline Match analyze(const Plan& p,const Route& r,const Plan* next=nullptr){
    auto m=detail::Graph(p).scan();
    // Keep the original closed-world signature, including all weight roles,
    // arithmetic, grids and every stride/offset. No unrecognized plan is run.
    if(next){
        b48::connect(p,*next,r);
        m.next_tm=detail::Graph(*next).entry();
    }else b48::validate(p,r);
    return m;
}

// The original binding may be a virtual pair56 map (before private result
// relocation). It must still pass b48::addresses. Never infer cross-layer
// legality from that one map: supply two maps in one address space.
struct Window {
    U workspace,bytes,layer_bytes;
    // True only for pair56: single.apb returns a separate ATen allocation;
    // its logical B48 temporary is never assigned to a device command.
    bool detached_single=false;
};
struct Safety {
    Match match;
    // Empty string = no storage conflict when moving pack up to LN.
    std::array<std::string,2> blocked_by;
    // Only after ta50::resolve has validated the selector, which is then
    // omitted by pair52. The earlier fill stays ordered on this same stream.
    std::array<std::string,2> after_selector;
    bool carry=false;
    bool early_tile(Index d)const{return blocked_by.at(d).empty();}
};
inline Safety check(const Plan& p,const Route& r,const Regions& here,
                    const Plan* next=nullptr,const Regions* there=nullptr,Window w={}){
    using detail::need;
    need(bool(next)==bool(there),"graph: need both boundary maps");
    Safety result{analyze(p,r,next),{},{},false};
    b48::addresses(p,r,here);
    detail::Graph g(p);
    auto address=[](const Regions& regions,const std::string& base){
        for(const auto& a:regions)if(a.base==base)return a.address;
        throw std::invalid_argument("graph: unbound base");
    };
    auto disjoint=[](U a,U bytes,U b,U size){return a+bytes<=b || b+size<=a;};
    for(Index d=0;d<result.match.ta.size();++d){
        auto& t=result.match.ta[d];
        const auto& tile=*g.buf.at(g.out(t.pack).base);
        U dest=address(here,tile.id);
        for(auto& b:p.buffers){
            if(b.id==tile.id || b.last<int(t.ln) || b.first>int(t.pack))continue;
            if(!disjoint(dest,tile.bytes,address(here,b.id),b.bytes)){
                if(result.blocked_by[d].empty())result.blocked_by[d]=b.id;
                if(b.id!=g.in(t.selector).base){result.after_selector[d]=b.id;break;}
            }
        }
    }
    if(!next)return result;
    b48::addresses(*next,r,*there);
    const auto& m=result.match;
    detail::Graph ng(*next);
    const auto ln=m.next_tm->ln;
    const U plane=g.buf.at(g.out(m.add).base)->bytes;
    need(address(here,g.out(m.add).base)==address(*there,ng.in(ln).base),
         "graph: different exported z");
    if(feed==Feed::native_ln)return result;
    const U dst=address(*there,ng.out(ln).base);
    need(w.workspace && !(w.workspace%256) && w.bytes>=plane &&
         w.workspace<=std::numeric_limits<U>::max()-w.bytes &&
         dst>=w.workspace && dst-w.workspace<=w.bytes-plane &&
         address(here,g.out(m.first_tm.ln).base)==dst,"graph: different TM slot");
    need(w.layer_bytes && !(w.layer_bytes%256),"graph: layer stride");
    for(Index j:{1u,2u}){
        U from=address(here,g.in(m.first_tm.ln,j).base);
        U to=address(*there,ng.in(ln,j).base);
        need(to>from && to-from==w.layer_bytes,"graph: next affine pointers");
        for(auto& b:p.buffers)
            need(disjoint(to,ng.buf.at(ng.in(ln,j).base)->bytes,address(here,b.id),b.bytes),
                 "graph: next weight aliases current block");
    }
    // The extra carry starts at add, not at the next LN. No current live
    // storage (including PT inputs), nor a prefix write, may occupy that span.
    for(auto& b:p.buffers)if(b.source!="temp" || b.last>=int(m.add)){
        if(w.detached_single && b.id==g.out(m.apb).base)continue;
        need(disjoint(dst,plane,address(here,b.id),b.bytes),"graph: carry clobbers live storage");
    }
    for(auto& b:next->buffers)if(b.first<int(ln))
        need(disjoint(dst,plane,address(*there,b.id),b.bytes),"graph: prefix clobbers carry");
    result.carry=true;
    return result;
}
} // graph322
