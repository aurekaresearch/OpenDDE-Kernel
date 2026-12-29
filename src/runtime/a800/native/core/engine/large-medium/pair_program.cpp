#include "pair_program.hpp"
#include "graph322.hpp"
#include <limits>
#include <stdexcept>
#include <utility>

namespace pair56 {
using namespace std;
namespace {
constexpr array<U,5> origin{1ull<<34,1ull<<35,1ull<<36,1ull<<37,1ull<<38};
void need(bool ok,const char* why){if(!ok)throw invalid_argument(why);}
U aligned(U size){return (size+255)/256*256;}
}

Program::Program(unsigned n,const b49::Library& lib,b49::Target target,Destination dest):destination(dest){
    const auto route=pair53::Session::route();
    const auto p=b48::make(n,0,route);
    const bool reuse=dest==Destination::private_scratch;
    need(reuse || dest==Destination::separate,"unknown destination policy");
    const auto layout=reuse?arena::private_result(p,route):arena::plan(p,route);
    const U row=U(n)*1024, plane=row*n;
    extents={0,layout.bytes-(reuse?plane:0),row,plane,plane};
    vector<b48::Region> external{{"s.in",origin[2],row},{"z.in",origin[3],plane},
                                 {"z.out",origin[4],plane}};
    // Virtual suffix addresses exist solely to validate the canonical whole
    // block. Neither single weight storage nor s.out may enter device commands.
    U suffix=1ull<<40;
    auto cutoff=int(p.ops.size())-3;
    need(p.ops.at(cutoff).label=="single.apb","unknown block suffix");
    for(auto& b:p.buffers){
        if(b.source=="temp" || b.source=="input" || b.id=="z.out")continue;
        if(b.first>=cutoff){
            external.push_back({b.id,suffix,b.bytes});
            suffix+=aligned(b.bytes);
            continue;
        }
        need(b.id.starts_with("w.") && (b.source.starts_with("packed/") ||
             b.source.starts_with("raw/")),"unexpected external pair role");
        slots.push_back({b.id,extents[0],b.bytes});
        external.push_back({b.id,origin[0]+extents[0],b.bytes});
        extents[0]+=aligned(b.bytes);
    }
    need(slots.size()==28 && extents[0]==17885184,"pair weight extent");
    for(size_t i=0;i<origin.size();++i){
        const U end=(i+1<origin.size())?origin[i+1]:(1ull<<40);
        const U span=i==1?layout.bytes:extents[i];
        need(extents[i] && span>=extents[i] && span<=(end-origin[i])/(i==0?2u:1u),
             "virtual pair plan overlap");
    }
    auto regions=arena::bind(p,route,layout,origin[1],layout.bytes,external);
    commands=pair52::resolve(p,route,regions,lib,target);
    // Resolve the structural plan once. The next layer consumes the same
    // logical output. Bank offsets are per-layer and never include the suffix.
    auto adjacent=b48::make(n,1,route);
    auto next=regions;
    for(auto& x:next){
        if(x.base=="z.in")x.address=origin[4];
        else if(x.base=="z.out")x.address=origin[3];
        else if(x.address>=origin[0] && x.address-origin[0]<extents[0])
            x.address+=extents[0];
    }
    auto proof=graph322::check(p,route,regions,&adjacent,&next,
                               {origin[1],extents[1],extents[0],true});
    const auto& match=proof.match;
    match.require_order(commands);
    carry_plan=proof.carry;
    tm_entry=match.cmd(match.first_tm.ln);
    transition_end=match.cmd(match.add);
    for(unsigned d:{0u,1u}){
        const auto& t=match.ta.at(d);
        ta_norm[d]=match.cmd(t.ln);
        ta_pack[d]=match.cmd(t.pack);
        need(t.transposed==bool(d) && ta_norm[d]+3==ta_pack[d],"incompatible TA producer");
    }
    auto patch=[&](U& field){
        if(reuse && field>=origin[1]+extents[1] && field<origin[1]+layout.bytes){
            // Only the reserved trailing plane is mapped to the fresh result.
            // No element of the original input or the sealed bank is changed.
            patches.push_back({&field,4,field-origin[1]-extents[1]});
            return;
        }
        for(unsigned i:{0u,1u,3u,4u}){
            if(field<origin[i] || field-origin[i]>=extents[i])continue;
            patches.push_back({&field,i,field-origin[i]});
            return;
        }
        throw invalid_argument("unmapped pointer in pair program");
    };
    // Only typed, non-null addresses are relocatable. Scalars, strides,
    // floating-point bit patterns and hidden zero scratch slots stay intact.
    for(auto& item:commands){
        if(auto s=get_if<ta50::Step>(&item.payload)){
            for(auto& a:s->args)if(a.type==ta50::Argument::ptr && a.bits)patch(a.bits);
        }else if(auto g=get_if<b50b::Gemm>(&item.payload)){
            patch(g->a);patch(g->b);patch(g->c);
        }else patch(get<b50b::Zero2D>(item.payload).dst);
    }
    need(!patches.empty(),"no relocation entries");
}

void Program::relocate(const Inputs& input){
    const array<Range,5> ranges{input.weights,input.workspace,input.s,input.z,input.result};
    for(size_t i=0;i<ranges.size();++i){
        auto [ptr,size]=ranges[i];
        const bool strict=i<2 || (i==4 && destination==Destination::private_scratch);
        need(ptr && ptr%(strict?256:16)==0 && size==extents[i] &&
             ptr<=numeric_limits<U>::max()-size,"bad runtime range");
        for(size_t j=0;j<i;++j)
            need(ptr+size<=ranges[j].ptr || ranges[j].ptr+ranges[j].bytes<=ptr,"runtime alias");
    }
    for(auto& p:patches)*p.field=ranges[p.base].ptr+p.offset;
}
}
