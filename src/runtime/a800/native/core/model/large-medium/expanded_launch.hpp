#pragma once
// Own A39 / CAP24 refiner ONLY. No ownership of CUDA buffers or modules here.
// Require A92 11,12,14..20; A88 9; original 10; b109_build 109,110.
#include <a88_launch.hpp>
#include <cmath>
#include "geometry.hpp"
namespace b109 {
using a84::Invocation;
using a84::U;
using a88::launch::disjoint;
using a88::launch::require;
inline constexpr unsigned flat_limit=524288;
enum class Role {in,project,cols,out,ta,pack,core,gate,pt,swi,apb};
struct Step {Role role; unsigned id,size;};
struct Plan {
    unsigned m,pitch,rows,slab;
    bool replay,warp;
    std::vector<Step> steps;
    template<class F> void visit_project(F&& visit)const {
        const tile_geometry::Square shape(m,128,64);
        if(shape.band_projection()) shape.projection_bands().visit(visit);
        else visit(0,m);
    }
    tile_geometry::RowBands output_bands() const {
        // Unaligned tall outputs already use the 128-row variant.
        return {rows,rows%16!=0 && (rows+63)/64>65535 && (rows+127)/128<=65535 ?128u:64u,65535,16};
    }
    explicit Plan(unsigned n):m(n){
        require(ode_request::bridge_refiner(m)||ode_request::expanded_plane(m),"refiner extent");
        // Only the large worker has no raw-bias refiner core in its image set.
        warp=requires_packed_core || ode_request::warp_refiner(m);
        const auto layout=tile_geometry::Square(m,128,64);
        const unsigned jt=layout.pages;
        require(layout.supports_projection() && (U(jt)*jt*4096*32<=INT32_MAX),"refiner grid");
        pitch=(m+15)/16*16; rows=m*m;
        replay=U(rows)*1024>=(512ull<<20);
        auto lim=(2u<<30)/(4096*m);
        slab=lim>=m?m:std::min(lim,m/4)/64*64;
        require(slab>0 && (slab==m || (slab%64==0 && (warp || m%slab!=1))),
                "unsupported single-row constexpr");
        for(int dir=0;dir<2;++dir){
            steps.push_back({Role::in,14,rows});
            const unsigned span=layout.spans%16?(m%16?4u:54u):(m%16?58u:57u);
            visit_project([&](unsigned,unsigned count){
                const bool span_layout=layout.use_span() && !layout.band_projection();
                steps.push_back({Role::project,span_layout?span:(m%16?15u:56u),count});
            });
            if(replay) steps.push_back({Role::in,14,rows});
            steps.push_back({Role::cols,jt%16?(m%16?16u:55u):(m%16?59u:60u),m});
            output_bands().visit([&](unsigned,unsigned count){
                steps.push_back({Role::out,count%16==0?36u:((count+63)/64>65535?119u:17u),count});
            });
        }
        for(int dir=0;dir<2;++dir){
            steps.push_back({Role::ta,18,rows});
            if(warp)steps.push_back({Role::pack,41u+unsigned(m%16==0)+2*unsigned(jt%16==0),m});
            for(unsigned a=0;a<m;a+=slab){
                auto r=std::min(slab,m-a);
                if(warp){steps.push_back({Role::core,61,r});continue;}
                steps.push_back({Role::core,slab==m?11u:(r%16?110u:109u),r});
                steps.push_back({Role::gate,12,r});
            }
        }
        for(unsigned a=0;a<rows;a+=flat_limit){
            auto r=std::min(flat_limit,rows-a);
            require(r>1,"refiner PT singleton");
            steps.push_back({Role::pt,r%16?19u:9u,r});
            steps.push_back({Role::swi,r%16?20u:10u,r});
        }
        steps.push_back({Role::apb,19,rows});
        if(rows%16==0) {
            // PT uses flat rows and already selects 9/10. APB uses two
            // dimensions and affine bias, unlike cache LN without bias.
            for(auto& step:steps) {
                switch(step.role) {
                case Role::in: step.id=35;break;
                case Role::out: step.id=36;break;
                case Role::ta: step.id=m%16?7:51;break;
                case Role::apb: step.id=m%16?32:9;break;
                default: break;
                }
            }
        }
    }
    unsigned count()const{return unsigned(steps.size())*4;}
    Step step(unsigned i)const{
        require(i<count(),"refiner excess");
        return steps[i%steps.size()];
    }
    Invocation make(unsigned ordinal,Role role,std::initializer_list<U> pointers)const{
        auto [kind,id,r]=step(ordinal);
        require(role==kind,"wrong refiner operation");
        const U plane=U(rows)*1024,padded=U(pitch)*pitch*1024;
        const unsigned kt=(m+127)/128,jt=(m+63)/64,blocks=(rows+63)/64;
        const U eps=std::bit_cast<unsigned>(1.e-5f);
        std::vector<U> a(pointers);
        auto check=[&](std::initializer_list<U> sizes){
            require(sizes.size()==a.size(),"refiner pointer count");
            unsigned i=0;
            for(U bytes:sizes){
                disjoint({{a[i],bytes}});
                for(unsigned j=0;j<i;++j)disjoint({{a[i],bytes},{a[j],sizes.begin()[j]}});
                ++i;
            }
        };
        auto emit=[&](unsigned threads,unsigned smem,unsigned x,unsigned y,unsigned z,std::initializer_list<U> args){
            for(auto v:args)require(v<=UINT32_MAX,"refiner scalar");
            a.insert(a.end(),args);a.insert(a.end(),{0,0});
            return Invocation{id,threads,smem,{x,y,z},std::move(a)};
        };
        switch(role){
        case Role::in:
            check({plane,2048,2048,padded});
            return emit(256,2048,blocks,1,1,{rows,512,eps});
        case Role::project:
            // Pointers 0 and 3 are already shifted by the caller. These
            // extents include channel gaps, not a second full tail plane.
            require(r && r<=m,"projection band");
            if(r==m)check({padded,2048*1024,plane,2*padded});
            else check({U(r)*m*1024,2048*1024,plane,U(1023)*pitch*pitch*2+U(r)*pitch*2});
            if(id==4 || id==54 || id==57 || id==58) {
                const unsigned groups=tile_geometry::Square(m,128,64).spans;
                // HAS_MASK=false. Preserve the distinct, valid input pointer for ABI revalidation.
                return emit(128,65536,16,groups,1,{m,pitch/8,groups});
            }
            require(U(r)*kt<=65535 && kt%16 && (id==56)==(m%16==0),"projection band grid");
            return emit(128,32768,16,r*kt,1,{m,pitch/8,kt});
        case Role::cols:
            check({padded,2048,2048,padded});
            return emit(256,32768,m*jt,1,1,{m,pitch,512,jt,eps});
        case Role::out:{
            const U extent=U(r)*1024;
            const unsigned gy=id==119?(r+127)/128:(r+63)/64;
            require(gy && gy<=65535 && (id==36)==(r%16==0),"output specialization");
            check({extent,extent,extent,512*1024,512*1024,extent});
            return emit(128,49152,id==119?8:4,gy,1,{r});
        }
        case Role::ta:case Role::pt:case Role::apb:{
            U bytes=U(r)*1024,affine=role==Role::ta?2048:1024;
            check({bytes,affine,affine,bytes});
            auto flat=role==Role::pt;
            a.push_back(a[3]); // S=O (no FP8)
            return emit(64,role==Role::ta?2048:64,(r+7)/8,1,1,{r,flat?r:m,512,eps,flat?0:m*512,512,512});
        }
        case Role::pack:
            check({U(rows)*32,U(jt)*jt*4096*32});
            return emit(128,16384,jt,jt,16,{m,jt});
        case Role::core:{
            const U span=U(m)*r;
            if(warp){
                check({span*4096,U(jt)*jt*4096*32,span*1024});
                const double scale=(1.0/std::sqrt(32.0))*1.4426950408889634;
                return {id,128,0,{jt,4*r,4},{a[0],a[1],a[2],m,jt,std::bit_cast<U>(scale)}};
            }
            const U head=slab==m?rows:tile_geometry::Square(m,128,64).head_stride();
            check({span*4096,head*32,span,span*1024});
            auto q=a[0],bias=a[1],mask=a[2],y=a[3];
            a={q,q+1024,q+2048,bias,mask,y,y};
            // Unpacked: sb_h=1 is constexpr. Packed: sb_k=1 instead.
            const U left=slab==m?m*16:head,right=slab==m?16:m;
            return emit(128,49152,jt,16,(r+1)/2,{m,m*2048,32,2048,m*2048,32,2048,m*2048,32,2048,
                        left,right,m,m*512,32,512,0,0,0x3e8293eeu,r});
        }
        case Role::gate:{
            const U span=U(m)*r;
            check({span*1024,span*4096,span*1024});
            a[1]+=3072;
            return emit(128,0,(m*r+1)/2,1,1,{span*512,512,2048,512});
        }
        case Role::swi:
            check({U(r)*1024,2048*1024,U(r)*2048});
            return emit(256,98304,(r+127)/128,8,1,{r,512,512,512,1024});
        }
        throw std::invalid_argument("refiner op");
    }
    void check(const Invocation& v,unsigned ordinal)const{
        auto [kind,id,r]=step(ordinal);
        require(v.index==id && v.args.size()>=6,"refiner header");
        auto& a=v.args;
        auto expected=[&](){
            switch(kind){
            case Role::pack:return make(ordinal,kind,{a[0],a[1]});
            case Role::core:
                if(warp)return make(ordinal,kind,{a[0],a[1],a[2]});
                return make(ordinal,kind,{a[0],a[3],a[4],a[5]});
            case Role::gate:
                require(a[1]>=3072,"gate offset");
                return make(ordinal,kind,{a[0],a[1]-3072,a[2]});
            case Role::out:return make(ordinal,kind,{a[0],a[1],a[2],a[3],a[4],a[5]});
            case Role::swi:return make(ordinal,kind,{a[0],a[1],a[2]});
            default:return make(ordinal,kind,{a[0],a[1],a[2],a[3]});
            }
        };
        require(v==expected(),"refiner ABI");
    }
};
inline unsigned commands(unsigned m){return Plan(m).count();}
inline void validate(const Invocation& v,unsigned m,unsigned ordinal){Plan(m).check(v,ordinal);}
} // namespace b109
