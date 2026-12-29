#pragma once
// OWN B83: CPU-only resolver of a pair, not a runtime admission or a graph.
// Addresses are bytes; tensor strides and mm leading dimensions are elements.
#include <ta_launch.hpp>
#include <bit>
#include <climits>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace b83 {
using U=std::uint64_t;
using A=ta50::Argument;
using S=ta50::Step;
using Grid=std::array<unsigned,3>;
inline void require(bool ok,const char* msg){ if(!ok)throw std::invalid_argument(msg); }
struct Descriptor {ta50::Image image; std::string_view types,aligned;};
inline const Descriptor images[]={
#include "b83_images.inc"
};
inline const Descriptor& descriptor(unsigned index) {
    for(auto& d:images)if(d.image.index==index)return d;
    throw std::invalid_argument("not a small-graph TA image");
}
inline A ptr(U p){return {A::ptr,p};}
inline A i32(unsigned v){require(v<=INT32_MAX,"dimension overflow");return {A::i32,v};}
inline A scalar(float v){return {A::f32,std::bit_cast<unsigned>(v)};}
inline void check_abi(const S& op){
    const auto& d=descriptor(op.index);
    const auto& a=op.args;
    require(op.kind==S::kernel&&d.types.size()==a.size()&&a.size()<=29
        &&d.image.slots.size()==a.size()&&d.aligned.size()+2==a.size(),"slot count");
    unsigned cursor=0;
    for(std::size_t j=0;j<a.size();++j){
        auto [off,w]=d.image.slots[j];
        cursor=(cursor+w-1)/w*w;
        require(w==a[j].width()&&off==cursor,"slot width or offset");
        cursor+=w;
        const auto tag=d.types[j];
        require(a[j].type==(tag=='p'?A::ptr:tag=='f'?A::f32:A::i32),"argument type");
        U x=a[j].bits;
        if(j>=d.aligned.size())require(!x,"scratch must be null");
        else if(tag!='f'){
            require(tag=='p'?x!=0:x<=INT32_MAX,"null pointer or overflow");
            require((x%16==0)==(d.aligned[j]=='y'),"specialization mismatch");
        }
    }
}
// Use immediately on final storage, no moves or resizes between fields() and launch.
inline std::array<void*,29> fields(S& op){
    check_abi(op);
    std::array<void*,29> result{};
    for(std::size_t j=0;j<op.args.size();++j) result[j]=&op.args[j].bits;
    return result;
}
struct Region {U addr,bytes;};
inline void check(Region r,U bytes){
    require(r.addr&&r.addr%16==0&&r.bytes>=bytes&&r.bytes<=~U(0)-r.addr,"bad device interval");
}
inline bool separate(Region a,Region b){
    return a.addr+a.bytes<=b.addr||b.addr+b.bytes<=a.addr;
}
// Caller validates real shape, device, stream, immutable tensor versions,
// membership, unobserved no-grad, capture status, budget and primary context.
// No large-branch fallback inside this resolver.
struct Contract {
    bool sm80_own_p1=false, main_full_unmasked=false, private_graph=false,
         frozen_fp32_bf16_amp=false, exact_r2_tiles=false, observed=false,
         external_capture=false, direct61=false, implicit_bool=false, fp8=false;
};
struct Copy {U dst,src,bytes;};
struct IO {
    Region x,clone; // BF16 contiguous (N,N,512); clone freshly allocated every replay
    // FP32 row-major, in this order per direction: gamma,beta,Wbias,Q,K,V,O,G.
    std::array<std::array<Region,8>,2> w;
};
struct Transfers {std::array<Copy,17> refresh; Copy clone;};
// Map leafs to ATen out ops or equivalent captured on the SAME side stream.
// BF16 one is 0x3f80. mask != 0 gives bool, reinterpreted as u8 for image 11.
struct Event {
    enum Kind {fill_bf16_one,subtract_one,multiply_1e9,cast_f32_bf16,ne_zero_u8,submit} kind;
    unsigned count{}; U dst{},src{};
    S step{}; // populated only for submit (mm/kernel); NEVER S::ones
    unsigned activity{}; // pinned A39 ID; diagnostic, not a dispatch key
};
struct Plan {
    unsigned n;
    Region workspace;
    U x,mid,target;
    std::array<std::array<U,8>,2> weight;
    std::vector<Event> body;
};
inline constexpr std::array<U,8> sizes{2048,2048,32768,1048576,1048576,1048576,1048576,1048576};
inline void geometry(unsigned n){
    // 16 MiB graph plane cap and exact old JIT divisibility classes.
    require(n>=4&&n<=128&&n%4==0&&n%16!=0,"different geometry or compiler key");
}
namespace detail {
inline Plan make(unsigned n,U base) {
    geometry(n);
    unsigned m=n*n, p=m*512;
    Plan t{};
    t.n=n;
    auto take=[&,off=U(0)](U bytes)mutable{
        U x=base+off;
        off=(off+bytes+255)&~U(255);
        t.workspace={base,off};
        return x;
    };
    t.x=take(2*p);
    for(auto& w:t.weight){
        for(unsigned j=0;j<3;++j)w[j]=take(sizes[j]);
        U pack=take(4*sizes[3]);
        w[3]=pack;w[4]=pack+sizes[3];w[5]=pack+2*sizes[3];w[7]=pack+3*sizes[3];
        w[6]=take(sizes[6]);
    }
    t.mid=take(2*p);t.target=take(2*p);
    // Shared scratch between directions, all distinct within a direction.
    U mask=take(2*m),sub=take(2*m),mb=take(2*m),u8=take(m);
    U y=take(2*p),wb=take(2*16*512),wp=take(2*2048*512),wo=take(2*512*512);
    U bias=take(2*16*m),pack=take(8*p),core=take(2*p),gated=take(2*p);
    auto leaf=[&](unsigned id,Event::Kind k,unsigned count,U dst,U src=0){
        t.body.push_back({k,count,dst,src,{},id});
    };
    auto kernel=[&](unsigned id,unsigned image,Grid grid,std::vector<A> args){
        args.push_back(ptr(0)); args.push_back(ptr(0));
        S step{S::kernel,descriptor(image).image.name,grid,image,std::move(args)};
        check_abi(step);
        t.body.push_back({Event::submit,0,0,0,std::move(step),id});
    };
    auto mm=[&](unsigned id,unsigned out,U w,U dst){
        // W[out,512], Y[m,512], output[m,out]. Do not reverse bias GEMM.
        S step{S::mm,out==16?"bias":"QKVG",{out,m,512},0,{ptr(w),ptr(y),ptr(dst)}};
        t.body.push_back({Event::submit,0,0,0,std::move(step),id});
    };
    for(unsigned d=0;d<2;++d){
        auto& w=t.weight[d];
        U z=d?t.mid:t.x, dst=d?t.target:t.mid;
        A sx=i32(d?512:n*512), sy=i32(d?n*512:512), c=i32(512);
        leaf(50,Event::fill_bf16_one,m,mask);
        kernel(112,7,{m/8,1,1},{ptr(z),ptr(w[0]),ptr(w[1]),ptr(y),ptr(y),i32(m),i32(n),c,scalar(1e-5f),sx,sy,c});
        leaf(90,Event::subtract_one,m,sub,mask);
        leaf(91,Event::multiply_1e9,m,mb,sub);
        leaf(24,Event::cast_f32_bf16,16*512,wb,w[2]);
        mm(39,16,wb,bias);
        leaf(24,Event::cast_f32_bf16,2048*512,wp,w[3]);
        mm(117,2048,wp,pack);
        leaf(127,Event::ne_zero_u8,m,u8,mask);
        A row=i32(n*2048),head=i32(32),tok=i32(2048);
        // fp32((1.0 / sqrt(32.0)) * 1.4426950408889634); sb_h=1 is constexpr.
        A scale{A::f32,0x3e8293eeu};
        kernel(128,11,{(n+63)/64,16,n/2},{
            ptr(pack),ptr(pack+1024),ptr(pack+2048),ptr(bias),ptr(u8),ptr(core),ptr(core),i32(n),
            row,head,tok,row,head,tok,row,head,tok,i32(n*16),i32(16),i32(n),
            i32(n*512),head,c,i32(0),i32(0),scale,i32(n)});
        kernel(129,12,{(p+1023)/1024,1,1},{ptr(core),ptr(pack+3072),ptr(gated),i32(p),c,tok,c});
        leaf(24,Event::cast_f32_bf16,512*512,wo,w[6]);
        kernel(130,13,{(m+63)/64,2,1},{ptr(gated),ptr(wo),ptr(z),ptr(dst),i32(m),i32(n),c,c,c,c,sx,sy,sx,sy});
    }
    return t;
}
} // detail
inline U bytes(unsigned n){return detail::make(n,256).workspace.bytes;}
inline Plan resolve(unsigned n,Region arena,const Contract& r){
    require(r.sm80_own_p1&&r.main_full_unmasked&&r.private_graph&&r.frozen_fp32_bf16_amp&&
            r.exact_r2_tiles&&!r.observed&&!r.external_capture&&!r.direct61&&!r.implicit_bool&&!r.fp8,
            "not the private R2 route");
    require(arena.addr%256==0,"workspace alignment");
    check(arena,bytes(n));
    return detail::make(n,arena.addr);
}
inline Transfers bind(const Plan& plan,const IO& io){
    U plane=U(plan.n)*plan.n*1024;
    std::vector<Region> used{plan.workspace};
    auto add=[&](Region a,U len){
        check(a,len); a.bytes=len;
        for(auto b:used)require(separate(a,b),"external alias");
        used.push_back(a);
    };
    add(io.x,plane);add(io.clone,plane);
    Transfers t{};
    t.refresh[0]={plan.x,io.x.addr,plane};
    for(unsigned d=0;d<2;++d)for(unsigned j=0;j<8;++j){
        add(io.w[d][j],sizes[j]);
        t.refresh[1+d*8+j]={plan.weight[d][j],io.w[d][j].addr,sizes[j]};
    }
    t.clone={io.clone.addr,plan.target,plane};
    return t;
}
// One instance per prediction. The caller owns the GPU backend, graph, streams,
// arena and tensor seals; backend lifetime must enclose all work. No implicit
// recovery, default-stream capture, synchronization or host timestamp inference.
class Sequence {
    Plan p;
    const void* owner=nullptr;
    bool busy=false,poison=false,closed=false;
    unsigned captures_=0,replays_=0;
public:
    explicit Sequence(unsigned n,Region arena,const Contract& r):p(resolve(n,arena,r)){}
    Sequence(const Sequence&)=delete;
    Sequence& operator=(const Sequence&)=delete;
    const Plan& plan() const{return p;}
    unsigned captures() const{return captures_;}
    unsigned replays() const{return replays_;}
    bool failed() const{return poison;}
    template<class Backend> void enqueue(Backend& b,const IO& io){
        require(!closed&&!poison&&!busy&&(!owner||owner==&b),"foreign/inactive sequence");
        auto t=b83::bind(p,io);
        owner=&b;busy=true;
        try{
            for(auto& op:t.refresh)b.copy(op); // current owner stream
            if(!captures_){
                b.side_wait_owner();
                // side_body MUST bind *both* cuBLAS and kernel stream to side.
                b.side_body(p.body);
                b.side_body(p.body);
                b.capture_side_body(p.body); // record only; backend guards cleanup
                b.owner_wait_side();
                ++captures_;
            }
            b.replay_owner();
            ++replays_;
            b.copy(t.clone);
            busy=false;
        }catch(...){poison=true;busy=false;throw;}
    }
    template<class Backend> void close(Backend& b){
        require(!busy&&(!owner||owner==&b),"foreign or busy close");
        if(closed)return;
        poison=true;
        if(owner)b.sync_both_and_release(); // failure retains ownership, close retry only
        closed=true;
        poison=false;
    }
};
} // b83
