#pragma once
// Private CUDA small-stack experiment. Caller checks the external stock
// contract, admission and memory budget. Keep the current context and stream
// for the lifetime of the entire session, including error cleanup.
#include "a84_small.hpp"
#include "b83b_driver.hpp"
#include <ATen/Context.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <cuda.h>
#include <dlfcn.h>
#include <fstream>
#include <thread>
#include <unistd.h>

namespace a84 {
inline void cuda_ok(CUresult code,const char* op) {
    if(code!=CUDA_SUCCESS)throw std::runtime_error(std::string(op)+" rc="+std::to_string(code));
}
inline void stream_policy(){
    c10::impl::VirtualGuardImpl v(at::kCUDA);
    auto d=v.getDevice();
    need(d==at::Device(at::kCUDA,0) && v.getStream(d)==v.getDefaultStream(d) &&
         v.getStream(d).id()==0,"small default stream");
    CUstreamCaptureStatus capture{};
    cuda_ok(cuStreamIsCapturing(nullptr,&capture),"stream policy");
    need(capture==CU_STREAM_CAPTURE_STATUS_NONE,"external capture");
}

inline bool device_policy(){
    stream_policy();
    need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled() &&
         at::autocast::is_autocast_enabled(at::kCUDA) &&
         at::autocast::get_autocast_dtype(at::kCUDA)==at::kBFloat16,"small BF16 AMP");
    auto policy=at::globalContext().allowBF16ReductionCuBLAS();
    using R=at::CuBLASReductionOption;
    need(policy==R::AllowReducedPrecisionWithSplitK ||
         policy==R::DisallowReducedPrecisionAllowSplitK,"unsupported reduction mode");
    return policy==R::AllowReducedPrecisionWithSplitK;
}

class PTMember {
    const unsigned index;
    CUmodule module=nullptr;
    CUfunction fn=nullptr;
    using Query=CUresult (*)(CUfunction,size_t,size_t*,size_t*);
    static_assert(std::endian::native==std::endian::little && sizeof(void*)==8);
public:
    PTMember(const PTMember&)=delete;
    PTMember(const std::string& dir,unsigned i):index(i){
        const bool norm=index==9;
        need(norm||index==2,"PT member");
        const std::string digest=norm?
            "82bc4585fafd3385658ddd0baee86033521feb9b778010c270d503bb26862c7d":
            "275ce748f6c978a5bca739a36a79e71e2c95ba76a4f2620d458dd80f6543d172";
        std::string bytes(norm?64944:112608,0);
        std::ifstream f(dir+"/ta_"+std::to_string(i)+".cubin",std::ios::binary);
        need(f.read(bytes.data(),bytes.size()).good() && f.peek()==EOF && !f.bad()
             && b47::digest_bytes(bytes)==digest,"PT image");
        auto query=reinterpret_cast<Query>(dlsym(RTLD_DEFAULT,"cuFuncGetParamInfo"));
        need(query,"parameter introspection");
        cuda_ok(cuModuleLoadData(&module,bytes.data()),"load PT");
        try {
            cuda_ok(cuModuleGetFunction(&fn,module,norm?"_row_ln_kernel":"_swi_t9"),"PT name");
            size_t offset=0,size=0;
            unsigned cursor=0;
            unsigned count=norm?14:6;
            for(unsigned k=0;k<count;++k){
                const unsigned width=(norm?(k>=5 && k<12):(k==3))?4:8;
                cursor=(cursor+width-1)/width*width;
                cuda_ok(query(fn,k,&offset,&size),"PT slot");
                need(offset==cursor && size==width,"PT ABI");
                cursor+=width;
            }
            need(query(fn,count,&offset,&size)==CUDA_ERROR_INVALID_VALUE,"PT trailing parameter");
            if(!norm)cuda_ok(cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                                65536),"PT shared memory");
        }catch(...){cuModuleUnload(module);throw;}
    }
    void launch(const Invocation& op)const{
        const bool norm=index==9;
        need(op.index==index && op.args.size()==(norm?14:6) && op.smem==(norm?64u:65536u) &&
             op.threads==(norm?64u:128u),"PT launch");
        std::array<U,14> args{};
        std::array<void*,14> fields{};
        for(size_t i=0;i<op.args.size();++i){
            args[i]=op.args[i];
            fields[i]=&args[i];
        }
        cuda_ok(cuLaunchKernel(fn,op.grid[0],op.grid[1],op.grid[2],op.threads,1,1,
                               op.smem,nullptr,fields.data(),nullptr),"PT launch");
    }
    void close(){
        if(module){cuda_ok(cuModuleUnload(module),"release PT");module=nullptr;}
    }
    ~PTMember(){if(module)cuModuleUnload(module);}
};

// Included inside namespace a84 in a84_device.hpp after the CUDA policy checks.
// Only the private small Engine owns this module. No external images or mutable registry.
class TM19 {
    static constexpr bool shadow=false;
    // Grid tile = 32x32 BF16. 16x16 threads: two aligned consecutive words
    // in two rows per thread. Transpose each 2x2 fragment by register byte
    // permutation, then exchange fragment positions via two padded planes.
    // Both dimensions are multiples of 16, so a partial tile never splits a word.
    static constexpr char code[]=R"tm19(.version 7.0
.target sm_80
.address_size 64
.visible .entry tm19_swap(
    .param .u64 output_ptr, .param .u64 input_ptr, .param .u64 gate_ptr,
    .param .u32 nrows, .param .u32 ncols
)
.reqntid 16, 16, 1
{
    .reg .b32 r<30>;
    .reg .b64 d<9>;
    .reg .f32 f<8>;
    .reg .pred p<5>;
    .shared .align 16 .b32 tile[544];

    ld.param.u64 d0,[output_ptr];
    ld.param.u64 d1,[input_ptr];
    ld.param.u64 d2,[gate_ptr];
    ld.param.u32 r0,[nrows];
    ld.param.u32 r1,[ncols];
    mov.u32 r2,%tid.x;
    mov.u32 r3,%tid.y;
    mov.u32 r4,%ctaid.x;
    mov.u32 r5,%ctaid.y;
    mad.lo.u32 r6,r4,16,r2;
    mad.lo.u32 r7,r5,16,r3;
    shl.b32 r6,r6,1;
    shl.b32 r7,r7,1;
    setp.ge.u32 p0,r6,r1;
    setp.ge.u32 p1,r7,r0;
    or.pred p2,p0,p1;
    @p2 bra BARRIER;
    mad.lo.u32 r8,r7,r1,r6;
    mul.wide.u32 d3,r8,2;
    add.u64 d4,d1,d3;
    mul.wide.u32 d5,r1,2;
    add.u64 d6,d4,d5;
    ld.global.u32 r9,[d4];
    ld.global.u32 r10,[d6];
    setp.eq.u64 p3,d2,0;
    @p3 bra EXCHANGE;

    add.u64 d4,d2,d3;
    add.u64 d6,d4,d5;
    ld.global.u32 r11,[d4];
    ld.global.u32 r12,[d6];
    shl.b32 r13,r9,16;
    and.b32 r14,r9,0xffff0000;
    shl.b32 r15,r10,16;
    and.b32 r16,r10,0xffff0000;
    shl.b32 r17,r11,16;
    and.b32 r18,r11,0xffff0000;
    shl.b32 r19,r12,16;
    and.b32 r20,r12,0xffff0000;
    mov.b32 f0,r13;
    mov.b32 f1,r14;
    mov.b32 f2,r15;
    mov.b32 f3,r16;
    mov.b32 f4,r17;
    mov.b32 f5,r18;
    mov.b32 f6,r19;
    mov.b32 f7,r20;
    mul.rn.f32 f0,f4,f0;
    mul.rn.f32 f1,f5,f1;
    mul.rn.f32 f2,f6,f2;
    mul.rn.f32 f3,f7,f3;
    cvt.rn.bf16x2.f32 r9,f1,f0;
    cvt.rn.bf16x2.f32 r10,f3,f2;

EXCHANGE:
    prmt.b32 r21,r9,r10,0x5410;
    prmt.b32 r22,r9,r10,0x7632;
    mov.u32 r23,tile;
    mad.lo.u32 r24,r3,17,r2;
    mad.lo.u32 r24,r24,4,r23;
    st.shared.u32 [r24],r21;
    st.shared.u32 [r24+1088],r22;
BARRIER:
    bar.sync 0;
    mad.lo.u32 r6,r5,16,r2;
    mad.lo.u32 r7,r4,16,r3;
    shl.b32 r6,r6,1;
    shl.b32 r7,r7,1;
    setp.ge.u32 p0,r6,r0;
    setp.ge.u32 p1,r7,r1;
    or.pred p2,p0,p1;
    @p2 bra FINISH;
    mov.u32 r23,tile;
    mad.lo.u32 r24,r2,17,r3;
    mad.lo.u32 r24,r24,4,r23;
    ld.shared.u32 r21,[r24];
    ld.shared.u32 r22,[r24+1088];
    mad.lo.u32 r8,r7,r0,r6;
    mul.wide.u32 d3,r8,2;
    add.u64 d4,d0,d3;
    mul.wide.u32 d5,r0,2;
    add.u64 d6,d4,d5;
    st.global.u32 [d4],r21;
    st.global.u32 [d6],r22;
FINISH:
    ret;
}
)tm19";
    CUmodule mod=nullptr;
    CUfunction fn=nullptr;
    U packed=0,post=0,checks=0;
    static void match(const T& got,const T& ref){
        need(got.sizes().equals(ref.sizes()) && got.strides().equals(ref.strides()) &&
             got.scalar_type()==at::kBFloat16 && ref.scalar_type()==at::kBFloat16 &&
             at::equal(got.view(at::kShort),ref.view(at::kShort)),"TM19 shadow mismatch");
    }
    static U read(const T& t,const D& shape){
        // aten::linear on a rank-3 input can return an owning-storage view.
        need(t.defined() && t.device()==at::Device(at::kCUDA,0) && t.scalar_type()==at::kBFloat16 &&
             t.sizes().equals(shape) && t.is_contiguous() && !t.requires_grad() &&
             !t.is_inference() && !t.is_neg() && !t.is_conj() && !t.storage_offset() &&
             t.storage().nbytes()==t.nbytes() && ptr(t)%16==0,"TM19 input layout");
        return ptr(t);
    }
    T swap(const T& value,const T& gate,unsigned n){
        const bool pack=gate.defined();
        unsigned rows=pack?n*n:512u,cols=pack?512u:n*n;
        D z{n,n,512},c{512,n,n};
        U src=read(value,pack?z:c),g=pack?read(gate,z):0;
        T dest=at::empty(pack?c:z,value.options());
        U dst=read(dest,pack?c:z);
        need(fn && dst!=src && (!pack || (g && g!=dst && g!=src)),"TM19 ownership");
        void* args[]={&dst,&src,&g,&rows,&cols};
        cuda_ok(cuLaunchKernel(fn,(cols+31)/32,(rows+31)/32,1,16,16,1,0,nullptr,args,nullptr),"TM19 transpose");
        if(pack)++packed;else ++post;
        if constexpr(shadow){
            if(pack)match(dest,(gate*value).permute({2,0,1}).contiguous());
            else match(dest,value.permute({1,2,0}).contiguous());
            ++checks;
        }
        return dest;
    }
public:
    TM19()=default;
    TM19(const TM19&)=delete;
    void open(){
        need(!mod,"TM19 reopen");
        using Query=CUresult(*)(CUfunction,size_t,size_t*,size_t*);
        auto query=reinterpret_cast<Query>(dlsym(RTLD_DEFAULT,"cuFuncGetParamInfo"));
        need(query,"TM19 parameter API");
        cuda_ok(cuModuleLoadData(&mod,code),"TM19 PTX");
        cuda_ok(cuModuleGetFunction(&fn,mod,"tm19_swap"),"TM19 function");
        size_t off=0,width=0;
        for(unsigned i=0;i<5;++i){
            cuda_ok(query(fn,i,&off,&width),"TM19 slot");
            need(off==(i<3?8*i:24+4*(i-3)) && width==(i<3?8:4),"TM19 ABI");
        }
        need(query(fn,5,&off,&width)==CUDA_ERROR_INVALID_VALUE,"TM19 extra slot");
    }
    void close(){
        if(mod){cuda_ok(cuModuleUnload(mod),"TM19 unload");mod=nullptr;fn=nullptr;}
    }
    ~TM19(){if(mod)cuModuleUnload(mod);}
    void report(U calls)const{
        need(packed==4*calls && post==2*calls && checks==(shadow?6*calls:0),"TM19 incomplete");
        std::fprintf(stdout,"TM19 %llu %llu %llu\n",(unsigned long long)packed,
                    (unsigned long long)post,(unsigned long long)checks);
    }
    T run(const a70::Block& layer,const T& z,const a70::Trace& trace){
        if(trace)return triangles(layer,z,trace);
        const unsigned n=layer.plan.n;
        small_size(n);
        c10::impl::ExcludeDispatchKeyGuard disabled(c10::DispatchKey::AutocastCUDA);
        T x=z;
        for(bool incoming:{false,true}){
            const std::string path=incoming?"tri_mul_in.":"tri_mul_out.";
            auto u=layer.norm(x,path+"layer_norm_in");
            auto branch=[&](const std::string& name){
                auto prefix=path+"linear_"+name;
                T gate=at::sigmoid(layer.linear(u,prefix+"_g"));
                return swap(layer.linear(u,prefix+"_p"),gate,n);
            };
            T product;
            {
                T a=branch("a"),b=branch("b");
                if(incoming)a=a.transpose(1,2);else b=b.transpose(1,2);
                product=at::bmm(a,b);
            }
            auto normalized=layer.norm(swap(product,T{},n),path+"layer_norm_out");
            product.reset();
            auto projection=layer.linear(normalized,path+"linear_z");
            normalized.reset();
            auto delta=projection*at::sigmoid(layer.linear(u,path+"linear_g"));
            T next=x+delta;
            if constexpr(shadow){
                auto original=layer.multiply(x,incoming);
                match(delta,original);
                match(next,x+original);
                need(!next._version() && !delta._version(),"TM19 version");
            }
            x=std::move(next);
        }
        return x;
    }
};

class Engine {
    const pid_t pid=getpid();
    const std::thread::id owner=std::this_thread::get_id();
    const b83b::Config cfg;
    CUcontext context=nullptr;
    b83b::Driver ta;
    PTMember norm,swi;
    TM19 tm19;
    std::vector<Block> layers;
    U projects=0;
    bool closed=false,failed=false,releasing=false;
    static b83b::Config qualify(b83b::Config c){
        small_size(c.n);
        need(device_policy()==c.reduced_precision_reduction,"cuBLAS mode");
        return c;
    }
    void check()const{
        need(!closed && pid==getpid() && owner==std::this_thread::get_id(),"small session");
        CUcontext current=nullptr;
        cuda_ok(cuCtxGetCurrent(&current),"small context");
        need(current && current==context,"foreign CUDA context");
    }
    void release(){
        check();
        stream_policy();
        need(!releasing,"prior close failed, terminate worker");
        releasing=true;
        // Close synchronizes both TA streams, including on an aborted graph.
        ta.close();
        // ATen or PT work may have followed the last TA submission.
        cuda_ok(cuStreamSynchronize(nullptr),"finish stack");
        tm19.close();norm.close();swi.close();
        closed=true;
    }
    friend class Block;
    T attend(const a70::Block& layer,const T& x,const a70::Trace& trace) {
        need(!trace && layer.plan.n==cfg.n,"TA scope");
        const at::Device dev(at::kCUDA,0);
        dense(x,layer.plan.z,at::kBFloat16,dev);
        auto clone=at::empty_like(x);
        b83::IO io{};
        io.x={ptr(x),x.nbytes()};
        io.clone={ptr(clone),clone.nbytes()};
        for(unsigned d=0;d<2;++d)for(unsigned j=0;j<8;++j){
            auto& w=layer.pair.at(b83b::suffix(d,j));
            need(w.device()==dev && w.is_contiguous() && w.scalar_type()==at::kFloat &&
                 !w.requires_grad() && w.nbytes()==b83::sizes[j],"small weight");
            io.w[d][j]={ptr(w),w.nbytes()};
        }
        ta.run(io);
        return clone;
    }
    void project(const PTPlan& plan,const T& x,const T& g,const T& b,T& y,const T& w,T& h){
        need(plan==plan_pt(cfg.n,ptr(x),ptr(g),ptr(b),ptr(y),ptr(w),ptr(h)),"PT binding");
        norm.launch(plan.norm);
        swi.launch(plan.swi);
        ++projects;
    }
public:
    Engine(const b47::Directory& dir,unsigned depth,const b83b::Config& config):
        cfg(qualify(config)),ta(cfg),norm(cfg.image_dir,9),swi(cfg.image_dir,2) {
        need(depth>0 && depth<=48,"small depth");
        cuda_ok(cuCtxGetCurrent(&context),"small current");
        tm19.open();
        layers.reserve(depth);
        need(depth==48,"small depth");
        auto& loader=bulk70::owner();
        for(unsigned i=0;i<depth;++i){
            auto raw=loader.load(dir.original(i),bulk70::Scope::Small);
            layers.emplace_back(a70::Block(i,cfg.n,std::move(raw)),i,cfg.n,loader.dev);
        }
    }
    std::pair<T,T> run(T s,T z){
        check();
        need(!failed,"small stack failed");
        failed=true;
        need(device_policy()==cfg.reduced_precision_reduction,"policy drift");
        for(auto& l:layers)std::tie(s,z)=l.run(*this,s,z);
        failed=false;
        return {s,z};
    }
    std::vector<I> finish(U calls){
        check();
        need(!failed && calls && projects==calls,"incomplete PT");
        failed=true;
        release();
        tm19.report(calls);
        auto t=ta.stats();
        const bool graph=cfg.mode==b83b::Mode::Graph;
        need(t.closed && !t.poisoned && t.clones==calls && t.refresh_copies==17*calls &&
             t.completed_submissions==calls && t.captures==U(graph) &&
             t.warm_pairs==2*U(graph) && t.eager_pairs==(graph?0:calls) &&
             t.replays==(graph?calls:0),"TA accounting");
        return {I(projects),I(t.eager_pairs),I(t.replays),I(t.captures),I(t.warm_pairs),
                I(t.refresh_copies),I(t.clones),I(t.host_mm),I(t.host_leaf),I(t.arena),I(t.blas_workspace)};
    }
    void abort(){
        failed=true;
        if(!closed) release();
    }
};
} // namespace a84
