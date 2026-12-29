#pragma once
#include <geometry.hpp>
#include <b109_launch.hpp>
#include <b88_aux.hpp>
// Derived from src21 a92_refine and CAP24. Caller verifies device, images,
// default stream, workload, exclusive ownership and no capture/hooks.
namespace b109 {
using namespace b88::detail;
using b88::T;
using b88::K;
using b88::D;
using b88::I;
using b88::Weights;
using b88::need;
template<class Launch>
struct Refine {
    Launch& launch;
    unsigned count=0;
    unsigned reused_tm=0, reused_ta=0;
    // Default-stream temporaries, private to one complete refinement. Two
    // allocations keep disjoint version counters for data and work views.
    T data{},work{};
    I plane=0;
    unsigned projections=0;
    T range(const T& bank,I offset,D shape,const T& like){
        I elements=1;
        for(I v:shape){need(v>0 && v<=INT64_MAX/elements,"scratch shape");elements*=v;}
        if(!bank.defined())return at::empty(shape,like.options());
        need(offset>=0 && elements<=bank.numel()-offset && bank.device()==like.device() &&
             bank.scalar_type()==bf && like.scalar_type()==bf,"scratch bounds");
        auto view=bank.narrow(0,offset,elements).view(shape);
        need(ptr(view)==ptr(bank)+2*U(offset) && ptr(view)%16==0 && view.is_contiguous(),"scratch alignment");
        return view;
    }
    void issue(const Plan& p,Role role,std::initializer_list<U> pointers){
        static_assert(std::is_same_v<std::invoke_result_t<Launch&,const Invocation&>,void>);
        const auto cmd=p.make(count,role,pointers);
        p.check(cmd,count);
        launch(cmd);
        ++count;
    }
    T tm(const Plan& p,const Group& g,const T& z,bool incoming){
        const I n=p.m,pad=p.pitch;
        dense(z,{n,n,512},g.dev,bf);
        auto weights=[&](K which){
            return at::cat({g.get("linear_a_"+which+".weight",{512,512}),
                            g.get("linear_b_"+which+".weight",{512,512})},0).to(bf);
        };
        auto packed=at::stack({weights("p"),weights("g")},1).reshape({2048,512});
        auto wo=g.get("linear_z.weight",{512,512}).to(bf);
        auto wg=g.get("linear_g.weight",{512,512}).to(bf);
        auto affine=[&](const K& key){return ptr(g.get("layer_norm_"+key,{512}));};
        T xin,x;
        auto normalize=[&](){
            xin=range(x.defined()?work:data,0,{pad*pad,512},z);
            issue(p,Role::in,{ptr(z),affine("in.weight"),affine("in.bias"),ptr(xin)});
        };
        {
            auto ab=range(work,0,{1024,pad,pad},z);
            ab.narrow(1,n,pad-n).zero_();
            ab.narrow(2,n,pad-n).zero_();
            normalize();
            p.visit_project([&](unsigned first,unsigned rows){
                need(p.step(count).size==rows && first+rows<=p.m,"refiner projection rows");
                issue(p,Role::project,{ptr(xin)+U(first)*n*1024,ptr(packed),
                                       ptr(z),ptr(ab)+U(first)*pad*2});
            });
            if(p.replay){
                x=xin.view({512,pad,pad});
                xin.reset();
            }else x=at::empty({512,pad,pad},z.options());
            auto a=ab.narrow(0,0,512),b=ab.narrow(0,512,512);
            if(incoming)at::matmul_out(x,a.transpose(-1,-2),b);
            else at::matmul_out(x,a,b.transpose(-1,-2));
        }
        if(p.replay) normalize();
        auto xo=range(work,plane,{pad*pad,512},xin);
        if(work.defined())need(ptr(x)==ptr(data) && ptr(xin)==ptr(work) &&
            ptr(xo)==ptr(work)+2*U(plane),"refiner TM lifetime");
        issue(p,Role::cols,{ptr(x),affine("out.weight"),affine("out.bias"),ptr(xo)});
        // The column kernel is the last reader of the batched product.
        // Only raw writes below, on the same stream. Never expose this scratch
        // beyond the next residual addition into disjoint storage.
        auto update=x.view({-1}).narrow(0,0,z.numel()).view_as(z);
        need(ptr(x)==ptr(update) && update.is_contiguous() &&
             update.nbytes()<=x.nbytes(),"refiner product reuse");
        ++reused_tm;
        x.reset();
        p.output_bands().visit([&](unsigned first,unsigned rows){
            need(p.step(count).size==rows,"refiner output rows");
            const U offset=U(first)*z.size(-1)*z.element_size();
            issue(p,Role::out,{ptr(xo)+offset,ptr(xin)+offset,ptr(z)+offset,
                               ptr(wo),ptr(wg),ptr(update)+offset});
        });
        return update;
    }
    T row(const Plan& p,const Group& g,const T& x,Role kind){
        const I n=p.m;
        need(x.is_contiguous() && x.scalar_type()==bf && x.device()==g.dev &&
             x.sizes().equals(kind==Role::pt?D{p.step(count).size,512}:D{n,n,512}),"refiner norm geometry");
        auto type=kind==Role::ta?at::kFloat:bf;
        auto w=g.get("weight",{512}).to(type);
        auto b=g.get("bias",{512}).to(type);
        auto y=range(kind==Role::pt?work:data,0,x.sizes().vec(),x);
        issue(p,kind,{ptr(x),ptr(w),ptr(b),ptr(y)});
        return y;
    }
    T warp_attention(const Plan& p,const Group& g,const T& z){
        const I n=p.m;
        dense(z,{n,n,512},g.dev,bf);
        auto mask=at::ones({n,n},z.options().dtype(at::kBool)).view(at::kByte);
        auto part=[&](K k){return g.get("mha.linear_"+k+".weight",{512,512}).view({16,32,512});};
        auto weight=at::stack({part("k"),part("v"),part("q"),part("g")},1).view({2048,512});
        auto y=row(p,g.sub("layer_norm"),z,Role::ta);
        // The lease names residue N, not expanded M. Keep the original GEMM direction.
        auto bias=g.linear(y,"linear",16).permute({2,0,1}).contiguous();
        dense(bias,{16,n,n},g.dev,bf);
        const I pitch=(n+63)/64*64;
        T dest,tiles;
        const auto before=y._version();
        for(I first=0;first<n;first+=p.slab){
            const I r=std::min<I>(p.slab,n-first);
            T packed;
            if(work.defined()){
                packed=range(work,0,{r,n,2048},z);
                auto slice=packed.view({r*n,2048});
                at::mm_out(slice,y.narrow(0,first,r).view({r*n,512}),weight.to(bf).t());
                need(ptr(slice)==ptr(work),"refiner TA packing");
                ++projections;
            }else packed=at::linear(y.narrow(0,first,r),weight);
            dense(packed,{r,n,2048},g.dev,bf);
            need(packed.nbytes()==size_t(r*n)*4096,"expanded KVQG size");
            auto core=range(work,r*n*2048,{r,n,512},z);
            auto valid=mask.narrow(0,first,r);
            need(valid.is_contiguous() && ptr(valid)==ptr(mask)+first*n,"implicit ones slice");
            if(!first){
                tiles=at::empty({16,pitch,pitch},z.options());
                issue(p,Role::pack,{ptr(bias),ptr(tiles)});
            }
            issue(p,Role::core,{ptr(packed),ptr(tiles),ptr(core)});
            packed.reset();
            T update;
            if(work.defined()){
                update=range(work,0,{r,n,512},z);
                auto slice=update.view({r*n,512});
                at::mm_out(slice,core.view({r*n,512}),g.get("mha.linear_o.weight",{512,512}).to(bf).t());
                need(ptr(slice)==ptr(work),"refiner TA output");
            }else update=g.linear(core,"mha.linear_o",512);
            if(p.slab==p.m)return z+update;
            if(!first)dest=y;
            // Bias has consumed the entire norm. The packed GEMM has
            // consumed exactly this prefix. The next slab reads disjoint rows.
            auto dst=dest.narrow(0,first,r);
            need(ptr(dest)==ptr(y) && ptr(z)!=ptr(y) &&
                 update.scalar_type()==bf && update.sizes()==dst.sizes(),
                 "refiner row retirement");
            at::add_out(dst,z.narrow(0,first,r),update);
            ++reused_ta;
        }
        need(dest._version()==before+(n+p.slab-1)/p.slab,"refiner slab residual writes");
        return dest;
    }
    T attention(const Plan& p,const Group& g,const T& z){
        if(p.warp)return warp_attention(p,g,z);
        const I n=p.m;
        dense(z,{n,n,512},g.dev,bf);
        auto mask=at::ones({n,n},z.options().dtype(at::kBool)).view(at::kByte);
        auto y=row(p,g.sub("layer_norm"),z,Role::ta);
        auto bias=g.linear(y,"linear",16);
        dense(bias,{n,n,16},g.dev,bf);
        auto w=[&](K k){return g.get("mha.linear_"+k+".weight",{512,512});};
        auto weight=at::cat({w("q"),w("k"),w("v"),w("g")},0);
        T dest;
        if(p.slab!=p.m){
            const I stride=tile_geometry::Square(p.m,128,64).head_stride();
            if(stride==n*n) {
                bias=bias.permute({2,0,1}).contiguous();
                dense(bias,{16,n,n},g.dev,bf);
            }else{
                auto storage=at::empty({16,stride},bias.options());
                auto heads=storage.narrow(1,0,n*n).view({16,n,n});
                heads.copy_(bias.permute({2,0,1}));
                need(heads.stride(0)==stride && heads.stride(1)==n &&
                     heads.stride(2)==1 && heads.storage_offset()==0,"refiner physical bias");
                bias=heads;
            }
            dest=y;
        }
        for(I first=0;first<n;first+=p.slab){
            const I r=std::min<I>(p.slab,n-first);
            auto packed=at::linear(y.narrow(0,first,r),weight);
            dense(packed,{r,n,2048},g.dev,bf);
            auto core=at::empty({r,n,512},z.options());
            issue(p,Role::core,{ptr(packed),ptr(bias),ptr(mask.narrow(0,first,r)),ptr(core)});
            auto gated=at::empty_like(core);
            issue(p,Role::gate,{ptr(core),ptr(packed),ptr(gated)});
            core.reset();
            packed.reset();
            auto update=g.linear(gated,"mha.linear_o",512);
            if(p.slab==p.m)return z+update;
            // Bias has consumed the entire norm. The packed GEMM has
            // consumed exactly this prefix. The next slab reads disjoint rows.
            auto dst=dest.narrow(0,first,r);
            need(ptr(dest)==ptr(y) && ptr(z)!=ptr(y) &&
                 update.scalar_type()==bf && update.sizes()==dst.sizes(),
                 "refiner row retirement");
            at::add_out(dst,z.narrow(0,first,r),update);
            ++reused_ta;
        }
        need(dest._version()==(n+p.slab-1)/p.slab,"refiner slab residual writes");
        return dest;
    }
    T transition(const Plan& p,const Group& g,const T& z){
        const I n=p.m;
        dense(z,{n,n,512},g.dev,bf);
        auto w=[&](K k){return g.get("linear_no_bias_"+k+".weight",{1024,512}).to(bf);};
        auto packed=at::stack({w("a"),w("b")},1).view({2048,512});
        auto wo=g.get("linear_no_bias.weight",{512,1024}).to(bf);
        auto flat=z.view({n*n,512});
        auto dst=range(data,0,{n*n,512},flat);
        const auto before=dst._version();
        for(I first=0;first<n*n;first+=flat_limit){
            const I r=std::min<I>(flat_limit,n*n-first);
            auto x=row(p,g.sub("layernorm1"),flat.narrow(0,first,r),Role::pt);
            auto h=range(work,r*512,{r,1024},z);
            issue(p,Role::swi,{ptr(x),ptr(packed),ptr(h)});
            x.reset();
            auto slice=dst.narrow(0,first,r);
            at::matmul_out(slice,h,wo.t());
        }
        need(dst._version()==before+(n*n+flat_limit-1)/flat_limit,"refiner PT write count");
        return dst.view_as(z);
    }
    T single(const Plan& p,const Group& g,const T& s,const T& z,const T& extra){
        const I n=p.m;
        auto a=g.sub("attention");
        auto u=g.ln(s,"layernorm_a");
        auto b=g.linear(row(p,g.sub("layernorm_z"),z,Role::apb),"linear_nobias_z",8).permute({2,0,1});
        auto heads=[n](T t){return t.view({n,8,64}).transpose(0,1);};
        auto q=heads(a.linear(u,"linear_q",512,true))/std::sqrt(64.);
        auto k=heads(a.linear(u,"linear_k",512));
        auto v=heads(a.linear(u,"linear_v",512));
        auto out=at::scaled_dot_product_attention(q.to(at::kFloat),k.to(at::kFloat),v.to(at::kFloat),
                 (b+extra.unsqueeze(0)).to(at::kFloat),0.,false,1.,false).to(bf);
        auto gate=at::sigmoid(a.linear(u,"linear_g",512)).view({n,8,64});
        return a.linear((out.transpose(0,1)*gate).flatten(1),"linear_o",512);
    }
    template<class Watch>
    std::pair<T,T> run(const Weights& w,T s,T z,const T& extra,Watch watch){
        need(z.defined() && z.is_cuda() && z.get_device()==0 && z.dim()==3 &&
             (ode_request::bridge_refiner(z.size(0)) || ode_request::expanded_plane(z.size(0))),"refiner device/geometry");
        const I n=z.size(0);
        const Plan p{unsigned(n)};
        auto d=z.device();
        need(!count && w.size()==228 && !at::GradMode::is_enabled() &&
             !c10::InferenceMode::is_enabled() && at::autocast::is_autocast_enabled(d.type()) &&
             at::autocast::get_autocast_dtype(d.type())==bf,"refiner contract");
        dense(s,{n,512},d,bf);
        dense(z,{n,n,512},d,bf);
        dense(extra,{n,n},d,bf);
        const I rows=I(p.pitch)*p.pitch;
        const bool fit=p.replay && p.warp && p.slab<p.m && I(p.slab)*5*n<=2*rows &&
            3*I(flat_limit)<=2*rows;
        const bool active=fit && z.use_count()==1 && z.storage().unique() && !z.is_view() &&
            z.storage().nbytes()==z.nbytes() && !z.is_alias_of(s) && !z.is_alias_of(extra);
        const auto entry=z._version();
        if(active){
            plane=rows*512;
            work=at::empty({plane*2},z.options());
            data=at::empty({plane},z.options());
            need(!data.is_alias_of(work) && !data.is_alias_of(z) && !work.is_alias_of(z),"scratch overlap");
        }
        auto residual=[&](T update){
            if(active){need(update.is_alias_of(data),"update bank");z.add_(update);}
            else z=z+update;
        };
        for(int i=0;i<4;++i){
            Group g{w,"structural_token_refiner.blocks."+std::to_string(i)+".",d};
            residual(tm(p,g.sub("tri_mul_out"),z,false));
            watch(i,"out",z);
            residual(tm(p,g.sub("tri_mul_in"),z,true));
            watch(i,"in",z);
            for(auto key:{"tri_att_start","tri_att_end"}){
                auto transposed=attention(p,g.sub(key),z).transpose(0,1);
                if(active){need(transposed.is_alias_of(data),"attention bank");z.copy_(transposed);}
                else z=transposed.contiguous();
                watch(i,key,z);
            }
            residual(transition(p,g.sub("pair_transition"),z));
            watch(i,"pair",z);
            auto apb=single(p,g.sub("attention_pair_bias"),s,z,extra);
            watch(i,"attention",apb);
            s=s+apb;
            watch(i,"intermediate",s);
            auto f=g.sub("single_transition");
            auto u=f.ln(s,"layernorm1");
            auto lhs=f.linear(u,"linear_no_bias_a",2048);
            at::silu_(lhs);
            auto rhs=f.linear(u,"linear_no_bias_b",2048);
            rhs.mul_(lhs);
            auto ff=at::empty_like(s);
            ff.copy_(f.linear(rhs,"linear_no_bias",512));
            watch(i,"transition",ff);
            s=s+ff;
            watch(i,"single",s);
        }
        need(count==p.count() && reused_tm==8 &&
             reused_ta==(p.slab==p.m?0u:8u*((p.m+p.slab-1)/p.slab)),"refiner incomplete");
        std::fprintf(stderr,"REUSE300 %u %u %u %u\n",p.m,p.slab,reused_tm,reused_ta);
        if(active)need(z._version()==entry+20 && z.use_count()==1 && z.storage().unique() &&
            projections==reused_ta && !s.is_alias_of(work) && !s.is_alias_of(data),"refiner ownership");
        std::fprintf(stderr,"BANK330 %u %u %u %u %lld %u\n",p.m,unsigned(fit),unsigned(active),
                     projections,(long long)plane*6,active?unsigned(z._version()-entry):0u);
        data.reset();
        work.reset();
        return {std::move(s),std::move(z)};
    }
};
}
