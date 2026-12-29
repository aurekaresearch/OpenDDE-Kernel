#ifdef COMPACT22
#include "geometry.hpp"
#endif
#include "b48.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
namespace b48 {
using namespace std;
using Names=vector<string>;
static void check(bool b,const string& s) {if(!b)throw invalid_argument("B48: "+s);}
static U mul(U a,U b){
    check(!a||b<=numeric_limits<U>::max()/a,"overflow product");return a*b;
}
static U plus64(U a,U b){
    check(b<=numeric_limits<U>::max()-a,"overflow sum");return a+b;
}
static U ceildiv(U a,U b){return a/b+(a%b!=0);}
static U width(const string& t){
    if(t=="bool")return 1;
    if(t=="bf16")return 2;
    check(t=="f32","dtype");return 4;
}
static Dims dense(Dims d){
    U st=1;
    for(size_t j=d.size();j-->0;){
        check(d[j],"empty dimension");
        U size=d[j];d[j]=st;st=mul(st,size);
    }
    return d;
}
U end_bytes(const View& v,const Buffer& b){
    check(v.base==b.id && !v.shape.empty() && v.shape.size()==v.stride.size(),"view");
    U end=plus64(v.offset,1);
    vector<pair<U,U>> axes;
    for(size_t i=0;i<v.shape.size();i++){
        check(v.shape[i]&&v.stride[i],"dimension");
        axes.emplace_back(v.stride[i],v.shape[i]);
        end=plus64(end,mul(v.stride[i],v.shape[i]-1));
    }
    sort(axes.begin(),axes.end());
    U covered=1;
    for(auto [step,size]:axes)if(size>1){
        check(step>=covered,"overlapping axis");covered=plus64(covered,mul(step,size-1));
    }
    U bytes=mul(end,width(b.type));
    check(bytes<=b.bytes,"out of storage: "+v.id);
    return bytes;
}

struct Builder {
    Plan p;
    U n,m,px,t;
    map<string,size_t> bi,vi;
    explicit Builder(U size,U layer,const Route& r):p{},n(size){
        check(n>0 && n<=2147483647u/512/n && layer<48,"domain");
        m=n*n;px=16*ceildiv(n,16);t=ceildiv(n,64);
#ifdef COMPACT22
        const bool compact=ode_request::compact_span(n);
        if(compact)px=ode_request::compact_pitch(n);
#else
        constexpr bool compact=false;
#endif
        if(r.graph || (!compact && m*4096<=(64ull<<20)))throw invalid_argument("B48: tiny/graph not represented");
        check(r.sm80_p1_frozen_bf16 && r.trunk && r.direct61 && r.fpf_fast && r.grouped_pt &&
              r.reverse_bias && r.implicit_all && r.full_rows && !r.capture && !r.observed &&
              !r.fp8 && !r.recompute_tm && r.pt_rows==524288,"unqualified route");
        check((compact || n%2==0 || n>128) && m<=2147483647u/512 && 4*n<=65535,"direct row layout");
        U last=ceildiv(m,2048)*2048-1;
        check((max(last,(n-1)*n+last/n)+1)*512<=(1ull<<31) &&
              16*t*t*4096<(1ull<<31),"project offset");
        U g=ceildiv(n*px,128),old=n*ceildiv(n,128);
        // The fused projection owns the entire padded plane. BK64 can
        // benefit even when the reduction in CTA count is less than 4%.
        // Keep the previous path for identical unpadded grids.
        // The compact sub-half-page path uses _k_proj14 with real NKT=1.
        // A 128-lane span cannot decode multiple row crossings.
        bool span=(!compact || n>=32) && g<=65535 && g<=old && 2*g>=px*px/128 && px*px%128==0 &&
                  (compact || !(g==old&&px==n));
        check(old<=65535,"TM grid");
        // Restrict to the verified row-LN path, including the last PT slice.
        check(compact || (n>128 && n<256) || (m>=65536 && (m%r.pt_rows==0 || m%r.pt_rows>1)),"PT short LN fallback");
        p.n=n;p.layer=layer;p.pitch=px;p.nt=t;p.span=span;
        p.eps=1e-5;p.scale64=(1.0/sqrt(32.0))*1.4426950408889634;
    }
    string view(string id,string base,Dims d,Dims st={},U off=0){
        check(vi.emplace(id,p.views.size()).second,"duplicate view");
        if(st.empty())st=dense(d);
        p.views.push_back({id,base,d,st,off});
        end_bytes(p.views.back(),p.buffers.at(bi.at(base)));
        return id;
    }
    string buf(string id,Dims d,string source="temp",string type="bf16"){
        check(bi.emplace(id,p.buffers.size()).second && !d.empty(),"duplicate storage");
        auto st=dense(d);
        p.buffers.push_back({id,type,d,mul(width(type),mul(st[0],d[0])),source});
        return view(id,id,d,st);
    }
    string weight(string role,Dims d,string ty="bf16",bool packed=false){
        return buf("w."+role,d,(packed?"packed/":"raw/")+role,ty);
    }
    void op(string label,string member,string math,Dims grid,Names reads,Names writes){
        int i=int(p.ops.size());
        set<string> inputs;
        for(bool write:{false,true})for(auto& name:write?writes:reads){
            auto& b=p.buffers.at(bi.at(p.views.at(vi.at(name)).base));
            if(write)check((b.source=="temp"||b.source=="output")&&!inputs.count(b.id),"alias");
            else {
                check(b.first>=0 || (b.source!="temp"&&b.source!="output"),"uninitialized");
                inputs.insert(b.id);
            }
            if(b.first<0)b.first=i;
            b.last=i;
        }
        p.ops.push_back({label,member,math,grid,reads,writes});
    }

    string tm(string z,bool incoming){
        const string d=incoming?"in":"out",a="tm."+d+".",w="tri_mul_"+d+".";
        auto xin=buf(a+"xin",{px*px,512}),xo=buf(a+"xo",{px*px,512});
        auto norm=view(a+"normalized",xin,{m,512}),post=view(a+"post",xo,{m,512});
        auto ab=buf(a+"ab",{1024,px,px});
        auto x=buf(a+"x",{512,px,px});
        auto out=buf(a+"res",{n,n,512});
        auto pg=weight(a+"pg",{2048,512},"bf16",true);
        auto affine=[&](string h){return weight(w+"layer_norm_"+h,{512},"f32");};
        if(!p.span && px>n){
            auto r=view(a+"padRows",ab,{1024,px-n,px},{px*px,px,1},n*px);
            auto c=view(a+"padCols",ab,{1024,px,px-n},{px*px,px,1},n);
            op(a+"zeroRows","zero","plus_zero",{},{},{r});
            op(a+"zeroCols","zero","plus_zero",{},{},{c});
        }
        op(a+"ln","_k_ln_rows","fp32_stats_affine_bf16",{ceildiv(m,64),1,1},
           {z,affine("in.weight"),affine("in.bias")},{norm});
        auto write=p.span?ab:view(a+"validAB",ab,{1024,n,n},{px*px,px,1});
        op(a+"pg",p.span?"_k_span14":"_k_proj14",
           p.span?"BK64.fp32_dot_sigmoid_p_bf16_zero_pad":"BK32.fp32_dot_sigmoid_p_bf16",
           {16,p.span?ceildiv(n*px,128):n*ceildiv(n,128),1},{norm,pg},{write});
        Dims row{px*px,px,1},tr{px*px,1,px};
        auto left=view(a+"left",ab,{512,px,px},incoming?tr:row);
        auto right=view(a+"right",ab,{512,px,px},incoming?row:tr,512*px*px);
        op(a+"bmm","torch.bmm_out",incoming?"At_B.bf16":"A_Bt.bf16",{}, {left,right},{x});
        auto active=view(a+"validX",x,{512,n,n},{px*px,px,1});
        op(a+"postLN","_k_ln_cols_T","fp32_stats_affine_bf16",{n*t,1,1},
           {active,affine("out.weight"),affine("out.bias")},{post});
        op(a+"residual","_k_out9","fp32_sigmoid_gate_xin_mul_proj_xo_bf16_add_rn_f32_bf16",
           {4,ceildiv(m,64),1},{post,norm,z,weight(w+"linear_z.weight",{512,512}),
           weight(w+"linear_g.weight",{512,512})},{out});
        return out;
    }
    string ta(string z,bool ending){
        const string d=ending?"end":"start",a="ta."+d+".",w="tri_att_"+d+".";
        Dims tr{512,n*512,1};
        auto input=ending?view(a+"transposed",z,{n,n,512},tr):z;
        auto mask=buf(a+"ones",{n,n},"temp","bool");
        op(a+"mask","fill_true","implicit_all.valid_u8_alias",{},{},{mask});
        auto norm=buf(a+"normalized",{n,n,512});
        op(a+"ln","_row_ln_kernel","fp32_stats_affine_bf16",{ceildiv(m,8),1,1},
           {input,weight(w+"layer_norm.weight",{512},"f32"),weight(w+"layer_norm.bias",{512},"f32")},{norm});
        auto bias=buf(a+"bias",{16,n,n});
        auto nt=view(a+"normT",norm,{512,m},{1,512});
        // Registration appends views. Function arguments have unspecified
        // evaluation order across compilers, so sequence all registrations.
        auto bw=weight(w+"linear.weight",{16,512});
        auto flat_bias=view(a+"bias2d",bias,{16,m});
        op(a+"reverseBias","torch.mm","W16_Xt.bf16",{}, {bw,nt},{flat_bias});
        auto mat=buf(a+"kvqg",{n,n,2048});
        auto kv=weight(a+"kvqg",{2048,512},"bf16",true);
        auto flat_norm=view(a+"norm2d",norm,{m,512});
        auto flat_mat=view(a+"mat2d",mat,{m,2048});
        op(a+"heads","F.linear","kvqg_per_head.bf16",{}, {flat_norm,kv},{flat_mat});
        auto tile=buf(a+"tile",{16,t*64,t*64});
        auto packed=view(a+"tileOrder",tile,{16,t,t,4096});
        // Boolean mask is a uint8 alias checked before packwarp; no direct61 mask pointer.
        op(a+"check","selector","implicit_ones.contiguous_u8",{},{mask},{});
        op(a+"biasTile","packwarp","bf16.pad_minus_inf",{t,t,16},{bias},{packed});
        auto lane=[&](string h,U off){return view(a+h,mat,{n,16,n,32},{n*2048,128,2048,1},off);};
        auto gate=view(a+"G",mat,{n,n,16,32},{n*2048,2048,128,1},96);
        auto h=buf(a+"gated",{n,n,512});
        auto q=lane("Q",64);
        auto k=lane("K",0);
        auto v=lane("V",32);
        auto heads=view(a+"H",h,{n,16,n,32},{n*512,32,512,1});
        op(a+"attention","direct61","fp32_qk_softmax_Pbf16_PVfp32_divbf16_sigmoidbf16_mulbf16",
           {t,n*4,4},{q,k,v,gate,packed},{heads});
        auto out=buf(a+"res",{n,n,512});
        auto dest=ending?view(a+"writeT",out,{n,n,512},tr):out;
        op(a+"residual","proj",ending?"TRANS.fp32_dot_bf16_add_rn_f32_bf16":"fp32_dot_bf16_add_rn_f32_bf16",
           {64,ceildiv(m,2048),1},{h,weight(w+"mha.linear_o.weight",{512,512}),input},{dest});
        return out; // ending result.transpose(0,1) restores the contiguous base
    }

    void finish(string z,string s){
        auto update=buf("pt.update",{n,n,512});
        auto weightA=weight("pair_transition.layernorm1.weight",{512});
        auto weightB=weight("pair_transition.layernorm1.bias",{512});
        auto ab=weight("pt.ab",{4096,512},"bf16",true);
        auto wo=weight("pair_transition.linear_no_bias.weight",{512,2048});
        auto woT=view("pt.woT",wo,{2048,512},{1,2048});
        for(U start=0;start<m;start+=524288){
            const U r=min<U>(m-start,524288);
            const string a="pt."+to_string(start/524288)+".";
            auto input=view(a+"input",z,{r,512},{},start*512);
            auto dst=view(a+"dst",update,{r,512},{},start*512);
            auto norm=buf(a+"normalized",{r,512}),hidden=buf(a+"hidden",{r,2048});
            op(a+"ln","_row_ln_kernel","fp32_stats_bf16affine_bf16",{ceildiv(r,8),1,1},
               {input,weightA,weightB},{norm});
            op(a+"swi","_swi_t9","fp32_dot_ab_bf16_silufp32_bf16_mul_bf16",
               {128,ceildiv(r,512),1},{norm,ab},{hidden});
            op(a+"output","torch.mm_out","full_K2048.bf16",{},{hidden,woT},{dst});
        }
        auto zout=buf("z.out",{n,n,512},"output");
        op("pt.add","torch.add","z_plus_update.bf16",{},{z,update},{zout});
        // Opaque, required host callbacks. No claim of APB or single kernel support.
        auto external=[&](string role,string name,Names reads,string result){
            auto w=[&](string suffix,Dims dims){
                reads.push_back(weight(role+"."+suffix,dims,"f32"));
            };
            if(role=="attention_pair_bias"){
                for(auto h:{"a","z"})for(auto x:{"weight","bias"})
                    w(string("layernorm_")+h+"."+x,{512});
                w("linear_nobias_z.weight",{16,512});
                for(char h:string("qkvog"))w(string("attention.linear_")+h+".weight",{512,512});
                w("attention.linear_q.bias",{512});
            }else{
                w("layernorm1.weight",{512});w("layernorm1.bias",{512});
                w("linear_no_bias_a.weight",{2048,512});w("linear_no_bias_b.weight",{2048,512});
                w("linear_no_bias.weight",{512,2048});
            }
            op(name,"required."+role,"stock_amp_then_original_residual",{},{reads},{result});
        };
        auto mid=buf("s.apb",{n,512});
        auto sout=buf("s.out",{n,512},"output");
        external("attention_pair_bias","single.apb",{s,zout},mid);
        external("single_transition","single.ff",{mid},sout);
        op("handoff","export","no_copy",{},{sout,zout},{});
        for(auto& b:p.buffers)check(b.first>=0 && b.last>=b.first,"unused "+b.id);
    }
};
Plan make(U n,U layer,const Route& r) {
    Builder b(n,layer,r);
    string s=b.buf("s.in",{n,512},"input");
    string z=b.buf("z.in",{n,n,512},"input");
    z=b.tm(z,false);
    z=b.tm(z,true);
    z=b.ta(z,false);
    z=b.ta(z,true);
    b.finish(z,s);
    return std::move(b.p);
}
void validate(const Plan& p,const Route& r) {
    check(p==make(p.n,p.layer,r),"noncanonical plan");
}
void connect(const Plan& x,const Plan& y,const Route& r) {
    validate(x,r);validate(y,r);
    check(y.layer==x.layer+1 && x.n==y.n,"layer boundary");
}
vector<Binding> bind_weights(const Plan& p,const Route& r,const b47::Layer& l){
    validate(p,r);
    check(l.index==p.layer && l.layout==b47::Layout::ordinary37,"layer or pack mismatch");
    map<string,b47::Weight> sources;
    auto add=[&](const auto& list,string stem){
        for(auto& w:list)check(sources.emplace(stem+w.role,w).second,"duplicate role");
    };
    add(l.packed,"packed/");add(l.retained,"raw/");
    check(l.packed.size()==5 && l.retained.size()==39,"weight count");
    vector<Binding> out;
    for(auto& b:p.buffers){
        if(!b.source.starts_with("packed/")&&!b.source.starts_with("raw/"))continue;
        auto it=sources.find(b.source);
        check(it!=sources.end(),"unbound weight");
        auto& w=it->second;
        check(w.data && uintptr_t(w.data.get())%64==0 && Dims(w.shape.begin(),w.shape.end())==b.shape &&
              mul(w.size,b.type=="f32"?2:1)==b.bytes,"weight ABI");
        out.push_back({b.id,w,b.type=="f32"});
        sources.erase(it);
    }
    check(sources.empty(),"unused role");
    return out;
}
vector<U> addresses(const Plan& p,const Route& r,const vector<Region>& storage){
    validate(p,r);
    check(storage.size()==p.buffers.size(),"region count");
    map<string,Region> by;
    for(const auto& a:storage){
        check(a.address && !(a.address%16) && by.emplace(a.base,a).second,"invalid base");
        plus64(a.address,a.capacity);
    }
    map<string,const Buffer*> bs;
    for(const auto& b:p.buffers){
        check(by.contains(b.id) && by.at(b.id).capacity>=b.bytes,"missing or short "+b.id);
        U lo=by.at(b.id).address;
        for(auto& [name,c]:bs){
            U other=by.at(name).address;
            if(lo>=plus64(other,c->bytes)||other>=plus64(lo,b.bytes))continue;
            check(b.source=="temp" && c->source=="temp" &&
                  (b.last<c->first || c->last<b.first),"live/address alias "+name+"/"+b.id);
        }
        bs.emplace(b.id,&b);
    }
    vector<U> result;
    for(auto& v:p.views){
        const auto& b=*bs.at(v.base);
        auto& a=by.at(v.base);
        check(end_bytes(v,b)<=a.capacity,"short view");
        result.push_back(plus64(a.address,mul(v.offset,width(b.type))));
    }
    return result;
}
} // namespace b48
