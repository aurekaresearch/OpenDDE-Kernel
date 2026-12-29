// CPU-only. Compile generated Program and real projection, attention, GEMM,
// Context and transport code. Stub only the driver and NCCL function addresses.
#include "pair_program.hpp"
#include "f116.hpp"
#include "plane_tiles.hpp"
#include <algorithm>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <map>
#include <sys/mman.h>
#include "large.hpp"
#include "medium.hpp"
using namespace std;
using U=b48::U;
using U117=unsigned long long;
using ta50::Step;
using cudaStream_t=void*;
using CUstream=void*;
using CUevent=void*;
using CUresult=int;
enum {CUDA_SUCCESS=0, CU_EVENT_DISABLE_TIMING=2, CU_STREAM_NON_BLOCKING=1};
static void ensure(bool ok,const char* msg){if(!ok)throw runtime_error(msg);}
static unsigned negative=0,sites_checked=0,dual[3]{},empty_ranks=0;
template<class F> void reject(F f){
    try{f();}catch(const exception&){++negative;return;}
    throw runtime_error("missed fault");
}
namespace hw {
struct Call {
    string op;
    U a=0,b=0,c=0,d=0,e=0,x=0,y=0,z=0,rows=0,pitch=0;
    bool operator==(const Call&)const=default;
};
vector<Call> log;
int link, events[2],created=0;
bool fail_wait=false;
void* const side=&link;
U stream(void* p){ensure(!p||p==side,"stream");return p!=nullptr;}
U event(void* p){ensure(p==events||p==events+1,"event");return p==events+1;}
}
int cuStreamCreate(void** p,unsigned flags){
    ensure(flags==CU_STREAM_NON_BLOCKING,"link flags");*p=hw::side;hw::created=0;return 0;
}
int cuEventCreate(void** p,unsigned flags){
    ensure(hw::created<2&&flags==CU_EVENT_DISABLE_TIMING,"event flags");
    *p=&hw::events[hw::created++];return 0;
}
int cuStreamDestroy(void*){return 0;}
int cuEventDestroy(void*){return 0;}
int cuEventRecord(void* e,void* s){hw::log.push_back({"record",hw::event(e),hw::stream(s)});return 0;}
int cuStreamWaitEvent(void* s,void* e,unsigned flags){
    hw::log.push_back({"wait",hw::event(e),hw::stream(s),flags});
    return hw::fail_wait && !s ? 1 : 0;
}
// Name lookup is confined to the test TU. No shared library is opened.
namespace ode_cp {
static int mock;
static void* resolve(const char*);
static void* dlopen(const char*,int){return &mock;}
static int dlclose(void*){return 0;}
static void* dlsym(void*,const char* name){return resolve(name);}
}
#include "context.hpp"
namespace ode_cp {
using H=Collectives::Handle;
int init(H* h,int,Collectives::Token,int){*h=reinterpret_cast<H>(&mock);return 0;}
int destroy(H){return 0;}
int begin(){hw::log.push_back({"begin"});return 0;}
int end(){hw::log.push_back({"end"});return 0;}
const char* reason(int){return "test";}
int all(const void* a,void* b,size_t bytes,int type,H,void* s){
    hw::log.push_back({"gather",U(a),U(b),bytes,U(type),hw::stream(s)});return 0;
}
int bcast(const void* a,void* b,size_t bytes,int type,int root,H,void* s){
    ensure(a==b,"not in-place");hw::log.push_back({"broadcast",U(b),U(root),bytes,U(type),hw::stream(s)});return 0;
}
static void* resolve(const char* key){
    const map<string,void*> syms={{"ncclCommInitRank",(void*)init},{"ncclCommDestroy",(void*)destroy},
        {"ncclCommAbort",(void*)destroy},{"ncclGroupStart",(void*)begin},{"ncclGroupEnd",(void*)end},
        {"ncclGetErrorString",(void*)reason},{"ncclAllGather",(void*)all},{"ncclBroadcast",(void*)bcast}};
    return syms.at(key);
}
}
using Axis=ode_cp::Context::Axis;
namespace recycle36 {
bool options(){return false;}
bool adapt(){return false;}
bool compress(){return false;}
constexpr unsigned mask[48][2]{};
struct { unsigned protect[2]{}; } state;
unsigned heads(unsigned,unsigned,unsigned,unsigned,unsigned=0){throw runtime_error("compression");}
unsigned rounds(){return 10;}
}
namespace ta50 {class Driver {
public:static void lower(pair56::Program& p,unsigned n,unsigned w){p.localize(n,w);}
};}
struct Trial {
    // CP never activates the single-rank mixed output path.
    static constexpr bool mixed_round() { return false; }
    unsigned mixed_attention=0;
    uint64_t borrowed_input=0;
    ode_cp::Context cp;
    pair56::Program* program;
    map<unsigned,unsigned> functions{{230,230},{231,231},{240,240},{241,241},{242,242},{243,243}};
    unsigned length23,mode117=5,blocks23=0,counts117[5]{},checks117=0,qw117=0,qx117=0;
    unsigned full_recycles220=0,alloc120=0,free120=0,loads120[2]{},epoch120[48][4]{};
    bool guarded_tail207=true;
    U117 keys117[48][5]{},cache117=1ull<<46,temp117=1ull<<47,stride117=516*12288;
    U117 cacheBytes117=256+48*stride117,tempBytes117;
    vector<b50b::Gemm> gemms;
    Trial(unsigned w,unsigned rank,pair56::Program& p,unsigned n):program(&p),length23(n),
        tempBytes117((516ull*n*n+255)&~255ull){
        if(w==1){ensure(!cp.active()&&cp.size()==1&&!rank,"single rank");return;}
        setenv("ODE_CP_SESSION",string(256,'0').c_str(),1);
        setenv("ODE_CP_WORLD",to_string(w).c_str(),1);
        setenv("ODE_CP_RANK",to_string(rank).c_str(),1);
        cp.open();ensure(cp.active()&&cp.size()==w&&cp.rank()==rank,"init");
    }
    void cu(int rc){ensure(!rc,"driver");}
    int cuMemsetD32Async(U,U,U,nullptr_t){return 0;}
    int cuMemcpyDtoH(void*,U,U){return 0;}
    int cuLaunchKernel(unsigned id,unsigned x,unsigned y,unsigned z,unsigned bx,unsigned by,unsigned bz,
                       unsigned sm,nullptr_t,void** argv,nullptr_t){
        ensure(x&&y&&bx==128&&by==1&&bz==1&&sm==(id>240?65536u:0u),"block");
        auto u=[&](int i){U v;memcpy(&v,argv[i],8);return v;};
        auto t=[&](int i){unsigned v;memcpy(&v,argv[i],4);return U(v);};
        if(id==230)hw::log.push_back({"pack",u(0),u(1),0,0,0,x,y,z,t(2),t(3)});
        else if(id==231)hw::log.push_back({"core",u(0),u(1),u(2),u(5),0,x,y,z,t(3),t(4)});
        else if(id==240)hw::log.push_back({"quant",u(0),u(1),u(2),u(3),0,x,y,z,t(4)});
        else hw::log.push_back({to_string(id),u(0),u(1),u(2),u(3),u(4),x,y,z,t(5),id==241?t(6):0});
        return 0;
    }
    void submit_full(const b50b::Gemm& g){
        hw::log.push_back({"gemm",g.a,g.b,g.c});gemms.push_back(g);
    }
    void submit(b50b::Zero2D){throw runtime_error("compression");}
#include "gemm.inc"
#include "emit.inc"
    void attention(const f116::Pair* args,unsigned dir23){
        unsigned layer=0,seed207=0,recycle207=0,short375=0,heads375=0,final375=0;
#include "dispatch.inc"
        ensure(!short375&&!heads375&&!final375,"full heads");
    }
};

// Derive a rank's global interval by counting all preceding owners. Do not
// use partition(), bands(), rows() or production launch offsets as the oracle.
static U owned(U n,U w,U r){return n/w+U(r<n%w);}
static U offset(U n,U w,U r){
    U first=0;for(U j=0;j<r;++j)first+=owned(n,w,j);return first;
}
static void verify_site(Trial& t,const jointsites::Site& site,unsigned index,
                        const f116::Pair* pairs,b50b::Gemm g,bool projected=true){
    auto& cp=t.cp;
    const U n=t.length23,w=cp.size(),r=cp.rank(),pitch=(n+15)/16*16;
    const auto& c=site.call;
    const unsigned j=min(index,4u);
    const bool tm=j<2,ta=j==2||j==3;
    const U axis=ta?0:tm?1:2;
    const U width=tm?512:ta?n:c.rows, stride=tm?2*pitch*pitch:ta?n*1024:1024;
    const U rows=tm?n*n:c.rows, group=ta?1:512;
    // TM: CP2 can overlap 128 + 128. CP4/CP8 own a single 128/64 shard.
    const U half=(width*stride>=67108864)?(tm?(w==2?256:0):width/2/w/group*group*w):0;
    const U elems=ta?n:1, rounded=tm?2*stride:elems*4096;
    const U h=c.ptr[2],sidebytes=512/w*stride;
    ensure(width*stride==site.bytes && (projected?owned(width,w,0):width)*rounded==site.y,"site span");
    const auto splits=cp.splits_[axis],resume=cp.resumed_[axis];
    hw::log.clear();t.gemms.clear();
    vector<hw::Call> want;vector<b50b::Gemm> expect;
    const U q=t.temp117,s=q+rows*512,base=t.cache117,cols=(j==4?4096:2048);
    const U weight=base+256+j*2048ull*516,scale=weight+cols*512;
    if(projected){
        if(!t.keys117[0][j])want.push_back({"quant",c.ptr[1],weight,scale,base,0,cols/4,1,1,cols});
        const U step=tm?rows:524288;
        for(U i=0;i<rows;i+=step){
            U m=min(rows-i,step);
            want.push_back({"quant",c.ptr[0]+i*1024,q+i*512,s+i*4,base,0,(m+3)/4,1,1,m});
        }
        t.emit117(0,index,site);
        ensure(cp.pending()==bool(half),"mismatch=deferred producer");
    }
    if(ta)t.attention(pairs,j-2);
    else t.submit(g);
    ensure(!cp.pending()&&cp.splits_[axis]==splits+bool(half)&&
           cp.resumed_[axis]==resume+bool(half&&projected),"split/resume mismatch");
    if(half)++dual[axis];
    U packed=0;
    for(unsigned k=0;k<(half?2u:1u);++k){
        const U begin=k?half:0,len=k?width-half:half?half:width;
        const U num=owned(len,w,r),start=begin+offset(len,w,r),dst=site.out+start*stride;
        const U last=packed+num;
        ensure(last<=owned(width,w,0)&&start+num<=begin+len,"ownership");
        if(!num)++empty_ranks;
        if(tm){
            ensure(num==(half?128:512/w)&&start%num==0&&last*stride<=sidebytes,"channel interval");
            for(U side:{0u,1u}){
                U chan=side*512+start;
                want.push_back({"241",q,weight+chan*1024,s,scale+chan*8,h+side*sidebytes+packed*stride,
                                num/16,(pitch*pitch+511)/512,1,n,pitch});
            }
        }else if(num&&projected){
            U a=start*elems,m=num*elems;
            ensure((a+m)<=rows&&last*elems*4096<=site.y,"activation extent");
            want.push_back({ta?"242":"243",q+a*512,weight,s+a*4,scale,h+packed*elems*4096,
                            ta?64u:128u,(m+511)/512,1,m});
        }
        if(ta){
            auto p=pairs[j-2];U nt=(n+63)/64;
            if(!k)want.push_back({"pack",p.raw,p.tile,0,0,0,nt,nt,16,n,nt});
            want.push_back({"core",h+(projected?packed:start)*n*4096,p.tile,dst,p.scale,
                            0,nt,4*num,4,n,nt});
        }else if(num){
            auto ref=g;
            if(tm){
                ref.a=h+sidebytes+packed*stride;ref.b=h+packed*stride;ref.batch=int(num);
                ensure(ref.k==int(pitch)&&ref.stride_a*2==stride&&ref.stride_b==ref.stride_a,"full TM K");
            }else{
                ref.b=h+packed*4096;ref.n=int(num);
                ensure(ref.k==2048&&ref.ldb==2048,"full PT K");
            }
            ref.c=dst;expect.push_back(ref);want.push_back({"gemm",ref.a,ref.b,ref.c});
        }
        // Two distinct stream edges, with issue of the next local projection
        // and consumer after done's record but BEFORE its default-stream wait.
        const U link=half&&!k;
        if(link){want.push_back({"record",0,0});want.push_back({"wait",0,1});}
        if(k)want.push_back({"wait",1,0});
        if(len%w==0)want.push_back({"gather",dst,site.out+begin*stride,num*stride,1,link});
        else{
            want.push_back({"begin"});
            U pos=begin;
            for(unsigned peer=0;peer<w;++peer){
                U m=owned(len,w,peer);
                if(m)want.push_back({"broadcast",site.out+pos*stride,peer,m*stride,1,link});
                pos+=m;
            }
            ensure(pos==begin+len,"peer tail");
            want.push_back({"end"});
        }
        if(link)want.push_back({"record",1,1});
        packed=last;
    }
    if(hw::log!=want){
        auto i=mismatch(want.begin(),want.end(),hw::log.begin(),hw::log.end()).first-want.begin();
        cerr<<"n="<<n<<" rank="<<r<<"/"<<w<<" site="<<index<<" mismatch="<<i<<"\n";
        throw runtime_error("dispatch, address or event ordering");
    }
    ensure(packed==owned(width,w,r)&&expect==t.gemms,"local packing/full GEMM");
    ++sites_checked;
}

static void outputs(pair52::Commands& cmds,unsigned n){
    unsigned seen=0;
    for(auto& cmd:cmds){
        auto* op=get_if<Step>(&cmd.payload);
        if(!op || (op->name!="tm.out.residual" && op->name!="tm.in.residual"))continue;
        ++seen;
        auto& a=op->args;
        const auto rows=U(n)*n;
        ensure(a.size()==9 && a.at(6).bits==rows && op->shape[1]==tile_geometry::output_grid(rows),"output shape");
        if(rows<=65535ull*64)continue;
        ensure(op->index==(rows%16?52:39) && op->shape[0]==4 && op->shape[2]==1,"output image");
        void* params[9];
        for(unsigned i=0;i<9;++i)params[i]=&a[i].bits;
        U first=0;
        auto visit=[&](unsigned y,void** slots){
            const auto word=[&](unsigned i){return *static_cast<uint64_t*>(slots[i]);};
            ensure(y>0 && y<=65535 && (word(6)+63)/64==y &&
                   (word(6)%16==0)==(rows%16==0),"physical output");
            for(unsigned i=0;i<6;++i)
                ensure(word(i)==a[i].bits+((i==3||i==4)?0:first*1024),"output offset");
            ensure(!word(7) && !word(8),"scratch");
            first+=word(6);
        };
        const auto grid=op->shape[1];
        tile_geometry::split_output(op->index,grid,9,params,visit);
        ensure(first==rows && a[6].bits==rows,"output coverage");
        reject([&]{tile_geometry::split_output(rows%16?39:52,grid,9,params,visit);});
        reject([&]{tile_geometry::split_output(op->index,grid+1,9,params,visit);});
        reject([&]{tile_geometry::split_output(op->index,grid,8,params,visit);});
    }
    ensure(seen==2,"missing TM outputs");
}

static void probe(pair56::Program& p,const pair53::Inputs& in,unsigned n,unsigned w){
    auto cmds=p.snapshot(in);
    outputs(cmds,n);
    f116::Plan f(cmds);
    f116::Pair pairs[]={f.get(cmds,n,0,0,w),f.get(cmds,n,1,0,w)};
    auto list=jointsites::read(cmds,n,pairs,in,w);
    if(n<=724)ensure(list.size()==midjointsites::read(cmds,n,pairs,in,w).size(),"medium sites");
    ensure(list.size()==4+(n*n+524287)/524288,"site count");
    U pad=U((n+15)/16*16)*((n+15)/16*16)*1024;
    for(auto& item:cmds)if(auto z=get_if<b50b::Zero2D>(&item.payload)){
        auto base=list.at(item.op<list[0].call.at?0:1).call.ptr[2];
        ensure(z->dst>=base&&z->dst+(z->height-1)*z->pitch_bytes+z->width_bytes==base+2*pad/w,"padding");
    }
    auto gemm=[&](unsigned i){return get<b50b::Gemm>(cmds.at(list.at(i).use).payload);};
    for(unsigned r=0;r<w;++r){
        Trial t(w,r,p,n);
        for(unsigned i=0;i<list.size();++i)
            verify_site(t,list.at(i),i,pairs,i==2||i==3?b50b::Gemm{}:gemm(i));
        ensure(t.checks117==list.size()&&t.qw117==5&&t.counts117[4]==list.size()-4,"count");
        t.cp.close(2,n,true);
        if(n==129){
            Trial tail(w,r,p,n);
            auto site=list.back();
            for(unsigned length=1;length<=w+1;++length){
                site.call.rows=length;site.x=site.bytes=U(length)*1024;
                site.y=U((length+w-1)/w)*4096;
                auto g=gemm(4);g.n=int(length);
                verify_site(tail,site,4,pairs,g);
            }
        }
    }
    auto bad=in;
    --bad.workspace.bytes;reject([&]{p.snapshot(bad);});
    bad=in;bad.result.ptr=bad.workspace.ptr;reject([&]{p.snapshot(bad);});
    auto broken=cmds;
    get<b50b::Gemm>(broken.at(list[0].use).payload).a+=16;
    reject([&]{jointsites::read(broken,n,pairs,in,w);});
    auto alias=pairs[0];alias.mat=alias.tile;reject([&]{f116::disjoint(alias,0,w);});
    reject([&]{jointsites::read(cmds,n,pairs,in,3);});
    reject([&]{Trial t(w,0,p,n);t.mode117=4;t.emit117(0,0,list[0]);});
    reject([&]{Trial t(w,0,p,n);t.full_recycles220=1;t.emit117(0,0,list[0]);});
    reject([&]{ta50::Driver::lower(p,n,w);});
    if(n==301){
        reject([&]{Trial t(w,0,p,n);t.emit117(0,2,list[2]);t.emit117(0,3,list[3]);});
        reject([&]{Trial t(w,0,p,n);t.emit117(0,2,list[2]);t.cp.deferred_.local.start++;t.attention(pairs,0);});
        reject([&]{Trial t(w,0,p,n);t.cp.close(2,n,true);});
        hw::fail_wait=true;
        hw::log.clear();
        reject([&]{Trial t(w,0,p,n);t.emit117(0,2,list[2]);t.attention(pairs,0);});
        hw::fail_wait=false;
        ensure(!hw::log.empty()&&hw::log.back()==hw::Call{"wait",1,0},"failure not propagated");
    }
}
static void bf16(pair56::Program& p,const pair53::Inputs& in,unsigned n){
    auto cmds=p.snapshot(in);
    outputs(cmds,n);
    const U kt=(n+127)/128, pitch=(n+15)/16*16;
    if(U(n)*kt>65535){
        unsigned seen=0;
        for(auto& cmd:cmds){
            auto* op=get_if<Step>(&cmd.payload);
            if(!op || (op->name!="tm.out.pg" && op->name!="tm.in.pg"))continue;
            ++seen;
            auto& a=op->args;
            ensure(a.size()==9 && a[4].bits==n && a[5].bits==pitch/8 && a[6].bits==kt,"TM attributes");
            void* args[9];
            for(unsigned j=0;j<9;++j)args[j]=&a[j].bits;
            U next=0;
            tile_geometry::split_residue(op->index,op->shape[1],9,args,[&](unsigned y,void** v){
                auto word=[&](unsigned j){return *static_cast<uint64_t*>(v[j]);};
                ensure(y && y<=65535 && y%kt==0,"physical projection");
                const U r=y/kt;
                ensure(word(0)+r*n*1024==a[0].bits+(next+r)*n*1024,"TM input end");
                ensure(word(3)+r*pitch*2==a[3].bits+(next+r)*pitch*2,"TM output row end");
                next+=r;
            });
            ensure(next==n,"TM projection coverage");
        }
        ensure(seen==2,"missing TM projections");
    }
    f116::Plan f(cmds);
    f116::Pair pairs[]={f.get(cmds,n,0,0),f.get(cmds,n,1,0)};
    auto list=jointsites::read(cmds,n,pairs,in);
    // Exercise the ordinary mixed projection too: crossing the u32
    // two-side count must rebase the output but not repeat quantization.
    Trial one(1,0,p,n);
    for(unsigned j:{0u,1u}){
        const auto& site=list.at(j);
        const auto& a=site.call;
        const U side=U(a.pitch)*a.pitch*1024;
        const U count=side>(1ull<<32)?4:side>UINT32_MAX?2:1;
        hw::log.clear();
        one.emit117(0,j,site);
        ensure(hw::log.size()==count+2 && hw::log[0].op=="quant" && hw::log[1].op=="quant" &&
               one.counts117[j]==1 && !one.cp.pending(),"standalone quantization");
        for(U i=0;i<count;i++){
            const U w=one.cache117+256+j*2048ull*516;
            const U offset=i*(2048/count);
            hw::Call expected{"241",one.temp117,w+offset*512,one.temp117+U(n)*n*512,
                              w+2048*512+offset*4,a.ptr[2]+i*(2*side/count),64/count,(a.rows+511)/512,1,n,a.pitch};
            ensure(hw::log.at(2+i)==expected,"standalone TM side");
        }
        if(count>=2){
            auto broken=site;
            broken.call.pitch+=16;
            hw::log.clear();
            reject([&]{one.emit117(0,j,broken);});
            ensure(hw::log.empty(),"invalid pitch reached the device");
        }
    }
    for(auto w:{2u,4u,8u})for(unsigned r=0;r<w;++r){
        Trial t(w,r,p,n);t.mode117=0;
        for(unsigned i:{2u,3u})verify_site(t,list[i],i,pairs,{},false);
        t.cp.close(2,n,false);
    }
}
static void sweep(){
    unsigned cases=0,physical=0;
    const auto r=pair53::Session::route();
    for(unsigned n=129;U(n)*n*512<=(1ull<<32);++n){
        const auto p=b48::make(n,0,r);
        const auto orig=arena::private_result(p,r);
        const U plane=U(n)*n*1024;
        if(U(n)*n*512<=(1ull<<31))ensure(p.span || n==p.pitch,"implicit TM zero");
        else ensure(!p.span,"long row projection");
        for(unsigned w:{2u,4u,8u}){
            auto a=arena::private_result(p,r,w);
            ensure(a.bytes<=orig.bytes,"allocation growth");
            auto get=[&](string_view base){
                for(auto& v:a.relative)if(v.base==base)return v;
                throw logic_error("missing slot");
            };
            auto x=get("tm.out.xin");
            for(auto name:{"ta.end.res","pt.update"}){
                auto y=get(name);
                ensure(x.address+plane<=y.address || y.address+plane<=x.address,"lost carry");
            }
            for(auto& b:p.buffers)if(b.source=="temp"){
                auto v=get(b.id);
                ensure(!(v.address%256) && v.address+v.capacity<=a.bytes,"plan bound");
                if(b.id.ends_with(".hidden"))
                    ensure(v.capacity==4096*ode_cp::partition(b.bytes/4096,w,0).count,"hidden short");
                if(b.id.ends_with(".ab"))ensure(v.capacity==b.bytes/w,"TM short");
                if(b.id.ends_with(".kvqg"))
                    ensure(v.capacity==4096*n*ode_cp::partition(n,w,0).count,"TA short");
                ++physical;
            }
            ++cases;
        }
    }
    cerr<<"SWEEP plans="<<cases<<" spans="<<physical<<'\n';
}

int main(int argc,char** argv){
    if(argc!=2)return 2;
    auto lib=pair52::load(argv[1]);sweep();
    constexpr U space=96ull<<30;
    auto ptr=mmap(nullptr,space,PROT_NONE,MAP_PRIVATE|MAP_ANON,-1,0);
    ensure(ptr!=MAP_FAILED,"reserve address space only");
    unsigned cases=0;
    vector<unsigned> lengths{129,180,240,241,255,256,257,301,498,512,724,725,768,799,800,801,899,
                             1024,1025,1204,1448,1463,1700,1900,1920,1921};
    for(unsigned n=2032;n<=2048;++n)lengths.push_back(n);
    for(unsigned n:{2049u,2050u,2052u,2064u,2112u,2177u,2253u,2623u,2624u,2625u,2688u,2729u,2730u,2731u,2779u,2780u,2816u,2817u,2848u,2849u,2850u,2851u,2864u,2880u,2881u,2895u,2896u})lengths.push_back(n);
    for(unsigned n:lengths){
        for(unsigned w:{1u,2u,4u,8u}){
            try{
                pair56::Program p(n,lib,{80,32,1024,163840},pair56::Destination::private_scratch);
                if(w!=1)ta50::Driver::lower(p,n,w);
                const U row=U(n)*1024,plane=row*n;
                for(U d:{0u,4096u}){
                    auto base=U(ptr)+d;
                    ensure(p.workspace_bytes()+2*plane+row+p.layer_bytes()+d<space,"mapping");
                    auto result=base+p.workspace_bytes();
                    pair53::Inputs in{{result+plane*2+row,p.layer_bytes()},{base,p.workspace_bytes()},
                                       {result+plane*2,row},{result+plane,plane},{result,plane}};
                    if(w==1)bf16(p,in,n);
                    else probe(p,in,n,w);
                    ++cases;
                }
            }catch(const exception& e){cerr<<"case "<<n<<"/"<<w<<": "<<e.what()<<'\n';return 1;}
        }
    }
    munmap(ptr,space);
    ensure(dual[0]&&dual[1]&&dual[2]&&empty_ranks,"coverage");
    cout<<"PASS binds="<<cases<<" rank_sites="<<sites_checked<<" negatives="<<negative
        <<" dual(TA/TM/PT)="<<dual[0]<<"/"<<dual[1]<<"/"<<dual[2]<<" empty_ranks="<<empty_ranks<<'\n';
}
