#include "geometry.hpp"
#include "geometry.hpp"
#include "recycle.hpp"
// Isolated one-job executable. No dispatcher callbacks to Python.
// Full N100 prediction, with shape and score trees, and ranked public outputs.
#include "job.inc"
#include "night.hpp"
#include "b92_expand.hpp"
#include "refine.hpp"
#ifdef ODE91_CUDA
#include "a92_refine.hpp"
#endif
#include "a90_embed.hpp"
#include "a70_pair.hpp"
#include <ATen/Context.h>
#include <cstdlib>
#include <array>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <optional>
#include <thread>
#include <unistd.h>
#include <sys/stat.h>
#include <set>
#include <filesystem>
#include <chrono>
static constexpr auto worker_family="small";
#ifdef ODE91_CUDA
#include "device.inc"
#endif

#include "a96.hpp"
#include "writer99.hpp"
#include "b100_shape.hpp"
#ifdef ODE91_CUDA
#include "b97_device.hpp"
#include "b98.hpp"
#include "p21_output.hpp"
#else
#include "b80_heads.hpp"
#endif
#include "strict.hpp"
#include "bulk70.hpp"
namespace a91 {
using namespace a88;
using host76::Job;
static Key hash(const T& x){
    need(at::isfinite(x).all().item<bool>(),"nonfinite observation");
    return host76::bits(x.cpu());
}
static Key state(at::Device d){return hash(at::globalContext().defaultGenerator(d).get_state());}

#ifdef ODE91_CUDA
template<class Start> static void device(const Key& expected,Start&& verify){
    const char* visible=std::getenv("CUDA_VISIBLE_DEVICES");
    need(visible && expected.size()==40 && expected==visible && expected.starts_with("GPU-"),"GPU assignment");
    a84::cuda_ok(cuInit(0),"driver");
    int count=0;
    a84::cuda_ok(cuDeviceGetCount(&count),"count");
    need(count==1,"single visible device");
    CUdevice dev{};
    a84::cuda_ok(cuDeviceGet(&dev,0),"device");
    CUuuid id{};
    a84::cuda_ok(cuDeviceGetUuid(&id,dev),"UUID");
    Key uid="GPU-";
    for(int i=0;i<16;++i){
        if(i==4||i==6||i==8||i==10)uid+='-';
        auto x=static_cast<unsigned char>(id.bytes[i]);
        for(unsigned u:{unsigned(x>>4),unsigned(x&15)})uid+="0123456789abcdef"[u];
    }
    int major=0,minor=0;
    a84::cuda_ok(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev),"major");
    a84::cuda_ok(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,dev),"minor");
    need(uid==expected && major==8 && minor==0,"foreign GPU");
    verify(); // after UUID/name check; CPU-only; never upload before admission
    auto init=at::empty({1},at::TensorOptions().device(at::Device(at::kCUDA,0)));
    a84::stream_policy();
    size_t free=0,total=0;
    a84::cuda_ok(cuMemGetInfo(&free,&total),"device capacity");
    need(total>=(76ull<<30) && free>=(12ull<<30),"device headroom");
    at::autocast::set_autocast_dtype(at::kCUDA,at::kBFloat16);
    at::autocast::set_autocast_enabled(at::kCUDA,true);
}
#endif

static Weights upload(Weights w,at::Device d){
    for(auto& [k,t]:w){
        need(t.is_contiguous() && !t.requires_grad(),"host input");
        t=t.to(d);
    }
    return w;
}

// This scope is internal to one preflighted serial batch, never shared between workers.
struct Resident20 {
    Resident20()=default;
    Resident20(const Resident20&)=delete;
    Resident20& operator=(const Resident20&)=delete;
    std::optional<b47::Directory> archive;
    compact22::Bank20 stack;
    Weights embedding,w,expander,refiner,weights96,heads;
    struct Stamp {
        const void *impl,*storage,*ptr;
        int64_t version;
        size_t bytes;
        bool operator==(const Stamp&)const=default;
    };
    std::vector<Stamp> stamps;
    CUcontext context=nullptr;
    const pid_t pid=getpid();
    const std::thread::id thread=std::this_thread::get_id();
    std::optional<at::CuBLASReductionOption> reduction;
    unsigned completed=0;
    size_t bytes=0;
    void bind_context(){
        CUcontext actual=nullptr;
        a84::cuda_ok(cuCtxGetCurrent(&actual),"resident context");
        const auto policy=at::globalContext().allowBF16ReductionCuBLAS();
        need(getpid()==pid && std::this_thread::get_id()==thread &&
             actual && (!context || context==actual) && (!reduction || *reduction==policy),
             "resident owner/policy drift");
        context=actual;
        reduction=policy;
    }
    template<class Fn> void visit(Fn&& fn)const{
        need(archive && stack.loads==1 && stack.single.size()==48 &&
             embedding.size()==93 && w.size()==342 && expander.size()==65 &&
             refiner.size()==228 && weights96.size()==768 && heads.size()==250,
             "resident inventory");
        fn(stack.weights,at::kByte);
        for(const auto& p:stack.single){
            need(p.size()==16,"resident single inventory");
            for(const auto& kv:p)fn(kv.second,at::kBFloat16);
        }
        for(const auto* group:{&embedding,&w,&expander,&refiner,&weights96,&heads})
            for(const auto& kv:*group)fn(kv.second,at::kFloat);
    }
    static Stamp stamp(const T& x,at::ScalarType dtype){
        need(x.defined() && x.device()==at::Device(at::kCUDA,0) && x.scalar_type()==dtype &&
             !x.requires_grad() && !x.is_inference() && !x.is_view() && x.is_contiguous() &&
             !x.storage_offset() && x.nbytes()==x.storage().nbytes(),"resident tensor");
        return {x.unsafeGetTensorImpl(),x.storage().unsafeGetStorageImpl(),x.const_data_ptr(),x._version(),x.nbytes()};
    }
    void seal(){
        need(stamps.empty() && !bytes && !completed && !stack.hits,"resident seal");
        visit([&](const T& x,at::ScalarType dtype){
            stamps.push_back(stamp(x,dtype));
            bytes+=x.nbytes();
        });
        need(stamps.size()==2515,"resident seal size");
    }
    void check(bool released=false) const {
        need(!bulk70::current && stamps.size()==2515,"resident incomplete");
        size_t j=0;
        visit([&](const T& x,at::ScalarType dtype){
            need(stamps.at(j++)==stamp(x,dtype),"resident mutation");
            if(released)
                need(x.use_count()==1 && x.storage().unique(),"resident consumer retained");
        });
    }
};

#ifdef ODE91_CUDA
// Opt-in, default stream only. No synchronization at phase boundaries.
// Event spans include possible host starvation, memory is an allocator snapshot.
struct Timeline304 {
    struct Sample { const char* label; CUevent event; long long host,used,pool,high,reserved; };
    bool capture=false;
    std::vector<Sample> marks;
    static long long now(){
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    Timeline304() {
        const char* s=std::getenv("ODE_PHASE304");
        if(s && std::string(s)=="1"){capture=true;marks.reserve(256);}
    }
    void mark(const char* label){
        if(!capture)return;
        const auto h=now();
        auto a=at::accelerator::getDeviceStats(0);
        marks.push_back({label,nullptr,h,(long long)a.allocated_bytes[0].current,
                         (long long)a.reserved_bytes[0].current,(long long)a.allocated_bytes[0].peak,
                         (long long)a.reserved_bytes[0].peak});
        auto& e=marks.back().event;
        a84::cuda_ok(cuEventCreate(&e,CU_EVENT_DEFAULT),"stage clock");
        a84::cuda_ok(cuEventRecord(e,nullptr),"stage record");
    }
    void finish(){
        if(!capture)return;
        mark("end");
        a84::cuda_ok(cuEventSynchronize(marks.back().event),"stage close");
        for(size_t i=0;i<marks.size();++i){
            auto& m=marks.at(i);
            float ms=0;
            if(i)a84::cuda_ok(cuEventElapsedTime(&ms,marks.at(i-1).event,m.event),"stage elapsed");
            std::fprintf(stderr,"PHASE304 %zu %s %lld %.9f %lld %lld %lld %lld\n",
                         i,m.label,m.host,double(ms),m.used,m.pool,m.high,m.reserved);
        }
    }
    ~Timeline304(){for(auto& m:marks)if(m.event)cuEventDestroy(m.event);}
};
#else
struct Timeline304 { void mark(const char*){} void finish(){} };
#endif

static void run(int argc,char** argv,Resident20* resident=nullptr){
    if(recycle36::options()){
        need(!resident,"compact options require a single request");
        recycle36::state={};
    }
    const bool hot=resident && resident->completed;
    if(hot)resident->check(true);
    need(argc==13 || argc==14,"predict CHECKPOINT ROOT JOB JOB_SHA PAIR_SHA UNPAIR_SHA CATALOG proof|run IMAGES CPU|UUID OUT NAME");
    const bool proof=Key(argv[8])=="proof";
    need(proof || Key(argv[8])=="run","expected proof or run");
    const auto& request=ode_request::active();
    const Key mode="loop";
    need(mode=="loop","operation");
    at::set_num_threads(4);
    at::NoGradGuard guard;
#ifdef ODE91_CUDA
    const auto d=at::Device(at::kCUDA,0);
    need(mode=="loop","CUDA loop only");
    // Match the stock CUDA worker's FP32 GEMM policy, including ref_pos.
    at::globalContext().setFloat32MatmulPrecision("high");
    need(at::globalContext().allowTF32CuBLAS(),"FP32 GEMM policy");
    std::future<b47::Directory> verified;
    device(argv[10],[&]{
        if(!hot)verified=std::async(std::launch::async,[path=Key(argv[1])]{return b47::Directory(path.c_str());});
    });
#else
    const auto d=at::Device(at::kCPU);
    need(Key(argv[10])=="CPU" && Key(argv[9])=="-","CPU selection");
    b75::policy();
#endif
    if(resident)resident->bind_context();
    Timeline304 clock304; clock304.mark("boot");
    std::ifstream input(argv[7],std::ios::binary);
    Key cat(15898,'\0');
    need(input.read(cat.data(),cat.size()) && input.peek()==EOF,"catalog length");
    need(!b63_live_fields() && !b63_live_bytes(),"initial input ownership");
    auto first=std::async(std::launch::async,[argv,&cat,first_seed=request.seeds[0],shape=ode_request::current20]{
        ode_request::Binding20 scope(shape);
        at::NoGradGuard worker;
        return std::make_unique<Job>(argv,cat,first_seed);
    });
#ifdef ODE91_CUDA
    if(!hot){
        const auto begun=std::chrono::steady_clock::now();
        const bool pending=verified.wait_for(std::chrono::seconds(0))!=std::future_status::ready;
        if(pending){
            auto x=at::zeros({128,512},at::TensorOptions().device(d).dtype(at::kBFloat16));
            auto y=at::mm(x,x.transpose(0,1));
            auto u=at::zeros({1,512},x.options());
            auto v=at::mm(u,x.transpose(0,1));
            need(y.numel()==128*128 && v.numel()==128,"BLAS bootstrap");
        }
        const auto submitted=std::chrono::steady_clock::now();
        verified.wait();
        const auto ready=std::chrono::steady_clock::now();
        auto ms=[](auto span){return std::chrono::duration<double,std::milli>(span).count();};
        std::fprintf(stderr,"OVERLAP253 pending=%d submitted=%.3f wait=%.3f\n",int(pending),ms(submitted-begun),ms(ready-submitted));
    }
    auto archive=hot ? *resident->archive : verified.get();
        clock304.mark("weights");
#else
    b47::Directory archive(argv[1]);
#endif
    b76::Keys names;
    for(auto& key:archive.names())if(key.starts_with("input_embedder."))names.push_back(key);
    need(names.size()==93 && archive.names().size()==4483,"weight inventory");
    std::optional<bulk70::Scope> staged;
    if(!hot)staged.emplace(d);
    auto group=[&](const Key& stem,size_t count){
        b76::Keys keys;
        for(auto& k:archive.names())if(k.starts_with(stem))keys.push_back(k);
        need(keys.size()==count,"weight group");
        return staged->select(archive,keys);
    };
    auto embedding=hot ? resident->embedding : staged->select(archive,names);
    auto w=hot ? resident->w : staged->select(archive,b76::aux_names(archive));
    auto expander=hot ? resident->expander : group("structural_token_expander.",65);
    auto refiner=hot ? resident->refiner : group("structural_token_refiner.",228);
    need(w.size()==342,"auxiliary parameters");
    std::cout<<"WEIGHTS 4483 93 342"<<std::endl;
#ifdef ODE91_CUDA
    b83b::Config cfg{argv[9],unsigned(request.n),b83b::Mode::Eager,{true,true,true,true,true},true,a84::device_policy()};
    auto initial=first.get();
    const unsigned sampled=request.sampled(initial->info);
    const auto depth=initial->info.depth;
    auto owner=std::make_unique<a88::Trial>(archive,cfg,sampled,
        resident ? &resident->stack : nullptr);
    bool finished=false;
    try {
#endif
    auto weights96=hot ? resident->weights96 : group("diffusion_module.",768);
#ifdef ODE91_CUDA
    if(resident && !hot)resident->weights96=weights96;
    a96::Net network(std::move(weights96),argv[9]);
#else
    a96::Net network(std::move(weights96));
#endif
    auto heads=hot ? resident->heads : group("confidence_head.",248);
    if(!hot){
        heads.merge(group("distogram_head.",2));
        staged->finish(archive,false);
        if(resident){
            resident->archive.emplace(archive);
            resident->embedding=embedding; resident->w=w;
            resident->expander=expander; resident->refiner=refiner;
            resident->heads=heads;
            resident->seal();
        }
    }
    if(resident){
        resident->check();
        need(resident->stack.hits==resident->completed,"resident reuse count");
    }
    need(heads.size()==250,"confidence weights");
        clock304.mark("ready");
#ifdef ODE91_CUDA
    auto head_driver=std::make_unique<b97::Device>(argv[9]);
    b97::Model confidence(heads);
#endif
    export81::prepare(argv[11],argv[12]);
    for(unsigned ordinal=0;ordinal<2;++ordinal){
        const unsigned seed=request.seeds[ordinal];
        if(ordinal!=0)need(b63_live_fields()==0 && b63_live_bytes()==0,"live input");
        clock304.mark("input");
        at::manual_seed(seed);
        auto start=state(d);
        auto handle=ordinal==0?std::move(initial):std::make_unique<Job>(argv,cat,seed);
        Job& job=*handle;
        need(job.info.depth==depth && request.sampled(job.info)==sampled,
             "unqualified geometry");
        Weights e,f;
        for(auto k:{"atom_to_token_idx","ref_pos","ref_charge","ref_mask","ref_element",
                    "ref_atom_name_chars","d_lm","v_lm","pad_info.mask_trunked","restype",
                    "profile","deletion_mean"})e.emplace(k,job.fields.at(k));
        for(auto k:{"token_bonds","msa","msa_mask","has_deletion","deletion_value","template_aatype",
                    "template_distogram","template_pseudo_beta_mask","template_unit_vector",
                    "template_backbone_frame_mask","template_visibility_id","template_token_mask"})
            f.emplace(k,job.fields.at(k));
        e=upload(std::move(e),d);
        f=upload(std::move(f),d);
        f.emplace("relp",host76::positions(job.fields).to(d));
        need(f.size()==13 && f.at("msa").min().item<I>()>=0 &&
             f.at("msa").max().item<I>()<32,"MSA tokens");
        std::cout<<"START "<<seed<<" "<<request.n<<" "<<request.atoms<<" "<<request.m<<" "<<depth<<" "<<start<<"\n";
        size_t index=0;
        const std::array<const char*,9> labels{"q0","condition","pair","block0","block1",
                                                "block2","projection","tokens","embedded"};
        clock304.mark("embed");
        auto embedded=a90::embed(embedding,e,request.n,[&](const T& x){
            if(proof)std::cout<<"OBS "<<labels.at(index)<<" "<<hash(x)<<"\n";
            ++index;
        });
        need(index==9 && state(d)==start,"input RNG");
        clock304.mark("cycle");
        if(proof)std::cout<<"OBS relative "<<hash(f.at("relp"))<<std::endl;
        if(mode=="loop"){
#ifdef ODE91_CUDA
            owner->check_context();
            need(owner->passes==(ordinal==0?0u:recycle36::rounds()) && owner->progress.complete(owner->passes),"seed order");
            owner->passes=owner->progress.commands=owner->progress.aten=owner->progress.local_pairs=0;
            auto tm=[&](const T& z){
            clock304.mark("template");
            auto r=b88::templates(w,f,z);
            clock304.mark("cycle");
            return r;
        };
            auto msa=[&](T m,T z){
            clock304.mark("msa");
            auto r=b88::msa(w,std::move(m),std::move(z),*owner);
            clock304.mark("cycle");
            return r;
        };
            auto stack=[&](const T& s,const T& z){
                need(owner->progress.complete(owner->passes+1),"auxiliary coverage");
        clock304.mark("trunk");
                auto y=owner->main.run(s,z);
        clock304.mark("cycle");
                ++owner->passes;
                return y;
            };
#else
            a75::Group root{w,""};
            auto tm=[&](const T& z){return b75::run(w,f,z,[&](T t){
                for(int i=0;i<2;++i)t=root.sub("template_embedder.pairformer_stack.blocks."+std::to_string(i)).pair(t);
                return t;
            });};
            auto msa=[&](T m,T z){return root.sub("msa_module").msa(std::move(m),std::move(z));};
            auto stack=[&](const T& s,const T& z){return a70::run(archive,s,z,48);};
#endif
            std::vector<Key> trace;
            auto [s,z]=a88::run(w,f,embedded,tm,msa,stack,[&](const T& x){trace.push_back(proof?hash(x):Key{});});
            need(trace.size()==2+8*recycle36::rounds() && (!proof || (hash(s)==trace[8*recycle36::rounds()] && hash(z)==trace[1+8*recycle36::rounds()])) && state(d)!=start,
                 "cycle completion");
            if(proof)for(size_t j=0;j<trace.size();++j)std::cout<<"LOOP "<<j<<" "<<trace[j]<<"\n";
#ifdef ODE91_CUDA
            need(owner->passes==recycle36::rounds() && owner->progress.complete(owner->passes),"partial prediction");
            std::cout<<"MSA "<<owner->passes<<" "<<owner->progress.commands<<"\n";
            if(owner->progress.local_pairs)
                std::cout<<"MSA_LOCAL_PAIRS "<<seed<<" "<<owner->progress.local_pairs<<"\n";
            if(sampled<1280)std::cout<<"MSA_ROWS "<<seed<<" "<<sampled<<" "
                <<owner->progress.sample.rows<<" "<<owner->progress.aten<<" "
                <<(owner->progress.sample.tail()?12*owner->passes:0)<<"\n";
#endif
        if(ordinal==0){
            archive.authenticate();
            if(hot)std::fprintf(stderr,"RES19_AUTH reused=1\n");
            else std::fprintf(stderr,"AUTH20 extents=61 whole=1 bytes=2043703343\n");
        }
        clock304.mark("expand");
#include "post92.inc"
        }
        std::cout<<"END "<<seed<<" "<<state(d)<<std::endl;
        clock304.mark("cleanup");
    }
    clock304.finish();
    need(!b63_live_fields() && !b63_live_bytes(),"input cleanup");
#ifdef ODE91_CUDA
    try{head_driver->complete(2);head_driver->close();}catch(...){a96::fatal();}
    network.close();
    auto counts=owner->close(true);
    finished=true;
    need(counts.size()==8 && counts[0]==recycle36::rounds() && counts[1]==owner->progress.sample.launches()*recycle36::rounds() &&
         counts[2]==recycle36::blocks() && counts[3]==0 && counts[4]==recycle36::blocks() &&
         counts[5]==858488832 && counts[6]>0 && counts[7]>0,"full pair counts");
    std::cout<<"DEVICE";
    for(auto item:counts)std::cout<<" "<<item;
    std::cout<<"\n";
    at::autocast::set_autocast_enabled(at::kCUDA,false);
    }catch(...){
        if(!owner->closing)try{owner->close(false);finished=true;}catch(...){}
        // No recovery after a failed device close. Do not destroy in-flight
        // CUDA buffers while unwinding an indeterminate stream state.
        if(!finished){
            try{throw;}catch(const std::exception& e){std::cerr<<"primary "<<e.what()<<std::endl;}
            catch(...){std::cerr<<"unknown primary"<<std::endl;}
            std::cerr<<"device close failed"<<std::endl;
            std::_Exit(3);
        }
        throw;
    }
#endif
    {
        auto a=at::accelerator::getDeviceStats(0);
        std::fprintf(stderr,"PEAK20 %lld %lld\n",(long long)a.allocated_bytes[0].peak,
            (long long)a.reserved_bytes[0].peak);
    }
    if(resident){
        resident->check();
        ++resident->completed;
        std::cout<<"RES19 "<<resident->completed<<" "<<resident->stack.loads<<" "
                 <<resident->stack.hits<<" "<<resident->stamps.size()<<" "
                 <<resident->stack.weights.nbytes()<<std::endl;
    }
    std::cout<<"CLOSED "<<argv[8]<<std::endl;
}
}

namespace series20 {
namespace fs=std::filesystem;
using Args=std::array<char*,15>;
using ode_request::Shape;
inline void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
struct FileId {
    std::uintmax_t dev,ino,size;
    std::intmax_t sec,nsec,change,cnsec;
    bool operator==(const FileId&) const=default;
    static FileId read(const char* name){
        struct stat v{};
        check(::lstat(name,&v)==0 && S_ISREG(v.st_mode) && v.st_size==2043703343,"resident checkpoint identity");
#ifdef __APPLE__
        auto m=v.st_mtimespec,c=v.st_ctimespec;
#else
        auto m=v.st_mtim,c=v.st_ctim;
#endif
        return {std::uintmax_t(v.st_dev),std::uintmax_t(v.st_ino),std::uintmax_t(v.st_size),
                m.tv_sec,m.tv_nsec,c.tv_sec,c.tv_nsec};
    }
};
inline void log_route(const Shape& s){
    std::cout<<"ROUTE "<<s.family()<<" N="<<s.n<<" M="<<s.m<<" atoms="<<s.atoms
             <<" chains="<<s.chains<<" windows="<<s.windows()
             <<" seeds="<<s.seeds[0]<<','<<s.seeds[1]<<std::endl;
}
inline bool same(const Shape& a,const Shape& b){
    return a.n==b.n && a.m==b.m && a.atoms==b.atoms && a.chains==b.chains && a.seeds==b.seeds;
}
template<class Fn> int dispatch(int argc,char** argv,bool plan,std::string_view family,Fn&& run){
    check(family=="medium" || family=="large" || family=="small","unsupported series family");
    check(argc>=15 && (argc-2)%13==0 && (argc-2)/13<=64,"series expects 1..64 groups of 13 worker arguments");
    const unsigned count=(argc-2)/13;
    std::vector<Args> args(count);
    std::vector<Shape> shapes;
    std::set<fs::path> outputs;
    std::optional<FileId> lock;
    // Fail closed before the first call. Keep the originals for per-request rechecks.
    try{
        for(unsigned i=0;i<count;++i){
            auto& q=args[i]; q[0]=argv[0];q[14]=nullptr;
            std::copy_n(argv+2+13*i,13,q.data()+1);
            for(unsigned k:{1u,7u,9u,10u})
                check(std::string_view(q[k])==args.front()[k],"mixed checkpoint/catalog/assets/UUID");
            check(std::string_view(q[8])=="run","series run only");
            const auto s=ode_request::inspect(14,q.data(),true);
            ode_request::domain(s.family()==family,"wrong worker family");
            shapes.push_back(s);
            const fs::path dest(q[11]);
            check(dest.is_absolute() && dest==dest.lexically_normal() && !dest.filename().empty() &&
                  dest.filename()!="." && dest.filename()!=".." &&
                  fs::canonical(dest.parent_path())==dest.parent_path() &&
                  fs::symlink_status(dest).type()==fs::file_type::not_found &&
                  outputs.emplace(dest).second,"need unique fresh canonical output roots");
        }
    }catch(const ode_request::Unsupported& e){
        std::cerr<<"UNSUPPORTED "<<e.what()<<std::endl;
        return 78;
    }
    if(!plan)lock=FileId::read(args.front()[1]);
    std::cout<<"SERIES_READY "<<count<<std::endl;
    for(unsigned i=0;i<count;++i){
        char** q=args[i].data();
        std::cout<<"SERIES_BEGIN "<<i<<std::endl;
        log_route(shapes[i]);
        auto now=ode_request::inspect(14,q);
        check(same(now,shapes[i]) && now.family()==family,"changed request");
        if(lock)check(*lock==FileId::read(q[1]),"changed checkpoint");
        check(fs::symlink_status(q[11]).type()==fs::file_type::not_found,"output root changed");
        {
            ode_request::Binding20 binding(&now);
            log_route(now);
            if(plan)ode_request::verify_inputs(now,q);
            else run(i,q,i+1<count);
        }
        check(!ode_request::current20 && !b63_live_bytes() && !b63_live_fields(),"retained input");
        if(lock)check(*lock==FileId::read(q[1]),"changed checkpoint");
        std::cout<<"SERIES_END "<<i<<std::endl;
    }
    return 0;
}
} // namespace series20

// Control plane only. The existing worker subsequently repeats UUID, stream,
// headroom and context checks. This probe may not launch any kernels.
#ifdef ODE91_CUDA
#include <time.h>
namespace cold227 {
struct Frame {
    std::array<std::string,14> args;
    std::array<char*,15> pointers{};
    bool receive(const char* self) {
        auto now=[]{
            struct timespec t;
            if(clock_gettime(CLOCK_MONOTONIC,&t))throw std::runtime_error("cold227 clock");
            return t.tv_sec*1000000000LL+t.tv_nsec;
        };
        const auto ready=now();
        auto ok=[](auto rc){if(rc!=0)throw std::runtime_error("cold227 device query");};
        int count=0; CUdevice d{}; CUuuid id{}; size_t capacity=0;
        ok(cuInit(0));ok(cuDeviceGetCount(&count));
        if(count!=1)throw std::runtime_error("cold227 device count");
        ok(cuDeviceGet(&d,0));
        ok(cuDeviceGetUuid_v2(&id,d));
        ok(cuDeviceTotalMem_v2(&capacity,d));
        std::string uid="GPU-";
        for(int i=0;i<16;++i){
            if(i==4||i==6||i==8||i==10)uid+='-';
            auto x=static_cast<unsigned char>(id.bytes[i]);
            uid+="0123456789abcdef"[x>>4];uid+="0123456789abcdef"[x&15];
        }
        const char* expected=std::getenv("CUDA_VISIBLE_DEVICES");
        if(!expected || uid!=expected)throw std::runtime_error("cold227 UUID");
        std::cout<<"PROBE227 "<<worker_family<<" "<<uid<<" "<<capacity;
        for(int number:{75,76,16,10,97}){
            int x=0;ok(cuDeviceGetAttribute(&x,static_cast<CUdevice_attribute>(number),d));
            std::cout<<" "<<x;
        }
        std::cout<<" "<<ready<<" "<<now()<<std::endl;
        std::string marker;
        if(!std::getline(std::cin,marker,'\0'))throw std::runtime_error("cold227 missing dispatch");
        if(marker=="cancel")return false;
        if(marker!="run")throw std::runtime_error("cold227 unexpected dispatch");
        args[0]=self;
        for(int i=1;i<14;++i)
            if(!std::getline(std::cin,args[i],'\0')||std::cin.eof()||args[i].size()>65535)
                throw std::runtime_error("cold227 truncated dispatch");
        if(std::cin.peek()!=EOF||args[8]!="run"||args[10]!=uid)
            throw std::runtime_error("cold227 frame");
        for(int i=0;i<14;++i)pointers[i]=args[i].data();
        return true;
    }
};
}
#endif

int main(int argc,char** argv){
    try{
        strict20::policy();
#ifdef ODE91_CUDA
        cold227::Frame frame;
        if(argc==2 && std::string_view(argv[1])=="--cold227"){
            if(!frame.receive(argv[0]))return 0;
            argv=frame.pointers.data();argc=14;
        }
#endif
        if(argc>1 && (std::string_view(argv[1])=="--series" ||
                     std::string_view(argv[1])=="--series-plan" ||
                     std::string_view(argv[1])=="--medium-series" ||
                     std::string_view(argv[1])=="--medium-series-plan")){
            const std::string_view flag=argv[1];
            a91::Resident20 resident;
            auto execute=[&](unsigned i,char** args,bool more){
                series20::check(i==resident.completed,"request order");
                auto begin=std::chrono::steady_clock::now();
                a91::run(14,args,&resident);
                // Per-request stack, graph objects, net and Job have been destroyed.
                a84::stream_policy();
                a84::cuda_ok(cuStreamSynchronize(nullptr),"request fence");
                resident.bind_context();
                at::autocast::clear_cache();
                resident.check(true);
                series20::check(!at::autocast::is_autocast_enabled(at::kCUDA),"resident AMP leak");
                if(more && std::string_view(worker_family)=="large")
                    at::accelerator::emptyCache();
                const auto stats=at::accelerator::getDeviceStats(0);
                size_t free=0,total=0;
                a84::cuda_ok(cuMemGetInfo(&free,&total),"series memory");
                std::fprintf(stderr,"SERIES20_MEM %u %zu %lld %lld %zu %zu\n",i,resident.bytes,
                    (long long)stats.allocated_bytes[0].current,
                    (long long)stats.reserved_bytes[0].current,free,total);
                auto elapsed=std::chrono::steady_clock::now()-begin;
                std::cout<<"SERIES_NS "<<i<<" "
                         <<std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()<<std::endl;
            };
            return series20::dispatch(argc,argv,flag.ends_with("-plan"),worker_family,execute);
        }
        if(argc==2 && std::string(argv[1])=="--link-check"){
            std::cout<<"LINK_ONLY "<<at::get_num_threads()<<std::endl;
            return 0;
        }
        try {
            auto request=ode_request::inspect(argc,argv);
            const auto family=request.family();
            ode_request::domain(family=="small","wrong worker family");
            ode_request::active(&request);
            const bool inspect=std::string(argv[8])=="inspect";
            if(inspect)ode_request::verify_inputs(request,argv);
            std::cout<<"ROUTE "<<family<<" N="<<request.n<<" M="<<request.m
                     <<" atoms="<<request.atoms<<" chains="<<request.chains
                     <<" windows="<<request.windows()<<" seeds="<<request.seeds[0]<<','<<request.seeds[1]<<std::endl;
            if(inspect)return 0;
        }catch(const ode_request::Unsupported& e){
            std::cerr<<"UNSUPPORTED "<<e.what()<<std::endl;
            return 78;
        }
        a91::run(argc,argv);
        return 0;
    }catch(const std::exception& e){
        std::cerr<<"rejected "<<e.what()<<std::endl;
        return 1;
    }
}
