// No model libraries, no device initialization. Never catch a worker failure.
#include "input.cpp"
#include <unistd.h>
#include <system_error>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

static std::filesystem::path self(){
#ifdef __APPLE__
    char path[4096];uint32_t len=sizeof path;
    b57::check(_NSGetExecutablePath(path,&len)==0,"entry path");
    return std::filesystem::canonical(path);
#else
    return std::filesystem::canonical("/proc/self/exe");
#endif
}
// Private fast launcher. The original command remains the authority; this
// reads only the job header to select a loader. No model work before commit.
#ifdef __linux__
#include <sys/socket.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <time.h>
namespace cold227 {
namespace fs = std::filesystem;
using b57::check;
using std::string;
static string bytes(const fs::path& p, size_t cap) {
    check(fs::is_regular_file(p) && fs::canonical(p)==p, "noncanonical file");
    const auto n=fs::file_size(p);
    check(n>0 && n<=cap,"size");
    string s(n,'\0');
    std::ifstream f(p,std::ios::binary);
    check(f.read(s.data(),n)&&f.peek()==EOF,"changed file");
    return s;
}
static int launch(int argc,char** argv) {
    auto now=[]{
        struct timespec t;
        check(clock_gettime(CLOCK_MONOTONIC,&t)==0,"clock");
        return std::to_string(t.tv_sec*1000000000LL+t.tv_nsec);
    };
    const auto boot_ns=now();
    // Private dialect: --cold227 MANIFEST_SHA PYTHON TORCH --root ROOT -i INPUT ...
    check(argc>=9 && std::string_view(argv[5])=="--root" &&
          std::string_view(argv[7])=="-i","cold227 outer command");
    const auto base=self().parent_path();
    const string pin=argv[2], py=argv[3];
    const fs::path torch=argv[4],root=fs::canonical(argv[6]),job=fs::canonical(argv[8]);
    const auto rel=job.lexically_relative(root);
    check(!rel.empty() && *rel.begin()!=".." && fs::path(py).is_absolute() &&
          fs::canonical(torch)==torch && fs::is_directory(torch/"lib") &&
          fs::is_directory(torch.parent_path()/"nvidia/cu13/lib"),"installation or root");
    const auto manifest=bytes(base/"manifest.json",1<<20);
    check(b57::sha(manifest)==pin,"untrusted runtime");
    const auto m=b57::Parser{manifest}.parse();
    auto verified=[&](const char* key, const string& name) {
        auto path=base/name;
        check(b57::sha(bytes(path,512ull<<20))==m.at(key).at(name.c_str()).str(),"loader identity");
        return path.string();
    };
    auto script=verified("launcher","predict.py");
    const auto raw=bytes(job,1<<20);
    size_t n=0;
    try {
        auto doc=b57::Parser{raw}.parse();
        for(const auto& e:doc.only().at("sequences").arr){
            const auto& p=e.at("proteinChain");
            n+=p.at("sequence").str().size()*std::min<size_t>(std::stoul(p.at("count").value),1537);
        }
    } catch(const std::exception&) { n=0; } // hint only; CLI validates as usual
    string family=n<=128?"small":n && n<=524288/n?"medium":"large";
    auto worker=verified("binaries","worker-"+family);
    auto env=[](const char* name) { const char* v=getenv(name);return string(v?v:""); };
    const string uuid=env("CUDA_VISIBLE_DEVICES");
    check(uuid.size()==40 && uuid.starts_with("GPU-") && uuid.find(',')==string::npos,
          "cold227 requires one device UUID");
    string path=(torch/"lib").string()+":"+(torch.parent_path()/"nvidia/cu13/lib").string();
    if(auto old=env("LD_LIBRARY_PATH");!old.empty()){
        check(!old.starts_with(":") && !old.ends_with(":") && old.find("::")==string::npos,"library path");
        path+=":"+old;
    }
    int fd[2];
    check(socketpair(AF_UNIX,SOCK_STREAM,0,fd)==0 && fd[0]>2 && fd[1]>2,"socketpair");
    const auto fork_ns=now();
    pid_t child=fork();
    check(child>=0,"fork");
    if(!child){
        close(fd[0]);
        if(dup2(fd[1],0)<0 || dup2(fd[1],1)<0) _exit(125);
        close(fd[1]);
        for(auto k:{"OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"})
            if(setenv(k,"4",1)) _exit(125);
        if(setenv("LD_BIND_NOW","1",1) || setenv("LD_LIBRARY_PATH",path.c_str(),1)) _exit(125);
        execl(worker.c_str(),worker.c_str(),"--cold227",(char*)nullptr);
        _exit(126);
    }
    close(fd[1]);
    std::vector<string> args={py,"-B",script,"--cold227",std::to_string(fd[0]),
                              std::to_string(child),family,path,pin,boot_ns,fork_ns};
    for(int i=5;i<argc;++i)args.emplace_back(argv[i]);
    std::vector<char*> ptrs;
    for(auto& s:args)ptrs.push_back(s.data());
    ptrs.push_back(nullptr);
    execv(py.c_str(),ptrs.data());
    close(fd[0]);
    while(waitpid(child,nullptr,0)<0 && errno==EINTR){}
    throw std::runtime_error("cold227 supervisor exec");
}
}
#endif

int main(int argc,char** argv){
    try{
#ifdef __linux__
        if(argc>1 && std::string_view(argv[1])=="--cold227")
            return cold227::launch(argc,argv);
#endif
        bool admit=argc==15 && std::string_view(argv[1])=="--admit227";
        if(admit){ --argc; ++argv; b57::check(std::string_view(argv[8])=="run","admission mode"); }

        b57::check(argc==13||argc==14,"invalid argument count");
        const std::string mode(argv[8]);
        b57::check(mode=="run"||mode=="proof"||mode=="plan","expected plan, proof or run");
        const auto shape=ode_request::inspect(argc,argv,mode!="plan");
        const std::string family(shape.family());
        if(mode=="plan")ode_request::verify_inputs(shape,argv);
        std::cout<<"ROUTE "<<family<<" N="<<shape.n<<" M="<<shape.m<<" atoms="<<shape.atoms
                 <<" chains="<<shape.chains<<" windows="<<shape.windows()
                 <<" seeds="<<shape.seeds[0]<<','<<shape.seeds[1]<<std::endl;
        if(mode=="plan" || admit)return 0;
        auto worker=(self().parent_path()/("worker-"+family)).string();
        argv[0]=worker.data();
        execv(argv[0],argv);
        throw std::system_error(errno,std::generic_category(),"worker exec");
    }catch(const ode_request::Unsupported& e){
        std::cerr<<"UNSUPPORTED "<<e.what()<<std::endl;
        return 78;
    }catch(const std::exception& e){
        std::cerr<<"INVALID "<<e.what()<<std::endl;
        return 1;
    }
}
