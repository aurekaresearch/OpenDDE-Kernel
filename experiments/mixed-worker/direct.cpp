#include <torch/custom_class.h>
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/core/function.h>
#include <fstream>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <filesystem>
#include <dlfcn.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include "score.hpp"
#include "json81.hpp"

using b66::need;
using Tensor=at::Tensor;
using std::string;
using Dict=c10::Dict<string, Tensor>;
#include "direct.hpp"
namespace fs=std::filesystem;
void save(const string& path,const string& bytes) {
    std::ofstream out(path,std::ios::binary);
    out.write(bytes.data(),bytes.size()); out.close(); need(bool(out),"output");
}
int main(int argc,char** argv) try {
    // Preserve unset for the baseline and validate the request-owned bitmask.
    if(const char* options=std::getenv("ODE_OPTIONS375"))
        need(string(options)=="1" || string(options)=="2" || string(options)=="3","invalid ODE_OPTIONS375");

    need(argc>=8,"native-dir checkpoint catalog job msa-root output seed...");
    need(setenv("ODE_JOINT117","all5",1)==0,"native configuration");
    at::set_num_threads(1);
    at::NoGradGuard guard;
    at::globalContext().setBenchmarkCuDNN(false);
    std::string family;
    c10::intrusive_ptr<c10::ivalue::Object> obj;
    torch::jit::Function* run=nullptr;

    for(int k=7;k<argc;k++){
        auto started=std::chrono::steady_clock::now();
        auto seed=static_cast<int64_t>(std::stoll(argv[k]));
        need(seed>=0 && seed<=UINT32_MAX,"invalid seed");
        auto job=prepare(argv[3],argv[4],argv[5],seed);
        Dict input;
        std::map<string,at::ScalarType> types={{"f",at::kFloat},{"l",at::kLong},{"b",at::kBool},{"c",at::kChar},{"i",at::kInt}};
        for(auto& [key,f]:job.fields){
            auto t=at::from_blob(f.ptr.get(),f.shape,at::TensorOptions().dtype(types.at(f.dtype)));
            need(t.nbytes()==f.bytes,"field size");
            input.insert(key,t);
        }
        int64_t n=input.at("token_index").numel(),m=input.at("parent_residue_idx").numel(),
            a=job.atoms.size(),c=input.at("asym_id").max().item<int64_t>()+1,d=input.at("msa").size(0);
        string fam=n<=128?"small":n*n<=524288?"medium":"large";
        need(input.size()==78 && d>0 && d<=16384,"input fields");
        auto out=fs::path(argv[6])/"predictions"/job.name/("seed_"+std::to_string(seed))/"predictions";
        need(fs::create_directories(out),"new output required");
        if(fam!=family){
            obj.reset();
            if(!dlopen((string(argv[1])+"/mm_"+fam+".so").c_str(),RTLD_NOW|RTLD_LOCAL))
                throw std::runtime_error(dlerror());
            auto type=torch::getCustomClass("__torch__.torch.classes.mm_"+fam+".NativeEngine");
            need(bool(type),"engine registration");
            obj=c10::ivalue::Object::create(c10::StrongTypePtr(nullptr,type),1);
            torch::jit::Stack init{obj,string(argv[2]),string(argv[1])+"/assets"};
            type->getMethod("__init__").run(init);
            run=type->findMethod("run_seed");
            need(run!=nullptr,"run_seed method");
            family=fam;
        }
        torch::jit::Stack call{obj,input,seed,n,m,a,c,d};
        auto t0=std::chrono::steady_clock::now();
        run->run(call);
        std::fflush(stdout); // MMOPTIONS is emitted once per seed by mm_bridge.
        need(call.size()==1,"unexpected response");
        b81::Weights fields,pred;
        for(auto& kv:call.at(0).toGenericDict())pred.emplace(kv.key().toStringRef(),kv.value().toTensor().contiguous());
        auto dev=pred.at("plddt").device();
        for(auto k:{"asym_id","atom_to_token_idx","has_frame","is_ligand","is_dna","is_rna","is_protein"})
            fields.emplace(k,input.at(k).to(dev,at::kLong).contiguous());
        double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        auto result=p21score::run_impl(fields,pred,10,true);
        auto ranks=b81::ranks(result);

        json81::ordered_full(result.full_data,b81::full_keys,[&](int i,const string& payload){
            string suffix="_sample_"+std::to_string(ranks[i].item<int>());
            save(out/(job.name+"_full_data"+suffix+".json"),payload);
            save(out/(job.name+"_summary_confidence"+suffix+".json"),json81::dump(result.summary_confidence.at(i),b81::summary_keys,true));
            auto xyz=result.full_data.at(i).at("atom_coordinate").cpu().to(at::kFloat).contiguous();
            auto ld=result.full_data.at(i).at("atom_plddt").cpu().to(at::kFloat).contiguous();
            need(xyz.numel()==a*3&&ld.numel()==a,"CIF extent");
            save(out/(job.name+suffix+".cif"),mixed::render(job.name+suffix,job.atoms,xyz.const_data_ptr<float>(),ld.const_data_ptr<float>()));
        });
        std::cout<<"RAW_NATIVE "<<seed<<" "<<n<<" "<<m<<" "<<a<<" "<<d<<" "<<c<<" "<<elapsed<<" "
                 <<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<std::endl;
    }
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"Standalone mixed worker error: "<<e.what()<<std::endl;
    return 1;
}
