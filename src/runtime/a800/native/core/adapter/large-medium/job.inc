#include "geometry.hpp"
#include "embed.hpp"
#include "b76_weights.hpp"
#include "b63.h"
#include <ATen/Parallel.h>
#include <ATen/CPUGeneratorImpl.h>
#include <fstream>
#include <iostream>
#include <memory>
namespace host76 {
struct Job {
    std::unique_ptr<b63_handle,decltype(&b63_close)> owner{nullptr,b63_close};
    b63_info info{};
    Weights fields;
    Job(char** args,const std::string& catalog,unsigned seed) {
        b63_handle* raw=nullptr;
        char why[512]{};
        const auto status=b63_build(args[2],args[3],args[4],args[5],args[6],seed,
                                   catalog.data(),catalog.size(),1,&raw,&info,why,sizeof(why));
        owner.reset(raw);
        if(status) throw std::runtime_error(why);
        need(raw && info.count==118 && info.n==unsigned(ode_request::active().n) && info.atoms==unsigned(ode_request::active().atoms),"B63 geometry");
        for(uint64_t i=0;i<info.count;++i) {
            b63_view v{};
            need(!b63_get(raw,i,&v) && v.data && v.owner && v.rank<=4,"B63 view");
            if(v.name[0]=='@')continue;
            Key t=v.dtype;
            at::ScalarType dt;
            if(t=="i8" || t=="int64")dt=at::kLong;
            else if(t=="f4" || t=="float32")dt=at::kFloat;
            else if(t=="int8" && Key(v.name)=="deletion_matrix")dt=at::kChar;
            else if(t=="bool")dt=at::kBool;
            else throw std::runtime_error("unexpected dtype "+t);
            D sizes;
            size_t total=c10::elementSize(dt);
            for(unsigned j=0;j<v.rank;++j){
                need(v.dims[j]>0 && v.dims[j]<=v.bytes/total,"B63 extent");
                sizes.push_back(v.dims[j]);
                total*=v.dims[j];
            }
            need(total==v.bytes && b63::valid_storage(info,v) && uintptr_t(v.data)%c10::elementSize(dt)==0,
                 "B63 storage");
            // Fields are private to this job. They die before owner.
            auto x=at::from_blob(v.data,sizes,at::TensorOptions().device(at::kCPU).dtype(dt));
            need(fields.emplace(v.name,x).second,"duplicate field");
        }
        need(fields.size()==78 && fields.at("inference_seed").item<I>()==seed,"field inventory");
    }
    Job(const Job&)=delete;
    Job& operator=(const Job&)=delete;
};
}
