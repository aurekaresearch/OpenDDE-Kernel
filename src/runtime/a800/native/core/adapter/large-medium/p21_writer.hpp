#include <cstdio>
#include "recycle.hpp"
#include "p21_cif.hpp"
#pragma once
#include "json81.hpp"
#include "b81_confidence.hpp"
#include <filesystem>
#include <fcntl.h>
#include <unistd.h>

namespace p21writer {
namespace fs=std::filesystem;
using b66::need;
using b66::Weights;
using std::string;

// Caller supplies a private parent and publishes only after a successful check.
inline void prepare(const fs::path& root,const string& name) {
    need(name.size()>0 && name.size()<=128 && name.find_first_not_of(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")==string::npos,"unsafe name");
    need(fs::create_directory(root) && fs::create_directory(root/name),"need a fresh output root");
}
inline void write_one(const fs::path& path,const string& data) {
    int fd=::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW,0600);
    need(fd>=0,"cannot create output");
    size_t pos=0;
    while(pos<data.size()) {
        auto n=::write(fd,data.data()+pos,data.size()-pos);
        if(n<0 && errno==EINTR)continue;
        if(n<=0)break;
        pos+=size_t(n);
    }
    int rc=::close(fd);
    need(rc==0 && pos==data.size(),"short output");
}
template<class Job>
inline void save(const Job& job,const fs::path& root,const string& name,unsigned seed,
                 const b66::T& coords,const b81::Result& result) {
    const auto files=p21cif::run(job,name,coords,result);
    const auto names=b81::ranks(result);
    std::fprintf(stdout,"ORDER %u %u",seed,recycle36::rounds());
    for(int k=0;k<5;++k) {
        need(result.summary_confidence.at(k).at("num_recycles").item<int64_t>()==recycle36::rounds(),"bad output cycle count");
        std::fprintf(stdout," %d",names[k].item<int>());
    }
    std::fprintf(stdout,"\n");
    const auto dir=root/name/("seed_"+std::to_string(seed))/"predictions";
    need(fs::create_directory(dir.parent_path()) && fs::create_directory(dir),"fresh seed output");
    std::set<int64_t> seen;
    json81::ordered_full(result.full_data,b81::full_keys,[&](int i,const string& payload){
        auto rank=names[i].item<int64_t>();
        need(rank>=0 && rank<5 && seen.insert(rank).second,"sample rank");
        write_one(dir/(name+"_sample_"+std::to_string(rank)+".cif"),files.at(i));
        string end="_sample_"+std::to_string(rank)+".json";
        write_one(dir/(name+"_summary_confidence"+end),
                  json81::dump(result.summary_confidence.at(i),b81::summary_keys,true));
        write_one(dir/(name+"_full_data"+end),payload);
    });
}
}
