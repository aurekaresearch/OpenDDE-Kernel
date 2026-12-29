// Included once at the end of the input translation unit.
#include "geometry.hpp"
namespace ode_request {
namespace {
using b57::check;
uint32_t seed_value(std::string_view s){
    uint32_t value=0;
    const auto [last,err]=std::from_chars(s.data(),s.data()+s.size(),value);
    check(err==std::errc{} && last==s.data()+s.size(),"invalid uint32 seed");
    return value;
}
std::array<uint32_t,2> request_seeds(const b57::Json& job,const char* override_pair){
    std::array<uint32_t,2> seeds{101,102};
    if(override_pair){
        std::string_view pair(override_pair);
        auto split=pair.find(',');
        domain(split!=pair.npos && pair.find(',',split+1)==pair.npos,"need exactly two seeds");
        seeds={seed_value(pair.substr(0,split)),seed_value(pair.substr(split+1))};
    }else if(job.obj.contains("modelSeeds")){
        const auto& list=job.at("modelSeeds");
        domain(list.kind=='[' && list.arr.size()==2,"need two job seeds");
        for(int i=0;i<2;++i){
            const auto& elem=list.arr[i];
            check(elem.kind=='i' || elem.kind=='"',"invalid seed");
            seeds[i]=seed_value(elem.value);
        }
    }
    check(seeds[0]!=seeds[1],"duplicate seeds");
    return seeds;
}
}
Shape inspect(int argc,char** argv,bool depth_check){
    check(argc==13||argc==14,"invalid argument count");
    auto raw=b57::read(std::filesystem::canonical(argv[2]),argv[3],argv[4],1u<<20);
    auto doc=b57::Parser{raw}.parse();
    domain(doc.kind=='[' && doc.arr.size()==1,"single job required");
    const auto& job=doc.only();
    const auto name=job.at("name").str();
    check(name==argv[12] && name.size()<=128 &&
          name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")==std::string::npos,
          "unsafe or mismatched job name");
    const auto seeds=request_seeds(job,argc==14?argv[13]:nullptr);
    const auto& entries=job.at("sequences");
    domain(entries.kind=='[' && entries.arr.size()>=1 && entries.arr.size()<=2,"one or two entities required");
    unsigned chains=0;
    unsigned last_id=0;
    size_t tokens=0;
    std::string first;
    for(const auto& entry:entries.arr){
        domain(entry.obj.size()==1 && entry.obj.contains("proteinChain"),"protein only");
        const auto& p=entry.at("proteinChain");
        domain(p.obj.contains("pairedMsaPath") && p.obj.contains("unpairedMsaPath"),"two MSA files required");
        for(const auto& [k,v]:p.obj)
            domain(k=="count"||k=="id"||k=="sequence"||k=="pairedMsaPath"||k=="unpairedMsaPath"||k=="templatesPath",
                   "templates or other unsupported chain features");
        auto seq=p.at("sequence").str();
        domain(seq.size()>4 && seq.find_first_not_of("ACDEFGHIKLMNPQRSTVWY")==std::string::npos,"standard amino acids only");
        auto count=p.at("count").value;
        domain(count=="1" || count=="2","copy count");
        const unsigned copies=unsigned(count[0]-'0');
        tokens+=copies*seq.size();
        domain(tokens && tokens<=uint64_t(INT32_MAX)/512/tokens,"pair index capacity");
        domain(first!=seq,"repeated sequence as a separate entity");
        first=seq;
        domain(p.at("pairedMsaPath").str()!=p.at("unpairedMsaPath").str(),"shared MSA path");
        if(p.obj.contains("id")){
            const auto& ids=p.at("id");
            check(ids.kind=='[' && ids.arr.size()==copies,"invalid chain identifiers");
            for(unsigned j=0;j<copies;++j){
                const auto id=ids.arr[j].str();
                domain(id.size()==1 && id[0]>='A' && id[0]<='Z' &&
                       unsigned(id[0])>last_id,"non-increasing or unsupported chain identifiers");
                last_id=unsigned(id[0]);
            }
        }else{
            domain(!chains || last_id==unsigned('A'+chains-1),"mixed explicit chain labels");
            last_id=unsigned('A'+chains+copies-1);
        }
        chains+=copies;
        domain(chains<=2,"more than two chains");
    }
    std::ifstream file(argv[7],std::ios::binary);
    std::string cat(15898,'\0');
    check(file.read(cat.data(),cat.size()) && file.peek()==EOF &&
          b57::sha(cat)=="b2e574a3aa33161966e437e0f3d962c16c6bad8c1bce907ac7d89fd5848fbc42","residue catalogue");
    auto db=b59::parse(cat);
    b59::Layout layout(doc);
    Shape result{int(layout.sequence.size()),0,0,int(layout.names.size()),seeds};
    for(size_t i=0;i<layout.sequence.size();++i){
        char aa=layout.sequence[i];
        result.m+=aa=='G'?1:2;
        for(const auto& atom:db.at(aa).atoms)
            result.atoms+=(layout.last(i)||atom.name!="OXT");
    }
    if(depth_check){
        const auto root=std::filesystem::canonical(argv[2]);
        const std::array<std::string,3> pins{argv[4],argv[5],argv[6]};
        if(result.family()=="medium")(void)b59::verified_msa(root,layout,pins);
        else (void)result.sampled_depth(b59::pool_depth(root,layout,pins));
    }
    return result;
}
void verify_inputs(const Shape& shape,char** argv){
    std::ifstream file(argv[7],std::ios::binary);
    std::string cat(15898,'\0');
    b57::check(file.read(cat.data(),cat.size()) && file.peek()==EOF,"catalogue length");
    uint64_t depth=0;
    for(unsigned seed:shape.seeds){
        b63_info info{};b63_handle* h=nullptr;char err[512]{};
        if(b63_build(argv[2],argv[3],argv[4],argv[5],argv[6],seed,cat.data(),
                     cat.size(),1,&h,&info,err,sizeof err))throw std::runtime_error(err);
        bool valid=true;
        for(uint64_t i=0;i<info.count && valid;++i){
            b63_view v{};
            valid=!b63_get(h,i,&v) && (v.name[0]=='@' || b63::valid_storage(info,v));
        }
        b63_close(h);
        b57::check(valid,"B63 storage");
        b57::check(info.count==118 && !b63_live_bytes() && !b63_live_fields() &&
                   (!depth || depth==info.depth),"input contract");
        depth=info.depth;
        auto sampled=shape.sampled(info);
        std::cout<<"PLAN "<<seed<<" depth="<<depth<<" sampled="<<sampled<<" fields="<<info.count<<'\n';
    }
}
}
