// Standalone: clang++ -std=c++20 -O3 -Wall -Wextra -Werror b47.cpp -o b47
// Consumers: link this TU with -DB47_LIBRARY and include only b47.hpp.
#include "b47.hpp"
#include <cstdlib>
#include <map>
#include <utility>
// Reuse the exact immutable release reader without modifying its original CLI.
#define B47_READER_ONLY
#include "a44.cpp"
#undef B47_READER_ONLY

namespace b47 {
std::string digest_bytes(std::string_view bytes) { return sha(bytes); }
struct Directory::Archive {
    Map mapping;
    // The only owned metadata. Map nodes and mmap-backed names have Archive
    // lifetime. The 48 per-layer maps below are secondary indices.
    map<View,Tensor> all;
    array<map<View,const Tensor*>,layers> tensors;
    explicit Archive(const char* path) {
        mapping.open_ck(path);
        Digest signature;
        size_t found=0;
        constexpr View stem="pairformer_stack.blocks.";
        for(auto& parsed:parse(mapping.data)) {
            View key=parsed.name;
            auto [pos,fresh]=all.emplace(key,std::move(parsed));
            ok(fresh,"duplicate full name");
            const auto& t=pos->second;
            signature.add(schema(t));
            ok(uintptr_t(t.bf16.data())%64==0,"alignment");
            if (!t.name.starts_with(stem)) continue;
            View s=t.name.substr(stem.size());
            auto dot=s.find('.');
            ok(dot==1||dot==2,"block key");
            unsigned i=0;
            for(char c:s.substr(0,dot)){
                ok(c>='0' && c<='9',"block number");
                i=i*10+c-'0';
            }
            ok(i<layers && s.substr(0,dot)==to_string(i),"block index");
            ok(tensors[i].emplace(s.substr(dot+1),&t).second,"duplicate role");
            ++found;
        }
        ok(signature.hex()=="d8a5c2dad57c5da9b96bac5577a0b34199508cda65e172391f3a8070721c86ab","schema");
        ok(all.size()==4483,"release count");
        ok(found==layers*57,"trunk count");
        for(auto& block:tensors) ok(block.size()==57,"layer count");
    }
};

void Directory::authenticate()const{
    ok(bool(owner) && owner->mapping.identity.valid(),"release verification not started");
    owner->mapping.identity.get();
}
Directory::Directory(const char* path) : owner(make_shared<Archive>(path)) {}
vector<string> Directory::names() const {
    ok(bool(owner),"directory closed");
    vector<string> result;
    result.reserve(owner->all.size());
    for(const auto& item:owner->all) result.emplace_back(item.first);
    return result;
}
Weight Directory::named(View name) const {
    ok(bool(owner),"directory closed");
    const auto& t=owner->all.at(name);
    return {string(t.name),t.shape,size_t(t.bf16.data()-owner->mapping.data.data()),
            t.bf16.size(),shared_ptr<const char>(owner,t.bf16.data())};
}
Weight Directory::get(unsigned i, View suffix) const {
    ok(owner && i<layers,"invalid layer");
    const auto& t=*owner->tensors[i].at(suffix);
    return {string(suffix),t.shape,size_t(t.bf16.data()-owner->mapping.data.data()),
            t.bf16.size(),shared_ptr<const char>(owner,t.bf16.data())};
}
vector<Weight> Directory::original(unsigned i) const {
    ok(owner && i<layers,"invalid layer");
    vector<Weight> result;
    for(auto& [key,t]:owner->tensors[i]) result.push_back(get(i,key));
    return result;
}

enum Mode { TA, TM, PT };
struct Group {
    Mode mode;
    string name;
    vector<const char*> input;
    unsigned rows() const {return mode==PT ? 4096 : 2048;}
    // Row in ordinary37 -> release matrix and row within it.
    const char* row(unsigned r) const {
        unsigned src,index;
        if(mode==TA) {src=r/32%4;index=(r/128)*32+r%32;}
        else if(mode==TM) {src=(r/1024)*2+r%2;index=r/2%512;}
        else {src=r%2;index=r/2;}
        return input[src]+index*1024;
    }
    unsigned permute(unsigned r) const {
        if(mode==TA)return r/32*32+r/2%4*8+r/8%4*2+r%2;
        if(mode==TM)return r/16*16+r%8*2+r/8%2;
        return r/64*64+r/2%4*16+r/8%8*2+r%2;
    }
    void write(char* dst, Layout how) const {
        if(how==Layout::ordinary37) {
            for(unsigned r=0;r<rows();++r) memcpy(dst+r*1024,row(r),1024);
            return;
        }
        // B41 direct from model BF16: no intermediate ordinary37 or FP32.
        for(unsigned tile=0;tile<rows()/128;++tile) {
            array<const char*,128> src;
            for(unsigned r=0;r<128;++r) src[r]=row(tile*128+permute(r));
            for(unsigned panel=0;panel<16;++panel) {
                for(unsigned r=0;r<128;++r) {
                    auto base=src[r]+panel*64;
                    for(unsigned c=0;c<4;++c) {
                        memcpy(dst,base+16*(c^(r/2%4)),16);
                        dst+=16;
                    }
                }
            }
        }
    }
};

Layer Directory::prepare(unsigned i, Layout how) const {
    ok(owner && i<layers,"invalid layer");
    ok(how==Layout::ordinary37||how==Layout::panel41,"invalid layout");
    Layer result{how,i,{},{}};
    shared_ptr<char> slab(static_cast<char*>(aligned_alloc(64,slab_bytes)),free);
    ok(bool(slab),"slab allocation");
    size_t off=0;
    set<string> used;
    auto add=[&](Mode mode,string role,string prefix,initializer_list<View> labels) {
        Group g{mode,role,{}};
        for(auto label:labels) {
            string key=prefix+string(label)+".weight";
            auto w=get(i,key);
            ok(used.insert(key).second && w.shape==vector<unsigned>{mode==PT?2048u:512u,512u},"source");
            g.input.push_back(w.data.get());
        }
        ok(g.input.size()==(mode==PT?2:4),"arity");
        const size_t bytes=g.rows()*1024;
        ok(bytes<=slab_bytes-off,"slab bounds");
        char* dst=slab.get()+off;
        g.write(dst,how);
        auto shape=how==Layout::ordinary37?vector<unsigned>{g.rows(),512}:vector<unsigned>{g.rows()/128,16,512,8};
        result.packed.push_back({role,shape,off,bytes,shared_ptr<const char>(slab,dst)});
        off+=bytes;
    };
    for(auto side:{"out","in"})
        add(TM,string("tm.")+side+".pg",string("tri_mul_")+side+".linear_",{"a_p","a_g","b_p","b_g"});
    for(auto side:{"start","end"})
        add(TA,string("ta.")+side+".kvqg",string("tri_att_")+side+".mha.linear_",{"k","v","q","g"});
    add(PT,"pt.ab","pair_transition.linear_no_bias_",{"a","b"});
    for(auto& w:original(i)) if(!used.count(w.role)) result.retained.push_back(std::move(w));
    ok(used.size()==18 && off==slab_bytes && result.retained.size()==39,"coverage");
    return result;
}
} // namespace b47

#ifndef B47_LIBRARY
static void emit47(unsigned i,const b47::Weight& t,const char* layout){
    size_t bytes=2;
    string dims;
    for(auto d:t.shape){bytes*=d;if(!dims.empty())dims+="x";dims+=to_string(d);}
    ok(t.size==bytes && uintptr_t(t.data.get())%64==0,"output type");
    printf("%u\t%s\t%s\t%s\t%zu\t%zu\t%s\n",i,layout,t.role.c_str(),dims.c_str(),t.offset,bytes,
           sha(View(t.data.get(),t.size)).c_str());
}
int main(int argc,char** argv){
    try{
        ok(argc==3 && (View(argv[1])=="--ordinary"||View(argv[1])=="--panel"||View(argv[1])=="--check"
                    ||View(argv[1])=="--stream-check"),"mode");
        using namespace b47;
        const View mode=argv[1];
        Directory dir(argv[2]);
        if(mode=="--stream-check"){
            Digest stream;
            size_t total=0;
            unsigned groups=0;
            for(unsigned i=0;i<Directory::layers;++i){
                auto layer=dir.prepare(i,Layout::panel41);
                for(const auto& t:layer.packed){
                    stream.add(View(t.data.get(),t.size));
                    total+=t.size;
                    ++groups;
                }
            }
            const auto digest=stream.hex();
            ok(groups==240 && total==603979776 &&
               digest=="78beb06b1971cee42d12d2a86fafffca221a5251e88fb24e4d70a3d3f2c2beb6",
               "stream layout mismatch");
            printf("%u %zu %s\n",groups,total,digest.c_str());
            ok(!fflush(stdout),"stream write");
            return 0;
        }
        if(mode=="--check"){
            int rejected=0;
            auto bad=[&](auto fn){try{fn();}catch(const runtime_error&){++rejected;}};
            bad([&]{dir.prepare(48,Layout::panel41);});
            bad([&]{dir.original(48);});
            bad([&]{dir.prepare(0,static_cast<Layout>(9));});
            try{dir.get(0,"tri_att_start.linear_q.weight");}catch(const out_of_range&){++rejected;}
            ok(rejected==4,"guard");
        }
        for(unsigned i=0;i<Directory::layers;++i){
            if(mode=="--check") for(auto& t:dir.original(i)) emit47(i,t,"raw");
            for(auto how:{Layout::ordinary37,Layout::panel41}) {
                if((how==Layout::ordinary37 && mode=="--panel")||(how==Layout::panel41 && mode=="--ordinary"))continue;
                auto layer=dir.prepare(i,how);
                const auto* name=how==Layout::ordinary37?"ordinary37":"panel41";
                auto first=layer.packed.front().data.get();
                for(auto& t:layer.packed){
                    ok(t.data.get()==first+t.offset,"slab gap");
                    emit47(i,t,name);
                }
                for(auto& t:layer.retained){
                    auto original=dir.get(i,t.role);
                    ok(t.data.get()==original.data.get() && t.offset==original.offset,"not zero-copy");
                    if(mode!="--check" || how==Layout::ordinary37)emit47(i,t,"retained");
                }
            }
        }
        ok(!fflush(stdout),"catalog write");
        return 0;
    }catch(const exception& e){fprintf(stderr,"B47 reject: %s\n",e.what());return 2;}
}
#endif
