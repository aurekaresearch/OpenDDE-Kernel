// B57, standalone C++20. Fixed-contract protein monomer MSA input stage.
// The caller owns all returned storage. No Python, accelerator, RNG or persisted features.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>
#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#else
#ifdef ODE72_CRYPTO3_ABI
extern "C" const void* EVP_sha256();
extern "C" int EVP_Digest(const void*,size_t,unsigned char*,unsigned*,const void*,void*);
#else
#include <openssl/evp.h>
#endif
#endif
namespace b57 {
using namespace std;
namespace fs = std::filesystem;
static_assert(endian::native==endian::little && sizeof(float)==4 && sizeof(double)==8);
void check(bool b, const char* msg) { if(!b) throw runtime_error(msg); }
string sha(string_view s) {
    unsigned char d[32];
#ifdef __APPLE__
    check(s.size()<=UINT32_MAX && CC_SHA256(s.data(),s.size(),d),"sha");
#else
    unsigned n=0;
    check(EVP_Digest(s.data(),s.size(),d,&n,EVP_sha256(),nullptr)==1 && n==32,"sha");
#endif
    char h[65];for(int i=0;i<32;++i)snprintf(h+2*i,3,"%02x",d[i]);
    return h;
}
// A deliberately restricted grammar: only objects, arrays, unsigned integers
// and UTF-8 strings without ASCII controls. No coercion.
struct Json {
    char kind{};
    map<string,Json> obj;
    vector<Json> arr;
    string value;
    const Json& at(const char* key) const { return obj.at(key); }
    const Json& only() const { check(kind=='[' && arr.size()==1,"expected singleton"); return arr.front(); }
    string str() const { check(kind=='"' && !value.empty(),"expected string"); return value; }
    void allow(initializer_list<string_view> names) const {
        check(kind=='{',"expected object");
        for(const auto& [k,v]:obj)check(find(names.begin(),names.end(),k)!=names.end(),"unhandled field");
    }
};
struct Parser {
    string_view text;
    size_t pos=0, nodes=0;
    char peek() {
        pos=text.find_first_not_of(" \r\n\t",pos);
        if(pos==text.npos)pos=text.size();
        return pos<text.size()?text[pos]:0;
    }
    bool accept(char c){ if(peek()!=c)return false; ++pos; return true; }
    string quoted(){
        check(accept('"'),"quote"); string s;
        while(pos<text.size()){
            char c=text[pos++];
            if(c=='"')return s;
            unsigned cp=static_cast<unsigned char>(c);
            if(c=='\\'){
                check(pos<text.size(),"escape");
                c=text[pos++];
                if(c!='u'){
                    check(c=='"'||c=='/'||c=='\\',"unsupported escape");
                    s+=c;continue;
                }
                auto hex4=[&]{
                    unsigned v=0;
                    for(int i=0;i<4;++i){
                        check(pos<text.size(),"short Unicode escape");
                        char h=text[pos++];
                        int d=h>='0'&&h<='9'?h-'0':h>='A'&&h<='F'?h-'A'+10:
                              h>='a'&&h<='f'?h-'a'+10:-1;
                        check(d>=0,"Unicode escape");
                        v=v*16+unsigned(d);
                    }
                    return v;
                };
                cp=hex4();
                if(cp>=0xd800 && cp<=0xdbff){
                    check(text.substr(pos,2)=="\\u","missing surrogate");
                    pos+=2;
                    unsigned low=hex4();
                    check(low>=0xdc00 && low<=0xdfff,"invalid surrogate");
                    cp=0x10000+((cp-0xd800)<<10)+(low-0xdc00);
                }
            }else if(cp>=128){
                check(cp>=0xc2 && cp<=0xf4,"UTF-8 lead");
                const unsigned tail=cp<0xe0?1:cp<0xf0?2:3;
                cp&=0x3f>>tail;
                for(unsigned i=0;i<tail;++i){
                    check(pos<text.size(),"short UTF-8");
                    unsigned byte=static_cast<unsigned char>(text[pos++]);
                    check((byte&0xc0)==0x80,"UTF-8 continuation");
                    cp=cp*64+(byte&63);
                }
                check(cp>=(tail==1?128u:tail==2?2048u:65536u),"overlong UTF-8");
            }
            check(cp>=32 && cp!=127 && cp<=0x10ffff && (cp<0xd800||cp>0xdfff),"invalid scalar");
            // Decode before duplicate-key and canonical path checks. No normalization.
            if(cp<128){s+=char(cp);continue;}
            unsigned tail=cp<2048?1:cp<65536?2:3;
            s+=char((tail==1?0xc0:tail==2?0xe0:0xf0)|(cp>>(6*tail)));
            while(tail){--tail;s+=char(0x80|((cp>>(6*tail))&63));}
        }
        throw runtime_error("truncated");
    }
    Json parse(int depth=0){
        check(depth<12 && ++nodes<=1024,"complexity");
        Json x;x.kind=peek();
        if(accept('{')){
            if(!accept('}')){
                do{
                    auto k=quoted();check(accept(':'),"colon");
                    check(x.obj.emplace(k,parse(depth+1)).second,"duplicate key");
                }while(accept(','));
                check(accept('}'),"brace");
            }
        }else if(accept('[')){
            if(!accept(']')){
                do{x.arr.push_back(parse(depth+1));}while(accept(','));
                check(accept(']'),"bracket");
            }
        }else if(x.kind=='"') x.value=quoted();
        else{
            auto a=pos;
            while(pos<text.size()&&text[pos]>='0'&&text[pos]<='9')++pos;
            check(pos>a && pos-a<=10 && (pos==a+1 || text[a]!='0'),"integer");
            x.value=string(text.substr(a,pos-a));x.kind='i';
        }
        if(!depth){peek();check(pos==text.size(),"trailing input");}
        return x;
    }
};
struct Job {
    string query,paired,unpaired;
    explicit Job(const Json& doc) {
        const auto& j=doc.only();
        j.allow({"name","assembly_id","modelSeeds","sequences"});
        const auto& entry=j.at("sequences").only();
        entry.allow({"proteinChain"});
        const auto& p=entry.at("proteinChain");
        p.allow({"id","sequence","count","pairedMsaPath","unpairedMsaPath","templatesPath"});
        check(p.at("count").kind=='i' && p.at("count").value=="1","monomer only");
        if(p.obj.contains("id"))p.at("id").only().str();
        query=p.at("sequence").str();
        check(query.size()>4&&query.size()<=8192&&query.find_first_not_of("ACDEFGHIKLMNPQRSTVWY")==string::npos,"unsupported query");
        paired=p.at("pairedMsaPath").str();unpaired=p.at("unpairedMsaPath").str();
        check(paired!=unpaired,"ambiguous MSA paths");
    }
};
// Explicit fixture root only. /sharedata/ is an input namespace, not permission to
// read arbitrary absolute paths. Assumes immutable trusted files under the root.
string read(const fs::path& root, string rel, string_view expected, size_t limit){
    const bool logical=rel.starts_with("/sharedata/"); if(logical)rel.erase(0,11);
    fs::path r(rel);
    check(!rel.empty() && (!logical || !r.is_absolute()),"invalid path");
    for(const auto& c:r)check(c!="..","parent");
    auto p=fs::canonical(root/r);
    auto back=p.lexically_relative(root);
    check(!back.empty()&&*back.begin()!=".."&&fs::is_regular_file(p),"outside root");
    size_t n=fs::file_size(p);check(n<=limit,"file too large");
    ifstream f(p,ios::binary);string s(n,'\0');
    check(f.read(s.data(),n)&&f.peek()==EOF&&sha(s)==expected,"file digest");
    return s;
}
constexpr int id(char c){
    constexpr int codes[]={0,3,4,3,6,13,7,8,9,20,11,10,12,2,20,14,5,1,15,16,4,19,17,20,18,6};
    return c=='-'?31:(c>='A'&&c<='Z'?codes[c-'A']:-1);
}
struct Fasta {
    size_t total=0;
    vector<string> rows;
    unordered_set<string> seen;
    void take(string_view raw){
        string row; bool header=false;
        auto save=[&]{
            if(!header)return;
            check(!row.empty()&&++total<=1000000,"bad row");
            string key; key.reserve(row.size());
            for(char c:row)if(c<'a'||c>'z')key+=c;
            if(seen.insert(std::move(key)).second)rows.emplace_back(std::move(row));
            row.clear();
        };
        while(!raw.empty()){
            auto n=raw.find_first_of("\r\n");auto s=raw.substr(0,n);
            raw.remove_prefix(n==raw.npos?raw.size():n+1);
            while(!s.empty()&&(s.front()==' '||s.front()=='\t'))s.remove_prefix(1);
            while(!s.empty()&&(s.back()==' '||s.back()=='\t'))s.remove_suffix(1);
            if(s.empty()||s.front()=='#')continue;
            if(s.front()=='>'){save();header=true;}
            else{
                check(header,"missing header");
                for(char c:s)check(c>=32&&c<=126,"invalid sequence byte");
                row+=s;
            }
        }
        save();
    }
};

// Final types at data_type_transform, before any MSA draw. The host contract
// is a standard, unmodified monomer with CA columns 1..N in residue order.
struct Inputs {
    size_t tokens{}, pair_rows{}, raw_rows{}, unique_rows{}, depth{};
    vector<int64_t> msa;
    vector<uint8_t> mask;
    vector<int8_t> del;
    vector<float> value,has,profile,mean;
    int64_t paired=1, unpaired=0, rna=1, inference_seed=0;
    template<class Sink> void views(Sink sink) const {
        auto plane=[&](const char* name,const char* dtype,const auto& data){
            check(data.size()==depth*tokens,"plane");
            sink(name,dtype,vector<size_t>{depth,tokens},data.data(),data.size()*sizeof(data[0]));
        };
        plane("msa","int64",msa);plane("msa_mask","bool",mask);
        plane("deletion_matrix","int8",del);plane("deletion_value","float32",value);
        plane("has_deletion","float32",has);
        sink("profile","float32",vector<size_t>{tokens,32},profile.data(),profile.size()*sizeof(float));
        sink("deletion_mean","float32",vector<size_t>{tokens},mean.data(),mean.size()*sizeof(float));
        auto scalar=[&](const char* name,const int64_t& x){
            sink(name,"int64",vector<size_t>{},&x,sizeof x);
        };
        scalar("prot_unpaired_num_alignments",unpaired);scalar("prot_unpair_num_alignments",unpaired);
        scalar("prot_paired_num_alignments",paired);scalar("prot_pair_num_alignments",paired);
        scalar("rna_unpaired_num_alignments",rna);scalar("rna_unpair_num_alignments",rna);
        scalar("rna_paired_num_alignments",rna);scalar("rna_pair_num_alignments",rna);
        scalar("inference_seed",inference_seed);
    }
};
array<float,128> value_table(){
    array<float,128> out{};
    for(int i=0;i<128;i++)out[i]=float(atan(double(i)/3.0)*(2.0/numbers::pi));
    return out;
}
Inputs assemble(const Job& j,string_view paired,string_view unpaired,int64_t seed){
    Inputs a; a.inference_seed=seed;
    Fasta f;f.take(paired);a.pair_rows=f.total;f.take(unpaired);
    const auto n=j.query.size();a.tokens=n;a.raw_rows=f.total;a.unique_rows=f.rows.size();
    check(!f.rows.empty() && size_t(count_if(f.rows[0].begin(),f.rows[0].end(),[](char c){return id(c)>=0;}))==n,"query width");
    a.depth=min<size_t>(16384,1+a.unique_rows);
    a.unpaired=a.depth-1;
    const size_t elements=n*a.depth;
    check(elements<=32u*1024u*1024u,"host budget");
    a.msa.resize(elements);a.del.resize(elements);a.mask.assign(elements,1);
    a.value.resize(elements);a.has.resize(elements);a.mean.resize(n);a.profile.resize(n*32);
    vector<uint64_t> counts(n*32),sum(n);
    auto val=value_table();
    for(size_t c=0;c<n;++c)a.msa[c]=id(j.query[c]); // paired placeholder before unpaired rows
    size_t row=0;
    for(const auto& s:f.rows){
        ++row;
        size_t col=0;uint64_t insert=0;
        auto emit=[&](int code){
            ++counts[32*col+code];sum[col]+=insert;
            if(row<a.depth){
                size_t t=row*n+col;int d=int(min<uint64_t>(insert,127));
                a.msa[t]=code;a.del[t]=int8_t(d);a.value[t]=val[d];a.has[t]=float(d>0);
            }
            ++col;insert=0;
        };
        for(char c:s){
            if(col==n)break;
            int code=id(c);
            if(code<0)++insert;else emit(code);
        }
        insert=0;while(col<n)emit(0);
    }
    for(size_t i=0;i<n;++i)a.mean[i]=float(double(sum[i])/a.unique_rows);
    for(size_t i=0;i<counts.size();++i)a.profile[i]=float(double(counts[i])/a.unique_rows);
    return a;
}
Inputs load(fs::path root,string file,array<string,3> pins,int64_t seed){
    root=fs::canonical(root);
    auto json=read(root,file,pins[0],1u<<20);
    Job j(Parser{json}.parse());
    auto p=read(root,j.paired,pins[1],1u<<27);
    auto u=read(root,j.unpaired,pins[2],1u<<27);
    return assemble(j,p,u,seed);
}
} // b57
#ifndef B57_LIBRARY
int main(int argc,char**argv) try{
    using namespace b57;
    if(argc==2 && string_view(argv[1])=="values"){
        auto tab=value_table();cout<<sha({reinterpret_cast<const char*>(tab.data()),sizeof tab})<<"\n";
        return 0;
    }
    check(argc==7,"usage: b57 ROOT JOB JOB_SHA PAIR_SHA UNPAIR_SHA SEED");
    string seed=argv[6];auto num=stoll(seed);check(num>=0&&num<=UINT32_MAX&&seed==to_string(num),"seed override");
    auto a=load(argv[1],argv[2],{argv[3],argv[4],argv[5]},num);
    cout<<"B57 "<<a.tokens<<" "<<a.pair_rows<<" "<<a.raw_rows<<" "<<a.unique_rows<<" "<<a.depth<<"\n";
    a.views([](const char* key,const char* dtype,const vector<size_t>& shape,const void* ptr,size_t bytes){
        cout<<key<<" "<<dtype<<" "<<bytes;
        for(size_t d:shape)cout<<" "<<d;
        cout<<"\n";cout.write(static_cast<const char*>(ptr),bytes);
    });
    cout.flush();check(bool(cout),"output");return 0;
}catch(const std::exception& e){std::cerr<<"declined: "<<e.what()<<"\n";return 2;}
#endif
