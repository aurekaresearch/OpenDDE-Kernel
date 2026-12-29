// Own each view independently; zero padding is explicitly materialized.
// No borrowed std::vector data survives without moving or copying its owner.
#include "b63.h"
#include <atomic>
#include <memory>
#include <cstring>
#include <vector>
#include <string>
#include <stdexcept>
namespace b63 {
using namespace std;
static atomic<uint64_t> bytes{0},fields{0};
struct Block {
    b63_view v{};
    atomic<uint64_t> refs{1};
    shared_ptr<void> data;
    Block(){++fields;}
    ~Block(){bytes-=v.bytes;--fields;}
    Block(const Block&)=delete;
    Block& operator=(const Block&)=delete;
};
struct Drop {
    void operator()(Block* b)const noexcept {
        if(b && b->refs.fetch_sub(1,memory_order_acq_rel)==1)delete b;
    }
};
}
struct b63_handle {
    b63_info info{};
    std::vector<std::unique_ptr<b63::Block,b63::Drop>> items;
    explicit b63_handle(){items.reserve(128);}
    void own(const std::string& key,const std::string& type,const std::vector<size_t>& shape,
             void* ptr,size_t length,std::shared_ptr<void> storage,bool moved) {
        if(key.size()>=48||type.size()>=12||shape.size()>4||!ptr||!length||!storage)
            throw std::runtime_error("invalid descriptor");
        std::unique_ptr<b63::Block,b63::Drop> b(new b63::Block);
        b->data=std::move(storage);
        auto& v=b->v;
        std::memcpy(v.name,key.c_str(),key.size()+1);
        std::memcpy(v.dtype,type.c_str(),type.size()+1);
        v.rank=shape.size();
        for(size_t i=0;i<shape.size();++i)v.dims[i]=shape[i];
        v.owner=b.get();v.data=ptr;v.bytes=length;
        b63::bytes+=length;
        items.push_back(std::move(b));
        info.count=items.size();info.owned_bytes+=length;
        if(moved)info.moved_bytes+=length;
    }
};
extern "C" {
int b63_get(const b63_handle *h,uint64_t i,b63_view *v){
    if(!v)return 1;
    *v={};
    if(!h||i>=h->items.size())return 1;
    *v=h->items[i]->v;return 0;
}
void b63_retain(void *owner){
    if(owner)static_cast<b63::Block*>(owner)->refs.fetch_add(1,std::memory_order_relaxed);
}
void b63_release(void *owner){b63::Drop{}(static_cast<b63::Block*>(owner));}
void b63_close(b63_handle *h){delete h;}
uint64_t b63_live_bytes(){return b63::bytes.load();}
uint64_t b63_live_fields(){return b63::fields.load();}
}

// B59: full standard monomer input prototype, using B57 and B58 unchanged.
// Generic CCD catalogue supplied separately, never per-job features or RNG.
#define main b58_probe_entry
#include "b58.cpp"
#undef main
#include <numeric>
#include <span>
#include <charconv>
namespace b59 {
using namespace std;
using b57::check;
using b58::Point;
using I=int64_t;
using L=vector<I>;
using F=vector<float>;
using B=vector<uint8_t>;
using Dim=vector<size_t>;
using Bond=array<uint32_t,3>;
static_assert(sizeof(Bond)==12);

// 32-bit MT19937 with single-word array initialization (Python positive int).
// sample(population of one, k=1) accepts a zero top bit, rejects a one.
struct SampleRng {
    array<uint32_t,624> state{};
    size_t cursor=624, draws=0;
    explicit SampleRng(uint32_t seed){
        state[0]=19650218;
        auto mix=[](uint32_t v){return v^(v>>30);};
        for(size_t i=1;i<624;++i)state[i]=1812433253u*mix(state[i-1])+i;
        size_t i=1;
        for(size_t k=0;k<1247;++k){
            bool first=k<624;
            uint32_t c=first?1664525u:1566083941u;
            state[i]=(state[i]^(mix(state[i-1])*c))+(first?seed:-uint32_t(i));
            if(++i==624){state[0]=state.back();i=1;}
        }
        state[0]=1u<<31;
    }
    uint32_t next(){
        if(cursor==624){
            for(size_t i=0;i<624;++i){
                uint32_t v=(state[i]&0x80000000u)|(state[(i+1)%624]&0x7fffffffu);
                state[i]=state[(i+397)%624]^(v>>1)^((v&1)?0x9908b0dfu:0u);
            }
            cursor=0;
        }
        ++draws;
        uint32_t v=state[cursor++];
        v^=v>>11;v^=(v<<7)&0x9d2c5680u;v^=(v<<15)&0xefc60000u;
        return v^(v>>18);
    }
    void one(){while(next()>>31){}}
};
struct Residue {
    string code;
    vector<b58::Atom> atoms;
    vector<Point> coord;
    vector<Bond> bonds;
};
using Catalog=map<char,Residue>;
Catalog parse(string_view bytes){
    auto sep=bytes.find("\nTOPOLOGY\n");
    check(sep!=string_view::npos,"catalogue version");
    istringstream first(string(bytes.substr(0,sep+1)));
    auto refs=b58::catalogue(first);
    istringstream f(string(bytes.substr(sep+10)));
    Catalog db;
    for(auto& [letter,atoms]:refs){
        auto& r=db[letter];
        r.atoms=std::move(atoms);
        char key;
        size_t count;
        check(bool(f>>key>>r.code>>count)&&key==letter&&r.code.size()==3&&count<=32,"amino acid");
        for(size_t j=0;j<r.atoms.size();++j){
            string name;
            check(bool(f>>name)&&name==r.atoms[j].name,"atom order");
            Point p{};
            for(auto& v:p){
                uint32_t bits;check(bool(f>>bits),"coord");v=bit_cast<float>(bits);
                check(isfinite(v),"coordinate");
            }
            r.coord.push_back(p);
        }
        for(size_t i=0;i<count;++i){
            Bond b{};
            check(bool(f>>b[0]>>b[1]>>b[2])&&b[0]<b[1]&&b[1]<r.atoms.size()&&b[2]>0,"bond");
            r.bonds.push_back(b);
        }
    }
    f>>ws;check(f.eof(),"catalogue trailing");
    return db;
}

// Ordered protein entities. Coordinates are generated per physical residue,
// while leaving-group selection runs once per entity, before copies are made.
struct Layout {
    string sequence;
    vector<string> names;
    L residue,asym,entity,sym;
    vector<b57::Job> jobs;

    explicit Layout(const b57::Json& doc) {
        const auto& seqs=doc.only().at("sequences");
        check(seqs.kind=='[' && !seqs.arr.empty() && seqs.arr.size()<=2,"entity count");
        for(const auto& e:seqs.arr) {
            const auto& p=e.at("proteinChain");
            p.allow({"id","count","sequence","pairedMsaPath","unpairedMsaPath","templatesPath"});
            
            b57::Json automatic;
            automatic.kind='[';
            for(size_t k=0;k<2;++k)if(p.at("count").value==to_string(k+1)){
                for(size_t j=0;j<=k;++j){
                    auto& id=automatic.arr.emplace_back();
                    id.kind='"';id.value=string(1,char('A'+names.size()+j));
                }
            }
            const auto& ids=p.obj.contains("id")?p.at("id"):automatic;
            check(ids.kind=='[' && !ids.arr.empty() && names.size()+ids.arr.size()<=26 &&
                  p.at("count").kind=='i' && p.at("count").value==to_string(ids.arr.size()),"copy count");
            check(seqs.arr.size()==1||ids.arr.size()==1,"mixed copy counts");
            // Reuse the strict per-entity parser, preserving all path checks.
            auto one=doc;
            one.arr.at(0).obj.at("sequences").arr={e};
            auto& fields=one.arr.at(0).obj.at("sequences").arr.at(0).obj.at("proteinChain").obj;
            fields.at("count").value="1";
            fields["id"]=ids;fields.at("id").arr.resize(1);
            auto& j=jobs.emplace_back(one);
            check(jobs.size()==1||j.query!=jobs.front().query,"duplicate entity");
            for(size_t copy=0;copy<ids.arr.size();++copy) {
                const auto tag=ids.arr[copy].str();
                check(tag.size()==1 && tag[0]>='A' && tag[0]<='Z' &&
                      (names.empty() || names.back()<tag),"invalid chain labels");
                check((sequence.size()+j.query.size()) && (sequence.size()+j.query.size())<=uint64_t(INT32_MAX)/512/(sequence.size()+j.query.size()),"pair index extent");
                sequence+=j.query;
                for(size_t i=0;i<j.query.size();++i) {
                    residue.push_back(i+1); asym.push_back(names.size());
                    entity.push_back(jobs.size()-1); sym.push_back(copy);
                }
                names.push_back(tag);
            }
        }
    }
    bool start(size_t t)const{return residue[t]==1;}
    bool last(size_t t)const{return t+1==sequence.size()||start(t+1);}
};

struct Columns {
    vector<string> name,entity_text;
    L residue,asym,entity,copy,sym,local_atom;
    vector<int32_t> mol_entity;
    void add(const Layout& l,size_t t) {
        local_atom.push_back(asym.empty()||l.asym[t]!=asym.back()?0:local_atom.back()+1);
        residue.push_back(l.residue[t]);asym.push_back(l.asym[t]);
        entity.push_back(l.entity[t]);sym.push_back(l.sym[t]);copy.push_back(l.sym[t]+1);
        mol_entity.push_back(int32_t(l.entity[t]));entity_text.push_back(to_string(l.entity[t]+1));
        name.push_back(l.names.at(l.asym[t]));
    }
};

template<class T>void repeat_columns(vector<T>& v,size_t width,size_t copies){
    check(width && v.size()%width==0,"MSA layout");
    size_t rows=v.size()/width;
    v.resize(v.size()*copies);
    // Backwards expansion leaves all earlier source rows intact.
    for(size_t r=rows;r--;) {
        auto first=v.begin()+r*width;
        for(size_t c=copies;c--;) {
            auto out=v.begin()+(r*copies+c)*width;
            if(out!=first)copy_n(first,width,out);
        }
    }
}
b57::Inputs homomer(const b57::Job& j,const string& p,const string& u,uint32_t seed,size_t copies) {
    auto a=b57::assemble(j,p,u,seed);
    check(a.depth*a.tokens*copies<=32*1024*1024,"MSA budget");
    if(copies>1) {
        repeat_columns(a.msa,a.tokens,copies);repeat_columns(a.mask,a.tokens,copies);
        repeat_columns(a.del,a.tokens,copies);repeat_columns(a.value,a.tokens,copies);
        repeat_columns(a.has,a.tokens,copies);repeat_columns(a.profile,a.tokens*32,copies);
        repeat_columns(a.mean,a.tokens,copies);
        a.tokens*=copies;
    }
    return a;
}

// Include inside namespace b59. Independent two-column row join, using B57's
// alphabet and first-seen pool. Caller checks count=1, distinct entity/chain
// identities, aligned residue order and the stock pair-as-unpair policy.
// Ambiguous species sorting fails closed; no linked NumPy sort assumptions.
namespace pair65 {
inline string species(string_view s) {
    size_t p=s.find_first_not_of(" \t");
    if(p==s.npos)return {};
    s.remove_prefix(p);
    if(s.starts_with("UniRef100_")){
        s.remove_prefix(10);
        auto k=s.find('_');
        if(k==0||k==s.npos)return {};
        s.remove_prefix(k+1);
        return string(s.substr(0,s.find_first_of("_/")));
    }
    if(!(s.starts_with("sp|")||s.starts_with("tr|")))return {};
    s.remove_prefix(3);
    auto run=[&](bool only_digits){
        size_t i=0;
        while(i<s.size()&&((s[i]>='0'&&s[i]<='9')||(!only_digits&&s[i]>='A'&&s[i]<='Z')))++i;
        s.remove_prefix(i);
        return i;
    };
    size_t id=run(false);
    if(id<6||id>10)return {};
    if(s.starts_with('_')){s.remove_prefix(1);if(!run(true))return {};}
    if(!s.starts_with('|'))return {};
    s.remove_prefix(1);
    size_t name=run(false);
    if(!name||name>10||!s.starts_with('_'))return {};
    s.remove_prefix(1);
    auto tail=s;
    return string(tail.substr(0,min<size_t>(5,run(false))));
}

struct Row {
    string ids;
    vector<uint32_t> counts;
    explicit Row(const string& raw,size_t n):ids(n,0),counts(n){
        size_t k=0;uint32_t pending=0;
        for(char c:raw){
            if(k==n)break;
            int code=b57::id(c);
            if(code<0){++pending;continue;}
            ids[k]=char(code);
            counts[k++]=pending;
            pending=0;
        }
    }
    bool empty()const{return ids.find_first_not_of(char(31))==string::npos;}
};
struct Side {
    size_t n;
    vector<Row> raw;                     // original paired order, including duplicates
    map<string,vector<size_t>> by_id;
    b57::Fasta pool;                    // independent first-seen paired+unpaired
    unordered_set<string> excluded;
    Side(size_t width,string_view paired,string_view unpaired):n(width){
        check(paired.size()<=1u<<27 && unpaired.size()<=1u<<27,"pair65 bytes");
        for(auto bytes:{paired,unpaired})for(unsigned char c:bytes)
            check((c>=32&&c<=126)||c=='\n'||c=='\r'||c=='\t',"pair65 ASCII");
        pool.take(paired);
        check(pool.total>0&&pool.total*n<=size_t(8)<<20,"pair65 paired capacity");
        pool.take(unpaired);
        check(pool.rows.size()*n<=size_t(32)<<20,"pair65 pool capacity");
        string seq;
        while(!paired.empty()){
            auto end=paired.find_first_of("\r\n");
            auto line=paired.substr(0,end);
            paired.remove_prefix(end==paired.npos?paired.size():end+1);
            auto a=line.find_first_not_of(" \t");
            if(a==line.npos||line[a]=='#')continue;
            line=line.substr(a,line.find_last_not_of(" \t")-a+1);
            if(line[0]=='>'){
                if(!seq.empty()){raw.emplace_back(seq,n);seq.clear();}
                string key=species(line.substr(1));
                if(!key.empty())by_id[key].push_back(raw.size());
            }else seq+=line;
        }
        if(!seq.empty())raw.emplace_back(seq,n);
        check(!raw.empty()&&size_t(count_if(pool.rows[0].begin(),pool.rows[0].end(),
              [](char c){return b57::id(c)>=0;}))==n,"pair65 query width");
    }
};

inline void store(b57::Inputs& out,size_t offset,const Row& src) {
    static const auto value=b57::value_table();
    for(size_t j=0;j<src.ids.size();++j){
        auto t=offset+j;
        uint32_t d=min<uint32_t>(127,src.counts[j]);
        out.msa[t]=src.ids[j];out.del[t]=int8_t(d);
        out.value[t]=value[d];out.has[t]=float(d!=0);
    }
}
} // pair65

inline b57::Inputs hetero(const vector<b57::Job>& jobs,const vector<string>& paired,
                          const vector<string>& unpaired,uint32_t seed,bool depth_only=false){
    using namespace pair65;
    check(jobs.size()==2&&paired.size()==2&&unpaired.size()==2&&jobs[0].query!=jobs[1].query,
          "pair65 two distinct proteins");
    for(const auto& j:jobs)check(j.query.size()>4&&j.query.size()<=8192&&
        j.query.find_first_not_of("ACDEFGHIKLMNPQRSTVWY")==string::npos,"pair65 query");
    Side a(jobs[0].query.size(),paired[0],unpaired[0]);
    Side b(jobs[1].query.size(),paired[1],unpaired[1]);
    using Match=array<size_t,2>;
    // With exactly two active chains, every non-query match is bilateral.
    // Nonzero ranks increase strictly with product. Reject ties, repeated
    // shared IDs and near ties instead of guessing a platform-specific order.
    map<size_t,Match> ranks;
    for(const auto& [label,left]:a.by_id){
        auto it=b.by_id.find(label);
        if(it==b.by_id.end())continue;
        const auto& right=it->second;
        check(left.size()==1&&right.size()==1&&left[0]&&right[0],"pair65 ambiguous species");
        check(ranks.emplace(left[0]*right[0],Match{left[0],right[0]}).second,"pair65 rank tie");
    }
    vector<Match> selected{{0,0}};
    size_t prev=0;
    for(const auto& [product,idx]:ranks){
        check(double(product-prev)>double(product)*1e-4,"pair65 rank separation");
        if(selected.size()<8192)selected.push_back(idx);
        prev=product;
    }
    vector<Match> kept;
    for(auto ij:selected){
        auto& l=a.raw.at(ij[0]);auto& r=b.raw.at(ij[1]);
        a.excluded.insert(l.ids);b.excluded.insert(r.ids);
        if(!(l.empty()&&r.empty()))kept.push_back(ij);
    }
    check(!kept.empty(),"pair65 empty");
    b57::Inputs out;
    out.tokens=a.n+b.n;out.paired=int64_t(kept.size());out.inference_seed=seed;
    out.pair_rows=a.raw.size()+b.raw.size();
    out.raw_rows=a.pool.total+b.pool.total;
    out.unique_rows=a.pool.rows.size()+b.pool.rows.size();
    auto live=[](const Side& s){
        size_t rows=0;
        for(const auto& raw:s.pool.rows)rows+=!s.excluded.contains(Row(raw,s.n).ids);
        return rows;
    };
    size_t u=min(16384-kept.size(),max(live(a),live(b)));
    out.unpaired=int64_t(max<size_t>(1,u));
    out.depth=kept.size()+u;
    size_t elems=out.depth*out.tokens;
    check(elems<=size_t(32)<<20,"pair65 merged capacity");
    if(depth_only)return out;
    out.msa.assign(elems,31);out.del.resize(elems);out.mask.assign(elems,1);
    out.has.resize(elems);out.value.resize(elems);
    out.profile.resize(out.tokens*32);out.mean.resize(out.tokens);
    size_t pos=0;
    for(auto ij:kept){
        pair65::store(out,pos,a.raw[ij[0]]);
        pair65::store(out,pos+a.n,b.raw[ij[1]]);
        pos+=out.tokens;
    }
    auto append=[&](const Side& s,size_t base){
        vector<uint64_t> hist(s.n*32),ins(s.n);
        size_t cursor=kept.size();
        for(const auto& raw:s.pool.rows){
            Row row(raw,s.n);
            for(size_t k=0;k<s.n;++k){
                ++hist[k*32+size_t(row.ids[k])];
                ins[k]+=row.counts[k];
            }
            if(cursor<out.depth&&!s.excluded.contains(row.ids))
                pair65::store(out,(cursor++)*out.tokens+base,row);
        }
        double div=double(s.pool.rows.size());
        for(size_t k=0;k<hist.size();++k)out.profile[32*base+k]=float(double(hist[k])/div);
        for(size_t k=0;k<s.n;++k)out.mean[base+k]=float(double(ins[k])/div);
    };
    append(a,0);append(b,a.n);
    return out;
}

struct Chain {
    b58::Ref ref;
    vector<Point> coord,unaltered;
    vector<Bond> peptide,local;
    vector<string> atom,element,code;
    L frame,tokatom,role,twin,parent,prev,next,seqpos,sframe,struct_index,struct_slot;
    L ca,cb,rep;
    F restype;
    size_t n;
    const Layout& layout;
    Columns col;
    b58::Random rotation;
    SampleRng sample;
    Chain(const Catalog& db,const Layout& l,uint32_t seed):
        n(l.sequence.size()),layout(l),rotation{mt19937(seed)},sample(seed){
        const auto& seq=l.sequence;
        uint32_t last_c=0;
        map<int,string> sym{{6,"C"},{7,"N"},{8,"O"},{16,"S"}};
        restype.resize(n*32);
        for(size_t t=0;t<n;++t){
            const auto& r=db.at(seq[t]);
            bool last=l.last(t),gly=seq[t]=='G';
            ref.append(int(t),r.atoms,last,rotation);
            restype[t*32+b57::id(seq[t])]=1;
            size_t base=coord.size(),st=role.size();
            array<I,2> slots{};
            map<string,uint32_t> ix;
            L renum;
            for(size_t j=0;j<r.atoms.size();++j){
                const auto& a=r.atoms[j];const string& k=a.name;
                if(!last&&k=="OXT"){renum.push_back(-1);if(!l.sym[t])sample.one();continue;}
                size_t dest=coord.size();
                renum.push_back(I(dest));ix[k]=uint32_t(dest);
                coord.push_back(r.coord[j]);unaltered.push_back(a.xyz);
                atom.push_back(k);code.push_back(r.code);element.push_back(sym.at(a.atomic));
                col.add(l,t);tokatom.push_back(dest-base);
                ca.push_back(k=="CA");cb.push_back(k==(gly?"CA":"CB"));
                rep.push_back(k=="CA"||k=="CB");
                unsigned group=!(k=="N"||k=="CA"||k=="C"||k=="O"||k=="OXT"||gly);
                struct_index.push_back(st+group);
                struct_slot.push_back(slots[group]++);
            }
            check(coord.size()==ref.pos.size()&&((slots[1]==0)==gly),"group");
            if(!l.start(t))peptide.push_back({last_c,ix.at("N"),1});
            last_c=ix.at("C");
            for(auto [i,j,order]:r.bonds)if(renum[i]>=0&&renum[j]>=0)
                local.push_back({uint32_t(renum[i]),uint32_t(renum[j]),order});
            L tri{ix.at("N"),ix.at("CA"),ix.at("C")};
            frame.insert(frame.end(),tri.begin(),tri.end());
            for(int s=0;s<(gly?1:2);++s){
                role.push_back(s+1);twin.push_back(gly?I(-1):I(st+1-s));
                parent.push_back(t);prev.push_back(l.start(t)?I(-1):I(t)-1);next.push_back(last?I(-1):I(t+1));seqpos.push_back(l.residue[t]);
                sframe.insert(sframe.end(),tri.begin(),tri.end());
            }
            if(last) {
                peptide.insert(peptide.end(),local.begin(),local.end());
                local.clear();
            }
        }
    }
};

struct Sink {
    size_t fields=0;
// Substitutes only the B59 wire writer, preserving all producers and masks.
    b63_handle& h;
    b57::Inputs& inputs;
    template<class T>void transfer(const string& key,const string& type,const Dim& shape,vector<T>&& src){
        auto owner=make_shared<vector<T>>(std::move(src));
        h.own(key,type,shape,owner->data(),owner->size()*sizeof(T),owner,true);
        fields+=!key.starts_with("@");
    }
    template<class T>void field(const string& key,const string& type,const Dim& shape,vector<T>&& v){
        transfer(key,type,shape,std::move(v));
    }
    void put(const string& key,const string& type,const Dim& shape,const void* ptr,size_t bytes){
        auto move_matching=[&](auto& v){
            if(v.data()!=ptr || bytes==0 || bytes!=sizeof(v[0])*v.size())return false;
            transfer(key,type,shape,std::move(v));return true;
        };
        if(move_matching(inputs.msa)||move_matching(inputs.mask)||move_matching(inputs.del)||
           move_matching(inputs.value)||move_matching(inputs.has)||move_matching(inputs.profile)||
           move_matching(inputs.mean))return;
        // Small fixed outputs that are still shared with their producer are copied
        // exactly once here, never by the Python importer.
        shared_ptr<void> owner(::operator new(bytes),[](void* p){::operator delete(p);});
        std::memcpy(owner.get(),ptr,bytes);
        h.own(key,type,shape,owner.get(),bytes,owner,false);
        fields+=!key.starts_with("@");
    }
    template<class T>void field(const string& k,const string& type,const Dim& shape,const vector<T>& x){
        size_t count=accumulate(shape.begin(),shape.end(),size_t(1),multiplies<>());
        int unit=type=="i8"?8:(type=="bool"?1:4);
        check(count*unit==x.size()*sizeof(T),"layout");
        put(k,type,shape,x.data(),x.size()*sizeof(T));
    }
    void ints(const string& k,const L& v){field(k,"i8",{v.size()},v);}
    void fill(const string& k,const string& type,const Dim& shape,I v=0){
        size_t count=accumulate(shape.begin(),shape.end(),size_t(1),multiplies<>());
        if(!v && count>=65536 && (type=="i8"||type=="f4")) {
            // Dense, writable and privately owned. No intervening vector or
            // explicit first write to every page. Consumers may touch it all.
            const size_t unit=type=="i8"?8:4;
            check(count<=b63::allocation_limit(k)/unit,"zero allocation");
            shared_ptr<void> owner(std::calloc(count,unit),std::free);
            if(!owner)throw bad_alloc();
            h.own(k,type,shape,owner.get(),count*unit,owner,false);
            ++fields;
            return;
        }
        if(type=="i8")field(k,type,shape,L(count,v));
        else if(type=="bool")field(k,type,shape,B(count,v));
        else field(k,type,shape,F(count,v));
    }
    void seq(const string& k,size_t n,I start){
        L v(n);iota(v.begin(),v.end(),start);ints(k,v);
    }
    void text(const string& k,size_t width,const vector<string>& x){
        vector<uint32_t> words(x.size()*width);
        for(size_t i=0;i<x.size();++i){
            check(x[i].size()<=width,"unicode overflow");
            copy(x[i].begin(),x[i].end(),words.begin()+i*width);
        }
        put("@"+k,"U"+to_string(width),{x.size()},words.data(),words.size()*4);
    }
};
void features(Sink& dst,const Chain& x){
    size_t n=x.n,m=x.role.size(),a=x.coord.size();
    dst.seq("token_index",n,0);dst.ints("residue_index",x.layout.residue);
    dst.ints("asym_id",x.layout.asym);dst.ints("entity_id",x.layout.entity);dst.ints("sym_id",x.layout.sym);
    dst.field("restype","f4",{n,32},x.restype);
    // Standard contiguous chain: no ligand, inter-chain or discontinuous bonds.
    dst.fill("token_bonds","f4",{n,n});dst.fill("bond_mask","i8",{a,a});
    dst.field("ref_pos","f4",{a,3},x.ref.pos);dst.ints("ref_mask",x.ref.mask);
    dst.field("ref_element","i8",{a,128},x.ref.element);
    dst.ints("ref_charge",x.ref.charge);dst.field("ref_atom_name_chars","i8",{a,4,64},x.ref.name);
    dst.ints("ref_space_uid",x.ref.uid);dst.fill("has_frame","i8",{n},1);
    dst.field("frame_atom_index","i8",{n,3},x.frame);
    dst.ints("atom_to_token_idx",x.ref.uid);dst.ints("atom_to_tokatom_idx",x.tokatom);
    dst.fill("is_protein","i8",{a},1);
    for(auto k:{"is_ligand","is_dna","is_rna","modified_res_mask"})
        dst.fill(k,"i8",{a});
    dst.fill("resolution","f4",{1},-1);
    dst.ints("mol_id",x.col.asym);dst.ints("entity_mol_id",x.col.entity);
    dst.ints("mol_atom_index",x.col.local_atom);dst.ints("pae_rep_atom_mask",x.ca);
    dst.ints("plddt_m_rep_atom_mask",x.ca);dst.ints("distogram_rep_atom_mask",x.cb);
    dst.seq("structural_token_index",m,0);
    dst.ints("residue_token_group_id",x.parent);dst.ints("parent_residue_idx",x.parent);
    dst.ints("subtoken_role",x.role);dst.ints("subtoken_role_id",x.role);dst.ints("twin_token_idx",x.twin);
    dst.ints("atom_to_structural_token_idx",x.struct_index);
    dst.ints("atom_to_structural_tokatom_idx",x.struct_slot);
    dst.ints("structural_distogram_rep_atom_mask",x.rep);dst.ints("structural_pae_rep_atom_mask",x.rep);
    dst.fill("structural_has_frame","i8",{m},1);dst.field("structural_frame_atom_index","i8",{m,3},x.sframe);
    dst.ints("prev_parent_residue_idx",x.prev);dst.ints("next_parent_residue_idx",x.next);
    dst.fill("structural_is_polymer","i8",{m},1);dst.fill("structural_polymer_type","i8",{m},1);
    dst.ints("structural_seq_pos",x.seqpos);
    for(auto k:{"template_restype","template_aatype"})dst.fill(k,"i8",{4,n},31);
    dst.fill("template_all_atom_mask","f4",{4,n,37});
    dst.fill("template_all_atom_positions","f4",{4,n,37,3});
    dst.fill("template_atom_mask","i8",{4,n,24});
    dst.fill("template_atom_positions","f4",{4,n,24,3});
    for(auto k:{"template_pseudo_beta_mask","template_backbone_frame_mask"})dst.fill(k,"f4",{4,n,n});
    dst.fill("template_distogram","f4",{4,n,n,39});
    dst.fill("template_unit_vector","f4",{4,n,n,3});
    L vis(4*n);for(size_t i=0;i<vis.size();++i)vis[i]=-I(i)-1;
    dst.field("template_visibility_id","i8",{4,n},std::move(vis));
    dst.fill("template_token_mask","bool",{4,n});
}
void windows(Sink& dst,const Chain& x){
    const auto a=x.coord.size(),b=(a+31)/32;
    vector<Point> delta(b*32*128);B same(delta.size()),valid(delta.size());
    for(size_t block=0;block<b;++block)for(size_t i=0;i<32;++i)for(size_t j=0;j<128;++j){
        size_t q=block*32+i,k=block*32+j-48,z=q*128+j;
        valid[(i*b+block)*128+j]=q<a&&k<a;
        same[z]=(q<a?x.ref.uid[q]:0)==(k<a?x.ref.uid[k]:0);
        for(int d=0;d<3;++d)delta[z][d]=(q<a?x.ref.pos[q][d]:0.f)-(k<a?x.ref.pos[k][d]:0.f);
    }
    dst.field("d_lm","f4",{b,32,128,3},std::move(delta));
    dst.field("v_lm","bool",{b,32,128,1},std::move(same));
    dst.field("pad_info.mask_trunked","bool",{32,b,128},std::move(valid)); // physical; logical axis 1,0,2
    dst.ints("@padding",L{I(b*32-a),48,I(b*32+48-a)});
}

void atoms(Sink& d,const Chain& x){
    size_t a=x.coord.size();
    d.field("@coord","f4",{a,3},x.coord);
    d.field("@bonds","u4",{x.peptide.size(),3},x.peptide);
    const auto& resid=x.col.residue;
    d.ints("@res_id",resid);d.ints("@label_seq_id",resid);
    d.text("ins_code",1,vector<string>(a,""));d.text("res_name",5,x.code);
    d.fill("@hetero","bool",{a});d.text("atom_name",6,x.atom);d.text("element",2,x.element);
    d.field("@ref_pos","f4",{a,3},x.unaltered);d.ints("@ref_charge",x.ref.charge);d.ints("@ref_mask",x.ref.mask);
    for(auto k:{"label_asym_id","auth_asym_id"})d.text(k,1,x.col.name);
    d.text("chain_id",16,x.col.name);
    d.ints("@copy_id",x.col.copy);d.text("label_entity_id",1,x.col.entity_text);
    d.ints("@asym_id_int",x.col.asym);d.ints("@entity_id_int",x.col.entity);
    d.ints("@sym_id_int",x.col.sym);d.ints("@mol_id",x.col.asym);
    for(auto k:{"mol_type","chain_mol_type"})d.text(k,7,vector<string>(a,"protein"));
    d.ints("@centre_atom_mask",x.ca);d.ints("@plddt_m_rep_atom_mask",x.ca);d.ints("@distogram_rep_atom_mask",x.cb);
    for(auto k:{"@is_ligand","@is_dna","@is_rna","@modified_res_mask"})
        d.fill(k,"i8",{a});
    d.fill("@is_protein","i8",{a},1);d.fill("@is_resolved","bool",{a},1);
    d.text("cano_seq_resname",3,x.code);d.ints("@tokatom_idx",x.tokatom);
    d.field("@entity_mol_id","i4",{a},x.col.mol_entity);d.ints("@mol_atom_index",x.col.local_atom);d.ints("@ref_space_uid",x.ref.uid);
}
// Check only the first FASTA record of each file. Header identifiers are
// opaque. Keep the original bytes for alignment/deletion and RNG processing.
inline void check_query(string_view data,string_view expected,const char* error){
    bool header=false;
    while(!data.empty()){
        auto end=data.find_first_of("\r\n");
        auto line=data.substr(0,end);
        data.remove_prefix(end==data.npos?data.size():end+1);
        auto start=line.find_first_not_of(" \t");
        if(start==line.npos || line[start]=='#')continue;
        line=line.substr(start,line.find_last_not_of(" \t")-start+1);
        if(line.front()=='>'){
            if(header)break;
            header=true;
        }else{
            check(header && expected.starts_with(line),error);
            expected.remove_prefix(line.size());
        }
    }
    check(header && expected.empty(),error);
}

inline auto verified_msa(const filesystem::path& root,const Layout& layout,
                         const array<string,3>& pins){
    const size_t count=layout.jobs.size();
    vector<string> paired,unpaired;
    auto pin=[count](const string& hashes,size_t i) {
        check(hashes.size()==count*65-1 && (!i||hashes[i*65-1]==':'),"MSA manifest");
        return hashes.substr(i*65,64);
    };
    for(size_t i=0;i<count;++i) {
        const auto& j=layout.jobs[i];
        paired.push_back(b57::read(root,j.paired,pin(pins[1],i),1u<<27));
        check_query(paired.back(),j.query,"paired query mismatch");
        unpaired.push_back(b57::read(root,j.unpaired,pin(pins[2],i),1u<<27));
        check_query(unpaired.back(),j.query,"unpaired query mismatch");
    }
    return pair{std::move(paired),std::move(unpaired)};
}

void generate(const filesystem::path& root,const string& path,const array<string,3>& pins,uint32_t seed,const Catalog& db,b63_handle& dst,bool with_windows){
    auto raw=b57::read(root,path,pins[0],1u<<20);
    auto doc=b57::Parser{raw}.parse();
    Layout layout(doc);
    const size_t count=layout.jobs.size();
    auto [paired,unpaired]=verified_msa(root,layout,pins);
    auto msa=count==1?homomer(layout.jobs[0],paired[0],unpaired[0],seed,layout.names.size()):
                      hetero(layout.jobs,paired,unpaired,seed);
    Chain x(db,layout,seed);
    auto n=x.n,a=x.coord.size();
    check(msa.tokens==n && a<=16384 && a*a*8<=size_t(2)<<30 &&
          n && n<=uint64_t(INT32_MAX)/512/n,"atom or pair index extent");
    Sink sink{0,dst,msa};
    auto& info=dst.info;
    info.n=n;info.atoms=a;info.m=x.role.size();info.depth=msa.depth;
    info.py_draws=x.sample.draws;info.py_index=x.sample.cursor;info.np_draws=x.rotation.draws;
    msa.views([&](auto... args){sink.put(args...);});
    features(sink,x);check(sink.fields==75,"before update");
    if(with_windows){windows(sink,x);check(sink.fields==78,"after update");}
    atoms(sink,x);
    sink.put("@py_mt","u4",{624},x.sample.state.data(),624*4);
    vector<uint32_t> after(624);
    for(auto& v:after)v=x.rotation.gen();
    sink.field("@np_probe","u4",{624},std::move(after));
}
}

extern "C" int b63_build(const char* root,const char* job,const char* js,
    const char* pa,const char* un,uint32_t seed,const void* raw,uint64_t size,uint32_t windows,
    b63_handle** out,b63_info* info,char* err,uint64_t cap){
    if(out)*out=nullptr;
    if(info)*info={};
    if(err&&cap)err[0]=0;
    try {
        if(!root||!job||!js||!pa||!un||!out||!info||!raw||size!=15898||windows>1)
            throw std::runtime_error("invalid ABI args");
        std::string_view catalog(static_cast<const char*>(raw),size);
        b57::check(b57::sha(catalog)=="b2e574a3aa33161966e437e0f3d962c16c6bad8c1bce907ac7d89fd5848fbc42","catalogue sha");
        auto db=b59::parse(catalog);
        auto h=std::make_unique<b63_handle>();
        b59::generate(std::filesystem::canonical(root),job,{js,pa,un},seed,db,*h,windows!=0);
        *info=h->info;*out=h.release();return 0;
    }catch(const std::exception& e){
        if(err&&cap)std::snprintf(err,cap,"%s",e.what());
        return 1;
    }catch(...){
        if(err&&cap)std::snprintf(err,cap,"unknown native exception");
        return 2;
    }
}

namespace b59 {
size_t pool_depth(const filesystem::path& root,const Layout& layout,
                  const array<string,3>& pins){
    const size_t count=layout.jobs.size();
    auto [paired,unpaired]=verified_msa(root,layout,pins);

    if(count==2)return hetero(layout.jobs,paired,unpaired,0,true).depth;
    b57::Fasta pool;
    pool.take(paired[0]);pool.take(unpaired[0]);
    const auto n=layout.jobs[0].query.size();
    check(!pool.rows.empty() && size_t(count_if(pool.rows[0].begin(),pool.rows[0].end(),
          [](char c){return b57::id(c)>=0;}))==n,"query width");
    return min<size_t>(16384,1+pool.rows.size());
}
}

#include "inspect.inc"
