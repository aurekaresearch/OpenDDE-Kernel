#include "b49.hpp"
#include <algorithm>
#include <bit>
#include <stdexcept>
#ifndef B49_NO_ARCHIVE
#include <zlib.h>
#endif
namespace b49 {
using namespace std;
namespace {
constexpr Recipe table[]={
#include "b49_table.inc"
#include "b49_extra.inc"
};
void check(bool yes,const string& msg){
    if(!yes)throw invalid_argument("B49: "+msg);
}
#ifndef B49_NO_ARCHIVE
string expand(string_view src){
    check(src.size()==1261294 && b47::digest_bytes(src)=="95ae346f13e7c5b441622874078c5f881afb3b3aaf604be5328220ea14ed1ae8","not original object source");
    constexpr string_view alpha="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    src.remove_prefix(src.find("b'")+2);
    string z;
    unsigned buf=0,bits=0;
    for(char x:src){
        if(x=='=')break;
        auto i=alpha.find(x);
        if(i>=64)throw invalid_argument("B49: base64");
        buf=(buf<<6)|unsigned(i);bits+=6;
        if(bits>=8){bits-=8;z.push_back(char((buf>>bits)&255));}
    }
    check(z.size()==945914 && b47::digest_bytes(z)=="66d7f231ac45910352c970f4f868a3ff7cebeaee66e7eb77848acf6129483562","bundle");
    string raw(3917331,0);
    uLongf sz=raw.size();
    int rc=uncompress(reinterpret_cast<Bytef*>(raw.data()),&sz,reinterpret_cast<const Bytef*>(z.data()),z.size());
    check(rc==Z_OK && sz==raw.size() && b47::digest_bytes(raw)=="94e2cf3b24d8c694c9e914b3a8fd6bcf42411524b5610895fbf3c0c046b6af1b","archive");
    return raw;
}
#endif
// Bounded decoder for this exact profile (CUDA ELF64 little endian SM80).
// Require the compiler's argument order and both scratch pointers; never infer
// trailing padding or dispatch based on a filename or section name alone.
void verify_abi(string_view b,const Recipe& r){
    auto get=[&](U pos,U width){
        if(pos>b.size() || width>b.size()-pos)throw invalid_argument("B49: short ELF");
        U value=0;
        for(U k=0;k<width;k++)value|=U(static_cast<unsigned char>(b[pos+k]))<<(8*k);
        return value;
    };
    check(b.size()>=64 && b.size()<=(8ull<<20) && b.substr(0,7)=="\x7f""ELF\2\1\1" &&
          get(16,2)==2 && get(18,2)==190 && get(48,1)==80,"target ELF");
    U base=get(40,8),count=get(60,2),names=get(62,2);
    check(get(58,2)==64 && base<=b.size() && count<=(b.size()-base)/64 &&
          names>0 && names<count,"section table");
    auto range=[&](U index){
        U p=base+64*index;
        U off=get(p+24,8),len=get(p+32,8);
        check(off<=b.size() && len<=b.size()-off,"section range");
        return pair{off,len};
    };
    auto [strings,length]=range(names);
    string_view pool=b.substr(strings,length);
    U at=0,last=0;
    bool text=false;
    for(U i=0;i<count;i++){
        U off=get(base+64*i,4);
        check(off<pool.size() && pool.find('\0',off)!=string_view::npos,"section name");
        auto id=pool.substr(off,pool.find('\0',off)-off);
        if(id==".nv.info."+string(r.name)){
            auto [start,len]=range(i);
            check(len && !at,"info");
            at=start;last=at+len;
        }
        if(id==".text."+string(r.name)){
            check(!text && range(i).second,"text");
            text=true;
        }
    }
    check(text && at,"no entry");
    map<U,pair<U,U>> slots;
    bool size_ok=false,block_ok=false;
    while(at<last){
        check(last-at>=4,"info header");
        U fmt=get(at,1),id=get(at+1,1),n=get(at+2,2);
        at+=4;
        check(fmt>=1 && fmt<=4 && (fmt!=4 || n<=last-at),"info bounds");
        if(id==23){
            check(fmt==4 && n==12 && !get(at,4),"parameter tag");
            check(slots.emplace(get(at+4,2),pair{get(at+6,2),get(at+8,4)}).second,"duplicate slot");
        }else if(id==25){
            check(!size_ok && fmt==3 && n==r.arg_bytes,"parameter bytes");
            size_ok=true;
        }else if(id==16){
            check(!block_ok && fmt==4 && n==12 && get(at,4)==r.warps*32 &&
                  get(at+4,4)==1 && get(at+8,4)==1,"threads");
            block_ok=true;
        }
        if(fmt==4)at+=n;
    }
    check(block_ok && size_ok && slots.size()==r.types.size()+2,"hidden ABI");
    U j=0,pos=0;
    for(auto k:string(r.types)+"gg"){
        U w=k=='i'||k=='f'?4:8;
        pos=(pos+w-1)/w*w;
        check(slots.contains(j) && slots.at(j)==pair<U,U>{pos,w==4?0x11f000u:0x21f400u},"ABI slot");
        ++j;pos+=w;
    }
    check(pos==r.arg_bytes,"ABI end");
}
struct Args {
    Step& a;
    const map<string,pair<char,U>>& ptrs;
    unsigned cursor=0;
    void slot(char k,U u,const string& v={},bool omit=false){
        unsigned n=(k=='i'||k=='f')?4:8;
        unsigned bit=1u<<a.args.size();
        if(k!='g'){
            a.types+=k;
            if(omit)a.omitted|=bit;
            else if(u%16==0)a.align16|=bit;
        }
        cursor=(cursor+n-1)/n*n;
        a.args.push_back({k,cursor,u,v});
        cursor+=n;
    }
    void ptr(const string& view){
        auto [k,u]=ptrs.at(view);
        check((k=='B'||k=='F') && u && !(u%16),"unaligned "+view);
        slot(k,u,view);
    }
    void scalar(U x,bool omitted=false){
        check(x<2147483648ull && (x!=1 || omitted),"invalid i32 or constexpr one");
        slot('i',x,{},omitted);
    }
    void eps(double x){slot('f',bit_cast<uint32_t>(static_cast<float>(x)),{},true);}
    void finish(string c,unsigned w,unsigned s){
        a.constants=std::move(c);a.warps=w;a.stages=s;
        slot('g',0);slot('g',0);
    }
};
}
#ifndef B49_NO_ARCHIVE
Library::Library(string_view src){
    auto raw=expand(src);
    for(auto& r:table){
        if(r.index>=52)continue;
        auto elf=raw.substr(r.offset,r.size);
        check(elf.size()==r.size && b47::digest_bytes(elf)==r.sha,"ELF identity");
        verify_abi(elf,r);
        check(binaries.emplace(r.index,std::move(elf)).second,"duplicate ID");
    }
}
#endif
void Library::insert(const Recipe& r,string_view expected,string_view elf){
    check(!elf.empty() && elf.size()<=(8ull<<20) && b47::digest_bytes(elf)==expected,"build digest");
    if(!r.sha.empty())check(r.sha==expected && elf.size()==r.size,"wrong existing object");
    else{
        check(elf.size()==r.size && r.debug_begin<r.debug_end && r.debug_end<=elf.size(),"unstable extent");
        string identity(elf);
        fill(identity.begin()+r.debug_begin,identity.begin()+r.debug_end,0);
        check(b47::digest_bytes(identity)==r.except_line,"unstable image outside .debug_line");
    }
    verify_abi(elf,r);
    check(binaries.emplace(r.index,elf).second,"duplicate binding");
}
Library::Library(const vector<Record>& records,const function<string(unsigned)>& load){
    map<unsigned,const Record*> ix;
    for(auto& t:records)check(ix.emplace(t.index,&t).second,"duplicate record");
    for(unsigned id:{2,4,9,14,15,16,19,35,39,52,53,54,55,56,57,58,59,60}){
        auto& r=recipe(id);
        check(ix.contains(id),"missing build record "+to_string(id));
        auto& t=*ix.at(id);
        check(r.name==t.name && r.warps*32==t.threads && r.shared==t.shared &&
              t.sha.size()==64 && t.length && t.length<=(8ull<<20),"manifest metadata");
        unsigned cursor=0;
        vector<pair<unsigned,unsigned>> slots;
        for(char kind:string(r.types)+"gg"){
            unsigned w=(kind=='i'||kind=='f')?4:8;
            cursor=(cursor+w-1)/w*w;
            slots.emplace_back(cursor,w);cursor+=w;
        }
        check(slots==t.slots && cursor==r.arg_bytes,"manifest slots");
        auto bytes=load(id);
        check(bytes.size()==t.length,"manifest length");
        insert(r,t.sha,bytes);
    }
}
void Library::bind(unsigned index,string_view key,string_view source,
                   string_view expected,string_view elf){
    auto& r=recipe(index);
    check(index>=52 && index<=60 && !binaries.contains(index) &&
          r.key==key && r.source==source,"unaccepted compiler signature");
    insert(r,expected,elf);
}
const Recipe& Library::recipe(unsigned i)const{
    for(auto& r:table)if(r.index==i)return r;
    throw invalid_argument("B49: unknown recipe");
}
string_view Library::image(unsigned i)const &{
    check(binaries.contains(i),"ELF not available");
    return binaries.at(i);
}
Steps Library::resolve(const b48::Plan& p,const b48::Route& r,const vector<b48::Region>& regions,Target tgt)const{
    static_assert(endian::native==endian::little && sizeof(void*)==8);
    check(tgt.sm==80 && tgt.warp==32 && tgt.max_threads>=256 && tgt.optin_bytes>=160*1024,"unsupported device");
    auto address=b48::addresses(p,r,regions);
    map<string,char> types;
    for(auto& b:p.buffers)types.emplace(b.id,b.type=="bf16"?'B':b.type=="f32"?'F':'?');
    map<string,pair<char,U>> ptrs;
    for(size_t i=0;i<p.views.size();++i){
        const auto& v=p.views[i];
        ptrs.emplace(v.id,pair{types.at(v.base),address.at(i)});
    }
    const U n=p.n,m=n*n;
    U pt=0;
    Steps steps;
    for(auto& op:p.ops){
        Step a;
        a.op=unsigned(steps.size());a.label=op.label;a.member=op.member;a.grid=op.grid;
        const auto& name=a.member;
        const auto& in=op.reads;
        const auto& out=op.writes;
        Args u{a,ptrs};
        if(!a.label.starts_with("tm.") && !a.label.starts_with("pt."))a.kind=Kind::delegated;
        else if(name=="torch.bmm_out"||name=="torch.mm_out")a.kind=Kind::blas;
        else if(name=="zero")a.kind=Kind::zero;
        else if(name=="torch.add")a.kind=Kind::add;
        else {
            if(name=="_k_ln_rows"||name=="_k_ln_cols_T"){
                for(auto& v:in)u.ptr(v);
                u.ptr(out.at(0));
                if(name=="_k_ln_rows"){u.scalar(m);u.scalar(512);}
                else{
                    u.scalar(n);u.scalar(p.pitch);u.scalar(512);
#ifdef COMPACT22
                    // This image takes NJT as a real 32-bit argument.
                    // A one-tile row divides by one and always has jt=0.
                    if(p.nt==1 && n>4 && n<=64)u.slot('i',1);
                    else
#endif
                    u.scalar(p.nt);
                }
                u.eps(p.eps);u.finish("i64,i512",8,3);
            }else if(name=="_k_proj14"||name=="_k_span14"){
                bool span=name=="_k_span14";
                u.ptr(in.at(0));u.ptr(in.at(1));
                // HAS_MASK=False. Use the exact host placeholder (not NULL).
                u.ptr(span?in.at(0):p.ops.at(a.op-1).reads.at(0));
                u.ptr(out.at(0));u.scalar(n);u.scalar(p.pitch/8,true);
#ifdef COMPACT22
                // Same physical slot as the small refiner: NKT is an
                // unspecialized i32. Keep alignment and zero-scratch checks.
                if(!span && n>4 && n<32 && p.pitch==16*((n+15)/16) && a.grid.at(1)==n)
                    u.slot('i',1);
                else
#endif
                    u.scalar(span?a.grid.at(1):(n+127)/128);
                u.finish(!span?"i512,b0,i0,b1,i128,i128,i32":
                         n==p.pitch?"b0,b0,i512,i128,i128,i64":"b0,i2,i512,i128,i128,i64",4,3);
            }else if(name=="_k_out9"){
                for(auto& v:in)u.ptr(v);
                u.ptr(out.at(0));u.scalar(m);u.finish("i512,b1,i0,i64,i128,i32",4,3);
            }else if(name=="_row_ln_kernel"){
                const U rows=min(m-pt,r.pt_rows);
                for(auto& v:in)u.ptr(v);
                u.ptr(out.at(0));u.ptr(out.at(0)); // S=O, OUT_FP8=False
                u.scalar(rows);u.scalar(rows);u.scalar(512);u.eps(p.eps);
                u.scalar(0);u.scalar(512);u.scalar(512);
                u.finish("b1,b1,b0,i8,i512",2,3);
            }else if(name=="_swi_t9"){
                const U rows=min(m-pt,r.pt_rows);
                u.ptr(in.at(0));u.ptr(in.at(1));u.ptr(out.at(0));u.scalar(rows);
                u.finish("i512,i512,i512,i2048,i128,i128,i32",4,5);
                pt+=rows;
            }else throw invalid_argument("B49: unhandled "+name);
            for(auto& x:table){
                if(x.name!=name || x.types!=a.types || x.constants!=a.constants ||
                   x.align16!=a.align16 || x.omitted!=a.omitted || x.warps!=a.warps || x.stages!=a.stages)continue;
                check(a.index<0,"ambiguous recipe");
                a.index=int(x.index);
                if(!binaries.contains(x.index)){a.kind=Kind::missing;continue;}
                check(x.shared<=tgt.optin_bytes && x.warps*32<=tgt.max_threads &&
                      x.arg_bytes==u.cursor,"metadata");
                a.kind=Kind::exact;
                a.params.resize(u.cursor);
                for(auto& arg:a.args){
                    unsigned len=(arg.kind=='i'||arg.kind=='f')?4:8;
                    for(unsigned k=0;k<len;++k)a.params.at(arg.offset+k)=static_cast<unsigned char>(arg.value>>(8*k));
                }
            }
            check(a.index>=0,"unrecognized signature: "+a.label);
        }
        steps.push_back(std::move(a));
    }
    check(pt==m,"incomplete PT");
    return steps;
}
void Library::require(const Steps& found,const b48::Plan& p,const b48::Route& r,const vector<b48::Region>& regions,Target tgt)const{
    check(found==resolve(p,r,regions,tgt),"changed steps");
    for(auto& s:found)check(s.kind!=Kind::missing,"missing recipe "+to_string(s.index));
}
} // namespace b49
