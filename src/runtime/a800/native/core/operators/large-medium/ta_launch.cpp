#include "ta_launch.hpp"
#include <bit>
#include <fstream>
#include <map>
#include <stdexcept>

namespace ta50 {
using namespace std;
static void require(bool b,const char* s){if(!b)throw invalid_argument(s);}
const Image& image(unsigned index){
    static const Image table[]={
#include "pair_images.inc"
    };
    static_assert(size(table)==32);
    for(const auto& row:table)if(row.index==index)return row;
    throw invalid_argument("unknown image");
}
string read_image(const string& dir,unsigned index){
    auto& entry=image(index);
    ifstream in(dir+"/ta_"+to_string(index)+".cubin",ios::binary);
    string data(entry.length,'\0');
    require(bool(in.read(data.data(),entry.length)) && in.peek()==char_traits<char>::eof()
            && b47::digest_bytes(data)==entry.sha,"wrong device binary");
    return data;
}
vector<Step> resolve(const b48::Plan& p,const b48::Route& route,const vector<b48::Region>& storage){
    auto offsets=b48::addresses(p,route,storage); // includes plan validation
    map<string,U> v;
    for(size_t i=0;i<offsets.size();++i)
        require(v.emplace(p.views.at(i).id,offsets[i]).second,"duplicate view");
    const unsigned n=p.n, m=n*n, t=p.nt;
    const auto ptr=[&](const string& id){
        auto address=v.at(id);
        require(address && !(address%16),"unaligned pointer");
        return Argument{Argument::ptr,address};
    };
    const auto i32=[](unsigned x){
        require(x<=INT32_MAX,"i32 overflow");return Argument{Argument::i32,x};
    };
    const Argument eps{Argument::f32,bit_cast<uint32_t>(float(p.eps))};
    const Argument scale{Argument::f64,bit_cast<U>(p.scale64)};
    const Argument scratch{Argument::ptr,0};
    vector<Step> out;
    for(auto& op:p.ops){
        if(!op.label.starts_with("ta."))continue;
        const bool tr=op.label.starts_with("ta.end.");
        const string a=tr?"ta.end.":"ta.start.";
        require(op.label.starts_with(a),"direction");
        auto input=[&](size_t i){return ptr(op.reads.at(i));};
        auto dst=[&](){return ptr(op.writes.at(0));};
        auto launch=[&](unsigned id,vector<Argument> args){
            auto& binary=image(id);
            require(op.member==binary.name && op.grid.size()==3,"wrong kernel");
            if(id!=61){args.push_back(scratch);args.push_back(scratch);}
            require(args.size()==binary.slots.size(),"argument count");
            unsigned end=0;
            for(unsigned j=0;j<args.size();++j){
                auto width=args[j].width();
                unsigned start=(end+width-1)/width*width;
                require(binary.slots[j]==Slot{start,width},"parameter slot");
                end=start+width;
            }
            array<unsigned,3> grid{};
            for(unsigned j=0;j<3;++j){
                require(op.grid[j] && op.grid[j]<=(j?65535u:unsigned(INT32_MAX)),"grid");
                grid[j]=op.grid[j];
            }
            out.push_back({Step::kernel,op.label,grid,id,std::move(args)});
        };
        if(op.label==a+"mask"){
            out.push_back({Step::ones,op.label,{m,1,1},0,{dst()}});
        }else if(op.label==a+"ln"){
            launch(n%16==0?51:m%16==0?7:18,
                   {input(0),input(1),input(2),dst(),dst(),i32(m),i32(n),i32(512),eps,
                    i32(tr?512:n*512),i32(tr?n*512:512),i32(512)});
        }else if(op.label==a+"reverseBias"){
            // Logical [16,512] @ [512,M], contiguous [16,M] in memory.
            out.push_back({Step::mm,op.label,{m,16,512},0,{input(1),input(0),dst()}});
        }else if(op.label==a+"heads"){
            // Logical [M,512] @ [512,2048], contiguous [M,2048].
            out.push_back({Step::mm,op.label,{2048,m,512},0,{input(1),input(0),dst()}});
        }else if(op.label==a+"biasTile"){
            launch(41+(n%16==0)+2*(t%16==0),{input(0),dst(),i32(n),i32(t)});
        }else if(op.label==a+"check"){
            require(input(0).bits==ptr(a+"ones").bits,"implicit mask");
        }else if(op.label==a+"attention"){
            // The kernel receives the packed base K. Its internal Q/V/G
            // offsets are measured in BF16 elements, not bytes.
            auto base=input(1);
            require(input(0).bits==base.bits+128 && input(2).bits==base.bits+64 &&
                    input(3).bits==base.bits+192,"KVQG offsets");
            launch(61,{base,input(4),dst(),i32(n),i32(t),scale});
        }else if(op.label==a+"residual"){
            launch((n%16==0?49:m%16==0?47:45)+tr,
                   {input(0),input(1),input(2),dst(),i32(n),i32(m)});
        }else throw invalid_argument("unexpected TA op");
    }
    require(out.size()==14 && out[6].args[3].bits==out[8].args[0].bits,"start/end dependency");
    return out;
}
}
