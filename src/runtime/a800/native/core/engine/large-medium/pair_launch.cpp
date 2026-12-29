#include "pair_launch.hpp"
#include <bit>
#include <climits>
#include <cstring>
#include <stdexcept>

namespace pair52 {
using namespace std;
using ta50::Step;
using ta50::Argument;
namespace {
#include "pair_add_image.inc"
static_assert(sizeof(add_image)==3368);
static_assert(endian::native==endian::little);
void check(bool ok,const char* msg){
    if(!ok)throw invalid_argument(msg);
}
Step exact(const b49::Step& item){
    const auto& im=pair52::image(item.index);
    check(im.name==item.member && im.threads==item.warps*32 &&
          im.slots.size()==item.args.size() && im.slots.size()<=16 &&
          item.grid.size()==3,"pair kernel metadata");
    Step s{Step::kernel,item.label,{},unsigned(item.index),{}};
    for(unsigned i=0;i<3;++i){
        check(item.grid[i] && item.grid[i]<=(i?65535u:unsigned(INT_MAX)),"pair grid");
        s.shape[i]=unsigned(item.grid[i]);
    }
    // Verify the fields passed via kernelParams against the independently
    // packed B49 parameter buffer, including the two hidden scratch slots.
    vector<unsigned char> packed(item.params.size());
    for(size_t i=0;i<item.args.size();++i){
        auto& a=item.args[i];
        auto kind=a.kind=='i'?Argument::i32:a.kind=='f'?Argument::f32:Argument::ptr;
        Argument arg{kind,a.value};
        check(im.slots[i]==ta50::Slot{a.offset,arg.width()} &&
              size_t(a.offset)+arg.width()<=packed.size(),"pair kernel ABI");
        memcpy(packed.data()+a.offset,&arg.bits,arg.width());
        s.args.push_back(arg);
    }
    check(packed==item.params,"packed parameter bytes");
    return s;
}
Step addition(const b50b::Add& add){
    const auto pairs=add.elements/2;
    check(pairs && !(add.elements%2) && pairs<=UINT_MAX &&
          (add.z|add.update|add.out)%4==0,"add width");
    return {Step::kernel,"pt.add",{unsigned((pairs+255)/256),1,1},add_id,
            {{Argument::ptr,add.z},{Argument::ptr,add.update},
             {Argument::ptr,add.out},{Argument::i32,pairs}}};
}
}
const ta50::Image& image(unsigned index){
    static const ta50::Image add{add_id,"pair_add",
        "0f69c5f3c4e052e3b5229c3acd387195f9df1c1c8e42625c4f38eae128daeb8d",
        sizeof(add_image),256,0,{{0,8},{8,8},{16,8},{24,4}}};
    return index==add_id?add:ta50::image(index);
}
string read_image(const string& dir,unsigned id){
    if(id!=add_id)return ta50::read_image(dir,id);
    string bytes(reinterpret_cast<const char*>(add_image),sizeof(add_image));
    check(b47::digest_bytes(bytes)==image(id).sha,"add image identity");
    return bytes;
}
b49::Library load(const string& dir){
    static const vector<b49::Record> records={
#include "pair_images.inc"
    };
    return b49::Library(records,[&](unsigned i){return ta50::read_image(dir,i);});
}
Commands resolve(const b48::Plan& p,const b48::Route& route,const vector<b48::Region>& regions,
                 const b49::Library& lib,b49::Target target){
    auto tmpt=lib.resolve(p,route,regions,target);
    auto external=b50b::resolve(p,route,regions,lib,target,tmpt);
    auto ta=ta50::resolve(p,route,regions);
    const auto count=tmpt.size();
    check(count==p.ops.size() && count>=6 && tmpt[count-4].label=="pt.add" &&
          tmpt[count-3].label=="single.apb" && tmpt[count-2].label=="single.ff" &&
          tmpt[count-1].label=="handoff","pair boundary");
    size_t ai=0,ei=0,checks=0;
    Commands result;
    for(unsigned i=0;i<count-3;++i){
        const auto& item=tmpt[i];
        check(item.op==i && p.ops[i].label==item.label,"pair order");
        if(item.kind==b49::Kind::delegated){
            // The two implicit mask guards were already evaluated by ta50.
            if(item.label=="ta.start.check" || item.label=="ta.end.check"){++checks;continue;}
            check(ta.at(ai).name==item.label,"TA sequence");
            result.push_back({i,std::move(ta.at(ai++))});
        }else if(item.kind==b49::Kind::exact){
            result.push_back({i,exact(item)});
        }else{
            const auto& cmd=external.at(ei++);
            check(cmd.op==i && cmd.label==item.label,"external sequence");
            if(auto g=get_if<b50b::Gemm>(&cmd.payload))result.push_back({i,*g});
            else if(auto z=get_if<b50b::Zero2D>(&cmd.payload))result.push_back({i,*z});
            else result.push_back({i,addition(get<b50b::Add>(cmd.payload))});
        }
    }
    check(ai==14 && checks==2 && ei==external.size() &&
          result.size()+5==count && result.back().op==count-4,"incomplete pair path");
    return result;
}
}
