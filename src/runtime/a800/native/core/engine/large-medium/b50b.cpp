#include "b50b.hpp"
#include <algorithm>
#include <bit>
#include <climits>
#include <map>
#include <stdexcept>
#include <utility>

namespace b50b {
using namespace std;
namespace {
void check(bool ok,const string& why){
    if(!ok)throw invalid_argument("B50b: "+why);
}
int narrow(U x){
    check(x && x<=INT_MAX,"BLAS width");
    return static_cast<int>(x);
}
struct Physical {
    const b48::View* v;
    const b48::Buffer* storage;
    U addr;
    // Expected footprint from the view's address (including stride holes).
    void end(U bytes)const{
        check(storage->type=="bf16" && bytes &&
              bytes==b48::end_bytes(*v,*storage)-v->offset*2,"extent "+v->id);
    }
};
struct Matrix {
    U ld,stride,rows,cols,count;
    Trans trans;
};
// Map the transpose of a logical row-major operand to its column-major cuBLAS
// interpretation. C_row = L_row R_row  <=>  C_col = R_row^T L_row^T.
Matrix column(const Physical& b,bool batched){
    const auto& d=b.v->shape;
    const auto& s=b.v->stride;
    size_t j=batched?1:0;
    check(d.size()==2+j,"matrix rank");
    U nr=d[j],nc=d[j+1],rs=s[j],cs=s[j+1];
    bool dense=cs==1 && rs==nc;
    check(dense||(rs==1 && cs==nr),"matrix orientation");
    U stride=batched?s[0]:0,count=batched?d[0]:1;
    check(!batched||stride==nr*nc,"batch stride");
    b.end(2*((count-1)*stride+nr*nc));
    return {dense?rs:cs,stride,nc,nr,count,dense?Trans::N:Trans::T};
}
Gemm product(const Physical& left,const Physical& right,const Physical& dst,bool batch){
    const auto a=column(right,batch), b=column(left,batch), c=column(dst,batch);
    check(a.cols==b.rows && c.rows==a.rows && c.cols==b.cols &&
          c.count==a.count && c.count==b.count && c.trans==Trans::N,"product");
    return {right.addr,left.addr,dst.addr,a.trans,b.trans,
        narrow(c.rows),narrow(c.cols),narrow(a.cols),narrow(a.ld),narrow(b.ld),narrow(c.ld),
        a.stride,b.stride,c.stride,narrow(c.count)};
}
Zero2D padding(const Physical& dst,bool rows,U pitch,U n){
    // Preserve original [:,N:,:] followed by [:,:,N:]. Intersection is written
    // twice. D2D8 pitch and width are bytes. Height counts rectangles, not bytes.
    check(pitch>n,"unneeded padding");
    U skip=rows?n*pitch:n;
    U step=rows?pitch*pitch:pitch;
    U lines=rows?1024:1024*pitch;
    U width=step-skip;
    check(dst.v->offset==skip && width && width<=step,"bad padding");
    dst.end(2*((lines-1)*step+width));
    return {dst.addr,2*step,2*width,lines};
}
}

Commands resolve(const b48::Plan& p,const b48::Route& r,const vector<b48::Region>& regions,
                 const b49::Library& lib,b49::Target target,const b49::Steps& steps){
    // Validate the original immutable schedule before inspecting any command.
    lib.require(steps,p,r,regions,target);
    auto addresses=b48::addresses(p,r,regions);
    map<string,const b48::Buffer*> storage;
    for(const auto& b:p.buffers)storage.emplace(b.id,&b);
    map<string,Physical> view;
    for(size_t j=0;j<p.views.size();++j){
        auto& v=p.views[j];
        view.emplace(v.id,Physical{&v,storage.at(v.base),addresses.at(j)});
    }
    Commands result;
    map<string,unsigned> versions;
    U next=0,tm=0,zeros=0,adds=0;
    for(auto& s:steps){
        if(s.kind==b49::Kind::exact||s.kind==b49::Kind::delegated)continue;
        auto& op=p.ops.at(s.op);
        auto& args=op.reads;
        const auto& dst=view.at(op.writes.at(0));
        auto& id=dst.storage->id;
        auto& writes=versions[id];
        Command cmd{s.op,s.label,id,writes,writes+1,{}};
        if(s.kind==b49::Kind::zero){
            cmd.payload=padding(dst,s.label.ends_with(".zeroRows"),p.pitch,p.n);
            ++zeros;
        }else if(s.kind==b49::Kind::blas){
            bool batch=s.member=="torch.bmm_out";
            auto& l=view.at(args.at(0));auto& right=view.at(args.at(1));
            auto g=product(l,right,dst,batch);
            if(batch){
                check(g.batch==512 && U(g.k)==p.pitch && g.lda==g.k && g.ldb==g.k &&
                    g.m==g.k && g.n==g.k && g.ta!=g.tb &&
                    (g.ta==Trans::T)==(tm==0),"TM directions");
                check(l.storage==right.storage && right.addr==l.addr+2*512*p.pitch*p.pitch,"A/B");
                ++tm;
            }else{
                check(id=="pt.update" && dst.v->offset==next*512 && g.batch==1 &&
                      g.m==512 && g.k==2048 && U(g.n)==min(r.pt_rows,p.n*p.n-next) &&
                      g.ta==Trans::T && g.tb==Trans::N,"PT slice");
                next+=U(g.n);
            }
            cmd.payload=g;
        }else if(s.kind==b49::Kind::add){
            auto& z=view.at(args.at(0));auto& update=view.at(args.at(1));
            U elems=p.n*p.n*512;
            check(update.storage->id=="pt.update" && id=="z.out" && next==p.n*p.n &&
                  !writes && !adds,"unique fresh PT residual");
            z.end(elems*2);update.end(elems*2);dst.end(elems*2);
            cmd.payload=Add{z.addr,update.addr,dst.addr,elems,versions.at("pt.update")};
            cmd.version_after=0; // fresh BF16 z + BF16 update; no addmm or out=
            ++adds;
        }else throw invalid_argument("B50b: unknown external step");
        writes=cmd.version_after;
        result.push_back(std::move(cmd));
    }
    check(tm==2 && zeros==(!p.span && p.pitch!=p.n?4u:0u) && adds==1 &&
          versions.at("pt.update")==(next+r.pt_rows-1)/r.pt_rows,"coverage");
    return result;
}
void require(const Commands& commands,const b48::Plan& p,const b48::Route& r,
             const vector<b48::Region>& regions,const b49::Library& library,
             b49::Target t,const b49::Steps& steps){
    check(commands==resolve(p,r,regions,library,t,steps),"changed commands");
    for(auto& cmd:commands)if(auto g=get_if<Gemm>(&cmd.payload)){
        check(bit_cast<uint32_t>(g->alpha)==0x3f800000 && !bit_cast<uint32_t>(g->beta),"scalars");
    }
}
} // namespace b50b
