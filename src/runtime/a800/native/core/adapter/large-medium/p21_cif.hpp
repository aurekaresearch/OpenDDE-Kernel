#define P21_CIF_OXT_LINUX_X86 1
#pragma once
// B82: one canonical protein chain, B63 original atom table, B81 confidence.
// No file opened here. Render before the caller's staged publication.
// Compile with -ffp-contract=off. Default preserves the Mac Accelerate reference.
// The explicit opt-in below reproduces the observed Linux x86 stock reference;
// it is NOT a backend-independent NumPy arithmetic guarantee.
#ifndef P21_CIF_OXT_LINUX_X86
#define P21_CIF_OXT_LINUX_X86 0
#endif
#if P21_CIF_OXT_LINUX_X86 != 0 && P21_CIF_OXT_LINUX_X86 != 1
#error P21_CIF_OXT_LINUX_X86_must_be_zero_or_one
#endif
#include "b63.h"
#include "b81_confidence.hpp"
#include <array>
#include <charconv>
#include <cfenv>
#include <set>
#include <optional>
#include <algorithm>
namespace p21cif {
using b66::T;
using b66::need;
using I=int64_t;
using Text=std::string;
using Files=std::array<Text,5>;
namespace detail {
using Row=std::vector<Text>;
using Rows=std::vector<Row>;
using Vec=std::array<float,3>;
using Mat=std::array<Vec,3>;
static_assert(sizeof(Vec)==12);
struct Chem {const char *id,*link,*name,*aliases,*formula,*mass;};
// b82_chem.py; fixed components.cif bb31ae5c... ; standard residues only
inline constexpr Chem table[]={
    {"ALA", "L-PEPTIDE LINKING", "ALANINE", "?", "C3 H7 N O2", "89.093"},
    {"ARG", "L-PEPTIDE LINKING", "ARGININE", "?", "C6 H15 N4 O2", "175.209"},
    {"ASN", "L-PEPTIDE LINKING", "ASPARAGINE", "?", "C4 H8 N2 O3", "132.118"},
    {"ASP", "L-PEPTIDE LINKING", "ASPARTIC ACID", "?", "C4 H7 N O4", "133.103"},
    {"CYS", "L-PEPTIDE LINKING", "CYSTEINE", "?", "C3 H7 N O2 S", "121.158"},
    {"GLN", "L-PEPTIDE LINKING", "GLUTAMINE", "?", "C5 H10 N2 O3", "146.144"},
    {"GLU", "L-PEPTIDE LINKING", "GLUTAMIC ACID", "?", "C5 H9 N O4", "147.129"},
    {"GLY", "PEPTIDE LINKING", "GLYCINE", "?", "C2 H5 N O2", "75.067"},
    {"HIS", "L-PEPTIDE LINKING", "HISTIDINE", "?", "C6 H10 N3 O2", "156.162"},
    {"ILE", "L-PEPTIDE LINKING", "ISOLEUCINE", "?", "C6 H13 N O2", "131.173"},
    {"LEU", "L-PEPTIDE LINKING", "LEUCINE", "?", "C6 H13 N O2", "131.173"},
    {"LYS", "L-PEPTIDE LINKING", "LYSINE", "?", "C6 H15 N2 O2", "147.195"},
    {"MET", "L-PEPTIDE LINKING", "METHIONINE", "?", "C5 H11 N O2 S", "149.211"},
    {"PHE", "L-PEPTIDE LINKING", "PHENYLALANINE", "?", "C9 H11 N O2", "165.189"},
    {"PRO", "L-PEPTIDE LINKING", "PROLINE", "?", "C5 H9 N O2", "115.130"},
    {"SER", "L-PEPTIDE LINKING", "SERINE", "?", "C3 H7 N O3", "105.093"},
    {"THR", "L-PEPTIDE LINKING", "THREONINE", "?", "C4 H9 N O3", "119.119"},
    {"TRP", "L-PEPTIDE LINKING", "TRYPTOPHAN", "?", "C11 H12 N2 O2", "204.225"},
    {"TYR", "L-PEPTIDE LINKING", "TYROSINE", "?", "C9 H11 N O3", "181.189"},
    {"VAL", "L-PEPTIDE LINKING", "VALINE", "?", "C5 H11 N O2", "117.146"},
};
inline Text number(float x) {
    need(std::isfinite(x),"B82 nonfinite CIF value");
    const double m=std::abs(double(x));
    const bool sci=m>=1.e6 || (m!=0. && m<1.e-4);
    char buf[64];
    auto rc=std::to_chars(buf,buf+sizeof(buf),x,sci?std::chars_format::scientific:std::chars_format::fixed);
    need(rc.ec==std::errc{},"B82 float encoding");
    Text v(buf,rc.ptr);
    if(!sci && v.find('.')==Text::npos)v+=".0";
    return v;
}
inline Text factor(float p) {
    need(p>=0 && p<=1.001f,"B82 pLDDT");
    const float hundred=p*100.f;
    return number(std::nearbyint(hundred*100.f)/100.f);
}
inline Text quote(const Text& x) {
    if(x.empty())return "''";
    if(x.front()=='_' || x.find(' ')!=Text::npos)return "'"+x+"'";
    return x;
}
inline void category(Text& bytes,const Text& group,Row keys,Rows rows) {
    need(!rows.empty(),"B82 empty category");
    size_t width=0;
    for(auto& k:keys) {
        k="_"+group+"."+k;
        width=std::max(width,k.size());
    }
    auto count=keys.size();
    std::vector<size_t> sizes(count);
    for(auto& r:rows) {
        need(r.size()==count,"B82 column count");
        for(size_t j=0;j<count;++j) {
            r[j]=quote(r[j]);
            sizes[j]=std::max(sizes[j],r[j].size());
        }
    }
    if(rows.size()==1) {
        for(size_t j=0;j<count;++j)
            bytes+=keys[j]+Text(width+3-keys[j].size(),' ')+rows.front()[j]+"\n";
    } else {
        bytes+="loop_\n";
        for(auto& key:keys)bytes+=key+" \n";
        for(auto& r:rows) {
            for(size_t j=0;j<count;++j) {
                bytes+=r[j];
                if(j+1<count)bytes.append(sizes[j]+1-r[j].size(),' ');
            }
            bytes+='\n';
        }
    }
    bytes+="#\n";
}
inline Vec diff(Vec a,const Vec& b) {
    for(int i=0;i<3;++i)a[i]-=b[i];
    return a;
}
inline float dot(const Vec& a,const Vec& b) {
    #if P21_CIF_OXT_LINUX_X86
    return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2];
#else
    return (a[0]*b[0]+a[2]*b[2])+a[1]*b[1];
#endif
}
inline float norm(const Vec& v){
#if P21_CIF_OXT_LINUX_X86
    // Keep norm reduction distinct from the frame projection dot product.
    return std::sqrt(std::fma(v[1],v[1],std::fma(v[0],v[0],v[2]*v[2])));
#else
    return std::sqrt(dot(v,v));
#endif
}
inline bool unit(Vec& v) {
    auto n=norm(v);
    if(!std::isfinite(n) || n<1.e-6f)return false;
    for(float& x:v)x/=n;
    return true;
}
using Ends=std::array<Vec,4>; // C CA O OXT
inline bool valid(const Ends& pos) {
    auto a=norm(diff(pos[3],pos[0])),b=norm(diff(pos[3],pos[2]));
    return a>=1.f && a<=1.7f && b>=1.8f && std::isfinite(b);
}
inline bool frame(const Ends& pos,Mat& rows) {
    auto u=diff(pos[1],pos[0]),v=diff(pos[2],pos[0]);
    if(!unit(u))return false;
    const float proj=dot(v,u);
    for(int i=0;i<3;++i)v[i]-=proj*u[i];
    if(!unit(v))return false;
    for(int i=0;i<3;++i){
        auto j=(i+1)%3,k=(i+2)%3;
        rows[i]={u[i],v[i],u[j]*v[k]-u[k]*v[j]};
    }
    return true;
}
inline std::optional<Vec> repair(const Ends& pos,const Ends& ref) {
    if(valid(pos) || !valid(ref))return {};
    const auto ca=norm(diff(pos[1],pos[0])),co=norm(diff(pos[2],pos[0]));
    if(!(ca>=1.3f && ca<=1.7f && co>=1.f && co<=1.5f))return {};
    Mat p,r;
    if(!frame(pos,p) || !frame(ref,r))return {};
    auto off=diff(ref[3],ref[0]);
    Vec out;
    for(int i=0;i<3;++i) {
        Vec rot;
        for(int j=0;j<3;++j)
#if P21_CIF_OXT_LINUX_X86
            rot[j]=std::fma(p[i][2],r[j][2],std::fma(p[i][1],r[j][1],p[i][0]*r[j][0]));
#else
            // Accelerate's 3x3 times transposed 3x3 uses an uncontracted tail row.
            rot[j]=(i==2) ? (p[i][0]*r[j][0]+p[i][1]*r[j][1])+p[i][2]*r[j][2]
                           : std::fma(p[i][2],r[j][2],std::fma(p[i][1],r[j][1],p[i][0]*r[j][0]));
#endif
        out[i]=pos[0][i]+((rot[0]*off[0]+rot[1]*off[1])+rot[2]*off[2]);
    }
    return out;
}
struct Views {
    std::map<Text,b63_view> fields;
    Views()=default;
    Views(const b63_handle* h,const b63_info& info) {
        need(h && info.count>0 && info.count<=256,"B82 missing input");
        for(uint64_t j=0;j<info.count;++j) {
            b63_view v{};
            need(!b63_get(h,j,&v) && v.owner && v.data && v.rank<=4,"B82 descriptor");
            if(v.name[0]=='@')need(fields.emplace(v.name,v).second,"B82 duplicate");
        }
    }
    template<class X> const X* get(const Text& key,const Text& type,uint64_t count,uint64_t cols=1)const{
        const auto& v=fields.at("@"+key);
        need(type==v.dtype && v.rank==(cols==1?1u:2u) && v.dims[0]==count &&
             (cols==1 || v.dims[1]==cols) && v.bytes==count*cols*sizeof(X) &&
             uintptr_t(v.data)%alignof(X)==0,"B82 atom field layout");
        return static_cast<const X*>(v.data);
    }
    Row chars(const Text& key,uint64_t count)const {
        const auto& v=fields.at("@"+key);
        need(v.rank==1 && v.dims[0]==count && v.bytes%(4*count)==0 &&
             uintptr_t(v.data)%4==0,"B82 character storage");
        auto width=v.bytes/(4*count);
        need(width && width<=16 && "U"+std::to_string(width)==v.dtype,"B82 unicode width");
        auto p=static_cast<const uint32_t*>(v.data);
        Row out(count);
        for(auto& s:out){
            for(uint64_t j=0;j<width;++j,++p)if(*p) {
                need(j==s.size() && ((*p>='0' && *p<='9') || (*p>='A' && *p<='Z') ||
                     (*p>='a' && *p<='z')),"B82 noncanonical name");
                s.push_back(char(*p));
            }
        }
        return out;
    }
};
inline bool safe(const Text& s) {
    return !s.empty() && s!="." && s!=".." && s.size()<=200 &&
           s.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-.")==Text::npos &&
           s.find(".cif")==Text::npos;
}
struct Molecule {
    Row residue,atom,element,resid,chains,entities;
    Text preamble;
    struct End {std::array<size_t,4> ids{}; Ends ref{}; bool ready=false;};
    std::vector<End> endings;
    Molecule(const Views& v,const b63_info& info,const Text& name){
        const size_t a=info.atoms,n=info.n;
        need(a>=n && n>1 && a<=16384 && safe(name),"P21 CIF size/name");
        auto rid=v.get<I>("res_id","i8",a),label=v.get<I>("label_seq_id","i8",a);
        auto prot=v.get<I>("is_protein","i8",a),mask=v.get<I>("ref_mask","i8",a);
        auto het=v.get<uint8_t>("hetero","bool",a);auto xyz=v.get<float>("ref_pos","f4",a,3);
        residue=v.chars("res_name",a);atom=v.chars("atom_name",a);element=v.chars("element",a);
        chains=v.chars("chain_id",a);entities=v.chars("label_entity_id",a);
        auto asym=v.chars("label_asym_id",a),ins=v.chars("ins_code",a);
        std::vector<Text> order;std::map<Text,std::vector<size_t>> members;
        for(size_t i=0;i<a;++i){
            need(!chains[i].empty() && chains[i]==asym[i] && !entities[i].empty() && !het[i] && prot[i]==1 && ins[i].empty() && label[i]==rid[i] && rid[i]>0,"P21 standard protein atoms");
            need(!atom[i].empty()&&!element[i].empty(),"P21 atom name");
            if(!members.count(chains[i]))order.push_back(chains[i]);
            members[chains[i]].push_back(i);resid.push_back(std::to_string(rid[i]));
        }
        need(order.size()==1 || order.size()==2,"P21 chain count");
        std::set<Text> used;Rows seq,chem,entity_rows,poly_rows;
        std::map<Text,Rows> byentity;std::map<Text,Text> strands;
        size_t total=0;
        std::map<Text,size_t> chain_residues;
        for(const auto& ch:order){
            const auto& ids=members.at(ch);Rows local;std::map<Text,size_t> last;
            const auto ent=entities[ids.front()];
            for(size_t k=0;k<ids.size();++k){auto i=ids[k];need(entities[i]==ent,"P21 chain entity");
                if(k==0 || rid[i]!=rid[ids[k-1]]){
                    need(rid[i]==I(local.size()+1),"P21 residue order");local.push_back({ent,"n",residue[i],resid[i]});used.insert(residue[i]);
                }else need(residue[i]==residue[ids[k-1]],"P21 residue identity");
            }
            total+=local.size();chain_residues[ch]=local.size();
            if(byentity.count(ent))need(byentity.at(ent)==local,"P21 shared entity sequence");else{byentity[ent]=local;entity_rows.push_back({ent,".","polymer"});}
            strands[ent]+=(strands[ent].empty()?"":",")+ch;
            for(auto i:ids)if(rid[i]==I(local.size()))need(last.emplace(atom[i],i).second,"P21 terminal duplicate");else need(atom[i]!="OXT","P21 nonterminal OXT");
            End end;end.ready=true;size_t k=0;
            for(auto key:{"C","CA","O","OXT"}){auto it=last.find(key);if(it==last.end()){end.ready=false;break;}
                auto i=end.ids[k]=it->second;end.ready=end.ready&&mask[i];
                for(size_t d=0;d<3;++d){end.ref[k][d]=xyz[3*i+d];end.ready=end.ready&&std::isfinite(end.ref[k][d]);}++k;}
            endings.push_back(end);
        }
        need(total==n,"P21 token count");
        for(const auto& row:entity_rows){const auto& ent=row[0];auto& local=byentity.at(ent);seq.insert(seq.end(),local.begin(),local.end());poly_rows.push_back({ent,strands[ent],"polypeptide(L)"});}
        for(auto& c:table)if(used.count(c.id))chem.push_back({c.id,c.link,"y",c.name,c.aliases,c.formula,c.mass});
        need(chem.size()==used.size(),"P21 CCD component");
        const auto& bond=v.fields.at("@bonds");need(bond.dims[0]>0&&bond.dims[0]<=8*a,"P21 bonds");
        auto pairs=v.get<uint32_t>("bonds","u4",bond.dims[0],3);std::set<std::pair<Text,I>> links;
        for(size_t k=0;k<bond.dims[0];++k){auto x=pairs[3*k],y=pairs[3*k+1];need(x<y&&y<a,"P21 bond range");
            need(chains[x]==chains[y],"P21 cross-chain covalent bond unsupported");
            if(rid[x]!=rid[y])need(rid[y]==rid[x]+1&&atom[x]=="C"&&atom[y]=="N"&&pairs[3*k+2]==1&&links.emplace(chains[x],rid[x]).second,"P21 peptide link");}
        need(links.size()==n-order.size(),"P21 missing peptide link");
        category(preamble,"entry",{"id"},{{name}});
        category(preamble,"chem_comp",{"id","type","mon_nstd_flag","name","pdbx_synonyms","formula","formula_weight"},std::move(chem));
        category(preamble,"entity",{"id","pdbx_description","type"},std::move(entity_rows));
        category(preamble,"entity_poly",{"entity_id","pdbx_strand_id","type"},std::move(poly_rows));
        category(preamble,"entity_poly_seq",{"entity_id","hetero","mon_id","num"},std::move(seq));
    }
    Text render(const Text& name,I rank,const T& pose,const T& ld)const{
        b75::tensor(pose,{I(atom.size()),3},at::kFloat);b75::tensor(ld,{I(atom.size())},at::kFloat);
        auto x=pose.contiguous(),p=ld.contiguous();auto xyz=x.const_data_ptr<float>(),conf=p.const_data_ptr<float>();
        std::map<size_t,Vec> fixes;
        for(const auto& e:endings)if(e.ready){Ends pos;for(size_t k=0;k<4;++k)std::copy_n(xyz+3*e.ids[k],3,pos[k].begin());auto f=repair(pos,e.ref);if(f)fixes[e.ids[3]]=*f;}
        Rows rows;rows.reserve(atom.size());
        for(size_t i=0;i<atom.size();++i){auto it=fixes.find(i);const float* pt=it==fixes.end()?xyz+3*i:it->second.data();
            rows.push_back({"ATOM",element[i],atom[i],".",residue[i],chains[i],entities[i],resid[i],".",resid[i],residue[i],chains[i],atom[i],factor(conf[i]),number(pt[0]),number(pt[1]),number(pt[2]),"1",std::to_string(i+1),"1.0"});}
        Text out="data_"+name+"_sample_"+std::to_string(rank)+"_predicted_by_opendde\n#\n"+preamble;
        category(out,"atom_site",{"group_PDB","type_symbol","label_atom_id","label_alt_id","label_comp_id","label_asym_id","label_entity_id","label_seq_id","pdbx_PDB_ins_code","auth_seq_id","auth_comp_id","auth_asym_id","auth_atom_id","B_iso_or_equiv","Cartn_x","Cartn_y","Cartn_z","pdbx_PDB_model_num","id","occupancy"},std::move(rows));return out;
    }
};
} // detail
inline Files run(const b63_handle* owner,const b63_info& info,const Text& name,const T& coords,
                 const b81::Result& scores) {
    b75::policy();
    need(std::fegetround()==FE_TONEAREST && scores.full_data.size()==5,"B82 policy");
    detail::Molecule mol(detail::Views(owner,info),info,name);
    b75::tensor(coords,{5,I(info.atoms),3},at::kFloat);
    auto rank=b81::ranks(scores);
    Files out;
    for(size_t i=0;i<out.size();++i)
        out[i]=mol.render(name,rank[i].item<I>(),coords[i],scores.full_data[i].at("atom_plddt"));
    return out;
}
template<class Job>
inline Files run(const Job& job,const Text& name,const T& coords,const b81::Result& scores) {
    return run(job.owner.get(),job.info,name,coords,scores);
}
} // namespace p21cif
