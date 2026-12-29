#pragma once
// Standalone C++17 mixed-molecule CIF writer. Formatting/arithmetic derived
// from p21_cif.hpp. Input order and coordinates are preserved. No Python/Torch.
#include <algorithm>
#include <array>
#include <charconv>
#include <cfenv>
#include <cmath>
#include <cctype>
#include <map>
#include <set>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
namespace mixed {
struct Atom {std::string chain,entity,res,name,element,kind; int pos; std::array<float,3> ref{}; int valid=0;};
struct Bond {size_t first,second; int order=1;};
namespace cif_detail {
using Text=std::string;using Row=std::vector<Text>;using Rows=std::vector<Row>;
inline void require(bool ok,const char* msg){if(!ok)throw std::invalid_argument(msg);}
inline Text number(float x) {
    require(std::isfinite(x),"B82 nonfinite CIF value");
    const double m=std::abs(double(x));
    const bool sci=m>=1.e6 || (m!=0. && m<1.e-4);
    char buf[64];
    auto rc=std::to_chars(buf,buf+sizeof(buf),x,sci?std::chars_format::scientific:std::chars_format::fixed);
    require(rc.ec==std::errc{},"B82 float encoding");
    Text v(buf,rc.ptr);
    if(!sci && v.find('.')==Text::npos)v+=".0";
    return v;
}
inline Text factor(float p) {
    require(p>=0 && p<=1.001f,"B82 pLDDT");
    const float hundred=p*100.f;
    return number(std::nearbyint(hundred*100.f)/100.f);
}
inline Text quote(const Text& x) {
    if(x.empty())return "''";
    require(x.find_first_of("\n\r\0",0,3)==Text::npos,"CIF multiline/control token");
    bool bare=x.find_first_of(" \t")==Text::npos && x.front()!='_' && x.front()!='#' && x.front()!=';' && x.front()!='\'' && x.front()!='"' && x.front()!='$' && x.front()!='[';
    Text lower=x;for(auto& c:lower)c=char(std::tolower(static_cast<unsigned char>(c)));
    bare=bare && lower!="loop_" && lower!="stop_" && lower!="global_" && lower.rfind("data_",0)!=0 && lower.rfind("save_",0)!=0;
    if(bare)return x;
    if(x.find('\'')==Text::npos)return "'"+x+"'";
    require(x.find('"')==Text::npos,"CIF value needs multiline quoting");
    return "\""+x+"\"";
}
inline void category(Text& bytes,const Text& group,Row keys,Rows rows) {
    require(!rows.empty(),"B82 empty category");
    size_t width=0;
    for(auto& k:keys) {
        k="_"+group+"."+k;
        width=std::max(width,k.size());
    }
    auto count=keys.size();
    std::vector<size_t> sizes(count);
    for(auto& r:rows) {
        require(r.size()==count,"B82 column count");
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
using Vec=std::array<float,3>;using Mat=std::array<Vec,3>;
inline Vec diff(Vec a,const Vec& b) {
    for(int i=0;i<3;++i)a[i]-=b[i];
    return a;
}
inline float dot(const Vec& a,const Vec& b) {
    #if 1
    return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2];
#else
    return (a[0]*b[0]+a[2]*b[2])+a[1]*b[1];
#endif
}
inline float norm(const Vec& v){
#if 1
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
#if 1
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
inline const std::map<Text,Row>& chemistry(){static const std::map<Text,Row> rows={
{"A",{"A","RNA LINKING","y","ADENOSINE-5'-MONOPHOSPHATE","?","C10 H14 N5 O7 P","347.221"}},
{"ALA",{"ALA","L-PEPTIDE LINKING","y","ALANINE","?","C3 H7 N O2","89.093"}},
{"ARG",{"ARG","L-PEPTIDE LINKING","y","ARGININE","?","C6 H15 N4 O2","175.209"}},
{"ASN",{"ASN","L-PEPTIDE LINKING","y","ASPARAGINE","?","C4 H8 N2 O3","132.118"}},
{"ASP",{"ASP","L-PEPTIDE LINKING","y","ASPARTIC ACID","?","C4 H7 N O4","133.103"}},
{"C",{"C","RNA LINKING","y","CYTIDINE-5'-MONOPHOSPHATE","?","C9 H14 N3 O8 P","323.197"}},
{"CYS",{"CYS","L-PEPTIDE LINKING","y","CYSTEINE","?","C3 H7 N O2 S","121.158"}},
{"DA",{"DA","DNA LINKING","y","2'-DEOXYADENOSINE-5'-MONOPHOSPHATE","?","C10 H14 N5 O6 P","331.222"}},
{"DC",{"DC","DNA LINKING","y","2'-DEOXYCYTIDINE-5'-MONOPHOSPHATE","?","C9 H14 N3 O7 P","307.197"}},
{"DT",{"DT","DNA LINKING","y","THYMIDINE-5'-MONOPHOSPHATE","?","C10 H15 N2 O8 P","322.208"}},
{"G",{"G","RNA LINKING","y","GUANOSINE-5'-MONOPHOSPHATE","?","C10 H14 N5 O8 P","363.221"}},
{"GLN",{"GLN","L-PEPTIDE LINKING","y","GLUTAMINE","?","C5 H10 N2 O3","146.144"}},
{"GLU",{"GLU","L-PEPTIDE LINKING","y","GLUTAMIC ACID","?","C5 H9 N O4","147.129"}},
{"GLY",{"GLY","PEPTIDE LINKING","y","GLYCINE","?","C2 H5 N O2","75.067"}},
{"HIS",{"HIS","L-PEPTIDE LINKING","y","HISTIDINE","?","C6 H10 N3 O2","156.162"}},
{"ILE",{"ILE","L-PEPTIDE LINKING","y","ISOLEUCINE","?","C6 H13 N O2","131.173"}},
{"LEU",{"LEU","L-PEPTIDE LINKING","y","LEUCINE","?","C6 H13 N O2","131.173"}},
{"LYS",{"LYS","L-PEPTIDE LINKING","y","LYSINE","?","C6 H15 N2 O2","147.195"}},
{"MET",{"MET","L-PEPTIDE LINKING","y","METHIONINE","?","C5 H11 N O2 S","149.211"}},
{"PHE",{"PHE","L-PEPTIDE LINKING","y","PHENYLALANINE","?","C9 H11 N O2","165.189"}},
{"PRO",{"PRO","L-PEPTIDE LINKING","y","PROLINE","?","C5 H9 N O2","115.130"}},
{"SER",{"SER","L-PEPTIDE LINKING","y","SERINE","?","C3 H7 N O3","105.093"}},
{"THR",{"THR","L-PEPTIDE LINKING","y","THREONINE","?","C4 H9 N O3","119.119"}},
{"TRP",{"TRP","L-PEPTIDE LINKING","y","TRYPTOPHAN","?","C11 H12 N2 O2","204.225"}},
{"TYR",{"TYR","L-PEPTIDE LINKING","y","TYROSINE","?","C9 H11 N O3","181.189"}},
{"U",{"U","RNA LINKING","y","URIDINE-5'-MONOPHOSPHATE","?","C9 H13 N2 O9 P","324.181"}},
{"VAL",{"VAL","L-PEPTIDE LINKING","y","VALINE","?","C5 H11 N O2","117.146"}},
};return rows;}
} // cif_detail
// plddt is a probability in [0,1], as in p21score atom_plddt, not [0,100].
// Valid reference coordinates enable free-terminal OXT repair. No bonds are
// inferred from coordinates; the optional Bond overload supplies connections. Unknown CCD descriptive fields
// are marked unknown rather than synthesized from an incomplete atom list.
inline std::string render_impl(const std::string& name,const std::vector<Atom>& atoms,
                          const float* xyz,const float* plddt,const std::vector<Bond>& bonds){
    using namespace cif_detail;
    require(!atoms.empty() && xyz && plddt,"CIF empty/null input");
    require(std::fegetround()==FE_TONEAREST,"CIF rounding mode");
    require(!name.empty() && name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-")==Text::npos,"CIF block name");
    struct Chain {Text entity,kind;std::vector<std::pair<int,Text>> residues;std::set<std::pair<int,Text>> names;};
    std::map<Text,Chain> chains;std::vector<Text> order;
    std::map<Text,Text> kinds;std::map<Text,std::vector<std::pair<int,Text>>> sequences;
    std::map<Text,Text> strands;std::vector<Text> entities;std::set<Text> used;
    for(const auto& a:atoms){
        require(a.pos>0 && !a.chain.empty() && !a.res.empty() && !a.name.empty() && !a.element.empty(),"CIF atom identity");
        require(!a.entity.empty() && a.entity.front()!='0' && a.entity.find_first_not_of("0123456789")==Text::npos,"CIF entity identifier");
        require(a.kind=="protein" || a.kind=="rna" || a.kind=="dna" || a.kind=="ligand","CIF molecule kind");
        if(!chains.count(a.chain)){chains.emplace(a.chain,Chain{a.entity,a.kind,{},{}});order.push_back(a.chain);}
        auto& ch=chains.at(a.chain);
        require(ch.entity==a.entity && ch.kind==a.kind,"CIF inconsistent chain");
        require(ch.names.emplace(a.pos,a.name).second,"CIF duplicate atom");
        if(ch.residues.empty() || ch.residues.back().first!=a.pos){
            require(ch.residues.empty() || a.pos>ch.residues.back().first,"CIF residue order");
            ch.residues.emplace_back(a.pos,a.res);
        }else require(ch.residues.back().second==a.res,"CIF inconsistent residue");
        used.insert(a.res);
    }
    for(const auto& id:order){const auto& ch=chains.at(id);
        if(!kinds.count(ch.entity)){entities.push_back(ch.entity);kinds[ch.entity]=ch.kind;sequences[ch.entity]=ch.residues;}
        else require(kinds.at(ch.entity)==ch.kind && sequences.at(ch.entity)==ch.residues,"CIF inconsistent shared entity");
        strands[ch.entity]+=(strands[ch.entity].empty()?"":",")+id;
    }
    std::set<std::pair<size_t,size_t>> seen_bonds;
    for(const auto& b:bonds){require(b.first<atoms.size() && b.second<atoms.size() && b.first!=b.second,"CIF bond endpoint");
        require(b.order>=1 && b.order<=3,"CIF bond order");
        require(seen_bonds.emplace(std::min(b.first,b.second),std::max(b.first,b.second)).second,"CIF duplicate bond");}
    Rows chem,entity,poly,seq;
    for(const auto& residue:used){auto it=chemistry().find(residue);
        if(it!=chemistry().end())chem.push_back(it->second);
        else chem.push_back({residue,"?","y","?","?","?","?"});
    }
    for(const auto& ent:entities){auto kind=kinds.at(ent);bool ligand=kind=="ligand";
        entity.push_back({ent,".",ligand?"non-polymer":"polymer"});
        if(!ligand){
            poly.push_back({ent,strands.at(ent),kind=="protein"?"polypeptide(L)":kind=="rna"?"polyribonucleotide":"polydeoxyribonucleotide"});
            for(const auto& r:sequences.at(ent))seq.push_back({ent,"n",r.second,std::to_string(r.first)});
        }
    }
    Text entry=name;
    auto suffix=entry.rfind("_sample_");
    if(suffix!=Text::npos && suffix+8<entry.size() && entry.find_first_not_of("0123456789",suffix+8)==Text::npos)entry.resize(suffix);
    Text out="data_"+name+"_predicted_by_opendde\n#\n";
    category(out,"entry",{"id"},{{entry}});
    category(out,"chem_comp",{"id","type","mon_nstd_flag","name","pdbx_synonyms","formula","formula_weight"},std::move(chem));
    category(out,"entity",{"id","pdbx_description","type"},std::move(entity));
    if(!poly.empty())category(out,"entity_poly",{"entity_id","pdbx_strand_id","type"},std::move(poly));
    if(!seq.empty())category(out,"entity_poly_seq",{"entity_id","hetero","mon_id","num"},std::move(seq));
    std::map<size_t,Vec> fixes;
    for(const auto& id:order){const auto& ch=chains.at(id);if(ch.kind!="protein")continue;
        int terminal=ch.residues.back().first;std::map<Text,size_t> ends;
        for(size_t i=0;i<atoms.size();++i)if(atoms[i].chain==id && atoms[i].pos==terminal)ends.emplace(atoms[i].name,i);
        Ends pos,ref;bool ready=true;std::array<size_t,4> ids{};size_t j=0;
        for(const auto& key:{"C","CA","O","OXT"}){auto it=ends.find(key);if(it==ends.end()){ready=false;break;}
            auto i=ids[j]=it->second;ready=ready && atoms[i].valid;
            for(size_t d=0;d<3;++d){pos[j][d]=xyz[3*i+d];ref[j][d]=atoms[i].ref[d];ready=ready && std::isfinite(ref[j][d]);}++j;}
        for(const auto& b:bonds){const auto& a=atoms[b.first];const auto& q=atoms[b.second];
            auto terminal_atom=[&](const Atom& x){return x.chain==id && x.pos==terminal && (x.name=="C" || x.name=="O" || x.name=="OXT");};
            if((terminal_atom(a) && (q.chain!=id || q.pos!=terminal)) || (terminal_atom(q) && (a.chain!=id || a.pos!=terminal)))ready=false;
        }
        if(ready){auto fixed=repair(pos,ref);if(fixed)fixes[ids[3]]=*fixed;}
    }
    Rows connections;
    for(const auto& b:bonds){auto first=b.first,second=b.second;if(first>second)std::swap(first,second);
        const auto& a=atoms[first];const auto& q=atoms[second];
        if(a.chain==q.chain && a.pos==q.pos)continue; // intra-residue bonds omitted by stock default
        const bool canonical=chemistry().count(a.res) && chemistry().count(q.res);
        if(canonical && a.chain==q.chain && q.pos==a.pos+1 && b.order==1 &&
            ((a.kind=="protein" && q.kind=="protein" && a.name=="C" && q.name=="N") ||
             ((a.kind=="dna" || a.kind=="rna") && (q.kind=="dna" || q.kind=="rna") && a.name=="O3'" && q.name=="P")))continue;
        connections.push_back({std::to_string(connections.size()+1),a.res=="CYS" && q.res=="CYS" && a.name=="SG" && q.name=="SG"?"disulf":"covale",b.order==1?"sing":b.order==2?"doub":"trip",a.chain,q.chain,a.res,q.res,a.kind=="ligand"?".":std::to_string(a.pos),q.kind=="ligand"?".":std::to_string(q.pos),a.name,q.name,".","."});
    }
    if(!connections.empty())category(out,"struct_conn",{"id","conn_type_id","pdbx_value_order","ptnr1_label_asym_id","ptnr2_label_asym_id","ptnr1_label_comp_id","ptnr2_label_comp_id","ptnr1_label_seq_id","ptnr2_label_seq_id","ptnr1_label_atom_id","ptnr2_label_atom_id","pdbx_ptnr1_PDB_ins_code","pdbx_ptnr2_PDB_ins_code"},std::move(connections));
    Rows rows;rows.reserve(atoms.size());
    for(size_t i=0;i<atoms.size();++i){const auto& a=atoms[i];auto pos=std::to_string(a.pos);
        auto fix=fixes.find(i);const float* coord=fix==fixes.end()?xyz+3*i:fix->second.data();
        rows.push_back({a.kind=="ligand"?"HETATM":"ATOM",a.element,a.name,".",a.res,a.chain,a.entity,pos,".",pos,a.res,a.chain,a.name,factor(plddt[i]),number(coord[0]),number(coord[1]),number(coord[2]),"1",std::to_string(i+1),"1.0"});
    }
    category(out,"atom_site",{"group_PDB","type_symbol","label_atom_id","label_alt_id","label_comp_id","label_asym_id","label_entity_id","label_seq_id","pdbx_PDB_ins_code","auth_seq_id","auth_comp_id","auth_asym_id","auth_atom_id","B_iso_or_equiv","Cartn_x","Cartn_y","Cartn_z","pdbx_PDB_model_num","id","occupancy"},std::move(rows));
    return out;
}
inline std::string render(const std::string& name,const std::vector<Atom>& atoms,const float* xyz,const float* plddt){return render_impl(name,atoms,xyz,plddt,{});}
inline std::string render(const std::string& name,const std::vector<Atom>& atoms,const float* xyz,const float* plddt,const std::vector<Bond>& bonds){return render_impl(name,atoms,xyz,plddt,bonds);}
} // namespace mixed
