#include "direct.hpp"
#include "msa.hpp"
#include <numeric>
#define main b58_probe_entry
#include "b58.cpp"
#undef main
namespace {
using namespace std;
using I=int64_t;
using L=vector<I>;
using F=vector<float>;
using B=vector<uint8_t>;
using b57::check;
using P=b58::Point;
struct Component{
 vector<b58::Atom> atoms;
 vector<string> elements;
 vector<pair<I,I>> bonds;
};
Component component(const string& path,const string& code){
 // Index by component name only. No input-specific coordinates or features.
 static map<string,streampos> idx;
 static string catalog;
 ifstream f(path);check(bool(f),"CCD asset");
 if(idx.empty()){
  catalog=path;string line;
  while(getline(f,line)){
    auto end=line.find(' ');check(end!=line.npos,"CCD header");
    istringstream h(line);string id;I atoms,bonds;
    check(bool(h>>id>>atoms>>bonds)&&atoms>0&&atoms<=100000&&bonds>=0&&bonds<=1000000,"CCD dimensions");
    idx.emplace(id,f.tellg()-streamoff(line.size()+1));
    for(I j=0;j<atoms+bonds;j++)check(bool(getline(f,line)),"truncated CCD");
  }
 }
 check(catalog==path&&idx.count(code),"unknown CCD");
 f.clear();f.seekg(idx.at(code));string name;int a,b;f>>name>>a>>b;if(name!=code)throw runtime_error("CCD index "+code+" vs "+name+" offset "+to_string(long(idx.at(code))));
 Component c;
 for(int i=0;i<a;i++){
   b58::Atom atom;string el;f>>atom.name>>el>>atom.atomic>>atom.charge>>atom.valid;
   for(auto& x:atom.xyz){uint32_t bits;check(bool(f>>bits),"component position");x=bit_cast<float>(bits);}
   check(atom.atomic>0&&atom.atomic<=118&&atom.name.size()<=4&&all_of(atom.name.begin(),atom.name.end(),[](char v){return v>=32&&v<96;}),"atom");
   c.atoms.push_back(atom);c.elements.push_back(el);
 }
 for(int i=0;i<b;i++){I u,v;check(bool(f>>u>>v)&&u>=0&&u<a&&v>=0&&v<a,"CCD bond");c.bonds.emplace_back(u,v);}
 return c;
}
template<class T>void put(Job& job,string key,L dims,vector<T> vals){
 string dtype=is_same_v<T,float>?"f":is_same_v<T,I>?"l":is_same_v<T,int8_t>?"c":is_same_v<T,uint8_t>?"b":"i";
 auto storage=make_shared<vector<T>>(std::move(vals));
 size_t count=1;
 for(auto dim:dims){check(dim>0&&count<=storage->size()/dim,"field overflow");count*=dim;}
 check(count==storage->size(),"field shape");
 check(job.fields.emplace(key,Field{dtype,dims,shared_ptr<void>(storage,storage->data()),sizeof(T)*count}).second,"duplicate key");
}
string get(const b57::Json& o,const char* key){return o.obj.count(key)?o.at(key).str():"";}
string aa(char c){
 static const string codes="ARNDCQEGHILKMFPSTWYV";
 static const vector<string> names={"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE","LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"};
 return names.at(codes.find(c));
}
}
Job prepare(const char* catalog,const char* json,const char* root,uint32_t seed){
 using namespace std;
 string raw=mixmsa::read(filesystem::absolute(json));
 auto data=b57::Parser{raw}.parse();auto& j=data.kind=='['?data.only():data;
 j.allow({"sequences","name","modelSeeds"});
 Job out;out.name=j.at("name").str();
 check(out.name!="."&&out.name!=".."&&out.name.find('/')==string::npos,"unsafe name");
 vector<mixmsa::Chain> chains;map<string,Component> db;map<string,L> v;
 vector<pair<I,I>> bonds; b58::Ref ref; b58::Random rng{mt19937(uint32_t(seed))};
 F rest;I n=0,m=0,uid=0,entity=0;
 auto path=[&](string s)->string{
  if(s.empty())return {};
  if(string(root)=="/" && s.starts_with("/"))s=s.substr(1);
  else if(s.starts_with("/sharedata/"))s=s.substr(11);
  filesystem::path p(s);
  check(!p.is_absolute()&&find(p.begin(),p.end(),"..")==p.end(),"MSA path");
  return filesystem::absolute(filesystem::path(root)/p).string();
 };
 for(auto& item:j.at("sequences").arr){
  check(item.obj.size()==1,"sequence type");auto& [type,seq]=*item.obj.begin();
  seq.allow({"count","sequence","ligand","pairedMsaPath","unpairedMsaPath","templatesPath","id"});
  string kind=map<string,string>{{"proteinChain","protein"},{"rnaSequence","rna"},{"dnaSequence","dna"},{"ligand","ligand"}}.at(type);
  bool lig=kind=="ligand",pro=kind=="protein",rna=kind=="rna";
  string s=get(seq,lig?"ligand":"sequence");check(!s.empty(),"sequence");
  if(lig){check(s.starts_with("CCD_")&&s.find('_',4)==string::npos,"single CCD ligand required");s=s.substr(4);}
  I count=seq.obj.count("count")?stoll(seq.at("count").value):1;
  check(count>0&&count<10000,"copies");
  for(I sym=0;sym<count;sym++){
   I ch=chains.size(),start=out.atoms.size(),first=n;
   string id;
   for(I x=ch+1;x;x=(x-1)/26)id=char('A'+(x-1)%26)+id;
   for(I pos=1,len=lig?1:s.size();pos<=len;pos++){
    string name=lig?s:pro?aa(s[pos-1]):(rna?"":"D")+s.substr(pos-1,1);
    if(!lig&&!pro)check(string(rna?"AGCU":"AGCT").find(s[pos-1])!=string::npos,"nonstandard base");
    if(!db.count(name))db.emplace(name,component(catalog,name));
    auto& comp=db.at(name);I base=out.atoms.size();
    vector<b58::Atom> keep;map<string,I> ix;array<I,2> slots{};
    bool gly=pro&&name=="GLY",purine=!lig&&!pro&&(s[pos-1]=='A'||s[pos-1]=='G');
    I groups=lig?comp.atoms.size():gly?1:2;
    for(size_t k=0;k<comp.atoms.size();++k){
     auto& a=comp.atoms[k];auto& key=a.name;
     if(!lig&&((pro&&key=="OXT"&&pos!=len)||(!pro&&key=="OP3"&&pos>1)))continue;
     I i=out.atoms.size(),local=i-base;ix[key]=i;keep.push_back(a);
     out.atoms.push_back({id,to_string(entity+1),name,key,comp.elements[k],kind,int(pos),a.xyz,a.valid});
     I group=lig?local:pro?!(gly||key=="CA"||key=="C"||key=="N"||key=="O"||key=="OXT"):!(key.ends_with("'")||key=="P"||key.starts_with("OP"));
     v["atom_to_token_idx"].push_back(n+(lig?local:0));
     v["atom_to_tokatom_idx"].push_back(lig?0:I(k));
     v["atom_to_structural_token_idx"].push_back(m+group);
     v["atom_to_structural_tokatom_idx"].push_back(lig?0:slots[group]++);
     v["is_protein"].push_back(pro);v["is_ligand"].push_back(lig);v["is_rna"].push_back(rna);v["is_dna"].push_back(kind=="dna");
     v["mol_id"].push_back(ch);v["entity_mol_id"].push_back(entity);v["mol_atom_index"].push_back(i-start);
     bool ca=pro?key=="CA":key=="C1'";
     v["pae_rep_atom_mask"].push_back(lig||ca);v["plddt_m_rep_atom_mask"].push_back(!lig&&ca);
     v["distogram_rep_atom_mask"].push_back(lig||key==(pro?(gly?"CA":"CB"):(purine?"C4":"C2")));
     bool rep=lig||(pro?(key=="CA"||key=="CB"):(key=="C4'"||key==(purine?"N9":"N1")));
     v["structural_distogram_rep_atom_mask"].push_back(rep);v["structural_pae_rep_atom_mask"].push_back(rep);
    }
    check(!keep.empty(),"empty component");
    ref.append(uid++,keep,true,rng);
    if(lig)for(auto [a,b]:comp.bonds)bonds.emplace_back(n+a,n+b);
    for(I g=0;g<groups;g++){
     I t=n+(lig?g:0),has=1; L frame;
     if(!lig)frame=pro?L{ix.at("N"),ix.at("CA"),ix.at("C")}:L{ix.at("C1'"),ix.at("C3'"),ix.at("C4'")};
     else{
      I b=base+g;frame={-1,b,-1};has=0;
      if(groups>=3){
       vector<pair<double,I>> near;
       for(I r=base;r<base+groups;r++)if(r!=b){
        double d=0;for(int h=0;h<3;h++){double f=double(ref.pos[b][h])-ref.pos[r][h];d+=f*f;}near.emplace_back(d,r);
       }
       partial_sort(near.begin(),near.begin()+2,near.end());
       I a=near[0].second,c=near[1].second;frame={a,b,c};
       double dot=0;for(int h=0;h<3;h++)dot+=(ref.pos[a][h]-ref.pos[b][h])*(ref.pos[c][h]-ref.pos[b][h]);
       has=ref.mask[a]&&ref.mask[b]&&ref.mask[c]&&near[0].first>1e-16&&abs(dot)<0.906307787*sqrt(near[0].first*near[1].first);
      }
     }
     if(lig||!g){
      v["token_index"].push_back(t);v["residue_index"].push_back(pos);v["entity_id"].push_back(entity);v["sym_id"].push_back(sym);v["asym_id"].push_back(ch);
      rest.resize(32*(t+1));rest[t*32+(lig?20:mixmsa::code(s[pos-1],kind))]=1;
      v["has_frame"].push_back(has);auto& f=v["frame_atom_index"];f.insert(f.end(),frame.begin(),frame.end());
     }
     auto& f=v["structural_frame_atom_index"];f.insert(f.end(),frame.begin(),frame.end());
     v["structural_has_frame"].push_back(has);v["structural_token_index"].push_back(m+g);
     v["structural_is_polymer"].push_back(!lig);v["structural_polymer_type"].push_back(lig?0:pro?1:rna?3:2);
     v["structural_seq_pos"].push_back(pos);v["subtoken_role"].push_back(lig?0:(pro?1:rna?5:3)+g);
     v["parent_residue_idx"].push_back(t);v["twin_token_idx"].push_back(lig||gly?-1:m+1-g);
     v["prev_parent_residue_idx"].push_back(pos==1?-1:t-1);v["next_parent_residue_idx"].push_back(pos==len?-1:t+1);
    }
    n+=lig?groups:1;m+=groups;
   }
   chains.push_back({kind,lig?string(n-first,'X'):s,path(get(seq,"pairedMsaPath")),path(get(seq,"unpairedMsaPath")),int(n-first)});
  }
  ++entity;
 }
 I a=out.atoms.size();check(n>0&&m>0&&a>0,"empty input");
 auto add=[&](string k,L shape,auto vals){put(out,k,shape,std::move(vals));};
 v["subtoken_role_id"]=v.at("subtoken_role");v["residue_token_group_id"]=v.at("parent_residue_idx");
 for(auto& [k,x]:v){I len=x.size();add(k,k.ends_with("frame_atom_index")?L{len/3,3}:L{len},std::move(x));}
 add("restype",{n,32},std::move(rest));F adj(n*n);for(auto [u,w]:bonds)adj[u*n+w]=adj[w*n+u]=1;
 add("token_bonds",{n,n},std::move(adj));add("bond_mask",{a,a},L(a*a));add("modified_res_mask",{a},L(a));
 add("resolution",{1},F{-1});add("inference_seed",{},L{seed});
 add("ref_mask",{a},std::move(ref.mask));add("ref_charge",{a},std::move(ref.charge));add("ref_atom_name_chars",{a,4,64},std::move(ref.name));
 add("ref_element",{a,128},std::move(ref.element));add("ref_space_uid",{a},ref.uid);
 F xyz;xyz.reserve(3*a);for(auto& p:ref.pos)xyz.insert(xyz.end(),p.begin(),p.end());add("ref_pos",{a,3},std::move(xyz));
 I b=(a+31)/32;F delta(b*32*128*3);B same(b*32*128),valid(same.size());
 for(I j=0;j<b;j++)for(I i=0;i<32;i++)for(I l=0;l<128;l++){
  I q=j*32+i,k=j*32+l-48,z=q*128+l;bool ok=k>=0&&k<a;
  valid[(i*b+j)*128+l]=q<a&&ok;same[z]=(q<a?ref.uid[q]:0)==(ok?ref.uid[k]:0);
  for(I h=0;h<3;h++)delta[3*z+h]=(q<a?ref.pos[q][h]:0.f)-(ok?ref.pos[k][h]:0.f);
 }
 add("d_lm",{b,32,128,3},std::move(delta));add("v_lm",{b,32,128,1},std::move(same));add("pad_info.mask_trunked",{32,b,128},std::move(valid));
 for(auto k:{"template_restype","template_aatype"})add(k,{4,n},L(4*n,31));
 add("template_all_atom_mask",{4,n,37},F(4*n*37));add("template_all_atom_positions",{4,n,37,3},F(4*n*37*3));
 add("template_atom_mask",{4,n,24},L(4*n*24));add("template_atom_positions",{4,n,24,3},F(4*n*24*3));
 for(auto k:{"template_pseudo_beta_mask","template_backbone_frame_mask"})add(k,{4,n,n},F(4*n*n));
 add("template_distogram",{4,n,n,39},F(4*n*n*39));add("template_unit_vector",{4,n,n,3},F(4*n*n*3));
 L vis(4*n);iota(vis.begin(),vis.end(),1);for(auto& i:vis)i=-i;
 add("template_visibility_id",{4,n},std::move(vis));add("template_token_mask",{4,n},B(4*n));
 mixmsa::build(chains,add);return out;
}
#ifdef CHECK_FIELDS
int main(int argc,char**argv)try{
 for(int i=3;i<argc;i++){
  auto j=prepare(argv[1],argv[i],argv[2],101);
  for(auto& [k,v]:j.fields)cout<<j.name<<" "<<k<<" "<<b57::sha(string_view((const char*)v.ptr.get(),v.bytes))<<"\n";
 }
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
#endif
