#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
namespace mixmsa {
struct Chain {std::string kind,sequence,paired,unpaired;int tokens;};
inline void need(bool b,const char* s){if(!b)throw std::runtime_error(s);}
inline int code(char c,const std::string& k){
 if(c=='-')return 31;if(c<'A'||c>'Z')return -1;
 if(k=="rna"){auto p=std::string("AGCU").find(c);return p==std::string::npos?25:21+int(p);}
 if(k=="dna"){auto p=std::string("AGCT").find(c);return p==std::string::npos?30:26+int(p);}
 constexpr int tab[]={0,3,4,3,6,13,7,8,9,20,11,10,12,2,20,14,5,1,15,16,4,19,17,20,18,6};return tab[c-'A'];
}
struct Row {std::string ids;std::vector<int> del;std::string desc;};
inline std::string read(const std::string& p){if(p.empty())return {};need(p.front()=='/',"MSA paths must be absolute");std::ifstream in(p,std::ios::binary);need(bool(in),"MSA file open");std::ostringstream s;s<<in.rdbuf();need(!in.bad(),"MSA file read");return s.str();}
inline std::vector<Row> parse(std::string raw,const Chain& c,bool dedup){
 std::vector<std::pair<std::string,std::string>> seqs;std::istringstream in(raw);std::string l,seq,desc;bool head=false;
 auto save=[&]{if(head)seqs.emplace_back(seq,desc);seq.clear();};
 while(std::getline(in,l)){auto a=l.find_first_not_of(" \r\t");if(a==l.npos)continue;auto b=l.find_last_not_of(" \r\t");l=l.substr(a,b-a+1);if(l[0]=='#')continue;if(l[0]=='>'){save();head=true;desc=l.substr(1);}else{need(head,"MSA missing header");seq+=l;}}save();
 if(seqs.empty())seqs.emplace_back(c.kind=="ligand"?std::string(c.tokens,'X'):c.sequence,"Original query");
 std::unordered_set<std::string> seen;std::vector<Row> rows;
 for(auto& [s,d]:seqs){std::string stripped;for(char x:s)if(!(x>='a'&&x<='z'))stripped+=x;if(dedup&&!seen.insert(stripped).second)continue;
 Row r{std::string(c.tokens,0),std::vector<int>(c.tokens),d};size_t j=0;int inserts=0;
 for(unsigned char x:s){need(x<128,"non ASCII MSA");int v=code(char(x),c.kind);if(v<0){++inserts;continue;}if(j<size_t(c.tokens)){r.ids[j]=char(v);r.del[j]=inserts;}++j;inserts=0;}need(rows.size()||j==size_t(c.tokens),"MSA first row width");rows.push_back(std::move(r));}
 return rows;
}
inline std::string species(std::string s){
 auto a=s.find_first_not_of(" \t\r\n");if(a==s.npos)return {};auto b=s.find_last_not_of(" \t\r\n");s=s.substr(a,b-a+1);
 static const std::regex up(R"(^(?:tr|sp)\|[A-Z0-9]{6,10}(?:_\d+)?\|(?:[A-Z0-9]{1,10}_)([A-Z0-9]{1,5}))");
 static const std::regex ur(R"(^UniRef100_[^_]+_([^_/]+))");std::smatch m;
 return std::regex_search(s,m,up)||std::regex_search(s,m,ur)?m[1].str():std::string();
}
template<class Emit> void build(const std::vector<Chain>& chains,Emit emit){
 need(!chains.empty(),"no MSA chains");size_t n=0;std::set<std::string> prot;
 for(auto& c:chains){need(c.tokens>0,"empty chain tokens");need(c.kind=="protein"||c.kind=="rna"||c.kind=="dna"||c.kind=="ligand","MSA chain kind");need(c.kind=="ligand"||c.tokens==int(c.sequence.size()),"MSA nonstandard residue/token map unsupported");n+=c.tokens;if(c.kind=="protein")prot.insert(c.sequence);}
 bool pairing=prot.size()>1;std::vector<std::vector<Row>> u,p;std::vector<float> profile(n*32),mean(n);size_t base=0;
 for(auto& c:chains){bool active=c.kind!="ligand"&&c.sequence.size()>4;
 std::string paired=c.kind=="protein"?read(c.paired):std::string();std::string unpaired=(c.kind=="protein"||c.kind=="rna")?read(c.unpaired):std::string();
 if(!paired.empty()&&paired.back()!='\n')paired+='\n';
 auto pool=parse(active?paired+unpaired:"",c,true);auto pair=parse(active&&pairing&&c.kind=="protein"?paired:"",c,false);
 std::vector<uint64_t> hist(size_t(c.tokens)*32),ds(c.tokens);
 for(auto& r:pool)for(int j=0;j<c.tokens;++j){++hist[size_t(j)*32+uint8_t(r.ids[j])];ds[j]+=r.del[j];}
 for(size_t j=0;j<hist.size();++j)profile[base*32+j]=float(double(hist[j])/pool.size());
 for(int j=0;j<c.tokens;++j)mean[base+j]=float(double(ds[j])/pool.size());
 base+=c.tokens;u.push_back(std::move(pool));p.push_back(std::move(pair));}
 if(pairing){
 // Exact bilateral unique-species path. Ambiguous species/rank order is rejected,
 // never guessed from a platform-dependent NumPy argsort.
 std::vector<size_t> pi;for(size_t i=0;i<chains.size();++i)if(chains[i].kind=="protein")pi.push_back(i);
 need(pi.size()==2,"MSA pairing currently requires two protein chains");
 std::map<std::string,std::vector<size_t>> maps[2];
 for(int j=0;j<2;++j)for(size_t r=0;r<p[pi[j]].size();++r){auto sp=species(p[pi[j]][r].desc);if(!sp.empty())maps[j][sp].push_back(r);}
 std::map<size_t,std::pair<size_t,size_t>> ranks;
 for(auto& [sp,idx]:maps[0])if(maps[1].count(sp)){auto& other=maps[1][sp];need(idx.size()==1&&other.size()==1&&idx[0]&&other[0],"ambiguous MSA species sorting");need(ranks.emplace(idx[0]*other[0],std::pair{idx[0],other[0]}).second,"ambiguous MSA rank tie");}
 std::vector<std::pair<size_t,size_t>> sel{{0,0}};size_t prev=0;
 for(auto& [product,ij]:ranks){need(double(product-prev)>double(product)*1e-4,"MSA rank precision tie");if(sel.size()<8192)sel.push_back(ij);prev=product;}
 for(size_t i=0;i<chains.size();++i){std::vector<Row> chosen;for(auto ij:sel){int r=i==pi[0]?int(ij.first):i==pi[1]?int(ij.second):-1;chosen.push_back(r<0?(chosen.empty()?p[i][0]:Row{std::string(chains[i].tokens,31),std::vector<int>(chains[i].tokens),""}):p[i].at(r));}p[i]=std::move(chosen);std::unordered_set<std::string> excluded;for(auto& r:p[i])excluded.insert(r.ids);std::erase_if(u[i],[&](auto& r){return excluded.count(r.ids);});}
 }
 // Stock filters paired rows globally only after unpaired cleanup.
 std::vector<size_t> live_pairs;
 for(size_t r=0;r<p[0].size();++r){bool nongap=false;for(auto& side:p)nongap|=side[r].ids.find_first_not_of(char(31))!=std::string::npos;if(nongap)live_pairs.push_back(r);}
 for(auto& side:p){std::vector<Row> kept;for(auto r:live_pairs)kept.push_back(std::move(side[r]));side=std::move(kept);}
 size_t pd=std::min<size_t>(8192,p[0].size()),ud=0;int64_t pu=1,ru=1;
 for(size_t i=0;i<chains.size();++i){if(p[i].size()!=pd)need(false,"MSA paired depth mismatch");u[i].resize(std::min(u[i].size(),16384-pd));ud=std::max(ud,u[i].size());if(chains[i].kind=="protein")pu=std::max<int64_t>(pu,u[i].size());if(chains[i].kind=="rna")ru=std::max<int64_t>(ru,u[i].size());}
 size_t depth=pd+ud;need(depth&&depth*n<=size_t(256)*1024*1024,"MSA host size limit");std::vector<int64_t> msa(depth*n,31);std::vector<int8_t> deletion(depth*n);std::vector<float> value(depth*n),has(depth*n);std::vector<uint8_t> mask(depth*n,1);base=0;
 for(size_t i=0;i<chains.size();++i){auto& c=chains[i];for(size_t r=0;r<depth;++r){const Row* row=r<pd?&p[i][r]:r-pd<u[i].size()?&u[i][r-pd]:nullptr;bool allgap=!row||row->ids.find_first_not_of(char(31))==std::string::npos;
 for(int j=0;j<c.tokens;++j){size_t t=r*n+base+j;int d=row?std::min(row->del[j],127):0;msa[t]=c.kind!="protein"&&allgap?uint8_t(p[i][0].ids[j]):row?uint8_t(row->ids[j]):31;deletion[t]=int8_t(d);has[t]=float(d>0);value[t]=float(std::atan(double(d)/3.0)*(2.0/std::acos(-1.0)));}}
 base+=c.tokens;}
 emit("msa",std::vector<int64_t>{int64_t(depth),int64_t(n)},std::move(msa));emit("msa_mask",std::vector<int64_t>{int64_t(depth),int64_t(n)},std::move(mask));emit("deletion_matrix",std::vector<int64_t>{int64_t(depth),int64_t(n)},std::move(deletion));emit("deletion_value",std::vector<int64_t>{int64_t(depth),int64_t(n)},std::move(value));emit("has_deletion",std::vector<int64_t>{int64_t(depth),int64_t(n)},std::move(has));emit("profile",std::vector<int64_t>{int64_t(n),32},std::move(profile));emit("deletion_mean",std::vector<int64_t>{int64_t(n)},std::move(mean));
 auto scalar=[&](const char* name,int64_t v){emit(std::string(name),std::vector<int64_t>{},std::vector<int64_t>{v});};
 for(auto k:{"prot_unpaired_num_alignments","prot_unpair_num_alignments"})scalar(k,pu);for(auto k:{"prot_paired_num_alignments","prot_pair_num_alignments"})scalar(k,pd);for(auto k:{"rna_unpaired_num_alignments","rna_unpair_num_alignments"})scalar(k,ru);for(auto k:{"rna_paired_num_alignments","rna_pair_num_alignments"})scalar(k,1);
}
}
