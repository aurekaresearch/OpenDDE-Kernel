#include <future>
// A44. Read only the hash-pinned uncompressed BF16 release. Never executes pickle.
// The file must be immutable throughout the mapping lifetime; no shared writable views.
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <set>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#else
#if defined(ODE72_CRYPTO3_ABI)
// Explicit opt-in for Linux runtimes with libcrypto.so.3 but no development kit.
// Link against that exact SONAME. Opaque types are never instantiated here.
extern "C" {
struct evp_md_ctx_st;
struct evp_md_st;
struct engine_st;
using EVP_MD_CTX = evp_md_ctx_st;
EVP_MD_CTX *EVP_MD_CTX_new(void);
void EVP_MD_CTX_free(EVP_MD_CTX *);
const evp_md_st *EVP_sha256(void);
int EVP_DigestInit_ex(EVP_MD_CTX *,const evp_md_st *,engine_st *);
int EVP_DigestUpdate(EVP_MD_CTX *,const void *,size_t);
int EVP_DigestFinal_ex(EVP_MD_CTX *,unsigned char *,unsigned int *);
}
#else
#include <openssl/evp.h>
#endif
#endif
using namespace std;
using U=uint32_t;
using View=string_view;
static_assert(endian::native==endian::little && sizeof(float)==4);
static void ok(bool b,const char* msg="invalid metadata"){if(!b)throw runtime_error(msg);}
struct Digest {
 Digest(const Digest&)=delete;
 Digest& operator=(const Digest&)=delete;
#ifdef __APPLE__
 CC_SHA256_CTX x;
 Digest(){ok(CC_SHA256_Init(&x));}
 void add(View v){ok(v.size()<=UINT32_MAX&&CC_SHA256_Update(&x,v.data(),(CC_LONG)v.size()));}
#else
 EVP_MD_CTX* x=EVP_MD_CTX_new();
 Digest(){
  if(!x || EVP_DigestInit_ex(x,EVP_sha256(),nullptr)!=1){
   EVP_MD_CTX_free(x);
   throw runtime_error("SHA256 initialization");
  }
 }
 ~Digest(){EVP_MD_CTX_free(x);}
 void add(View v){ok(EVP_DigestUpdate(x,v.data(),v.size())==1);}
#endif
 string hex(){
  unsigned char out[32];
#ifdef __APPLE__
  ok(CC_SHA256_Final(out,&x));
#else
  unsigned len=0;ok(EVP_DigestFinal_ex(x,out,&len)==1&&len==32);
#endif
  char h[65]; for(int i=0;i<32;i++)snprintf(h+2*i,3,"%02x",out[i]); return h;
 }
};
static string sha(View v){Digest d;d.add(v);return d.hex();}
struct Map {
 int fd=-1; View data;
 Map()=default;
 Map(const Map&)=delete;
#include "parallel_verify.inc"
 void open_ck(const char* name){
  fd=open(name,O_RDONLY|O_CLOEXEC|O_NOFOLLOW);struct stat st{};
  ok(fd>=0&&fstat(fd,&st)==0&&S_ISREG(st.st_mode)&&st.st_size==2043703343,"file");
  void* p=mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
  ok(p!=MAP_FAILED,"map"); data=View(static_cast<char*>(p),st.st_size);
  verify_pieces();
 }
 ~Map(){if(identity.valid())identity.wait();if(!data.empty())munmap((void*)data.data(),data.size());if(fd>=0)close(fd);}
};
struct Cursor {
 View v;
 View take(size_t n){ok(n<=v.size());View r=v.substr(0,n);v.remove_prefix(n);return r;}
 U num(int n){U x=0;memcpy(&x,take(n).data(),n);return x;}
 void expect(View token){ok(take(token.size())==token);}
 bool eat(char b){if(!v.empty()&&v.front()==b){take(1);return true;}return false;}
 U memo=0;
 void put(){U i=eat('q')?num(1):(expect("r"),num(4));ok(i==memo++);}
 void get(U id){expect("h");ok(num(1)==id);}
 View text(){expect("X");auto r=take(num(4));put();return r;}
 U integer(){if(eat('K'))return num(1);if(eat('M'))return num(2);expect("J");return num(4);}
 vector<U> dims(){
  vector<U> r;if(eat(')'))return r;
  while(r.size()<3){r.push_back(integer());if(eat(char(0x84+r.size()))){put();return r;}}
  throw runtime_error("shape");
 }
};
struct Tensor {View name; vector<U> shape,stride; View bf16;};
// Explicit grammar of the single verified release. A GLOBAL is text, not a function.
static vector<Tensor> parse(View archive){
 Cursor z{archive};
 auto file=[&](string key){
  z.expect("PK\x03\x04"); z.take(2);ok(z.num(2)==2056&&z.num(2)==0);
  z.take(16);U sz=z.num(2),ext=z.num(2);
  ok(z.take(sz)=="opendde_v2/"+key);z.take(ext);
  ok((archive.size()-z.v.size())%64==0);
 };
 auto payload=[&](U n){
  auto v=z.take(n);z.expect("PK\x07\x08");z.take(4);ok(z.num(4)==n&&z.num(4)==n);return v;
 };
 file("data.pkl");Cursor p{payload(712234)};
 ok(sha(p.v)=="2a042c40169ecd57557ca6107ba12e24e85ec30c4b8d7569bec37ff8a5acc5fe");
 file(".format_version");ok(payload(1)=="1");
 file(".storage_alignment");ok(payload(2)=="64");
 file("byteorder");ok(payload(6)=="little");
 p.expect("\x80\x02}");p.put();ok(p.text()=="model");
 p.expect("ccollections\nOrderedDict\n");p.put();p.expect(")R");p.put();
 vector<Tensor> out;set<View> names;size_t total=0;
 for(int i=0;i<4483;i++){
  if(i%1000==0)p.expect("(");
  auto name=p.text();ok(names.insert(name).second&&!name.starts_with("module."));
  if(!i){p.expect("ctorch._utils\n_rebuild_tensor_v2\n");p.put();}else p.get(5);
  p.expect("((");
  if(!i){ok(p.text()=="storage");p.expect("ctorch\nBFloat16Storage\n");p.put();}
  else{p.get(6);p.get(7);}
  auto key=to_string(i);ok(p.text()==key);
  if(!i)ok(p.text()=="cpu");else p.get(9);
  U count=p.integer();p.expect("t");p.put();p.expect("Q");ok(p.integer()==0);
  auto shape=p.dims(),stride=p.dims();ok(shape.size()==stride.size());
  size_t size=1;
  for(size_t d=shape.size();d-->0;){ok(shape[d]&&stride[d]==size);size*=shape[d];}
  ok(size==count&&size<=UINT32_MAX/2);
  p.expect("\x89");p.get(2);p.expect(")R");p.put();p.expect("t");p.put();p.expect("R");p.put();
  if((i+1)%1000==0||i==4482)p.expect("u");
  file("data/"+key);out.push_back({name,shape,stride,payload(2*count)});total+=count;
 }
 p.expect("s.");ok(p.v.empty()&&p.memo==35864&&total==1021060914);
 file("version");ok(payload(2)=="3\n");file(".data/serialization_id");payload(40);
 ok(archive.size()-z.v.size()==2043408056);return out;
}
static string schema(const Tensor& t){
 string k(t.name);k+=":bf16";
 for(auto vec:{&t.shape,&t.stride}){k+=":";for(U val:*vec)k+=to_string(val)+",";}
 return k+"\n";
}
#ifndef B47_READER_ONLY
static void emit(const vector<Tensor>& tensors,bool proof){
 Digest index,raw,full;vector<U> page(65536);
 for(auto& t:tensors){
  index.add(schema(t));
  if(!proof)continue;
  raw.add(t.bf16);
  for(size_t off=0;off<t.bf16.size();){
   auto n=min(page.size(),(t.bf16.size()-off)/2);
   for(size_t j=0;j<n;j++){
    uint16_t x;memcpy(&x,t.bf16.data()+off+2*j,2);
    ok((x&0x7f80)!=0x7f80,"nonfinite");
    page[j]=U(x)<<16;
   }
   full.add(View((const char*)page.data(),n*4));off+=n*2;
  }
 }
 printf("{\"tensors\":%zu,\"index\":\"%s\"",tensors.size(),index.hex().c_str());
 if(proof)printf(",\"bf16\":\"%s\",\"fp32\":\"%s\"",raw.hex().c_str(),full.hex().c_str());
 puts("}");
}
int main(int argc,char**argv){
 try{
  ok(argc==3&& (View(argv[1])=="--scan"||View(argv[1])=="--proof"),"use --scan/--proof opendde_v2.pt");
  Map m;m.open_ck(argv[2]);auto tensors=parse(m.data);
  emit(tensors,View(argv[1])=="--proof");return 0;
 }catch(const exception& e){fprintf(stderr,"A44 reject: %s\n",e.what());return 2;}
}
#endif
