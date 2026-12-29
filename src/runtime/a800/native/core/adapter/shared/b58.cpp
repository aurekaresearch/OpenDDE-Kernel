// Independent reference-coordinate feasibility gate; generic chemistry only.
// B57 owns the raw job parser. No per-target activation, RNG state or atom list is read.
#define B57_LIBRARY
#include "b57.cpp"
#include <random>
#include <sstream>
namespace b58 {
using namespace std;
using b57::check;
using Point=array<float,3>;
struct Atom {string name;int atomic,charge,valid; Point xyz;};
using DB=map<char,vector<Atom>>;
DB catalogue(istream& f){
    DB db;
    for(char aa:string_view("ACDEFGHIKLMNPQRSTVWY")){
        char key;int count;
        check(bool(f>>key>>count)&&aa==key&&count>=5&&count<=16,"record");
        unordered_set<string> names;
        for(int j=0;j<count;++j){
            Atom a;
            check(bool(f>>a.name>>a.atomic>>a.charge>>a.valid),"atom");
            check(a.name.size()<=4&&names.insert(a.name).second&&a.atomic>=1&&a.atomic<=118&&
                   abs(int64_t(a.charge))<=8&&(a.valid==0||a.valid==1),"metadata");
            for(char c:a.name)check(c>=32&&c<96,"ascii");
            for(float& v:a.xyz){
                uint32_t u;check(bool(f>>u),"xyz");v=bit_cast<float>(u);
                check(isfinite(v)&&abs(v)<1000,"coordinate");
            }
            db[key].push_back(a);
        }
        for(auto k:{"CA","N","C","O","OXT"})check(names.contains(k),"backbone or OXT");
    }
    f>>ws;check(f.eof(),"extra");return db;
}
struct Random {
    mt19937 gen;
    int draws=0;
    double uniform(){
        uint32_t a=gen()>>5,b=gen()>>6;draws+=2;
        return (double(a)*0x1p26+double(b))*0x1p-53;
    }
    array<double,2> polar(){
        for(;;){
            double x=2*uniform()-1,y=2*uniform()-1;
            double t=x*x+y*y;
            if(t>0&&t<1){
                double r=sqrt(-2*log(t)/t);
                return {y*r,x*r};
            }
        }
    }
};
// Uniform translation in [-1,1)^3, normalized 4D Gaussian to a rotation.
struct Rotation {
    array<double,3> offset;
    double r[3][3];
    explicit Rotation(Random& rng){
        for(auto& t:offset)t=2*rng.uniform()-1;
        auto [x,y]=rng.polar();auto [z,w]=rng.polar();
        double norm=sqrt(x*x+y*y+z*z+w*w);
        check(isfinite(norm)&&norm>0,"norm");
        x/=norm;y/=norm;z/=norm;w/=norm;
        double q[]={x,y,z};
        for(int i=0;i<3;++i){
            int j=(i+1)%3,k=(i+2)%3;
            r[i][i]=w*w+q[i]*q[i]-q[j]*q[j]-q[k]*q[k];
            r[i][j]=2*(q[i]*q[j]-w*q[k]);
            r[j][i]=2*(q[i]*q[j]+w*q[k]);
        }
    }
    Point apply(Point xyz,Point mean) const {
        Point out;
        for(int i=0;i<3;++i){
            double sum=0;
            for(int j=0;j<3;++j)sum+=r[i][j]*double(xyz[j]-mean[j]);
            out[i]=float(sum+offset[i]);
        }
        return out;
    }
};
struct Ref {
    vector<Point> pos;
    vector<int64_t> uid, charge, mask, element, name;
    void append(int index,const vector<Atom>& aa,bool last,Random& rng) {
        Point mean{};int n=0;
        for(auto& a:aa)if(last||a.name!="OXT"){
            ++n;for(int i=0;i<3;++i)mean[i]+=a.xyz[i];
        }
        for(float& x:mean)x/=n;
        Rotation transform(rng);
        for(auto& a:aa)if(last||a.name!="OXT"){
            size_t i=pos.size();
            pos.push_back(transform.apply(a.xyz,mean));
            uid.push_back(index);charge.push_back(a.charge);mask.push_back(a.valid);
            element.resize(128*(i+1));element[i*128+a.atomic-1]=1;
            name.resize(256*(i+1));
            for(size_t k=0;k<4;++k)
                name[i*256+k*64+(k<a.name.size()?a.name[k]-32:0)]=1;
        }
    }
};
static_assert(sizeof(Point)==12);
template<class T>void write(const vector<T>& x){
    cout.write(reinterpret_cast<const char*>(x.data()),x.size()*sizeof(T));
}
} // b58
int main(int argc,char**argv)try{
    using namespace b58;
    check(argc==6,"ROOT JOB JOB_SHA SEED GENERIC_CCD_SHA");
    auto doc=b57::read(filesystem::canonical(argv[1]),argv[2],argv[3],1<<20);
    b57::Job job(b57::Parser{doc}.parse());
    auto seed=stoull(argv[4]);check(seed<=UINT32_MAX&&to_string(seed)==argv[4],"seed");
    string raw(65537,' ');cin.read(raw.data(),raw.size());raw.resize(cin.gcount());
    check(raw.size()<=65536&&b57::sha(raw)==argv[5],"dictionary pin");
    istringstream stream(raw);auto db=catalogue(stream);
    Ref out;Random rng{mt19937(uint32_t(seed))};
    for(size_t j=0;j<job.query.size();++j)
        out.append(int(j),db.at(job.query[j]),j+1==job.query.size(),rng);
    cout<<"REF "<<out.pos.size()<<" "<<rng.draws<<"\n";
    write(out.pos);write(out.uid);write(out.charge);write(out.mask);write(out.element);write(out.name);
    vector<uint32_t> probe(624);for(auto& x:probe)x=rng.gen();
    write(probe);
    cout.flush();check(bool(cout),"pipe");return 0;
}catch(const std::exception& e){std::cerr<<"decline: "<<e.what()<<"\n";return 2;}
