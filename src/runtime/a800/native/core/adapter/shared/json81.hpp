#pragma once
// Compact full-data JSON and four-space summary JSON for the single-chain CPU profile.
#include <b66_single.hpp>
#include <charconv>
#include <cfenv>
#include <array>
#include <vector>
#include <future>
#include <cmath>
#include <algorithm>
#include <string_view>

namespace json81 {
using b66::T;
using b66::need;
using b66::Weights;
using std::string;

inline void real(string& out,float value,bool round) {
    if(round) {
        // np.round(..., 2) keeps the original single-precision dtype.
        value=std::nearbyint(value*100.f)/100.f;
    }
    need(std::isfinite(value),"JSON finite value");
    char buf[96];
    auto style=std::abs(double(value))>=1.e-4 && std::abs(double(value))<1.e16
              ? std::chars_format::fixed : std::chars_format::general;
    auto [end,ec]=std::to_chars(buf,buf+sizeof(buf),double(value),style);
    need(ec==std::errc{},"number encoding");
    std::string_view digits(buf,end-buf);
    out+=digits;
    if(digits.find_first_of(".eE")==digits.npos)out+=".0";
}

// Exact per-process spelling of positive hundredths in compact float planes.
// Derive every entry with the same float division and host encoder as real().
struct Spelling {
    std::array<char,32> bytes{};
    size_t n=0;
};
inline const auto& hundredths(){
    static const auto table=[]{
        std::vector<Spelling> t(10001);
        for(size_t i=0;i<t.size();++i){
            string text;
            real(text,static_cast<float>(i)/100.f,false);
            need(text.size()<=t[i].bytes.size(),"hundredth length");
            std::copy(text.begin(),text.end(),t[i].bytes.begin());
            t[i].n=text.size();
        }
        return t;
    }();
    return table;
}
inline void plane(string& out,const float* data,int64_t rows,int64_t cols){
    const auto& t=hundredths();
    out.reserve(out.size()+static_cast<size_t>(rows*cols)*21+2*rows+2);
    out+='[';
    for(int64_t r=0;r<rows;++r){
        if(r)out+=", ";
        out+='[';
        for(int64_t c=0;c<cols;++c){
            if(c)out+=", ";
            const float x=*data++;
            const float key=std::nearbyint(x*100.f);
            if(!std::signbit(key) && key<=10000.f){
                const auto& part=t[static_cast<size_t>(key)];
                out.append(part.bytes.data(),part.n);
            }else real(out,x,true);
        }
        out+=']';
    }
    out+=']';
}

inline void emit(string& out,const T& value,bool pretty) {
    need(value.is_cpu() && !value.requires_grad() && value.dim()<=2 &&
         value.numel()>0 && value.numel()<=2048*2048,"output tensor bounds");
    auto v=value.contiguous();
    if(!pretty && v.dim()==2 && v.scalar_type()==at::kFloat && v.numel()>=4096){
        plane(out,v.const_data_ptr<float>(),v.size(0),v.size(1));
        return;
    }
    auto item=[&](int64_t i){
        switch(v.scalar_type()) {
        case at::kFloat:real(out,v.const_data_ptr<float>()[i],!pretty);break;
        case at::kLong:out+=std::to_string(v.const_data_ptr<int64_t>()[i]);break;
        case at::kInt:out+=std::to_string(v.const_data_ptr<int>()[i]);break;
        case at::kBool:out+=v.const_data_ptr<bool>()[i]?"true":"false";break;
        default:throw std::invalid_argument("JSON tensor type");
        }
    };
    if(v.dim()==0){item(0);return;}
    auto array=[&](int64_t n,int indent,auto write){
        out+='[';
        for(int64_t i=0;i<n;++i) {
            if(i)out+=pretty?",":", ";
            if(pretty){out+='\n';out.append(indent+4,' ');}
            write(i);
        }
        if(pretty){out+='\n';out.append(indent,' ');}
        out+=']';
    };
    if(v.dim()==1)array(v.size(0),4,item);
    else array(v.size(0),4,[&](int64_t i){
        array(v.size(1),8,[&](int64_t j){item(i*v.size(1)+j);});
    });
}

template<class Keys>
string dump(const Weights& obj,const Keys& order,bool summary) {
    need(std::fegetround()==FE_TONEAREST,"JSON rounding mode");
    string out="{";
    if(!summary) {
        size_t reserve=0;
        for(const auto& entry:obj){
            const auto& t=entry.second;
            if(t.dim()==2 && t.scalar_type()==at::kFloat &&
               t.numel()>=65536 && t.numel()<=2048*2048 && entry.first!="atom_coordinate")
                reserve+=size_t(t.numel())*21+2*size_t(t.size(0))+2;
        }
        if(reserve)out.reserve(reserve+256*1024);
    }
    std::set<string> seen;
    bool first=true;
    for(const auto& label:order) {
        string k(label);
        need(!k.empty() && k.find_first_not_of("abcdefghijklmnopqrstuvwxyz_0123456789")==string::npos &&
             seen.insert(k).second && obj.contains(k),"JSON field");
        if(!summary && (k=="atom_coordinate" || k=="atom_is_polymer"))continue;
        if(!first)out+=summary?",":", ";
        if(summary)out+="\n    ";
        first=false;
        out+='"';out+=k;out+="\": ";
        emit(out,obj.at(k),summary);
    }
    need(seen.size()==obj.size() && !first,"JSON inventory");
    out+=summary?"\n}":"}";
    return out;
}

// All tensors have already been copied to the host. A job owns its result
// until this scope drains. The caller alone creates files and orders writes.
template<class Samples,class Keys,class Write>
void ordered_full(const Samples& samples,const Keys& keys,Write write){
    need(samples.size()==5,"five full results required");
    const auto& ref=samples.at(0).at("token_pair_pae");
    // Keep small arrays synchronous. Bound background work to four CPU jobs.
    // No worker writes a path, mutates a tensor or touches a CUDA stream.
    const bool parallel=ref.is_cpu() && ref.dim()==2 && ref.numel()>=65536
        && ref.numel()<=2048*2048;
    std::array<std::future<string>,4> pending;
    if(parallel){
        for(const auto& row:samples)
            for(const auto& item:row) need(item.second.is_cpu(),"CPU outputs only");
        for(size_t i=1;i<samples.size();++i)
            pending[i-1]=std::async(std::launch::async,[&samples,&keys,i]{
                return dump(samples.at(i),keys,false);
            });
    }
    for(size_t i=0;i<samples.size();++i){
        auto payload=(parallel && i>0)?pending[i-1].get():dump(samples.at(i),keys,false);
        write(int(i),payload);
    }
}
}
