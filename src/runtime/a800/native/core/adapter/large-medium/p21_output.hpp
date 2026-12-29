#include "geometry.hpp"
#pragma once
#include "p21_confidence.hpp"
#include "p21_writer.hpp"
namespace p21output {
// Call after raw GPU/CPU heads and coordinates have completed. All six predictions
// and residue-space features must remain live through run(). No inference_mode.
inline b81::Result score(const b66::Weights& residue,const b66::Weights& predictions){return p21score::run(residue,predictions,recycle36::rounds());}
template<class Job> void save(const Job& job,const std::filesystem::path& root,const std::string& name,unsigned seed,const b81::Result& result){
 b66::need(ode_request::active().allows(seed),"P21 seed");
 b66::need(ode_request::active().sampled(job.info)>0,"P21 job geometry");
 p21writer::save(job,root,name,seed,p21score::coordinates(result),result);
}
}
