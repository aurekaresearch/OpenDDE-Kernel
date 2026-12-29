"""CPU actual-C++ schedule/retirement and independent receipt checks; no CUDA/Torch."""
import ast
import argparse
import contextlib
import io
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).parents[2]/'src/runtime'
HEADER=ROOT/'a800/native/core/model/shared/recycle.hpp'
CLI=ROOT/'a800/native/runtime/cli.py'
DRIVER=ROOT/'a800/native/core/operators/large-medium/range_driver.inc'

def function(text,anchor):
 start=text.index(anchor);i=text.index('{',start);depth=1;j=i+1
 while depth:
  depth+=(text[j]=='{')-(text[j]=='}');j+=1
 return text[start:j]

def helpers(text):
 nodes=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name in {'attention_counts375','schedule375','command375'}]
 def require(ok,msg):
  if not ok:raise ValueError(msg)
 env=dict(math=math,require=require,argparse=argparse,os=os,Path=Path);exec(compile(ast.Module(body=nodes,type_ignores=[]),'<real receipt functions>','exec'),env);return env

HARNESS=r'''
#include <iostream>
#include <sstream>
#include <iomanip>
#include <array>
#include <set>
#include "recycle.hpp"
using CUdeviceptr=unsigned long long;
std::set<CUdeviceptr> live;
void ensure(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
int cuStreamSynchronize(std::nullptr_t){return 0;}
int cuMemFree(CUdeviceptr p){ensure(live.erase(p)==1,"double free or foreign pointer");return 0;}
void cu(int x){ensure(!x,"driver error");}
struct Driver {
 unsigned mode117=5,blocks23=0,freed117=0,alloc120=0,free120=0,qw117=0;
 unsigned loads120[2]={0,0};CUdeviceptr temp117=0,cache117=0;
END117
};
int main(int argc,char** argv){
 if(argc!=2)return 1;
 if(std::string(argv[1])=="caps"){
  setenv("ODE_OPTIONS375","1",1);
  for(unsigned cap=1;cap<=10;++cap){
   unsigned mask=1u<<(cap-1);if(cap>5)mask|=1u<<4;
   unsigned active=0,shorts=0;
   for(unsigned seed=0;seed<2;++seed)for(unsigned r=0;r<cap;++r)
    for(unsigned l=0;l<48;++l)for(unsigned d=0;d<2;++d){
     auto h=recycle36::heads(l,d,r,cap,mask);active+=h;shorts+=(h<16);
    }
   std::cout<<"["<<cap<<","<<mask<<","<<active<<","<<shorts<<","<<192*std::popcount(mask)<<"]\n";
  }
  return 0;
 }
 setenv("ODE_OPTIONS375",argv[1],1);
 std::string a,b;
 while(std::cin>>a>>b){
  if(a.size()!=10||b.size()!=10)return 2;
  recycle36::state={};live={101};Driver driver;driver.cache117=101;
  std::ostringstream rows,certs;rows<<std::setprecision(17);bool rf=true,cf=true;
  unsigned executed[2]={},active=0,shorts=0,finals=0;
  for(unsigned seed=0;seed<2;++seed){
   recycle36::state.begin();driver.temp117=201+seed;live.insert(driver.temp117);
   for(unsigned k=1;k<=recycle36::rounds();++k){
    unsigned before=recycle36::rounds();
    for(unsigned l=0;l<48;++l)for(unsigned d=0;d<2;++d){
     unsigned h=recycle36::heads(l,d,k-1,before,recycle36::state.protect[seed]);
     if(recycle36::compress()){active+=h;shorts+=(h<16);finals+=(k==before);}
    }
    driver.blocks23+=48;
    // Actual source body executes BEFORE Monitor/Protocol check.
    driver.end117();
    if(recycle36::adapt())ensure(driver.temp117&&driver.cache117,"uncertified retirement");
    char c=(seed?b:a)[k-1];double s=0,z=0;
    if(recycle36::adapt()&&k>=3){
     if(c=='0')s=z=.1;
     else if(c=='1'){s=.001;z=.01;}
     else if(c=='2'){s=.0005;z=.03;}
     else if(c=='3')s=z=.02;
     else if(c=='4')s=z=.020000001;
     else return 3;
    }
    recycle36::state.check(k,s,z,recycle36::mode51());
    if(recycle36::adapt()&&k==before&&before<10){
     if(!cf)certs<<',';cf=false;
     certs<<'['<<seed+1<<','<<k<<','<<before<<','<<recycle36::rounds()<<','
          <<unsigned(recycle36::state.completed==recycle36::state.calls)<<']';
    }
    if(!rf)rows<<',';rf=false;
    rows<<'['<<seed+1<<','<<k<<','<<s<<','<<z<<','<<recycle36::rounds()<<']';
    ++executed[seed];
   }
   ensure(recycle36::state.completed==seed+1,"seed never certified");
   // New owner synchronization commits retirement before suffix allocation.
   if(recycle36::adapt())driver.end117();
   ensure(!driver.temp117&&driver.freed117==seed+1,"scratch not retired once");
   ensure(bool(driver.cache117)==(seed==0),"weight bank seed ownership");
  }
  unsigned replay=0,replay_short=0;
  if(recycle36::compress())for(unsigned seed=0;seed<2;++seed)
   for(unsigned r=0;r<executed[seed];++r)for(unsigned l=0;l<48;++l)for(unsigned d=0;d<2;++d){
    auto h=recycle36::heads(l,d,r,executed[seed],recycle36::state.terminal_masks[seed] | recycle36::state.protect[seed]);
    replay+=h;replay_short+=(h<16);
   }
  ensure(replay==active&&replay_short==shorts,"historical full-head work lost");
  ensure(live.empty(),"leaked allocation");
  std::cout<<"{\"rows\":["<<rows.str()<<"],\"certs\":["<<certs.str()<<"],\"depths\":["<<executed[0]<<','<<executed[1]
    <<"],\"masks\":["<<recycle36::state.terminal_masks[0]<<','<<recycle36::state.terminal_masks[1]
    <<"],\"counts\":["<<active<<','<<shorts<<','<<finals<<"],\"frees\":"<<driver.freed117<<"}\n";
 }
}
'''

class FinalCertificateTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  compiler=shutil.which('clang++')or shutil.which('g++')
  if not compiler:raise unittest.SkipTest('C++20 host compiler required')
  cls.tmp=tempfile.TemporaryDirectory();base=Path(cls.tmp.name)
  spec=importlib.util.spec_from_file_location('materializer7',ROOT/'portable/native/materialize.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  paths=['core/model/shared/recycle.hpp','core/operators/shared/recycle_monitor.hpp',
         'core/operators/large-medium/range_driver.inc','core/model/large-medium/prediction.inc','runtime/cli.py']
  raw={key:(ROOT/'a800/native'/key).read_bytes()for key in paths}
  certified=raw.copy();mod.certify_recycle_stop(certified)
  mat=raw.copy();mod.configure_recycles(mat)
  cls.variants={};cls.native={'certified':certified,'materialized':mat};cls.materializer=mod
  for name,files in cls.native.items():
   d=base/name;d.mkdir();(d/'recycle.hpp').write_bytes(files['core/model/shared/recycle.hpp']);(d/'main.cpp').write_text(HARNESS.replace('END117',function(files['core/operators/large-medium/range_driver.inc'].decode(),'    void end117()')))
   subprocess.run([compiler,'-std=c++20','-O1',str(d/'main.cpp'),'-o',str(d/'check')],check=True,capture_output=True,text=True)
   cls.variants[name]=(d/'check',helpers(files['runtime/cli.py'].decode()))
 @classmethod
 def tearDownClass(cls):cls.tmp.cleanup()
 def execute(self,variant,choice,patterns):
  binary,helper=self.variants[variant];p=subprocess.run([str(binary),str(choice)],input=''.join(a+' '+b+'\n'for a,b in patterns),text=True,capture_output=True,check=True)
  return [json.loads(x)for x in p.stdout.splitlines()]
 def receipt(self,variant,choice,case,n=705):
  helpers_=self.variants[variant][1];a,b=case['depths'];k=(a+b)*48;p=(n*n+524287)//524288
  counts=[n,k,k,k,k,k,k*p,240,k*(2+3*p),k*(4+p),48*12288*516+256,((516*n*n+255)//256)*256,2]
  records={'OPTIONS375':[[str(x)for x in[choice,a,b,*case['counts']]]], 'DRIFT375':[[str(x)for x in r]for r in case['rows']], 'STOPCHECK7':[[str(x)for x in r]for r in case['certs']], 'PRECISION207':[['5','10','0','0','0']], 'JOINT117':[['five',*map(str,counts)]], 'FEED287':[[str(n),str(k),str((a+b)*47)]]}
  if n<=128:records.update(PRECISION207=[],JOINT117=[['off',str(n),str(k),*(['0']*11)]],FEED287=[[str(n),'0','0']])
  self.assertEqual(helpers_['schedule375'](lambda key:records.get(key,[]),n,choice),[a,b]);self.assertEqual(case['frees'],2);return records
 def test_exhaustive_binary_stability_and_both_seed_lifetimes(self):
  patterns=[('00'+format(i,'08b'),'00'+format(255-i,'08b'))for i in range(256)]
  for variant in self.variants:
   for choice in [2,3]:
    for case in self.execute(variant,choice,patterns):self.receipt(variant,choice,case);self.assertTrue(all(5<=x<=10 for x in case['depths']))
 def test_failed_final_then_later_stable_and_recorded_extra_work(self):
  for variant in self.variants:
   case=self.execute(variant,2,[('0011011111','0011111111')])[0]
   self.assertEqual(case['depths'],[8,5]);self.assertEqual(case['certs'][0],[1,5,5,10,0]);self.assertEqual(case['masks'][0],(1<<4)|(1<<7));self.receipt(variant,2,case)
 def test_repeated_rejection_and_cap_ten_is_hard_limit(self):
  for variant in self.variants:
   case=self.execute(variant,2,[('0011011011','0000000000')])[0];self.assertEqual(case['depths'],[10,10]);self.assertEqual(sum(c[-1]==0 for c in case['certs']),2);self.receipt(variant,2,case)
 def test_combined_rechecks_relaxed_and_boundary_stops_on_rebound(self):
  for variant in self.variants:
   case=self.execute(variant,3,[('0022000000','0033000000')])[0]
   self.assertEqual(case['depths'],[10,10])
   self.assertEqual(case['certs'],[[1,5,5,10,0],[2,5,5,10,0]])
   self.assertEqual(case['masks'],[528,528])
   if variant=='materialized':self.assertEqual(case['counts'],[28064,616,384])
   self.receipt(variant,3,case)
   case=self.execute(variant,3,[('0012200000','0033300000')])[0]
   self.assertEqual(case['depths'],[5,5])
   self.assertEqual(case['certs'],[[1,5,5,5,1],[2,5,5,5,1]])
   self.assertEqual(case['masks'],[16,16])
   if variant=='materialized':self.assertEqual(case['counts'],[14032,308,192])
   self.receipt(variant,3,case)
 def test_combined_needs_a_strict_measurement_in_the_confirmation_window(self):
  case=self.execute('materialized',3,[('0022200000','0022100000'),('0010222000','0021200000')])
  for trial in case:
   self.assertEqual(trial['depths'][0],10)
   self.assertEqual(trial['depths'][1],5)
   self.receipt('materialized',3,trial)
 def test_compression_only_and_no_stop_controls(self):
  for variant in self.variants:
   case=self.execute(variant,1,[('0011111111','0011111111')])[0];self.assertEqual(case['depths'],[10,10]);self.assertFalse(case['certs']);self.assertEqual(case['counts'],[27400,770,192]if variant=='materialized'else[24744,1386,192]);self.receipt(variant,1,case)
   self.assertEqual(self.variants[variant][1]['schedule375'](lambda key:[],100,0),[10,10])
 def test_relaxed_threshold_and_boundary_are_same_in_cpp_checker(self):
  for variant in self.variants:
   for choice in [2,3]:
    for case in self.execute(variant,choice,[('0022222222','0033333333'),('0044444444','0000000000')]):self.receipt(variant,choice,case)
 def test_near_threshold_plateau_cannot_certify_an_early_stop(self):
  for variant in self.variants:
   for choice in [2]:
    case=self.execute(variant,choice,[('0033333333','0011111111')])[0]
    self.assertEqual(case['depths'],[10,5])
    self.assertEqual(case['certs'][0],[1,5,5,10,0])
    self.receipt(variant,choice,case)
 def test_corrupt_or_missing_certificate_and_underreported_heads_rejected(self):
  for variant in self.variants:
   case=self.execute(variant,3,[('0011011111','0011111111')])[0];good=self.receipt(variant,3,case)
   for field in ['STOPCHECK7','DRIFT375','OPTIONS375']:
    bad=copy.deepcopy(good)
    if field=='OPTIONS375':bad[field][0][3]=str(int(bad[field][0][3])-332)
    else:bad[field]=bad[field][:-1]
    with self.assertRaises(ValueError):self.variants[variant][1]['schedule375'](lambda k:bad.get(k,[]),705,3)
 def test_small_worker_receipt_uses_bf16_projection_control(self):
  for variant in self.variants:
   for choice in [2,3]:
    case=self.execute(variant,choice,[('0011011111','0011111111')])[0]
    self.receipt(variant,choice,case,n=100)
 def test_seed_suffix_retirement_hook_after_monitor_and_before_suffix(self):
  for files in self.native.values():
   model=files['core/model/large-medium/prediction.inc'].decode();observe=model.index('auto [s,z]=a88::run(');commit=model.index('if(recycle36::adapt())owner->stack.sync();',observe);suffix=model.index('#include "post92.inc"',commit);self.assertLess(observe,commit);self.assertLess(commit,suffix)
  for family in ['small','medium','large']:
   text=(ROOT/f'a800/native/core/operators/{family}/a88_recycle.hpp').read_text();self.assertLess(text.index('monitor.observe('),text.index('monitor.finish(pool)'))
 def test_all_final_cap_positions_one_through_ten_and_public_switches(self):
  for variant,(binary,helper)in self.variants.items():
   result=subprocess.run([str(binary),'caps'],capture_output=True,text=True,check=True)
   cases=[json.loads(line)for line in result.stdout.splitlines()]
   self.assertEqual([r[0]for r in cases],list(range(1,11)))
   for cap,mask,*counts in cases:self.assertEqual(helper['attention_counts375']((cap,cap),(mask,mask)),counts)
   for flags in [[],['--early-stop'],['--attn-compression'],['--early-stop','--attn-compression']]:
    args=helper['command375'](flags+['--','pred','-i','input.json','-o','out','--checkpoint','checkpoint.pt'])
    self.assertEqual('--early-stop'in args,'--early-stop'in flags)
    self.assertEqual('--attn-compression'in args,'--attn-compression'in flags)
   for cycles in range(1,10):
    with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
     helper['command375'](['--','pred','-i','input.json','-o','out','--checkpoint','checkpoint.pt','--cycle',str(cycles)])
 def test_locked_source_snapshot_and_transform_failure_are_closed(self):
  source=self.materializer.snapshot(ROOT/'a800/native')
  transformed=source.copy();self.materializer.localized_workspace(transformed)
  self.materializer.configure_recycles(transformed)
  self.assertEqual(transformed['core/model/shared/recycle.hpp'],self.native['materialized']['core/model/shared/recycle.hpp'])
  broken=source.copy();broken['core/model/shared/recycle.hpp']=b'wrong source'
  with self.assertRaises(ValueError):self.materializer.configure_recycles(broken)
if __name__=='__main__':unittest.main()
