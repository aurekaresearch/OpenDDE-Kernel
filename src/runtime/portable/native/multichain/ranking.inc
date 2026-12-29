// Stock uses float32 log/sum and NumPy's default (unstable) argsort.
// Equal values need the *whole support group*, including rows past the crop.
// Only send row offsets, never sequences or model tensors, to the launcher
// environment's NumPy. No shell, user code or input-derived command line.
inline vector<size_t> reference_rank_order(const vector<vector<size_t>>& hits,
                                           const vector<size_t>& copies, size_t chains){
    const char* python=getenv("ODE_RANK_PYTHON");
    check(python && python[0]=='/',"missing MSA ranking interpreter");
    ode_request::domain(chains && hits.size()<=(size_t(32)<<20)/chains,
                        "expanded species table capacity");
    // glibc may decorate fclose with attributes GCC drops in template arguments.
    struct CloseFile {
        void operator()(FILE* file) const noexcept { fclose(file); }
    };
    unique_ptr<FILE,CloseFile> input(tmpfile()),output(tmpfile());
    check(input && output && fileno(input.get())>2 && fileno(output.get())>2,"MSA ranking files");
    vector<int32_t> row;
    row.reserve(chains);
    for(const auto& hit:hits){
        row.clear();
        for(size_t i=0;i<copies.size();++i)
            row.insert(row.end(),copies[i],hit[i]==size_t(-1)?-1:int32_t(hit[i]));
        check(row.size()==chains && fwrite(row.data(),sizeof(int32_t),chains,input.get())==chains,
              "MSA ranking input");
    }
    check(fseek(input.get(),0,SEEK_SET)==0,"MSA ranking seek");
    const char script[]=R"PY(import sys
import numpy as np
rows=np.frombuffer(sys.stdin.buffer.read(),dtype=np.int32).reshape(-1,int(sys.argv[1]))
rank=np.sum(np.log(np.abs(rows.astype(np.float32))+1e-10),axis=1)
sys.stdout.buffer.write(np.argsort(rank).astype(np.uint32).tobytes())
)PY";
    const auto width=to_string(chains);
    const char* args[]={python,"-I","-B","-c",script,width.c_str(),nullptr};
    posix_spawn_file_actions_t actions;
    check(posix_spawn_file_actions_init(&actions)==0,"MSA ranking setup");
    pid_t pid=0;
    const bool started=posix_spawn_file_actions_adddup2(&actions,fileno(input.get()),0)==0 &&
        posix_spawn_file_actions_adddup2(&actions,fileno(output.get()),1)==0 &&
        posix_spawn(&pid,python,&actions,nullptr,const_cast<char**>(args),environ)==0;
    posix_spawn_file_actions_destroy(&actions);
    check(started,"start MSA ranking");
    int status=0;
    pid_t done;
    do{done=waitpid(pid,&status,0);}while(done<0 && errno==EINTR);
    check(done==pid && WIFEXITED(status) && WEXITSTATUS(status)==0,"NumPy MSA ranking failed");
    check(fseek(output.get(),0,SEEK_SET)==0,"MSA ranking output");
    vector<uint32_t> order(hits.size());
    check(fread(order.data(),sizeof(uint32_t),order.size(),output.get())==order.size() &&
          fgetc(output.get())==EOF && !ferror(output.get()),"MSA ranking length");
    vector<bool> seen(order.size());
    for(auto i:order){
        check(i<order.size() && !seen[i],"invalid MSA ranking permutation");
        seen[i]=true;
    }
    return vector<size_t>(order.begin(),order.end());
}
