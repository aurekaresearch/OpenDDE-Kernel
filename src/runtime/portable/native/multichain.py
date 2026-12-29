"""Extend the verified native adapter in memory, without rewriting its bank.

Call apply(files) at materialization, after the capacity transforms. All
specialized mathematical operators and the CLI/B63 boundaries stay intact.
"""
from pathlib import Path


def apply(files):
    source = Path(__file__).with_name("multichain")

    def fragment(name):
        return (source / (name + ".inc")).read_text(encoding="utf-8").rstrip()

    def edit(path, *steps):
        key = "core/adapter/" + path
        text = files[key].decode()
        for begin, end, replacement in steps:
            if text.count(begin) != 1 or (end and end not in text):
                raise ValueError((path, begin, end))
            first = text.index(begin)
            last = text.index(end, first) if end else first + len(begin)
            text = text[:first] + replacement + text[last:]
        files[key] = text.encode()

    edit("frontend/entry.cpp",
         ('        close(fd[0]);', None,
          '        close(fd[0]);\n        if(setenv("ODE_RANK_PYTHON",py.c_str(),1)) _exit(125);'))
    edit("shared/geometry.hpp",
         ("(chains==1 || chains==2)", None, "(chains>=1 && chains<=n/5)"))
    edit("shared/inspect.inc",
         ("entries.arr.size()>=1", "    for(const auto& entry:entries.arr)",
          '!entries.arr.empty(),"protein entities required");\n'),
         ('        auto count=p.at("count")', "    std::ifstream file(argv[7]",
          '''        domain(p.at("pairedMsaPath").str()!=p.at("unpairedMsaPath").str(),"shared MSA path");
    }
'''),
         ('if(depth_check){', None, 'if(depth_check || entries.arr.size()>1 || result.chains>2){'),
         ('if(result.family()=="medium")', None, 'if(result.family()=="medium" && entries.arr.size()==1)'))
    edit("shared/input.cpp",
         ('#include "b63.h"', None, '#include "b63.h"\n#include "geometry.hpp"\n#include <spawn.h>\n#include <sys/wait.h>\n#include <unistd.h>\n#include <cerrno>\n#include <cstdio>\nextern char **environ;'),
         ("struct Layout {", "struct Columns {", fragment("layout") + "\n\n"),
         ("L residue,asym,entity,copy,sym,local_atom;", None,
          "L residue,asym,entity,copy,sym,local_atom,mol,group;"),
         ("        mol_entity.push_back", "        name.push_back(l.names",
          '''        const auto c=l.asym[t];
        mol.push_back(l.molecule[c]);group.push_back(l.mol_entity[c]);
        mol_entity.push_back(int32_t(group.back()));entity_text.push_back(to_string(l.source[c]+1));
'''),
         ('inline b57::Inputs hetero(', 'struct Chain {',
          fragment("species") + "\n\n" + fragment("ranking") + "\n\n" + fragment("merge") + "\n\n"),
         ('dst.ints("mol_id",x.col.asym);dst.ints("entity_mol_id",x.col.entity);', None,
          'dst.ints("mol_id",x.col.mol);dst.ints("entity_mol_id",x.col.group);'),
         ('d.ints("@mol_id",x.col.asym);', None, 'd.ints("@mol_id",x.col.mol);'),
         ('    for(auto k:{"label_asym_id","auth_asym_id"})d.text(k,1,x.col.name);', None,
          '''    size_t width=1;
    for(const auto& tag:x.layout.names)width=max(width,tag.size());
    for(auto k:{"label_asym_id","auth_asym_id"})d.text(k,width,x.col.name);'''),
         ('d.text("label_entity_id",1,x.col.entity_text);', None,
          'd.text("label_entity_id",to_string(x.layout.jobs.size()).size(),x.col.entity_text);'),
         ('hetero(layout.jobs,paired,unpaired,seed);', None,
          'assemble_chains(layout,paired,unpaired,seed,false);'),
         ('    for(size_t i=0;i<count;++i) {\n        const auto& j=layout.jobs[i];', None,
          '''    size_t input_bytes=0;
    for(size_t i=0;i<count;++i) {
        const auto& j=layout.jobs[i];'''),
         ('        check_query(unpaired.back(),j.query,"unpaired query mismatch");', None,
          '''        check_query(unpaired.back(),j.query,"unpaired query mismatch");
        input_bytes+=paired.back().size()+unpaired.back().size();
        ode_request::domain(input_bytes<=(size_t(512)<<20),"aggregate chain MSA bytes");'''),
         ('if(count==2)return hetero(layout.jobs,paired,unpaired,0,true).depth;', None,
          'if(count>1)return assemble_chains(layout,paired,unpaired,0,true).depth;'))
    edit("large-medium/p21_cif.hpp",
         ('order.size()==1 || order.size()==2', None, '!order.empty() && order.size()<=n/5'))
    edit("large-medium/p21_confidence.hpp",
         ('asym.max().item<I>()<=1', None, 'asym.max().item<I>()<n/5'),
         ('contiguous one/two protein chains', None, 'contiguous standard protein chains'),
         ('                // With exactly two protein chains', '                piptm.index_put_',
          fragment("score") + "\n"),
         ('        if(nc==2){', '        bool collision=false;',
          '''        if(nc>=2){
            // Ordered (i,j) pairs with a frame on i, in stock insertion
            // order. Cache the frame flag instead of synchronizing per pair.
            std::vector<bool> framed;
            for(const auto& m:masks)framed.push_back((m&valid).any().item<bool>());
            for(I c=0;c<nc;++c){
                std::vector<T> vals;
                for(I p=0;p<nc;++p)if(framed[p]){
                    if(p==c){
                        for(I q=0;q<nc;++q)if(q!=p)vals.push_back(piptm.index({Slice(),p,q}));
                    }else vals.push_back(piptm.index({Slice(),p,c}));
                }
                if(!vals.empty())ciptm.select(1,c).copy_(at::stack(vals,-1).mean(-1));
            }
            for(I c=0;c<nc;++c)for(I e=0;e<nc;++e)if(c!=e)
                pglobal.index_put_({Slice(),c,e},(ciptm.select(1,c)+ciptm.select(1,e))*.5);
        }
'''))
