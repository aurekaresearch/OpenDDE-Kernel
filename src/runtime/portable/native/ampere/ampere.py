"""Bind full-width SM80 device images to the common native command stream.

Built with NVRTC 13.0, --gpu-architecture=sm_80 --ptxas-options=-v.
The recorded NVRTC program name matters for reproducible device images.
"""
from pathlib import Path
import hashlib
import json


# Source name, SHA256, image SHA256. The external image-bank digest also covers
# the generated header so changing a kernel requires a new launcher identity.
IMAGES = {
    "dual64": ("dual64", "04fb54c56a5086de2688dab7ae7a1c5224d1885d8fa335f32d9740b1a0a102e7",
               "af8bcb43ac56abfc68aaae9124ba1c7972199ed25385bedd37fd1f9f457bb3af"),
    "log_bias": ("pack", "11bfd6a3bacacdb4100a54b903b58a1e5eee462c2180e111046bd6ecc29c037d",
                 "8a8dc17bd059b32ea67de0f7f90d27f10dcd8fd34d9e09791bd564a78dc47bac"),
    "mixed": ("mixed", "82ff6e0d6c5c3693b16ef5efd438e9c8699aef5fef70fd2e30102626b8c56e05",
              "7687d71bd3934df57330576f6ab2546d0bca099743baa9f184d61e7e85002166"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def apply(files, bank, dump):
    root = Path(__file__).parent
    header = "core/operators/large-medium/range_images.inc"
    metadata = "kernels/attention/identity.json"
    identity = json.loads(files[metadata])
    if identity["header_sha256"] != digest(files[header]):
        raise ValueError("unrecognized attention header")
    code = ["", "#ifndef COMPACT22"]
    for name, (stem, source_hash, image_hash) in IMAGES.items():
        source = (root / (stem + ".cu")).read_bytes()
        image = (root / (stem + ".cubin")).read_bytes()
        if (digest(source), digest(image)) != (source_hash, image_hash):
            raise ValueError("unreviewed native projection or attention image: " + name)
        files[f"kernels/attention/{name}.cu"] = source
        identity["kernels"][name] = dict(source=source_hash, cubin=image_hash, bytes=len(image),
                                         target="sm_80", program=stem + ".cu")
        code.append(f'inline static constexpr char {name}_sha[]="{image_hash}";')
        code.append(f"alignas(16) inline static constexpr unsigned char {name}_image[]={{")
        code.extend(",".join(map(str, image[i:i+24])) + "," for i in range(0, len(image), 24))
        code.append("};")
    files[header] += ("\n".join(code) + "\n#endif\n").encode()
    identity["header_sha256"] = digest(files[header])
    files[metadata] = dump(identity)
    updated = digest(dump(dict(parent=bank, attention=identity)))

    def replace(path, old, new, count=1):
        src = files[path].decode()
        if src.count(old) != count:
            raise ValueError(f"changed source anchor in {path}: {old[:60]}")
        files[path] = src.replace(old, new).encode()

    for path in ("build_runtime.py", "runtime/cli.py"):
        replace(path, bank, updated)
    replace("build_runtime.py", '("core","pack")', '("core","pack","dual64","log_bias","mixed")')
    driver = "core/operators/large-medium/range_driver.inc"
    key = "    U117 keys117"
    replace(driver, key, (root / "precision.inc").read_text() + "\n" + key)
    replace(driver, "        cacheBytes117=256+48*stride117;",
            "        configure_mixed(arm);\n        cacheBytes117=256+48*stride117;")
    # The wide single-device branch in projection.inc returns early.
    # Capture the source before either the narrow or wide projection.
    replace(driver, '#include "projection.inc"', '''        if(tm && mixed_round()){
            ensure(!borrowed_input,"previous mixed input still live");
            borrowed_input=a.ptr[0];
        }
#include "projection.inc"''')
    anchor = "            if(next<sites.size() && j==sites[next].call.at){"
    replace(driver, anchor, '''            if(borrowed_input){
                if(auto part=std::get_if<Step>(&cmds.at(j).payload);
                   part && mixed_residual(layer,unsigned(next),*part))continue;
            }
''' + anchor, 2)
    replace(driver, "            void* b[]={&p.mat,&p.tile,&p.out,&p.n,&p.nt,&p.scale};",
            """            const bool mixed=mixed_round();
            mixed_attention+=mixed;
            // The fast member additionally consumes raw BF16 bias for stable retries.
            void* b[]={&p.mat,&p.tile,&p.out,&p.n,&p.nt,&p.scale,&p.raw};""")
    # Decide which heads participate before packing the bias. Masked
    # directions use the original BF16 pack and one CTA per head group.
    text = files[driver].decode()
    start = text.index("            const bool mixed=mixed_round();")
    active = text.index("            unsigned active375=16;", start)
    end = text.index('#include "attention.inc"', active)
    replace(driver, text[start:end], text[active:end] + text[start:active].replace(
        "mixed=mixed_round();", "mixed=mixed_round() && active375==16;"))
    replace(driver, "functions.at(230),p.nt", "functions.at(mixed?245:230),p.nt")
    replace("core/operators/parallel/attention.inc", "functions.at(231)", "functions.at(mixed?246:231)")
    replace(driver, "        finish117();", "        verify_mixed();\n        finish117();")
    entry = '    family = route[0][0]'
    check = """    want = (sum(depths)-4)*96 if family in {"medium", "large"} else 0
    short = int(find("OPTIONS375")[0][4]) if want and choice else 0
    require(find("MIXED_FULL") == [[str(want), str(want-short), str(2*int(blocks)-want+short)]],
            "mixed schedule coverage")
    require(find("MIXED_HASHES") == ([EXPECTED_MIXED] if want else []),
            "mixed image identity")"""
    hashes = [IMAGES[key][2] for key in ("dual64", "log_bias", "mixed")]
    replace("runtime/cli.py", entry, entry + "\n" + check.replace("EXPECTED_MIXED", repr(hashes)))
    replace("runtime/cli.py","48*12288*516+256","48*14336*516+256")
    return updated
