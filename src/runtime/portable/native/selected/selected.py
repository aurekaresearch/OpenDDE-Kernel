"""Derive the optional head-skipping variant of the unpermuted attention kernel."""
def generate(source):
    text = source.decode()
    def replace(old,new,count=1):
        nonlocal text
        if text.count(old) != count:
            raise ValueError("unexpected attention layout: "+old)
        text = text.replace(old,new)
    replace("void natural_k(", "void selected_k(")
    replace("double scale64){", "double scale64, unsigned mask){")
    needle = "    const U *x=mat+Offset(r)*n*1024+h*64;"
    replace(needle, """    // Each CTA owns a slice of exactly one head. All threads agree on
    // this branch before any barrier. Inactive heads have no K/V traffic.
    if (!(mask & (1u<<h))) {
        #pragma unroll
        for (U t=m;t<m+16;t+=8) if (t<U(n)) {
            #pragma unroll
            for (int i=0;i<4;++i)out[(Offset(r)*n+t)*256+h*16+i*4+a]=0u;
        }
        return;
    }
""" + needle)
    # The first key page may be partial, both on initial issue and on retry.
    replace("const U *start=x+part*1024+(tid%8)*4;",
            "const U *start=x+(part<U(n)?part:0)*1024+(tid%8)*4;",2)
    hopper = "    fullkv(ad+dest*4,start,tid);" in text
    if hopper:
        replace("    fullkv(ad+dest*4,start,tid);",
                "    if(n<64)kv12(ad+dest*4,x,0,tid,n);else fullkv(ad+dest*4,start,tid);")
    replace("    blockcopy(ad+dest*4,start);",
            "    if(n<64)tailcopy(ad+dest*4,x,n,0,tid);else blockcopy(ad+dest*4,start);",
            1 if hopper else 2)
    return text.encode()


# NVRTC 13.0, --gpu-architecture=sm_<target> --ptxas-options=-v
IMAGES = {
    80: ('80', '50f30fe0dbb85e1e28122adaa1f42dc41b19a32cfae51131a295b8580db90610', '0606e2b599a918f6568bb49113571ac2b514bec62c04991a9b582ca1ce5e30da'),
    90: ('90a', 'a2aaaac86cab6c29460ffc02ad9917ad607454e7b27a3bbddbaf967a73f8cd5c', '49a06e0be0278af5a0a54cc1b65df266b9e3379050bc0499223d802af5630013'),
    100: ('100', '50f30fe0dbb85e1e28122adaa1f42dc41b19a32cfae51131a295b8580db90610', 'b0cd56e9b1731ad0ddc0cef73620d21cd4fde1ee4408298c73ab93ec3b04f4f9'),
    120: ('120', '50f30fe0dbb85e1e28122adaa1f42dc41b19a32cfae51131a295b8580db90610', '0e60404f5e0665903465283ebdba03cdb5185aa41155daf10c8483ce206cb1cf'),
}


def apply(files, sm, parent, dump):
    """Bind exactly one optional kernel. The uncompressed call retains its original image."""
    from pathlib import Path
    import json
    import hashlib

    def digest(data):
        return hashlib.sha256(data).hexdigest()

    def change(key, before, after, count=1):
        text = files[key].decode()
        if text.count(before) != count:
            raise ValueError(f"unexpected head selection input {key}: {before[:48]}")
        files[key] = text.replace(before, after).encode()

    target, src_sha, image_sha = IMAGES[sm]
    base = "hopper" if sm == 90 else "core"
    src = generate(files[f"kernels/attention/{base}.cu"])
    obj = Path(__file__).with_name(target + ".cubin").read_bytes()
    if digest(src) != src_sha or digest(obj) != image_sha:
        raise ValueError("unexpected selected head source or device image")

    path = "core/operators/large-medium/range_images.inc"
    meta = "kernels/attention/identity.json"
    identity = json.loads(files[meta])
    if identity["header_sha256"] != digest(files[path]):
        raise ValueError("unrecognized attention header")
    code = ['','alignas(16) inline static constexpr unsigned char selected_image[]={']
    code.extend(",".join(map(str,obj[i:i+24]))+"," for i in range(0,len(obj),24))
    code.extend(['};',f'inline static constexpr char selected_sha[]="{image_sha}";',''])
    files[path] += "\n".join(code).encode()
    files["kernels/attention/selected.cu"] = src
    identity["kernels"]["selected"] = dict(source=src_sha,cubin=image_sha,bytes=len(obj),
                                            target="sm_"+target,program="selected.cu")
    identity["header_sha256"] = digest(files[path])
    files[meta] = dump(identity)
    bank = digest(dump(dict(parent=parent,attention=identity)))
    for key in ("build_runtime.py","runtime/cli.py"):
        change(key,parent,bank)
    change("build_runtime.py",'for name in ("core","pack"', 'for name in ("selected","core","pack"')

    # Keep the same physical head order for every schedule. The selected
    # kernel writes zeros into inactive slots, including non-contiguous ones.
    key = "core/operators/large-medium/medium70.hpp"
    text = files[key].decode()
    block = text[text.index('    // Apply the identical stable head permutation'):text.index('    size_t j=0; U offset=0;')]
    guard = "if(recycle36::compress()){"
    if block.count("index_select(") != 3 or block.count(guard) != 1:
        raise ValueError("unrecognized projection layout")
    change(key, block, "")
    key = "core/operators/large-medium/range_driver.inc"
    change(key, '        length23=n;', '''        if(recycle36::compress())
            register23(247,"selected_k",selected_image,sizeof(selected_image),selected_sha,
                       {{0,8},{8,8},{16,8},{24,4},{28,4},{32,8},{40,4}});
        length23=n;''',2)
    change(key, '''                    b50b::Zero2D tail{p.out+active375*64ull,1024,(16-active375)*64ull,1ull*p.n*p.n};
                    submit(tail);
''', '')
    change(key, "recycle36::heads(layer,dir23,recycle207,recycle36::rounds());",
           "recycle36::heads(layer,dir23,recycle207,recycle36::rounds(),recycle36::state.protect[seed207]);")
    return bank
