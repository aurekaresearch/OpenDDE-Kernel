// Allocation uses the largest rank, not floor division. The final PT slab
// may have fewer rows than ranks; a non-owner still joins the gather.
U projection_bytes(const b48::Buffer& b,const b48::Plan& p,unsigned world){
    if(world==1)return b.bytes;
    need(world==2 || world==4 || world==8,"CP workspace degree");
    if(b.id=="tm.out.ab" || b.id=="tm.in.ab"){
        need(b.bytes==2048*p.pitch*p.pitch,"CP channels");
        return b.bytes/world;
    }
    if(b.id=="ta.start.kvqg" || b.id=="ta.end.kvqg"){
        need(b.bytes==4096*p.n*p.n,"CP rows");
        return 4096*p.n*((p.n+world-1)/world);
    }
    if(b.id.starts_with("pt.") && b.id.ends_with(".hidden")){
        need(b.bytes && !(b.bytes%4096),"CP PT tokens");
        return 4096*((b.bytes/4096+world-1)/world);
    }
    return b.bytes;
}
