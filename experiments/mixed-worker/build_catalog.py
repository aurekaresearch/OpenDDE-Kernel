"""One-time packaging of public CCD data. No target, sequence, seed or MSA inputs."""
import sys
import numpy as np
from ode_portable import startup
from opendde.data.core import ccd

def write(code, mol):
    ids = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()>1]
    names = {i:k for k,i in mol.atom_map.items()}
    if not ids or any(i not in names or not 0<len(names[i])<=4 or not all(32<ord(c)<96 for c in names[i]) for i in ids):
        return
    index={i:j for j,i in enumerate(ids)}
    bonds=[(index[b.GetBeginAtomIdx()],index[b.GetEndAtomIdx()]) for b in mol.GetBonds() if b.GetBeginAtomIdx() in index and b.GetEndAtomIdx() in index]
    xyz=mol.GetConformer(mol.ref_conf_id).GetPositions().astype(np.float32)
    if not np.isfinite(xyz).all():return
    rows=[f"{code} {len(ids)} {len(bonds)}"]
    for i in ids:
        a=mol.GetAtomWithIdx(i)
        rows.append(" ".join(map(str,[names[i],a.GetSymbol().upper(),a.GetAtomicNum(),a.GetFormalCharge(),int(mol.ref_mask[i]),*xyz[i].view(np.uint32)])))
    rows.extend(f"{i} {j}" for i,j in bonds)
    print("\n".join(rows))

molecules,_=startup.molecular_catalog(ccd)
for code in sorted(molecules):
    if code.isalnum() and (not sys.argv[1:] or code in sys.argv[1:]):
        write(code,molecules[code])
