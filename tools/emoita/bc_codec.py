"""Reversible byte shuffle of entire torch archive. No quantization."""
import io,struct,zlib,hashlib
import torch,numpy as np
MAGIC=b'BCFP32Z1'
def pack(obj):
    fp=io.BytesIO()
    torch.save(obj,fp)
    raw=fp.getvalue()
    mat=np.frombuffer(raw+b'\0'*(-len(raw)%4),dtype=np.uint8).reshape(-1,4)
    return MAGIC+struct.pack('<Q',len(raw))+hashlib.sha256(raw).digest()+zlib.compress(mat.T.tobytes(),1)
def unpack(blob):
    assert blob[:8]==MAGIC
    n=struct.unpack('<Q',blob[8:16])[0]
    raw=np.frombuffer(zlib.decompress(blob[48:]),dtype=np.uint8).reshape(4,-1).T.tobytes()[:n]
    if hashlib.sha256(raw).digest()!=blob[16:48]:raise ValueError('corrupt FP32 stream')
    return torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
