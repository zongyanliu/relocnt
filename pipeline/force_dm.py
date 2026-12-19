"""Diagnostic adapted decoder. Require nonempty presequence, same valid site range as the probe.
Keep the network and the original native decoding in place. Compare every path to native decode.
"""
import sys, runpy, json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
D=root/'dm1'
sys.path.insert(0,str(D/'pylibs_crf'))
import torch
from pytorchcrf import CRF
raw=CRF.decode
archive=[]
def record(self,e,*args,**kwargs):
    original=raw(self,e,*args,**kwargs)
    u,v,t=self.start_transitions.double(),self.end_transitions.double(),self.transitions.double()
    n=e.shape[1]
    assert n==200 and self.batch_first
    # Candidate path with j ones followed by n-j zeros, for 0 <= j <= n.
    j=torch.arange(n+1,device=e.device)
    a=e.double()
    scores=torch.nn.functional.pad((a[:,:,1]-a[:,:,0]).cumsum(1),(1,0))
    scores+=torch.where(j>0,u[1],u[0])+torch.where(j==n,v[1],v[0])
    scores+=(j-1).clamp_min(0)*t[1,1]+(n-j-1).clamp_min(0)*t[0,0]+((j>0)&(j<n))*t[1,0]
    assert torch.equal(scores.argmax(1),original[0].sum(1))
    archive.extend(scores.cpu().numpy())
    return original
CRF.decode=record
base=Path(__file__).resolve().parent
file=base/'forced_input.fa'
file.write_text((base/'comparison.fa').read_text()+(base/'extra.fa').read_text())
sys.argv=['predict_deepmat.py','--vendor',str(D/'vendor/deepmat'),'--crflib',str(D/'pylibs_crf'),'--ism',str(D/'work/ism_model'),'--ckpt',str(D/'dl/zenodo/model0.pth'),'--fasta',str(file),'--out',str(base/'native.jsonl')]
ctx=runpy.run_path(str(D/'code/predict_deepmat.py'))
ref=[json.loads(x) for f in ['deepmat.jsonl','extra_dm.jsonl'] for x in (base/f).read_text().splitlines()]
assert len(ref)==len(archive)==len(ctx['rows'])
with (base/'forced.tsv').open('w') as f:
    f.write('name\tnative\tforced\n')
    for old,row,s in zip(ref,ctx['rows'],archive):
        for field in ['name','n_ones','length','pred_class']:
            assert old[field]==row[field],(field,row)
        stop=min(200,row['length'])
        f.write(f"{row['name']}\t{row['n_ones']+1}\t{s[1:stop].argmax()+2}\n")
print('checked',len(ref))
