"""Exploratory replay on previously scored nine-fold cache. Write only to the review directory."""
from pathlib import Path
import sys, importlib, hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,'reports/SETVAL_20261218')
for n in ('c_score','peak_test'):
    mod=importlib.import_module(n)
    print(n,hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest())
    mod.OUT=D/('legacy_'+mod.OUT.name)
    if n=='c_score':
        # True starts outside model support have probability zero. Keep them as misses.
        import numpy as np
        z=np.load(mod.POST,allow_pickle=True)
        v=dict(z)
        print("out of support",sum(v['obs']>v['nres']))
        v['post']=np.pad(v['post'],((0,0),(0,0),(0,int(v['obs'].max())-v['post'].shape[2])))
        mod.POST=D/'padding.npz'
        np.savez_compressed(mod.POST,**v)
    else:
        # Existing peak_test receives a fold-local vector but indexes it by global row.
        import numpy as np
        obs=np.load(mod.POST,allow_pickle=True)['obs'].astype(int)
        aggregate=mod.aggregate
        def aligned(post,nres,idx,sites,local):
            assert np.array_equal(obs[idx],local)
            return aggregate(post,nres,idx,sites,obs)
        mod.aggregate=aligned
    mod.main()
