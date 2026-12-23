"""End-to-end wall time of the released tool, and of the external comparators,
on the 166-protein panel. Run from a checkout with ntermset importable."""
import subprocess, sys, time, os, pathlib, json
FA = sys.argv[1]
OUT = pathlib.Path(sys.argv[2])
def timed(label, cmd, **kw):
    t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    return dict(tool=label, seconds=round(time.time() - t, 1), returncode=r.returncode)
rows = []
for dev in ('cuda', 'cpu'):
    o = f'/tmp/ntermset_timing_{dev}.tsv'
    if os.path.exists(o): os.remove(o)
    rows.append(timed(f'reLocNT ({dev})',
                      [sys.executable, '-m', 'ntermset.predict', FA, '--out', o,
                       '--device', dev]))
OUT.write_text('\t'.join(rows[0]) + '\n' +
               '\n'.join('\t'.join(str(r[k]) for k in rows[0]) for r in rows) + '\n')
print(json.dumps(rows, indent=1))
