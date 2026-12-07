"""Make several variants in parallel (4 at a time) and put them on one comparison sheet.

usage: python batch.py out_sheet.png 'recipe|new_name|args.key=value;paint.key=value' ...

Each job is `recipe|new_name|changes`, with changes separated by ";" (same syntax as make.py --set).
Group orders must be quoted so they stay a string: args.group_orders='1,2,1,2'.
Failed jobs are listed with their error and left off the sheet.
"""
import sys,io,contextlib,time; sys.path.insert(0,'.'); import make
from concurrent.futures import ProcessPoolExecutor
def f(job):
    import torch; torch.set_num_threads(3); n,new,ch=(job.split('|')+[''])[:3]; t=time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()): make.make(n,new,[c for c in ch.split(';') if c])
        return new,round(time.time()-t)
    except Exception as e: return new,repr(e)
if __name__=='__main__':
    jobs=sys.argv[2:]
    with ProcessPoolExecutor(4) as ex: rs=list(ex.map(f,jobs))
    print(rs); make.sheet(sys.argv[1],[r[0] for r in rs if isinstance(r[1],int)])
