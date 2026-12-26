import os,torch,json
from pathlib import Path
task=os.environ['TASK']
root=Path(__file__).resolve().parent/task
stages={'SwingXtimes':9,'BinFill':7,'StopCube':4}[task]
limit={'SwingXtimes':450,'BinFill':500,'StopCube':200}[task]
index=['SwingXtimes','BinFill','StopCube'].index(task)
def select(split):
    n={'demo':32,'val':8,'test':24,'wide':12}[split]
    lo=910000+index*20000+['demo','val','test','wide'].index(split)*4000
    ret=[]
    for seed in range(lo,lo+4000):
        if seed%2!=len(ret)%2:continue
        g=torch.Generator().manual_seed(seed)
        if task=='StopCube':
            torch.randint(27,33,(1,),generator=g)
            if torch.randint(0,3,(1,),generator=g).item()!=0 or torch.randint(2,6,(1,),generator=g).item()!=3:continue
        if task=='BinFill' and torch.randint(0,2,(1,),generator=g).item()!=0:continue
        ret.append(seed)
        if len(ret)==n:return ret
    raise RuntimeError(split)
ids={s:select(s) for s in ('demo','val','test','wide')}
assert len(set(sum(ids.values(),[])))==76
if __name__=='__main__':(root/'seeds.json').write_text(json.dumps(ids,indent=2))
