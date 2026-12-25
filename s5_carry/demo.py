"""Generate operator-space inputs separately, feed the same Trial as the live monitor."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .cell import task, yaw
from .trial import Trial, SIDES, XR

OUT=Path(__file__).parent/'results'


def script(cell, method='direct', error=0., gap=None, single=False):
    # Nominal geometry for a synthetic operator ONLY. No reads from solver.
    c=cell
    if c.mode in ("press","spread"):
        from .press import motion
        yield from motion(c,method,height_error_mm=error,width=66. if gap is None else gap)
        return
    if c.mode=='squeeze':
        from .squeeze import squeeze_script
        yield from squeeze_script(c,method,error,66. if gap is None else gap,single)
        return
    if gap is None:
        gap=25.
    start=c.start
    up=np.array([0.,0.,c.rise])
    clear=start-[c.approach,0,0]
    plan=[('ready',clear,0.,80.,.32),('approach',start,0.,80.,1.45),
          ('close',start,0.,gap,.8),('lift',start+up,0.,gap,1.6)]
    if c.mode=='shelf':
        # Withdraw fully before changing bay. A short wrist-yaw correction
        # outside the rack, then square up before insertion.
        pull=np.array([.226,0.,0.])
        plan.extend([('draw',start+up-pull,0.,gap,3.5),
                     ('transfer',(start+c.end)*.5+up-pull,12.*(1-2*c.variant),gap,2.25),
                     ('square',c.end+up-pull,0.,gap,2.25),
                     ('insert',c.end+up,0.,gap,3.5)])
    else:
        plan.append(('transfer',c.end+up,c.angle,gap,4.6 if c.mode=='long' else 3.))
    end=c.end
    leave=end-yaw(c.angle)@np.array([.065,0.,0.])
    plan.extend([('lower',end,c.angle,gap,1.6),('open',end,c.angle,80.,.82),
                 ('retract',leave,c.angle,80.,1.2),('rest',leave,c.angle,80.,.5)])
    last=plan[0]
    for label,center,deg,width,time in plan:
        n=round(time/.02)
        for j in range(1,n+1):
            a=j/n
            a=a*a*(3.-2.*a)
            v=last[1]+(center-last[1])*a
            rot=yaw(last[2]+(deg-last[2])*a)
            joint=last[3]+(width-last[3])*a
            delta=v+(c.offset@rot.T)-c.initial
            if method in ('B','C'):
                delta[:]=delta.mean(axis=0)
            q=Rotation.from_matrix(XR.T@rot@XR).as_quat()
            raw={}
            for i,k in enumerate(SIDES):
                shift=delta[i]+[0.,0.,error*.001*(1-2*i)]
                if label=='ready':
                    shift*=0
                if label=='approach':
                    shift[2]*=a
                pose=([-.2+.4*i,1.2,-.4]+XR.T@shift).tolist()+q.tolist()
                trigger=0. if joint>=80. or (single and i==1) else float(.03+.94*(1.-joint/80.))
                raw[k]=dict(pose=pose,grip=float(label!='rest' and (label!='ready' or j>5)),
                            trigger=trigger)
            yield label,raw
        last=(label,center,deg,width,time)


def simulate(c,method,steps,**opts):
    tr=Trial(c.mode,method,c.variant,**opts)
    for i,(label,raw) in enumerate(steps):
        tr.advance(raw,i*.02,i)
        yield dict(t=round(i*.02,5),label=label,raw=raw,obs=tr.observe(),target=tr.target,
                   audit=tr.world.audit(),mode=c.mode,variant=c.variant,method=method,
                   status=tr.status,coupled=tr.coupled,flags=tr.flags,guard=tr.diagnostic.get("cause"))


def replay(path,**opts):
    rows=[json.loads(line) for line in Path(path).read_text('utf8').splitlines()]
    meta=rows[0]
    c=task(meta['mode'],meta['variant'])
    for x,y in zip(rows,simulate(c,meta['method'],((j["label"],j["raw"]) for j in rows),**opts),strict=True):
        if x!=y:
            raise AssertionError(f'replay mismatch at {x["t"]}')
    print('identical',len(rows),'frames')


def run(mode='fixed',method='direct',variant=0,save=True,error=0.,gap=None,single=False,**opts):
    c=task(mode,variant)
    rows=list(simulate(c,method,script(c,method,error,gap,single),**opts))
    if save:
        path=OUT/mode/f'{method}_{variant}.jsonl'
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('w',encoding='utf8') as f:
            for row in rows:
                f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
    return rows


def summary(rows):
    for label in dict.fromkeys(x["label"] for x in rows):
        section=[x for x in rows if x["label"]==label]
        x=section[-1]
        a=x["audit"]
        guards={z['guard'] for z in section if z["guard"]}
        print(label,np.round(np.array(a["p"])*1000,2),np.round(Rotation.from_matrix(a['R']).as_euler('xyz',degrees=True),2),
              round(a['support_n'],2),np.round(a['normal_n'],2),np.round(a['vertical_n'],2),
              round(a['height_m']*1000,2),round(a['max_penetration_m']*1000,3),guards or '-',a['unexpected'],a['stable'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['press','spread','fixed','long','shelf','plain','squeeze'],nargs='?',default='press')
    cli.add_argument('--variant',type=int,choices=[0,1],default=0)
    cli.add_argument('--method',choices=['A','B','C','direct'],default='direct')
    cli.add_argument('--replay',type=Path)
    args=cli.parse_args()
    if args.replay:
        replay(args.replay)
    else:
        summary(run(args.mode,args.method,args.variant))
