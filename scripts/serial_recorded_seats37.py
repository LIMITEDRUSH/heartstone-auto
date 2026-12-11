"""Train-only serial board draws with uniform per-turn marginals and separate encounter accounting."""
from collections import defaultdict
import hashlib
import math
from statistics import NormalDist

import operating_rollout37 as games

np=games.np
ndtri=np.vectorize(NormalDist().inv_cdf,otypes=[float])
ndtr=np.vectorize(NormalDist().cdf,otypes=[float])


def estimate(linkage,selected):
    groups=[linkage["per_source"][s]["matched"] for s in selected if linkage["per_source"][s]["matched"]]
    # If X,Y are unit normals with correlation r, the chance an independent
    # unit normal lies between them is acos((1+r)/2)/pi = E|Phi(X)-Phi(Y)|.
    grid=np.arange(96)/100
    observed,projected=[],[]
    for g in groups:
        lag=np.array([p["t2"]-p["t1"] for p in g])
        observed.append(np.mean([p["other"]-p["same"] for p in g]))
        projected.append((1/3-np.arccos((1+grid[:,None]**lag)/2)/np.pi).mean(1))
    errors=(np.asarray(projected)-np.asarray(observed)[:,None]).mean(0)
    return float(grid[np.argmin(abs(errors))])


def innovations(key,lane,episode,seat):
    raw=hashlib.shake_256(f"serial-roster-v1/{key}/{lane}/{episode}/{seat}".encode()).digest(8*10)
    ints=np.frombuffer(raw,dtype="<u8")>>np.uint64(12)
    return ndtri((ints.astype(np.float64)+.5)/(2**52))


def quantiles(z,rho):
    latent=z.copy()
    scale=math.sqrt(1-rho*rho)
    for i in range(1,len(z)):
        latent[i]=rho*latent[i-1]+scale*z[i]
    return ndtr(latent)


def body(row):
    return sum(m["atk"]+m["hp"] for m in row["board"])


class Seats(games.SourceSeats):
    def __init__(self,env,bank,start,source_order,rho):
        super().__init__(env,bank,start,source_order)
        self.rho=rho
        self.order={t:np.argsort([body(row) for row in rows],kind="stable") for t,rows in bank.items()}
        self.paths={}
        self.last={}
        self.drawn={}
        self.encounters={}

    def draw(self,game,episode,seat,turn,label,count):
        if label!="board":
            return super().draw(game,episode,seat,turn,label,count)
        band=turn if turn in self.bank else min(self.turns,key=lambda k:(abs(k-turn),-k))
        if self.rho is None or not 5<=turn<=14:
            idx=super().draw(game,episode,seat,turn,label,count)
        else:
            key=(game,episode,seat)
            if key not in self.paths:
                self.paths[key]=quantiles(innovations(self.draw_seeds[game],self.original_halls[game],episode,seat),self.rho)
            idx=int(self.order[band][min(count-1,int(count*self.paths[key][turn-5]))])
            self.exposures[game].append([turn,seat,self.sources[band][idx]])
        if game<4 and 5<=turn<=14:
            self.drawn[(game,turn,seat)]=body(self.bank[band][idx])
            if self.last.get(game,0)<turn:
                self.inspect(game,turn)
                self.last[game]=turn
        return idx

    def inspect(self,lane,current):
        # Separate train-environment telemetry. Never supplied to the actor.
        game=games.c.orjson.loads(self.env.save(lane))["game"]
        for c in game["last_combats"]:
            t=c["turn"]
            if t!=current-1 or t<5 or 0 not in (c["a"],c["b"]):continue
            scouts=[(s,v) for s,v in enumerate(game["players"][0]["scouted"]) if v["turn"]==t]
            ghost=c["b"] is None
            if len(scouts)!=1:
                self.encounters[lane,t]=dict(ghost=ghost,status="scout_unresolved")
                continue
            s,v=scouts[0]
            if s==0 or (not ghost and s not in (c["a"],c["b"])):
                raise ValueError("Observed combat and scout disagree")
            self.encounters[lane,t]=dict(ghost=ghost,status="linked",seat=s,
                actual=body(v),draw=self.drawn.get((lane,t,s)) if not ghost else None)

    def audit(self):
        summary=defaultdict(list)
        for (_,t,_),a in self.drawn.items():summary[t].append(a)
        return dict(all_draws={t:dict(n=len(v),mean=float(np.mean(v))) for t,v in summary.items()},
            fights=[dict(lane=lane,turn=t,**v) for (lane,t),v in self.encounters.items()],
            scope="First four assigned lanes in each cohort. T5..13 learner fights observed via next T6..14 board injection only; deaths or absent next round may be unobserved. A ghost may have a scout without a same-turn draw.")
