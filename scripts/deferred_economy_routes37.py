"""Choose between economic routes at their actual visible disagreement, then honor that prefix."""
from itertools import combinations

import economic_stage_policy37 as stage

np, L = stage.np, stage.L
ALL = (0,1,2,3)


def tree(games):
    """The action trie depends on the four tapes alone, never their placements."""
    actions = [r["actions"] for r in games]
    def visit(members, start):
        paths = [actions[m] for m in members]
        for j in range(start,min(map(len,paths))):
            groups = {}
            for m in members:
                groups.setdefault(actions[m][j],[]).append(m)
            if len(groups)>1:
                node = dict(decision=j, members=members, choices=list(groups), children=list(groups.values()))
                return [node]+[row for sub in groups.values() if len(sub)>1 for row in visit(sub,j+1)]
        if len(set(map(len,paths)))!=1:
            raise ValueError("A complete route cannot be a strict action prefix of another")
        return []
    return visit(list(ALL),0)


def option_features(f, ids, action, members, growth, state):
    zone = slot = None
    if action < L.A_BUY:
        family = action
    elif action < L.A_SELL:
        family,zone,slot = 8,"shop",action-L.A_BUY
    elif action < L.A_ACTIVATE:
        family,zone,slot = 9,"board",action-L.A_SELL
    elif action < L.A_CHOOSE:
        family,zone,slot = 10,"board",action-L.A_ACTIVATE
    elif action < L.A_PLAY:
        family,zone,slot = 11,"choice",action-L.A_CHOOSE
    elif action < L.A_MAGNETIZE:
        family,zone,slot = 12,"hand",(action-L.A_PLAY)//L.N_POS
    elif action < L.A_MOVE and action!=196:
        family,zone,slot = 13,"hand",(action-L.A_MAGNETIZE)//L.N_BOARD
    elif action==196:
        family = 14
    else:
        family,zone,slot = 15,"board",(action-L.A_MOVE)//L.N_BOARD
    target = np.zeros(6)
    if zone:
        width = L.MINION_F if zone=="board" else L.ITEM_F
        units = f[slice(*L.F[zone])].reshape(-1,width)
        keys = ids[slice(*L.C[zone])]
        if slot<len(units) and keys[slot]:
            u = units[slot] if zone=="board" else units[slot,9:]
            target = np.array([float(np.log1p(10*max(0,u[1]+u[2])))/4,u[4],growth[keys[slot]],
                               u[9],u[11],u[17]])
    types = np.eye(16)[family]
    roles = np.array([i in members for i in ALL],float)
    return np.concatenate((roles,types,target,np.outer(roles,state).ravel(),
                           state*(action==L.A_UPGRADE),target*(family==9))).astype(np.float32)


def inputs(f,ids,actions,groups,growth):
    context = stage.features(f[None],ids[None])[0]
    return np.stack([option_features(f,ids,a,m,growth,context) for a,m in zip(actions,groups,strict=True)])


def fit(roots):
    designs, responses, weights = [], [], []
    for root in roots:
        ranks = np.asarray(root["ranks"])
        for node in root["nodes"]:
            x = np.asarray(node["features"])
            groups = node["children"]
            pairs = list(combinations(range(len(groups)),2))
            for a,b in pairs:
                designs.append(x[a]-x[b])
                responses.append(ranks[groups[b]].mean()-ranks[groups[a]].mean())
                weights.append(1/(len(root["nodes"])*len(pairs)))
    x,y,w = map(np.asarray,(designs,responses,weights))
    scale = np.maximum(.15,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z = x/scale
    cov = (z.T*w)@z
    theta = np.linalg.solve(cov+np.eye(z.shape[1])*.18*w.sum(),z.T@(w*y))
    return dict(scale=scale.tolist(),weights=theta.tolist(),difference_rows=len(x),total_root_weight=float(w.sum()))


def pick(model, features, groups):
    scores = np.asarray(features) @ (np.asarray(model["weights"])/np.asarray(model["scale"]))
    base = min(range(len(groups)),key=lambda j:min(groups[j]))
    best = int(scores.argmax())
    return best if scores[best]-scores[base]>.10 else base


class Policy:
    def __init__(self, expert, growth, model, count):
        self.choices = [stage.Policy(expert,{},count) for _ in ALL]
        self.growth,self.model = growth,model
        self.active = np.full(count,-2)
        self.members = [ALL for _ in range(count)]
        self.forks = [[] for _ in range(count)]

    def __call__(self,f,ids,scores,lanes):
        active = np.searchsorted(stage.STARTS,np.rint(f[:,0]*20).astype(int),side="right")-1
        for lane,st in zip(lanes,active,strict=True):
            if self.active[lane]!=st:
                self.active[lane]=st
                self.members[lane] = (0,) if st<0 else ALL
        proposals = []
        for mode,rule in enumerate(self.choices):
            rule.stage[lanes]=active
            rule.mode[lanes]=mode
            proposals.append(rule(f,ids,scores,lanes).argmax(1))
        out = scores.copy()
        best = out.max(1)
        for j,lane in enumerate(lanes):
            groups = {}
            for mode in self.members[lane]:
                groups.setdefault(int(proposals[mode][j]),[]).append(mode)
            actions,members = list(groups),list(groups.values())
            k=0
            if len(groups)>1:
                x=inputs(f[j],ids[j],actions,members,self.growth)
                k=pick(self.model,x,members)
                self.forks[lane].append(dict(turn=round(float(f[j,0])*20),choices=actions,groups=members,
                    chosen=actions[k],selected=k,default_was=actions[0],cost=round(float(f[j,11])*10)))
            self.members[lane]=members[k]
            out[j,actions[k]]=best[j]+1
        return out
