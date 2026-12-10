"""Reproduce the 883M CPU proxy; optionally score accepted Stage 2 candidates."""
import argparse
import gzip,hashlib,inspect,json,sys,time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch


import evaluate_curriculum37_stage1 as stage
import evaluate_curriculum37_stage2 as validation
import evaluate_mixed_opponents as legacy
from train_stage_a import write_json,weights_hash



def accepted_stage2(parents, stage1_acceptance):
    """Read acceptance fingerprints only; the proxy never opens the held-out simulations."""
    approved = []
    for budget in validation.CONFIRMATION:
        file = validation.OUTPUT / f"acceptance-{budget}.json"
        if file.is_file() and stage.read(file)["both_pass"] is True:
            approved.append((budget, file))
    if len(approved) != 1:
        raise ValueError("Stage 2 proxy scoring requires both independent cold-start confirmations")
    budget, acceptance = approved[0]
    verdict = stage.read(acceptance)
    selection = validation.selection_path(budget)
    lock = stage.read(selection)
    if (verdict["budget"], verdict["selection_sha256"], lock["outcome"], lock["nominated_budget"],
            lock["parent_acceptance_sha256"]) != (
            budget, stage.digest(selection), "nominate", budget, stage1_acceptance):
        raise ValueError("Stage 2 acceptance does not match the frozen nomination")
    paths = {}
    for seed in validation.SEEDS:
        path, fingerprint, state_hash = validation.checkpoint(seed, budget, parents[seed]["sha256"])
        report_path = validation.report_path("confirmation", budget, seed)
        report = stage.read(report_path)
        if (stage.digest(report_path) != verdict["results"][str(seed)] or not report["qualifies"]
                or report["policy_sha256"] != fingerprint or report["state_sha256"] != state_hash
                or lock["policy_sha256"][str(seed)] != fingerprint
                or report["parent_acceptance_sha256"] != stage1_acceptance):
            raise ValueError("Accepted Stage 2 weights have changed")
        paths[seed] = (path, fingerprint)
    return stage.digest(acceptance), paths


def run(output, stage2):
    OUT=output
    SEED=883_000_000
    GAMES=128
    THREADS=4
    torch.set_num_threads(THREADS)
    torch.set_float32_matmul_precision('highest')
    _,catalog,mapping,native=legacy.environment()
    import taverngym as engine
    import diagnose_recorded_games as diag
    import bgagent.evaluation as chooser
    import bgagent.filters as filters
    import curriculum37_model as curriculum
    from bgagent.model import TavernNet
    from bgagent.policy import model_config_from
    from optimize_recorded_boards import BATCH_SIZE, RecordedSeats

    assert BATCH_SIZE==32
    assert native=='6c2afe6701810e7c'
    root=stage.ROOT
    public=root/'results/diagnosis-37.2'
    paths={'G1':root/'results/stage-g/policy.pt','old-script-3M':public/'promoted/policy.pt'}
    source={'G1':stage.read(paths['G1'].with_name('selection.json'))['sha256'],
            'old-script-3M':stage.read(public/'promoted/model.json')['source_checkpoint']['sha256']}
    parent_budget,acceptance,parents=validation.validated_parents()
    assert parent_budget==3_000_000
    for k,parent in parents.items():
     label=f'stage1-{k}-3M'
     paths[label]=parent['path']
     source[label]=parent['sha256']
    stage2_acceptance = None
    if stage2:
     stage2_acceptance, candidates = accepted_stage2(parents, acceptance)
     for seed, (path, fingerprint) in candidates.items():
      label = f'stage2-{seed}'
      paths[label] = path
      source[label] = fingerprint
    assert all(stage.digest(p)==source[k] for k,p in paths.items())
    exam=diag.EXAM
    provenance=stage.read(public/'opponents/provenance.json')
    expected=stage.digest(exam)
    assert provenance['frozen_sha256']==expected and len(set(provenance['frozen_game_ids']))==11
    bank,info=diag.load_exam(exam,catalog)
    assert not info['rejected'] and info['unique_boards']==116
    rules=legacy.tr.season15_rules()
    assert rules=={'turn_action_caps':[50],'timewarp_enabled':True}
    stock_choose=chooser._choose
    stock_filter=filters.ActionFilter
    native_batch=engine.BatchEnv

    class FirstAudit:
     def __init__(self,env,n):
      self.env=env
      self.active=np.ones(n,dtype=bool)
      self.own_rejection=0
      self.opposition_rejection=0
      self.initial_hashes=[]
      for i in range(n):
       raw=env.save(i)
       state=json.loads(raw)
       g=state['game']
       assert state['index']==0 and len(g['players'])==8 and not any(p['previous_warband'] for p in g['players'])
       assert g['cfg']['timewarp_enabled'] is True and g['cfg']['turn_action_caps']==[50]
       self.initial_hashes.append(hashlib.sha256(raw.encode()).hexdigest())
     def __getattr__(self,key):
      return getattr(self.env,key)
     def step(self,actions):
      assert not any(self.env.episode_index(int(i))!=0 for i in np.flatnonzero(self.active))
      _,done,info=result=self.env.step(actions)
      rejected=info['rejected'].reshape(-1,8)
      self.own_rejection+=int(rejected[self.active,0].sum())
      self.opposition_rejection+=int(rejected[self.active,1:].sum())
      self.active &= ~done[::8]
      return result

    def cpu_choose(model, feats, cards, mask, sample, device, amp, rng):
     assert not sample
     return stock_choose(model,feats,cards,mask,False,torch.device('cpu'),False,rng)

    class PageAware:
     @staticmethod
     def for_model(n,model):
      return curriculum.action_filter(model,n)

    def get_model(label):
     if label=='script':return None
     if label=='G1': return legacy.tr.transfer(paths[label],mapping).float().eval()
     if label=='old-script-3M':
      d=torch.load(paths[label],map_location='cpu',weights_only=True)
      model=TavernNet(model_config_from(d))
      model.load_state_dict(d['model'])
      return model.float().eval()
     return curriculum.load_policy(paths[label],'cpu').float().eval()

    def score(label):
     path=OUT/f'{label}.games.jsonl.gz'
     receipt_path=OUT/f'{label}.json'
     model=get_model(label)
     choose_filter=PageAware if label.startswith(('stage1-', 'stage2-')) else stock_filter
     identity=dict(seat=0,opponent_seats=list(range(1,8)),build=engine.game_version(),native=native,
         policy=label,policy_sha256=source.get(label,'native-bot_action'),weights_tensor_sha256=weights_hash(model) if model is not None else None,
         rules=rules,first_lobby_only=True,bank_sha256=expected,seed=SEED,batch_size=BATCH_SIZE,games=GAMES,
         inference='CPU FP32 greedy, no autocast',
         action_filter='curriculum PageAwareFilter' if label.startswith(('stage1-', 'stage2-')) else 'historical stock ActionFilter' if model is not None else None,
         driver_sha256=stage.digest(Path(diag.__file__)),recorded_seats_sha256=stage.digest(Path(inspect.getfile(RecordedSeats))))
     if receipt_path.is_file():
      report=stage.read(receipt_path)
      assert report['identity']==identity and report['raw_sha256']==stage.digest(path)
      rows=list(map(json.loads,gzip.decompress(path.read_bytes()).splitlines()))
     else:
      audits=[]
      def make_batch(count,*args,**kwargs):
       assert tuple(kwargs['controlled'])==tuple(range(8))
       wrapped=FirstAudit(native_batch(count,*args,**kwargs),count)
       audits.append(wrapped)
       return wrapped
      start=time.monotonic()
      with patch.object(engine,'BatchEnv',side_effect=make_batch),patch.object(chooser,'_choose',side_effect=cpu_choose),patch.object(filters,'ActionFilter',choose_filter):
       rows=diag.evaluate_policy(model,bank,SEED,GAMES,kind='script' if model is None else 'policy',
                                 timewarp_enabled=True,recorded_seats=tuple(range(1,8)))
      rows=[dict(game=i,**r) for i,r in enumerate(rows)]
      # Use JSON-shaped rows for identical handling on cache reload.
      rows=json.loads(json.dumps(rows))
      payload=gzip.compress(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows).encode(),mtime=0)
      temp=path.with_suffix('.tmp');temp.write_bytes(payload);temp.replace(path)
      hashes=[x for batch in audits for x in batch.initial_hashes]
      assert len(hashes)==len(set(hashes))==GAMES
      report=dict(identity=identity,raw_sha256=stage.digest(path),initial_sha256=hashlib.sha256(''.join(hashes).encode()).hexdigest(),
                  learner_rejected=sum(batch.own_rejection for batch in audits),
                  recorded_seat_rejected=sum(batch.opposition_rejection for batch in audits),active_seconds=time.monotonic()-start)
      write_json(receipt_path,report)
     assert [r['game'] for r in rows]==list(range(GAMES))
     assert not report['learner_rejected'] and not report['recorded_seat_rejected']
     print(label,'mean',sum(r['placement'] for r in rows)/GAMES,'first',sum(r['placement']==1 for r in rows),
           'top4',sum(r['placement']<=4 for r in rows),'eighth',sum(r['placement']==8 for r in rows),
           'active_s',round(report['active_seconds'],1),flush=True)
     return rows,report

    def describe(rows):
     x=np.array([r['placement'] for r in rows])
     metrics={}
     for t in (7,8,9):
      snaps=[r['end_recruit'][str(t)] for r in rows if str(t) in r['end_recruit']]
      metrics[t]=dict(reached=sum(t in r['recruits_reached'] for r in rows),
          reached_next=sum(t+1 in r['recruits_reached'] for r in rows),
          end_recruit_n=len(snaps),
          medians={k:float(np.median([v[k] for v in snaps])) for k in ('tier','board_size','total_atk_hp')} if snaps else {})
     return dict(mean=float(x.mean()),first=int((x==1).sum()),top4=int((x<=4).sum()),eighth=int((x==8).sum()),
                 rank_counts={k:int((x==k).sum()) for k in range(1,9)},turns=metrics)

    def paired(rows,ref):
     p=stage.paired(rows,ref)
     p['turns']={}
     for t in (7,8,9):
      z=np.array([int(t in a['recruits_reached'])-int(t in b['recruits_reached']) for a,b in zip(rows,ref,strict=True)])
      k=str(t)
      snapshots=[(a['end_recruit'][k],b['end_recruit'][k]) for a,b in zip(rows,ref,strict=True)
           if k in a['end_recruit'] and k in b['end_recruit']]
      p['turns'][t]=dict(reached_rate_delta=float(z.mean()),reached_rate_ci95=stage.interval(z),
                        both_snapshots=len(snapshots),conditional_median_differences=
                        {key:float(np.median([a[key]-b[key] for a,b in snapshots])) for key in ('tier','total_atk_hp')} if snapshots else {})
     return p

    OUT.mkdir(exist_ok=True,parents=True)
    rows={}
    receipts={}
    references=('script','G1','old-script-3M','stage1-19001-3M','stage1-29003-3M')
    if stage2:
     frozen=stage.OUTPUT/'recorded-regression'
     previous=stage.read(frozen/'summary.json')
     assert (previous['status'],previous['engine'],previous['seed'],previous['games'],previous['batch_size'],
             previous['bank_sha256'],previous['stage1_acceptance_sha256'])==(
             'complete',native,SEED,GAMES,BATCH_SIZE,expected,acceptance)
     for label in references:
      receipt=stage.read(frozen/f'{label}.json')
      path=frozen/f'{label}.games.jsonl.gz'
      i=receipt['identity']
      if ((i['policy_sha256'],i['native'],i['seed'],i['games'],i['batch_size'],i['bank_sha256'],
           i['driver_sha256'],i['recorded_seats_sha256'])!=
         (source.get(label,'native-bot_action'),native,SEED,GAMES,BATCH_SIZE,expected,
          stage.digest(Path(diag.__file__)),stage.digest(Path(inspect.getfile(RecordedSeats))))
         or receipt['raw_sha256']!=stage.digest(path) or receipt!=previous['records'][label]['receipt']
         or receipt['learner_rejected'] or receipt['recorded_seat_rejected']):
       raise ValueError('A frozen Stage 1 proxy reference no longer matches')
      records=list(map(json.loads,gzip.decompress(path.read_bytes()).splitlines()))
      if [r['game'] for r in records]!=list(range(GAMES)):
       raise ValueError('Missing or reordered Stage 1 proxy game indices')
      rows[label],receipts[label]=records,receipt
     policies=tuple(f'stage2-{s}' for s in validation.SEEDS)
    else:
     policies=references
    for label in policies:
     rows[label],receipts[label]=score(label)
     assert len({r['initial_sha256'] for r in receipts.values()})==1
     report=dict(scope='Historical local recorded-board proxy regression only. This does not participate in Stage 1 or Stage 2 selection and does not use a new human final exam.',
                 status='complete' if all(k in rows for k in policies) else 'running', seed_design='Fresh common diagnostic simulation seed; original recorded source bank and draw scheme reused, original sealed simulation seed was not rerun.',
                 original_7_3_note='The older G1 7.297 result used an earlier effective configuration with scheduled Timewarp off. This uses current corrected 37.2 Timewarp-enabled full rules. Interpret the contemporaneous paired G1 reference, not a subtraction across those historical results.',
                 seed=SEED,games=GAMES,batch_size=BATCH_SIZE,first_lobby_only=True,engine=native,build=engine.game_version(),
                 rules=rules,bank_sha256=expected,bank_sources=11,bank_boards=116,stage1_acceptance_sha256=acceptance,
                 opponents='Seven unscaled recorded-board seats, with the existing keyed independent seat-turn draws and unresolved original hidden state.',
                 records={k:dict(summary=describe(v),receipt=receipts[k]) for k,v in rows.items()},
                 paired_vs_old_script_3M=({k:paired(v,rows['old-script-3M']) for k,v in rows.items() if k!='old-script-3M'} if 'old-script-3M' in rows else {}),
                 paired_vs_G1=({k:paired(v,rows['G1']) for k,v in rows.items() if k!='G1'} if 'G1' in rows else {}),
                 uncertainty='Paired whole-game percentile bootstrap on this frozen 11-source bank. Recruitment medians are conditioned on observed end-recruit snapshots.',
                 precision='All five policies use the same CPU FP32 evaluation backend. Historical official CUDA BF16 scoring can differ per game.')
     if stage2:
      report['precision']='Both Stage 2 candidates and all five frozen references use CPU FP32. Historical CUDA BF16 scoring can differ per game.'
      report['stage2_acceptance_sha256']=stage2_acceptance
      report['reused_reference_summary_sha256']=stage.digest(frozen/'summary.json')
      report['paired_vs_own_stage1_parent']={
          f'stage2-{s}':paired(rows[f'stage2-{s}'],rows[f'stage1-{s}-3M'])
          for s in validation.SEEDS if f'stage2-{s}' in rows}
     write_json(OUT/'summary.json',report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Separate output directory")
    parser.add_argument("--stage2", action="store_true", help="Score both accepted Stage 2 candidates on the old proxy")
    args = parser.parse_args()
    output = args.out.resolve()
    published = (stage.OUTPUT / "historical-controls", stage.OUTPUT / "recorded-regression")
    if any(output.is_relative_to(folder.resolve()) for folder in published):
        parser.error("Use an output directory outside the published Stage 1 regression results")
    prior_summary = output / "summary.json"
    if prior_summary.exists():
        data = stage.read(prior_summary)
        if (data.get("bank_sources"), data.get("seed"), "stage2_acceptance_sha256" in data) != (
                11, 883_000_000, args.stage2):
            parser.error("The output directory belongs to a different experiment")
    run(output, args.stage2)


if __name__ == "__main__":
    main()
