"""Reproduce the historical Stage 1 CPU controls in a separate output directory."""
import argparse
import gzip,hashlib,inspect,json,sys,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

import evaluate_curriculum37_stage1 as stage
import evaluate_mixed_opponents as frozen
from train_stage_a import weights_hash,write_json
from curriculum37_rules import simple_rules


def run(output):
    OUT=output
    PLAN={'initial':872_000_000,'extension':873_000_000}
    assert stage.VALIDATION_SEEDS==PLAN and stage.GAMES['validation']==128
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('highest')
    _,catalog,mapping,native=frozen.environment()
    assert native=='6c2afe6701810e7c'
    import taverngym as engine
    from bgagent.evaluation import _choose
    from bgagent.filters import ActionFilter
    from bgagent.model import TavernNet
    from bgagent.policy import model_config_from
    import curriculum37_model as curriculum

    root=stage.ROOT
    origin=root/'results/diagnosis-37.2/promoted'
    old={k:root/'results'/f'stage-{k[0].lower()}'/'policy.pt' for k in ('A1','G1')}
    source={'A1':(old['A1'],frozen.A1_SHA),
            'G1':(old['G1'],stage.read(old['G1'].with_name('selection.json'))['sha256']),
            'script-3M':(origin/'policy.pt',stage.read(origin/'model.json')['source_checkpoint']['sha256'])}
    for path,fp in source.values(): assert stage.digest(path)==fp
    timings={}
    models={k:frozen.tr.transfer(path,mapping).float().eval() for k,(path,_) in source.items() if k!='script-3M'}
    p=source['script-3M'][0]
    d=torch.load(p,map_location='cpu',weights_only=True)
    model=TavernNet(model_config_from(d))
    model.load_state_dict(d['model'])
    models['script-3M']=model.float().eval()
    del d
    old_transfer_hash=weights_hash(models['A1'])
    assert old_transfer_hash==stage.read(origin/'protocol.json')['initial_weights_sha256']
    depends={'stage1_simulator_driver':stage.digest(Path(stage.__file__)),
             'historical_transfer':stage.digest(Path(frozen.tr.__file__)),
             'historical_action_filter':stage.digest(Path(inspect.getfile(ActionFilter))),
             'action_selection':stage.digest(Path(inspect.getfile(_choose))),
             'simple_rules':stage.digest(root/'scripts/curriculum37_rules.py')}
    base=dict(engine=native,build=engine.game_version(),mode='CPU float32, greedy, no autocast',threads=3,
              slot0_only=True,native_opponent_seats=list(range(1,8)),batch_size=stage.BATCH,first_game_only=True,
              games=128,rules=simple_rules(),provenance=depends)
    OUT.mkdir(exist_ok=True,parents=True)
    def evaluated(path,meta,model,legacy=False):
      path.parent.mkdir(exist_ok=True,parents=True)
      side=path.with_name(path.name.split(".games")[0]+'.json')
      if side.exists():
       receipt=stage.read(side)
       assert receipt['identity']==meta and receipt['raw_sha256']==stage.digest(path)
       rows=list(map(json.loads,gzip.decompress(path.read_bytes()).splitlines()))
      else:
       start=time.monotonic()
       if model is None:
        rows=stage.simulate(engine,simple_rules(),'script',meta['seed'],128)
       elif legacy:
        with patch.object(curriculum,'action_filter',side_effect=lambda model,count:ActionFilter.for_model(count,model)):
         rows=stage.simulate(engine,simple_rules(),'policy',meta['seed'],128,model)
       else:
        rows=stage.simulate(engine,simple_rules(),'policy',meta['seed'],128,model)
       payload=gzip.compress(''.join(json.dumps(r)+'\n' for r in rows).encode(),mtime=0)
       tmp=path.with_suffix('.tmp');tmp.write_bytes(payload);tmp.replace(path)
       receipt=dict(identity=meta,raw_sha256=stage.digest(path),summary=stage.summary(rows),
                    active_seconds=time.monotonic()-start)
       write_json(side,receipt)
      assert [r['game'] for r in rows]==list(range(128))
      assert all(r['rejected']==0 and r['outside_mask']==0 for r in rows)
      print(meta['seed'],meta['policy'],receipt['summary']['mean'],round(receipt['active_seconds'],1),flush=True)
      return rows,receipt
    def original(label,cohort):
     folder=stage.OUTPUT/'validation'/cohort
     meta=stage.read(folder/f'{label}.json')
     raw=folder/f'{label}.games.jsonl.gz'
     assert meta['raw_sha256']==stage.digest(raw)
     assert meta['identity']['seed']==PLAN[cohort] and meta['identity']['native_sha']==native and meta['identity']['games']==128
     rows=list(map(json.loads,gzip.decompress(raw.read_bytes()).splitlines()))
     assert [r['game'] for r in rows]==list(range(128))
     return rows,meta

    results={}
    for domain,seed in PLAN.items():
     folder=OUT/f'seed-{seed}'
     results[domain]={}
     data={}
     for label in ('script','A1','G1','script-3M'):
      model=models.get(label)
      path=folder/f'{label}.games.jsonl.gz'
      m=dict(base,seed=seed,policy=label,source_sha256=source[label][1] if label in source else 'native-bot_action',
             model_tensor_sha256=weights_hash(model) if model is not None else None,
             filter='historical stock bgagent ActionFilter and saved filter flags' if model is not None else None)
      data[label],rr=evaluated(path,m,model,True)
      results[domain][label]=dict(summary=rr['summary'],raw_sha256=rr['raw_sha256'],active_seconds=rr['active_seconds'])
      if label!='script':
       results[domain][label]['paired_vs_script']=stage.paired(data[label],data['script'])
     public_baseline=stage.OUTPUT/'validation'/domain/'script.json'
     if public_baseline.is_file():
      extra,_=original('script',domain)
      results[domain]['native_script_exact_stage1_reference']=extra==data['script']
      assert extra==data['script']
     results[domain]['script-3M_vs_A1']=stage.paired(data['script-3M'],data['A1'])
     results[domain]['script-3M_vs_G1']=stage.paired(data['script-3M'],data['G1'])
     report=dict(scope='Historical reference only. Excluded from Stage 1 validation selection and promotion.',
                 rule_scope='Same simplified Stage 1 seat-0 vs seven native scripts.',stage1_discovery_seeds=PLAN,
                 comparison_scope='Paired first full simulator lobbies, 128 per discovery batch. No confirmation records read.',
                 precision='Historical models use CPU FP32 without autocast; formal curriculum evaluation uses CUDA BF16 autocast. Near ties can choose different actions and propagate to differing placements.',
                 input_hashes={k:v[1] for k,v in source.items()},cohorts=results)
     write_json(OUT/'summary.json',report)

    # The cross-backend probe is one pre-existing discovery checkpoint, never a confirmation policy.
    seed=19001; budget=1_000_000; domain='initial'; label=f'policy-seed-{seed}-{budget}'
    ckpt=stage.RUN/f'seed-{seed}'/f'policy-{budget}.pt'
    if ckpt.is_file() and (stage.OUTPUT/'validation'/domain/f'{label}.json').is_file():
     gpu, gm=original(label,domain)
     assert gm['identity']['policy_sha256']==stage.digest(ckpt)
     engine_rules=json.loads(engine.BatchEnv(1,seed=PLAN[domain],controlled=(0,),config=simple_rules(),threads=1).save(0))['game']['cfg']
     engine_rules.setdefault('experimental_mode',False)
     assert gm['identity']['effective_rules']==engine_rules
     new=curriculum.load_policy(ckpt,'cpu').float().eval()
     cpu, cm=evaluated(OUT/f'seed-{PLAN[domain]}'/f'{label}-cpu.games.jsonl.gz',
        dict(base,seed=PLAN[domain],policy=label,source_sha256=stage.digest(ckpt),filter='native curriculum PageAwareFilter'),new)
     x,y=stage.placements(cpu),stage.placements(gpu)
     comparison=dict(training_seed=seed,training_decisions=budget,discovery_seed=PLAN[domain],
       cpu=stage.summary(cpu),gpu=stage.summary(gpu),matches=int((x==y).sum()),full_record_matches=sum(a==b for a,b in zip(cpu,gpu,strict=True)),
       paired_cpu_minus_gpu=stage.paired(cpu,gpu),cpu_raw_sha256=cm['raw_sha256'],gpu_raw_sha256=gm['raw_sha256'],
       scope='This checkpoint and this discovery batch. Greedy trajectory divergence is backend-specific; a one-checkpoint retest neither establishes nor invalidates agreement elsewhere.')
     report['cross_backend_test']=comparison
     write_json(OUT/'summary.json',report)
     print('cross_backend',json.dumps(comparison),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Separate directory for the CPU reproduction")
    args = parser.parse_args()
    output = args.out.resolve()
    published = (stage.OUTPUT / "historical-controls", stage.OUTPUT / "recorded-regression")
    if any(output.is_relative_to(folder.resolve()) for folder in published):
        parser.error("Use an output directory outside the published regression results")
    prior_summary = output / "summary.json"
    if prior_summary.exists() and stage.read(prior_summary).get("scope") != (
            "Historical reference only. Excluded from Stage 1 validation selection and promotion."):
        parser.error("The output directory belongs to a different experiment")
    run(output)


if __name__ == "__main__":
    main()
