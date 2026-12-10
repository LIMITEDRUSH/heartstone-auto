"""Reproduce the paired placement-threshold audit from the twelve sealed gzip files."""
import argparse
import gzip,hashlib,json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results/curriculum-37.2/prior-placement-gains.json"


def run(output):
    root=ROOT/'results/diagnosis-37.2/matched-v2/sealed'
    target=output
    roles=('script','A1','D1','G1','script-3000000','mixed-3000000')
    arms=('native','recorded')
    n=384; base_seed=132000000; rounds=10000; boot_seed=179
    sample=np.random.default_rng(boot_seed).integers(0,n,size=(rounds,n))
    thresholds=np.arange(1,8)
    receipts={}
    rank={}; traces={}
    def ci(boots): return np.quantile(boots,[.025,.975],axis=0).tolist()
    def estimate(values):
        arr=np.asarray(values,dtype=float)
        return dict(estimate=float(arr.mean()),paired_ci95=ci(arr[sample].mean(axis=1)))
    for arm in arms:
        ident=None
        for role in roles:
            name=f'{arm}-{role}'
            raw=root/f'{name}.games.jsonl.gz'; side=root/f'{name}.json'
            blob=raw.read_bytes(); info=json.loads(side.read_bytes()); ident_r=info['identity']
            sha=hashlib.sha256(blob).hexdigest()
            assert sha==info['raw_sha256']
            assert ident_r['games']==n and ident_r['seed']==base_seed and ident_r['policy']==role
            assert ident_r['opponent']==arm and ident_r['recorded_seats']==(list(range(1,8)) if arm=='recorded' else [])
            assert ident_r['native']=='6c2afe6701810e7c' and ident_r['rules']['timewarp_enabled'] is True
            current={k:ident_r[k] for k in ('native','bank','seed','games','recorded_seats','rules','protocol','evaluator')}
            if ident is None: ident=current
            assert ident==current
            data=list(map(json.loads,gzip.decompress(blob).splitlines()))
            assert [r['game'] for r in data]==list(range(n))
            loc=np.asarray([r['placement'] for r in data])
            assert np.all((loc>=1)&(loc<=8)) and loc.tolist()==info['placements']
            rank[arm,role]=loc; traces[arm,role]=data
            receipts[name]=dict(raw_sha256=sha,policy_sha256=ident_r['source'])
        receipts[arm+'_identity']=ident
    assert all(receipts['native-'+r]['policy_sha256']==receipts['recorded-'+r]['policy_sha256'] for r in roles)
    def totals(x):
        return dict(mean=float(x.mean()), rank_counts={i:int((x==i).sum()) for i in range(1,9)})

    def decomposition(arm, ref):
        x=rank[arm,'script-3000000']; y=rank[arm,ref]
        difference=((x[:,None]<=thresholds).astype(np.int8)-(y[:,None]<=thresholds).astype(np.int8))
        assert np.array_equal(difference.sum(axis=1),y-x)
        boot=difference[sample].mean(axis=1)
        contribution=difference.mean(axis=0)
        bounds=np.quantile(boot,[.025,.975],axis=0).T
        tails=difference[:,4:].sum(axis=1)
        total=(y-x).mean()
        total_boot=boot.sum(axis=1)
        shares=boot[total_boot>0,4:].sum(axis=1)/total_boot[total_boot>0]
        cumulative=[dict(rank_at_most=int(j), reference_count=int((y<=j).sum()), candidate_count=int((x<=j).sum()),
                         places=float(v), paired_ci95=b.tolist())
                    for j,v,b in zip(thresholds,contribution,bounds,strict=True)]
        return dict(rank_improvement=estimate(y-x), by_threshold=cumulative,
                    first_place_contribution=estimate(difference[:,0]),
                    final_three_cutoff_contribution=estimate(tails),
                    final_three_cutoff_share=({ 'estimate':float(tails.mean()/total),'paired_ci95':ci(shares),
                                                'bootstrap_draws_with_positive_total':len(shares)} if total>0 else None),
                    avoid_eighth_contribution=estimate(difference[:,6]),
                    eighth_reference_escaped=int(((y==8)&(x<8)).sum()),
                    eighth_candidate_new=int(((y<8)&(x==8)).sum()),
                    top4=estimate(difference[:,3]))

    def midgame(arm, ref):
        x=traces[arm,'script-3000000']; y=traces[arm,ref]
        out={}
        for turn in range(7,11):
            key=str(turn)
            xc=np.asarray([turn in r['recruits_reached'] for r in x],dtype=int)
            yc=np.asarray([turn in r['recruits_reached'] for r in y],dtype=int)
            result=dict(candidate_reached=int(xc.sum()),reference_reached=int(yc.sum()),paired_reach_gain=estimate(xc-yc))
            if turn<=9:
                xs=[r['end_recruit'][key] for r in x if key in r['end_recruit']]
                ys=[r['end_recruit'][key] for r in y if key in r['end_recruit']]
                def medians(eligible):
                    return {k:float(np.median([r[k] for r in eligible])) for k in ('tier','total_atk_hp')} if eligible else {}
                joint=[(a['end_recruit'][key],b['end_recruit'][key]) for a,b in zip(x,y,strict=True) if key in a['end_recruit'] and key in b['end_recruit']]
                result.update(candidate_end_recruit_n=len(xs),reference_end_recruit_n=len(ys),
                              candidate_conditional_medians=medians(xs),reference_conditional_medians=medians(ys),
                              paired_both_end_recruit_n=len(joint),
                              paired_conditional_median_difference=medians(
                                  [{k:a[k]-b[k] for k in ('tier','total_atk_hp')} for a,b in joint]))
            out[turn]=result
        return out

    def factor(arm,a,b):
        x=rank[arm,a]; y=rank[arm,b]
        return dict(mean_placement_a_minus_b=estimate(x-y),first_place_rate_a_minus_b=estimate((x==1).astype(int)-(y==1)),
            top4_rate_a_minus_b=estimate((x<=4).astype(int)-(y<=4)))
    data=dict(setup=dict(path=root.relative_to(ROOT).as_posix(),first_seed=base_seed,games_per_policy_and_condition=n,
                        fixed_recorded_bank_sources=11,fixed_recorded_bank_snapshots=116,
                        statement='The first-lobby trajectory index is a common randomization pairing, not a source replay ID.'),
              bootstrap=dict(method='global paired percentile bootstrap of whole game indices; reuse each complete draw for all cutoffs',
                             replicates=rounds,seed=boot_seed,coverage=.95,caveat='Pointwise descriptive intervals, not simultaneous bounds.'),
              identity='E[rank]=8-sum(P(rank<=k), k=1..7). Positive difference is improvement; each cutoff contributes one unit times its probability change.',
              policy_placement={a:{r:totals(rank[a,r]) for r in roles} for a in arms},
              input_integrity=receipts,
              recorded={r:decomposition('recorded',r) for r in ('G1','A1')},
              native_context={r:decomposition('native',r) for r in ('G1','A1')},
              recorded_midgame={r:midgame('recorded',r) for r in ('G1','A1')},
              matched_opponent_training=(dict(contrast='mixed-3000000 minus script-3000000',interpretation='Same A1 initialization, 37.2 build, PPO quota, and evaluation schedule. Training opponent regime changes, with one training realization per arm.',
                        outcomes={a:factor(a,'mixed-3000000','script-3000000') for a in arms})),
              terminology=dict(promoted_3m='The released 37.2 cold-start simulator checkpoint trained against seven native-script seats, then tested against both native and recorded opponents.',
                               native_script='Built-in bot in tested seat 0, not the policy trained against native scripts.',
                               G1='Older training lineage and supervised specialist, transferred to the same 37.2 evaluation. The G1 contrast is historical, with multiple factors changing.',
                               A1='Transferred initial weights for the pure-script branch. This comparison measures the realized 37.2 continuation bundle from a common starting policy.',
                               online='Recorded boards originate in real matches. All twelve sealed records here are simulator games; the checkpoint was promoted under simulator criteria and this audit does not score live-client matches or compare to the paper agent.'),
              limitations=['Frozen checkpoints and one fixed 11-source recorded bank. Resampling evaluation games estimates simulation-seed variability, not between-source or between-training-run variability.',
                           'Board injections use independently sampled seats and turn snapshots, without the original opposing hand, hidden counters, or coherent full-lobby strategy.',
                           'Recruitment medians condition on observed end-recruit snaps. Pairing games where both policies have a snap still conditions on post-policy survival and cannot identify why either policy survived.',
                           'Zero first-place events produce a degenerate empirical bootstrap interval. It is not a population bound of zero on either policy\'s win probability.',
                           'The threshold decomposition is arithmetic accounting of placements. It does not identify an action-level mechanism or a gain in ability to win outside this recorded exam.'])
    payload=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if target.exists():
        assert json.loads(target.read_bytes())==json.loads(payload),'Refusing to replace a different prior audit'
    else:
        tmp=target.with_suffix('.tmp'); tmp.write_text(payload,encoding='utf8'); tmp.replace(target)
    for ref in ('G1','A1'):
     d=data['recorded'][ref]
     print(ref,json.dumps({k:d[k] for k in ('rank_improvement','first_place_contribution','final_three_cutoff_contribution','final_three_cutoff_share','avoid_eighth_contribution','eighth_reference_escaped','eighth_candidate_new','top4')}))
     print('cutpoints',[(r['rank_at_most'],r['reference_count'],r['candidate_count'],round(r['places'],6),r['paired_ci95']) for r in d['by_threshold']])
     z=data['native_context'][ref]; print('native',ref,z['rank_improvement'],z['first_place_contribution'])
    print('group alternative',data['matched_opponent_training']['outcomes'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Separate JSON output path")
    args = parser.parse_args()
    output = args.out.resolve()
    if output == FROZEN.resolve():
        parser.error("Use a separate JSON output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    run(output)


if __name__ == "__main__":
    main()
