"""Report all observed paired blocks even when an empty block stops the frozen qualification."""
import qualify_paid_contenders37 as test

mix,store,c,np=test.mix,test.store,test.c,test.np


def main():
    report={}
    all_rows=[]
    for factory in test.OPERATORS:
        rows=[]
        blocks=[]
        for b in range(16):
            root=test.OUT/str(factory)
            v=mix.read(root/f"selection-{b:02}.json")
            observed=c.read_gz(root/f"new-futures-{b:02}.json.gz")
            if len(observed)!=2*v["per_group"]:
                raise ValueError("Incomplete eligible future group")
            rows.extend(observed)
            blocks.append({k:v[k] for k in ("block","origins","live","eligible","per_group")})
        operators={}
        for op in test.OPERATORS:
            groups={}
            for group in ("selected","random"):
                keep=[z for z in rows if z["group"]==group]
                sample=np.array([z["outcomes"][str(op)]["sample"] for z in keep])
                greedy=np.array([z["outcomes"][str(op)]["greedy"] for z in keep])
                first=sample==1
                groups[group]=dict(origins=len(keep),sampled_slots=sample.size,
                    sample_rank=float(sample.mean()),sample_first=int(first.sum()),sample_top4=int((sample<=4).sum()),
                    sample_eighth=int((sample==8).sum()),greedy_rank=float(greedy.mean()),greedy_first=int((greedy==1).sum()),
                    first_in_both_halves=int((first[:,:4].any(1)&first[:,4:].any(1)).sum()),
                    first_differs_by_continuer=int((first!=(greedy==1)).any(1).sum()))
            operators[op]=groups
        report[factory]=dict(blocks=blocks,operators=operators)
        all_rows.extend(rows)
    store.freeze(test.OUT/"coverage.json",dict(results=report,
        full_suffixes=sum(len(v) for z in all_rows for a in z["outcomes"].values() for v in a.values()),
        disposition=mix.read(test.OUT/"results.json"),scope="Descriptive only. An empty paired block stopped the "
        "registered executable. No imputation, additional data, changed gate or course dispatch."))


if __name__=="__main__":
    main()
