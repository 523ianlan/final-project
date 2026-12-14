"""Consolidated presentation tables from admitted formal results only."""
import itertools
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from src.utils import read_json
from src.analysis import table,summary

def enrich(root: Path,df: pd.DataFrame,lat: pd.DataFrame,pairs: pd.DataFrame,config: dict) -> None:
    """Keep explicit per-seed architectures, mask identities, timings and n."""
    a=root/"analysis"
    if df.empty:return
    main=df[df.role!="before_ft"].drop_duplicates(["seed","name"])
    timing=lat[(lat.device=="cpu")&(lat.batch_size==1)][["seed","name","median_ms","speedup"]]
    joined=df.merge(timing,on=["seed","name"],how="left",validate="many_to_one")
    joined["total_component_seconds"]=joined.conditional_cost_seconds+joined.shared_preprocessing_seconds
    joined["optimizer_updates"]=[int(r.ft_epochs)*int(np.ceil(config["dataset"]["train_size"]/config["baseline" if r.name=="dense" else "matched"]["batch_size"])) for r in joined.itertuples()]
    joined["solver_iterations"]=[sum(s["iterations"] for s in read_json(root/f"seed_{r.seed}"/r.name.removesuffix("_before")/"manifest.json").get("solvers",[])) for r in joined.itertuples()]
    joined["task_wall_seconds"]=[(pd.Timestamp(m["end_time"])-pd.Timestamp(m["start_time"])).total_seconds() if r.role!="before_ft" else np.nan for r in joined.itertuples() for m in [read_json(root/f"seed_{r.seed}"/r.name.removesuffix("_before")/"manifest.json")]]
    table(joined,a/"cost_breakdown")
    rep=joined[joined.role.isin(["baseline","original_ft_assumed"])].copy()
    before=joined[joined.role=="before_ft"].set_index(["seed","budget"])
    rep["accuracy_before_pct"]=[100*(r.accuracy if r.method=="Dense" else before.loc[(r.seed,r.budget)].accuracy) for r in rep.itertuples()]
    rep["accuracy_final_pct"]=100*rep.accuracy
    rep["solver_status"]=["N/A" if r.method=="Dense" else " / ".join(s["solver_status"] for s in read_json(root/f"seed_{r.seed}"/r.name/"manifest.json")["solvers"]) for r in rep.itertuples()]
    rep["seed_count"]=rep.groupby("budget").seed.transform("nunique")
    rep["timing_setting"]="CPU batch 1, ms"
    rep.loc[rep.method=="Dense","ft_seconds"]=0
    table(rep,a/"table1_replication")
    table(summary(rep,["budget"],["parameters","parameter_reduction_pct","macs","mac_reduction_pct","accuracy_before_pct","accuracy_final_pct","accuracy_drop_pp","solver_seconds","ft_seconds","median_ms","speedup"]),a/"replication_summary")
    table(lat.merge(main[["seed","name","solver_seconds","scoring_seconds","ft_seconds","reconstruction_seconds"]],on=["seed","name"],how="left"),a/"table8_efficiency")
    widths=[]
    ids={}
    for r in main.itertuples():
        if r.budget not in ("E1","E2"):continue
        state=torch.load(r.checkpoint,map_location="cpu",weights_only=True)
        ids[r.seed,r.budget,r.method]=[set(x) for x in state["ids"][1:3]]
        if r.method=="Entropic":continue
        for t in range(config["dynamic"]["rounds"]):
            path=root/f"seed_{r.seed}"/r.name
            npz=np.load(path/f"round_{t}_scores.npz")
            ids[r.seed,r.budget,r.method,t]=[set(npz[f"layer{j}_keep_ids"]) for j in range(2)]
            history=pd.read_csv(path/"round_history.csv").iloc[t]
            assert all(len(x)==history[f"width{j+1}"] for j,x in enumerate(ids[r.seed,r.budget,r.method,t]))
            assert len(pd.read_csv(path/f"round_{t}"/"training_history.csv"))==config["matched"]["epochs_per_round"]
    for seed,budget in sorted({k[:2] for k in ids}):
        names=sorted(k[2] for k in ids if len(k)==3 and k[:2]==(seed,budget))
        for name1,name2 in itertools.combinations(names,2):
            for t in [*range(config["dynamic"]["rounds"]),"final"]:
                suffix=() if t=="final" else (t,)
                if suffix and "Entropic" in (name1,name2):continue
                x=ids[(seed,budget,name1)+suffix]
                y=ids[(seed,budget,name2)+suffix]
                for j,(u,v) in enumerate(zip(x,y)):
                    widths.append(dict(seed=seed,budget=budget,method1=name1,method2=name2,round=t,layer=j+1,jaccard=len(u&v)/len(u|v),overlap=len(u&v)/len(u),identical=u==v))
    table(pd.DataFrame(widths),a/"all_mask_overlaps")
    if len(pairs):
        vals=[]
        for r in pairs.itertuples():
            left,right=r.comparison.split(" - ")
            x,y=[ids[r.seed,r.budget,m] for m in (left,right)]
            vals.append(np.mean([len(u&v)/len(u|v) for u,v in zip(x,y)]))
        pairs["final_mean_layer_jaccard"]=vals
        table(pairs,a/"paired_differences")
        table(summary(pairs,["budget","comparison"],["difference_pp","additional_seconds","final_mean_layer_jaccard"]),a/"table5_ablation")
    for n,b in [(3,"E1"),(4,"E2")]:
        m=joined[(joined.role=="matched")&(joined.budget==b)].copy()
        m["pruning_seconds"]=m.solver_seconds+m.activation_seconds+m.scoring_seconds+m.reconstruction_seconds
        table(m,a/f"table{n}_matched_{b}_per_seed")
        table(summary(m,["budget","method"],["accuracy","parameters","macs","accuracy_drop_pp","pruning_seconds","ft_seconds","conditional_cost_seconds","shared_preprocessing_seconds","median_ms","speedup"]),a/f"table{n}_matched_{b}")
    audit=[]
    for name in ["dense","E1","E2","E3"]+[b+"_"+m for b in config["matched"]["budgets"] for m in config["matched"]["methods"]]:
        statuses=[]
        for seed in config["runtime"]["seeds"]:
            path=root/f"seed_{seed}"/name/"manifest.json"
            statuses.append(read_json(path)["status"] if path.exists() else "MISSING")
        audit.append(dict(experiment=name,expected=len(statuses),completed=statuses.count("COMPLETED"),failed=statuses.count("FAILED"),valid=int((main.name==name).sum()),missing=statuses.count("MISSING"),fidelity="ASSUMED" if name=="dense" else "ADAPTED",limitation="ReLU and raw pixels assumed" if name=="dense" else "conditional widths" if "_" in name else "alternative solver and assumed FT"))
    table(pd.DataFrame(audit),a/"table9_research_audit")
