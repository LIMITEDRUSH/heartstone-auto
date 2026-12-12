"""Run the existing 40-source development design for a qualified public-only endpoint."""
from pathlib import Path
from unittest.mock import patch

import evaluate_locked_operations37 as evaluation
import train_asymmetric_baseline37 as training


def selected(family):
    if family!="asymmetric":raise ValueError("Wrong evaluation family")
    status=training.mix.read(training.OUT/"normal/results.json")
    return ["central"] if status["qualifies"] else []


def runner(family,role,s,expert,cat,net,lock):
    if family!="asymmetric" or role not in training.ROLES:raise ValueError("Unexpected arm")
    checkpoint=training.mix.read(training.OUT/str(s)/role/f"update-{training.UPDATES:03d}.json")["checkpoint"]
    if checkpoint!=lock[f"{s}-{role}"]:raise ValueError("Changed terminal checkpoint")
    model,_=training.load(cat,s,role,training.UPDATES)
    model.eval()
    def play(engine,field,key):
        public_actor=training.p.Scores(expert,model,32)
        return training.mix.games.rollout(engine,field[0],net,key,32,public_actor,trace=True,source_order=field[1])[2]
    return play


if __name__=="__main__":
    if not selected("asymmetric"):raise ValueError("Training-library gate not met")
    dest=evaluation.val.OUT/"locked-asymmetric-v1"
    dest.mkdir(parents=True,exist_ok=True)
    training.store.freeze(dest/"adapter.json",dict(driver=training.r.train.sha(Path(__file__)),
        shared=training.r.train.sha(Path(evaluation.__file__)),training=training.r.train.sha(training.OUT/"protocol.json")))
    with patch.dict(evaluation.FAMILIES,asymmetric=training.OUT), patch.dict(evaluation.ROLES,asymmetric=training.ROLES), \
         patch.object(evaluation,"eligibility",selected), patch.object(evaluation,"runner",runner), \
         training.qualification.recover.deferred_opponent_discover():
        evaluation.run("asymmetric")
