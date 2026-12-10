"""Independently exercise the frozen stage-1 model and both seeds' first update on CPU."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from curriculum37_rules import simple_rules


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path.home() / ".local/share/heartstone-37.2"
RUN = RUNTIME / "runs/curriculum-stage1-2seed-v1"
OUT = ROOT / "results/curriculum-37.2/stage1/model-audit.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    torch.set_num_threads(1)
    sys.path.insert(0, str(RUNTIME / ".venv/Lib/site-packages"))
    import taverngym as t
    from bgagent import layout
    from curriculum37_model import TYPE_GROUPS, action_filter, load_policy

    tests = {}
    for seed in (19001, 29003):
        directory = RUN / f"seed-{seed}"
        old = torch.load(directory / "policy-0.pt", map_location="cpu", mmap=True, weights_only=True)
        trained = torch.load(directory / "state-10000.pt", map_location="cpu", mmap=True, weights_only=True)
        assert old["ppo_decisions"] == 0 and trained["ppo_decisions"] == 10_000
        comparison = {}
        for name in ("card.projection", "card.weight", "h_type.weight", "h_move.weight", "v.2.weight", "place.2.weight"):
            delta = trained["model"][name] - old["model"][name]
            assert torch.isfinite(delta).all() and delta.abs().max() > 0
            comparison[name] = float(delta.abs().max())
            if name == "card.projection":
                for part, sl in (("printed_numeric", slice(0,4)), ("printed_categories", slice(4,100)), ("printed_text", slice(100,None))):
                    v = float(delta[sl].abs().max())
                    assert v > 0
                    comparison[part] = v
        assert torch.equal(old["model"]["card.printed"], trained["model"]["card.printed"])
        tests[seed] = dict(policy_0_sha256=sha(directory/"policy-0.pt"), policy_10000_sha256=sha(directory/"policy-10000.pt"),
                           optimizer_steps=trained["status"]["optimizer_steps"], largest_parameter_changes=comparison)
    model = load_policy(RUN/"seed-19001/policy-10000.pt", device="cpu")
    policy_hash = sha(ROOT/"scripts/curriculum37_model.py")
    for seed in tests:
        prot = json.loads((RUN/f"seed-{seed}/protocol.json").read_bytes())
        assert prot["source"]["curriculum37_model.py"] == policy_hash and prot["rules"] == simple_rules()
        assert prot["initial_weights"] == "random" and prot["supervised_rows"] == prot["replay_opponents"] == 0
    env = t.BatchEnv(2, seed=1690011, config=simple_rules(), controlled=tuple(range(8)), threads=1)
    env.step([env.game(i//8).bot_action(i%8) for i in range(16)])
    obs = env.observe()
    feat, cards, legal = (torch.from_numpy(obs[k][:4]) for k in ("features","cards","action_mask"))
    config = model.cfg
    assert [n for a,b in TYPE_GROUPS for n in range(a,b)] == list(range(245))
    assert TYPE_GROUPS[-2:] == ((196,197), (197,245)) and t.action_name(196) == "NextHandPage"
    assert all(t.action_name(a) == f"Move {{ from: {(a-196)//7}, to: {(a-196)%7} }}" for a in range(197,245))
    filt = action_filter(model, 1)
    f = feat.numpy()[:1]
    synth = np.ones((1,245),dtype=bool)
    filt.apply(f,synth,np.array([0]))
    filt.record(np.array([0]),np.array([196]))
    assert filt.moves[0] == 0
    for _ in range(config.move_cap):
        filt.record(np.array([0]),np.array([197]))
    capped = filt.apply(f,synth,np.array([0]))
    assert capped[0,196] and not capped[0,197:].any()

    with torch.no_grad():
        logits, values, places = model(feat,cards,legal)
        assert torch.equal(torch.isfinite(logits),legal) and values.shape==(4,) and places.shape==(4,8)
        assert torch.isfinite(values).all() and torch.isfinite(places).all()
        # Give each source/target pair a distinctive numerical score. Page must stay independent
        # of that score. 197 must use flattened Move slot 1 and 244 must use slot 48.
        hooks = [model.h_type.register_forward_hook(lambda mod, args, out: torch.zeros_like(out)),
                 model.h_move.register_forward_hook(lambda mod, args, out: torch.arange(49,dtype=out.dtype).reshape(1,7,7).expand_as(out))]
        mask = torch.ones_like(legal)
        mask[:,203] = False
        injected, _, _ = model(feat,cards,mask)
        for hook in hooks:
            hook.remove()
        expected = torch.arange(1,49,dtype=torch.float32)
        expected[203-197] = -torch.inf
        assert (injected[:,196]==0).all() and torch.allclose(injected[:,197:],F.log_softmax(expected,0).expand(4,-1))
        tokens = list(model.tokens(feat,cards).shape)
        # The value head's last stage is linear. Force a value outside the tanh range in a
        # throwaway in-memory copy of its parameters, then restore the checkpoint values.
        last = model.v[-1]
        saved = {k:v.clone() for k,v in last.state_dict().items()}
        last.weight.zero_()
        last.bias.fill_(3)
        assert torch.all(model(feat,cards,legal)[1]==3)
        last.load_state_dict(saved)

    model.train()
    logits, values, places = model(feat,cards,legal)
    chosen = legal.to(torch.float32).argmax(dim=1)
    loss = F.cross_entropy(logits,chosen) + F.mse_loss(values,torch.ones_like(values)) + F.cross_entropy(places,torch.zeros(4,dtype=torch.long))
    loss.backward()
    grad = model.card.projection.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert all(grad[a:b].abs().max() > 0 for a,b in [(0,4),(4,100),(100,356)])
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.card.printed.shape[1] == 356 and not model.card.printed.requires_grad
    assert not torch.any(model.card.printed[0]) and not torch.any(model.card.weight[0])
    result = dict(status="PASS", device="cpu", build=t.game_version(), native_hash=t.build_info()["source_hash"],
                  model_source_sha256=policy_hash, tested_training_budgets=[0,10000], training_seeds=tests,
                  parameters=sum(p.numel() for p in model.parameters()), d=config.d,layers=config.layers,heads=config.heads,
                  token_shape=tokens, tokens_by_type=dict(layout.TOKENS), obs_floats=layout.OBS_FLOATS, obs_cards=layout.OBS_CARDS,
                  card_id_embeddings=list(model.card.weight.shape), printed_table=list(model.card.printed.shape),
                  projected_features={"numeric_stats":4,"hashed_static":96,"hashed_rule_text_tfidf":256},
                  phase="random initialization and first complete PPO update compared in both training seeds",
                  page_action=196, move_targets=[197,244], masked_pointer_slice_verified=True,
                  page_does_not_consume_move_cap=True, page_survives_move_cap=True,
                  legal_logit_mask_verified=True, printed_projection_registered_and_updated=True,
                  outputs=["245 factored policy logits","unbounded linear scalar value","8 placement logits"],
                  finite_backward_all_parameter_gradients=True, no_GPU_work=True)
    payload = (json.dumps(result, indent=2) + "\n").encode()
    if OUT.exists() and OUT.read_bytes() != payload:
        raise ValueError("Existing model audit changed")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    if not OUT.exists():
        OUT.write_bytes(payload)
    print(result["status"], result["parameters"], result["token_shape"])


if __name__ == "__main__":
    main()
