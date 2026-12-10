"""Initialize an eight-layer, width-384 PPO policy from a trained width-192 model."""
from dataclasses import asdict

import numpy as np
import torch
from bgagent.model import TavernNet
from bgagent.policy import model_config_from


@torch.no_grad()
def widen(source, destination, observations):
    blob = torch.load(source, map_location="cpu", weights_only=True)
    cfg = model_config_from(blob)
    if (cfg.d, cfg.layers, cfg.heads) != (192, 4, 8):
        raise ValueError("Expected a four-layer, eight-head parent of width 192")
    parent = TavernNet(cfg).eval()
    parent.load_state_dict(blob["model"])
    large_cfg = type(cfg)(**{**asdict(cfg), "d":384, "layers":8})
    torch.manual_seed(9800)
    child = TavernNet(large_cfg).eval()
    dest = child.state_dict()
    for key, raw in parent.state_dict().items():
        target = dest[key]
        value = raw
        if key == "card.weight" or key in ("ctx_pos", "type_emb"):
            target.copy_(value.repeat_interleave(2, dim=1))
            continue
        if value.ndim == 2 and target.shape[1] == 2 * value.shape[1]:
            value = value.repeat_interleave(2, dim=1) * 0.5
        if target.shape[0] == 2 * value.shape[0]:
            value = value.repeat_interleave(2, dim=0)
        # Each head has twice as many coordinates. Preserve its normalized dot product.
        if "self_attn.in_proj_" in key:
            value[:2*large_cfg.d] *= 2 ** -0.25
        if key.startswith(("mag_q.", "mag_k.")):
            value = value * 2 ** -0.25
        if value.shape != target.shape:
            raise ValueError((key, value.shape, target.shape))
        target.copy_(value)
    for index in range(cfg.layers, large_cfg.layers):
        for projection in ("self_attn.out_proj", "linear2"):
            for field in ("weight", "bias"):
                dest[f"trunk.layers.{index}.{projection}.{field}"].zero_()
    child.load_state_dict(dest)
    with np.load(observations) as a:
        sampled = np.random.default_rng(9800).choice(len(a["cards"]), 160, replace=False)
        feats, cards, mask = (torch.as_tensor(a[k][sampled]) for k in ("features", "cards", "mask"))
    errors = []
    for start in range(0,len(cards),16):
        batch = feats[start:start+16], cards[start:start+16], mask[start:start+16].bool()
        src_out, dst_out = parent(*batch), child(*batch)
        a, b = src_out[0][batch[2]], dst_out[0][batch[2]]
        errors.append([float((a-b).abs().max()),float((src_out[1]-dst_out[1]).abs().max()),
                       float((src_out[2]-dst_out[2]).abs().max())])
        if not torch.equal(src_out[0].argmax(-1), dst_out[0].argmax(-1)):
            raise RuntimeError("The wider network changed an initial greedy action")
    maximum = np.max(errors, axis=0)
    if max(maximum) > 0.001:
        raise RuntimeError(f"Expansion changed initial outputs: {maximum}")
    torch.save(dict(model=child.state_dict(), model_config=asdict(large_cfg)), destination)
    return dict(sanity_states=len(cards), max_errors=dict(zip(("logits","value","placement"),maximum.tolist())),
                parameters=sum(x.numel() for x in child.parameters()), architecture=asdict(large_cfg))
