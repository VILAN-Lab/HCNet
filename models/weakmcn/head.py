# coding=utf-8
import torch
import torch.nn as nn

from models.hyptorch.nn import ToPoincare, HyperbolicDistanceLayer, LorentzInnerProductLayer,oxy_angle,half_aperture,exp_map0,pairwise_dist
from utils.distributed import all_gather_with_grad

def hyperbolic_einsum(vis_emb, lan_emb, hyp_layer):
    a, v, d = vis_emb.shape
    b, q, _ = lan_emb.shape


    vis = vis_emb.unsqueeze(0).unsqueeze(2)
    lan = lan_emb.unsqueeze(1).unsqueeze(3)


    vis = vis.expand(b, a, q, v, d).reshape(-1, d)
    lan = lan.expand(b, a, q, v, d).reshape(-1, d)


    dist = hyp_layer(vis, lan)


    return dist.view(b, a, q, v)

def hyperbolic_einsum_byk(vis_emb, lan_emb, hyp_layer):
    b, k, d = vis_emb.shape
    _, y, _ = lan_emb.shape


    vis = vis_emb.unsqueeze(2).expand(b, k, y, d)
    lan = lan_emb.unsqueeze(1).expand(b, k, y, d)


    vis = vis.reshape(-1, d)
    lan = lan.reshape(-1, d)


    dist = hyp_layer(vis, lan)


    dist = dist.view(b, k, y).permute(0, 2, 1)

    return dist



class WeakREChead(nn.Module):
    def __init__(self, __C):
        super(WeakREChead, self).__init__()
        self.alpha = __C.alpha
        self.curv = float(getattr(__C, 'CURV', 1.0))
        self.sim = LorentzInnerProductLayer(curv=self.curv)



        self.gather = getattr(__C, 'CONTRAST_GATHER', True)



    def forward(self, vis_fs, lan_fs, vis_fs_hyp=None, lan_fs_hyp=None):
        if self.training:
            loss = self.getContrast(vis_fs, lan_fs, vis_fs_hyp, lan_fs_hyp)
            return loss
        else:
            predictions = self.getPrediction(vis_fs, lan_fs, vis_fs_hyp, lan_fs_hyp)
            return predictions

    def getPrediction(self, vis_emb, lan_emb, vis_emb_hyp, lan_emb_hyp):
        sim_map = torch.einsum('bkd, byd -> byk', vis_emb, lan_emb)
        

        hyper_sim = hyperbolic_einsum_byk(vis_emb_hyp, lan_emb_hyp, self.sim)
        sim_map = sim_map * (2.0 - self.alpha) + self.alpha * hyper_sim
        
        
        maxval, v = sim_map.max(dim=2, keepdim=True)
        predictions = torch.zeros_like(sim_map).to(sim_map.device).scatter(2, v.expand(sim_map.shape), 1).bool()
        return predictions

    def getContrast(self, vis_emb, lan_emb, vis_emb_hyp, lan_emb_hyp):






        if self.gather:
            vis_g, rank, local_bs = all_gather_with_grad(vis_emb)
            vis_g_hyp, _, _ = all_gather_with_grad(vis_emb_hyp)
        else:

            vis_g, rank, local_bs = vis_emb, 0, vis_emb.shape[0]
            vis_g_hyp = vis_emb_hyp

        sim_map = torch.einsum('avd, bqd -> baqv', vis_g, lan_emb)

        hyper_sim = hyperbolic_einsum(vis_g_hyp, lan_emb_hyp, self.sim)
        sim_map = sim_map * (2.0 - self.alpha) + self.alpha * hyper_sim


        local_n = sim_map.shape[0]
        global_n = sim_map.shape[1]
        max_sims, _ = sim_map.topk(k=2, dim=-1, largest=True, sorted=True)
        max_sims = max_sims.squeeze(2)


        max_sim_0, max_sim_1 = max_sims[..., 0], max_sims[..., 1]
        offset = rank * local_bs
        rows = torch.arange(local_n, device=max_sim_1.device)
        target_pred = offset + rows
        pos_mask = torch.zeros(local_n, global_n, dtype=torch.bool, device=max_sim_1.device)
        pos_mask[rows, target_pred] = True
        max_sim_1 = max_sim_1.masked_select(~pos_mask).contiguous().view(
            local_n,
            global_n - 1)
        new_logits = torch.cat([max_sim_0, max_sim_1], dim=1)

        loss = nn.CrossEntropyLoss(reduction="mean")(new_logits, target_pred)
        return loss
