# coding=utf-8
import torch
import torch.nn as nn
from models.language_encoder import language_encoder
from models.visual_encoder import visual_encoder
from models.weakmcn.head import WeakREChead
from models.network_blocks import MultiScaleFusion, SimpleFusion, GaranAttention
from models.weakmcn.seg_head import REShead
from EfficientSAM.efficient_sam.build_efficient_sam import build_efficient_sam_vitt, build_efficient_sam_vits
from utils.utils import  clip_boxes_to_image
from models.hyptorch.nn import exp_map0, oxy_angle, half_aperture


class HierTextEnhancer(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.scale = dim ** -0.5
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, L3_feat, hier_feats, hier_mask):
        q = self.q_proj(L3_feat).unsqueeze(1)
        k = self.k_proj(hier_feats)
        v = self.v_proj(hier_feats)
        attn = torch.bmm(q, k.transpose(1, 2)) * self.scale
        mask_3 = hier_mask[:, :3].unsqueeze(1)
        attn = attn.masked_fill(mask_3 == 0, -1e4)
        attn = torch.softmax(attn, dim=-1)
        out = self.out_proj(torch.bmm(attn, v).squeeze(1))
        g = torch.sigmoid(self.gate)
        return L3_feat + g * out


class HierarchicalLorentzLoss(nn.Module):
    def __init__(self, margin=0.3, aperture_margin=0.05, min_radius=0.1, curv=1.0):
        super().__init__()
        self.margin = margin
        self.aperture_margin = aperture_margin
        self.min_radius = min_radius
        self.curv = curv

    def forward(self, t_levels, t_mask, v_levels=None):
        device = t_levels[0].device
        L = len(t_levels)
        loss = torch.tensor(0.0, device=device)
        n = 0


        for i in range(L - 1):
            valid = t_mask[:, i] * t_mask[:, i + 1]
            if valid.sum() == 0:
                continue
            angle = oxy_angle(t_levels[i], t_levels[i + 1], curv=self.curv)
            ap = half_aperture(t_levels[i], curv=self.curv, min_radius=self.min_radius)
            viol = torch.relu(angle - ap + self.margin)
            loss = loss + (viol * valid).sum() / valid.sum().clamp(min=1)
            n += 1


        for i in range(L - 1):
            valid = t_mask[:, i] * t_mask[:, i + 1]
            if valid.sum() == 0:
                continue
            ap_p = half_aperture(t_levels[i], curv=self.curv, min_radius=self.min_radius)
            ap_c = half_aperture(t_levels[i + 1], curv=self.curv, min_radius=self.min_radius)
            viol = torch.relu(ap_c - ap_p + self.aperture_margin)
            loss = loss + 0.5 * (viol * valid).sum() / valid.sum().clamp(min=1)
            n += 1


        if v_levels is not None and len(v_levels) == L:
            for i in range(L - 1):
                valid = t_mask[:, i] * t_mask[:, i + 1]
                if valid.sum() == 0:
                    continue
                delta_t = (half_aperture(t_levels[i], curv=self.curv, min_radius=self.min_radius)
                           - half_aperture(t_levels[i + 1], curv=self.curv, min_radius=self.min_radius)).detach()
                delta_v = (half_aperture(v_levels[i], curv=self.curv, min_radius=self.min_radius)
                           - half_aperture(v_levels[i + 1], curv=self.curv, min_radius=self.min_radius))
                loss = loss + ((delta_t - delta_v) ** 2 * valid).sum() / valid.sum().clamp(min=1)
                n += 1

        return loss / max(n, 1)
import math
import torch.nn.functional as F
import torchvision.transforms as T

class PositionEmbeddingSine(nn.Module):

    def __init__(self, num_pos_feats=256, temperature=10000, normalize=True, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, positions):
        y_embed = positions[:, :, 1:] * self.scale
        x_embed = positions[:, :, :1] * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=positions.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode='floor') / self.num_pos_feats)



        pos_x = x_embed[:, :, :] / dim_t
        pos_y = y_embed[:, :, :] / dim_t
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
        pos = torch.cat((pos_y, pos_x), dim=2)
        return pos


class Net(nn.Module):
    def __init__(self, __C, pretrained_emb, token_size):
        super(Net, self).__init__()
        self.select_num = __C.SELECT_NUM
        self.visualize = False
        self.visual_encoder = visual_encoder(__C).eval()
        self.lang_encoder = language_encoder(__C, pretrained_emb, token_size)
        self.scale_factor_h, self.scale_factor_w = __C.INPUT_SHAPE
        self.num_points = __C.NUM_POINTS

        self.curv = float(getattr(__C, 'CURV', 1.0))


        self.clamp_norm = float(getattr(__C, 'CLAMP_NORM', 5.0))



        self.freeze_bn = bool(getattr(__C, 'FREEZE_BN', False))

        print("__C.HIDDEN_SIZE", __C.HIDDEN_SIZE)
        print("__C.WREC_DIM", __C.WREC_DIM)
        print("[HCNet] hyperbolic curvature c =", self.curv)

        self.linear_vs = nn.Linear(__C.WREC_DIM, __C.HIDDEN_SIZE)
        self.linear_ts = nn.Linear(512, __C.HIDDEN_SIZE)

        self.linear_vs_hyp = nn.Linear(__C.WREC_DIM, __C.HIDDEN_SIZE)
        self.linear_ts_hyp = nn.Linear(__C.HIDDEN_SIZE, __C.HIDDEN_SIZE)

        self.head = WeakREChead(__C)
        self.seg_head = REShead(__C.WRES_DIM,  __C.INPUT_SHAPE, __C.IOU_THRESH,
                               filter_epoch=getattr(__C, 'FILTER_EPOCH', 15))
        self.multi_scale_manner = MultiScaleFusion(v_planes=(256, 512, 1024), hiden_planes=__C.WREC_DIM, scaled=True)
        self.multi_scale_manner_sup = MultiScaleFusion(v_planes=(__C.WRES_DIM, __C.WRES_DIM, __C.WRES_DIM), hiden_planes=__C.WRES_DIM,
                                                       scaled=True)
        self.fusion_manner = nn.ModuleList(
            [
                SimpleFusion(v_planes=__C.WREC_DIM, out_planes=__C.WRES_DIM, q_planes=512),
                SimpleFusion(v_planes=__C.WREC_DIM, out_planes=__C.WRES_DIM, q_planes=512),
                SimpleFusion(v_planes=__C.WREC_DIM, out_planes=__C.WRES_DIM, q_planes=512)
            ]
        )
        self.attention_manner = GaranAttention(512, __C.WRES_DIM)


        if __C.USE_VITS:
            self.efficientsam = build_efficient_sam_vits()
        else:
            self.efficientsam = build_efficient_sam_vitt()
        self.linear_sam_rec = nn.Linear(256, __C.WREC_DIM)
        self.linear_sam_res = nn.Linear(256, __C.WREC_DIM)




        self.dino_model = torch.hub.load(
            './Dino/facebookresearch_dinov2_main',
            'dinov2_vitb14_reg', source='local'
        )
        self.dino_transforms = T.Compose([
            T.Resize(364, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(364),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        self.linear_dino_rec = nn.Linear(768, __C.WREC_DIM)
        self.linear_dino_res = nn.Linear(768, __C.WREC_DIM)

        self.linear_router_rec = nn.Linear(__C.WREC_DIM, 2)
        self.linear_router_res = nn.Linear(__C.WREC_DIM, 2)

        self.class_num = __C.CLASS_NUM
        self.pixel_mean = torch.tensor(__C.MEAN).view(-1, 1, 1)
        self.pixel_std = torch.tensor(__C.STD).view(-1, 1, 1)
        self.pos_encoder = PositionEmbeddingSine()

        self.use_hier = getattr(__C, 'USE_HIER', False)
        if self.use_hier:
            self.hier_enhancer = HierTextEnhancer(dim=512)
            self.hier_loss_fn = HierarchicalLorentzLoss(
                margin=float(getattr(__C, 'CONE_MARGIN', 0.3)),
                aperture_margin=float(getattr(__C, 'CONE_APERTURE_MARGIN', 0.05)),
                min_radius=float(getattr(__C, 'CONE_MIN_RADIUS', 0.1)),
                curv=self.curv)
            self.linear_hier_hyp = nn.Linear(__C.HIDDEN_SIZE, __C.HIDDEN_SIZE)

        if __C.VIS_FREEZE:
            self.frozen(self.visual_encoder)
            self.frozen(self.efficientsam)
            self.frozen(self.dino_model)

    def frozen(self, module):
        if getattr(module, 'module', False):
            for child in module.module():
                for param in child.parameters():
                    param.requires_grad = False
        else:
            for param in module.parameters():
                param.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_bn:
            self.visual_encoder.eval()
        return self

    def reverse_normalization(self, x):

        original_mean = self.pixel_mean.view(1, 3, 1, 1).to(x.device)
        original_std = self.pixel_std.view(1, 3, 1, 1).to(x.device)

        x_unnormalized = x * original_std + original_mean
        return x_unnormalized

    def generate_masks(self, batched_images, pts_sampled, pts_labels, model):
        batch_size, num_channels, img_H, img_W = batched_images.size()
        pts_sampled = torch.reshape(pts_sampled, [batch_size, 1, -1, 2])
        pts_labels = torch.reshape(pts_labels, [batch_size, 1, -1])
        predicted_logits, predicted_iou = model(
            batched_images,
            pts_sampled,
            pts_labels,
        )

        sorted_ids = torch.argsort(predicted_iou, dim=-1, descending=True)
        predicted_iou = torch.take_along_dim(predicted_iou, sorted_ids, dim=2)
        predicted_logits = torch.take_along_dim(
            predicted_logits, sorted_ids[..., None, None], dim=2
        )

        predict_mask = torch.ge(predicted_logits[:, :, 0, :, :], 0).int()
        return predict_mask.detach()

    def generate_prompts(self, boxes, using_gt=False, point_prompt=False):

        if using_gt:
            boxes[..., 0] = boxes[..., 0] * self.scale_factor_h
            boxes[..., 1] = boxes[..., 1] * self.scale_factor_w
            boxes[..., 2] = boxes[..., 2] * self.scale_factor_h
            boxes[..., 3] = boxes[..., 3] * self.scale_factor_w

        if point_prompt:

            prompt = self.sample_points_in_boxes(boxes, self.num_points)


            pts_labels = torch.ones(boxes.size(0), self.num_points).to(point_prompt.device)

        else:
            boxes_top_left = torch.cat([boxes[..., None, 0], boxes[..., None, 1]], dim=-1)
            boxes_bottom_right = torch.cat([boxes[..., None, 2], boxes[..., None, 3]], dim=-1)
            prompt = torch.stack([boxes_top_left, boxes_bottom_right], dim=-2)
            pts_labels = torch.tensor([[2, 3]]).to(boxes.device)
            pts_labels = pts_labels[None, :].repeat(boxes.size(0), 1, 1)
        return prompt, pts_labels

    def get_position_embedding(self, yolov3_output):
        bbox = yolov3_output[..., :2].mean(2)
        scaled_bbox = bbox / self.scale_factor_h
        position_embeddings = self.pos_encoder(scaled_bbox)
        return position_embeddings

    def forward(self, x, y, box_gt=None, mask_gt=None, info_iter=None, gpu_tracker=None, epoch=None,
                y_hier=None, y_hier_mask=None):

        with torch.no_grad():
            boxes_all, x_, boxes_sml = self.visual_encoder(x)



            resized_image_feature_dino = self.reverse_normalization(x)
            resized_image_feature_dino = F.interpolate(resized_image_feature_dino, size=(364, 364),
                                                       mode='bilinear', align_corners=False)
            resized_image_feature_dino = self.dino_transforms(resized_image_feature_dino)
            dino_output = self.dino_model(resized_image_feature_dino, is_training=True)
            dino_feature = dino_output['x_norm_patchtokens'].to(x.device)

            resized_image_feature_sam = self.reverse_normalization(x)
            sam_feature = self.efficientsam.get_image_embeddings(resized_image_feature_sam).to(x.device)

        y_ = self.lang_encoder(y)


        s, m, l = x_
        x_input = [l, m, s]
        l_new, m_new, s_new = self.multi_scale_manner(x_input)


        rec_feature = F.adaptive_avg_pool2d(s_new, (1, 1)).permute(0, 2, 3, 1).squeeze(1)
        res_feature = F.adaptive_avg_pool2d(l_new, (1, 1)).permute(0, 2, 3, 1).squeeze(1)


        dino_feature = dino_feature.transpose(1, 2).contiguous().view(dino_feature.size(0), dino_feature.size(2), 26, 26)
        dino_feature_rec = F.avg_pool2d(dino_feature, kernel_size=2, stride=2)
        dino_feature_res = F.interpolate(dino_feature, size=(52, 52), mode='bilinear', align_corners=False)
        dino_feature_rec = self.linear_dino_rec(dino_feature_rec.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        dino_feature_res = self.linear_dino_res(dino_feature_res.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


        sam_feature_rec = self.linear_sam_rec(sam_feature.permute(0, 2, 3, 1))
        sam_feature_rec = sam_feature_rec.permute(0, 3, 1, 2)
        sam_feature_rec = F.avg_pool2d(sam_feature_rec, kernel_size=2, stride=2)
        sam_feature_res = self.linear_sam_res(sam_feature.permute(0, 2, 3, 1))
        sam_feature_res = sam_feature_res.permute(0, 3, 1, 2)
        sam_feature_res = F.interpolate(sam_feature_res, size=(52, 52), mode='bilinear', align_corners=False)


        router_logits = self.linear_router_rec(rec_feature.detach()).squeeze(1)
        router_logits = torch.softmax(router_logits, dim=-1)
        s_new = s_new + dino_feature_rec * router_logits[:, 0][:, None, None, None] + sam_feature_rec * router_logits[:, 1][:, None, None, None]



        router_logits = self.linear_router_res(res_feature.detach()).squeeze(1)
        router_logits = torch.softmax(router_logits, dim=-1)
        l_new = l_new + dino_feature_res * router_logits[:, 0][:, None, None, None] + sam_feature_res * router_logits[:, 1][:, None, None, None]


        x_ = [s_new, m_new, l_new]

        boxes_sml_new = []
        mean_i = torch.mean(boxes_sml[0], dim=2, keepdim=True)
        mean_i = mean_i.squeeze(2)[:, :, 4]
        vals, indices = mean_i.topk(k=int(self.select_num), dim=1, largest=True, sorted=True)
        bs, gridnum, anncornum, ch = boxes_sml[0].shape
        bs_, selnum = indices.shape
        box_sml_new = boxes_sml[0].masked_select(
            torch.zeros(bs, gridnum).to(boxes_sml[0].device).scatter(1, indices, 1).bool().unsqueeze(2).unsqueeze(
                3).expand(bs, gridnum, anncornum, ch)).contiguous().view(bs, selnum, anncornum, ch)
        boxes_sml_new.append(box_sml_new)

        batchsize, dim, h, w = x_[0].size()
        i_new = x_[0].view(batchsize, dim, h * w).permute(0, 2, 1)
        bs, gridnum, ch = i_new.shape
        i_new = i_new.masked_select(
            torch.zeros(bs, gridnum).to(i_new.device).scatter(1, indices, 1).
            bool().unsqueeze(2).expand(bs, gridnum, ch)).contiguous().view(bs, selnum, ch)


        x_new = self.linear_vs(i_new)
        position_embedding = self.get_position_embedding(boxes_sml_new[0])
        x_new = x_new + position_embedding
        vis_hyp = self.linear_vs_hyp(i_new) + position_embedding

        flat_lang = y_['flat_lang_feat']
        hier_lorentz = None
        if self.use_hier and y_hier is not None:
            B, L, T = y_hier.shape
            y_hier_safe = y_hier.clone()
            for li in range(L):
                invalid = (y_hier_mask[:, li] == 0)
                if invalid.any():
                    y_hier_safe[invalid, li, :] = y[invalid]
            hier_feat = self.lang_encoder(
                y_hier_safe.view(B * L, T))['flat_lang_feat'].view(B, L, -1)
            flat_lang = self.hier_enhancer(flat_lang, hier_feat[:, :3, :], y_hier_mask)
            hier_hyp = [self.linear_hier_hyp(hier_feat[:, i:i+1, :]).squeeze(1)
                        for i in range(L)]
            def _clamp_norm(v, max_norm=self.clamp_norm):
                n = torch.norm(v, dim=-1, keepdim=True).clamp(min=1e-8)
                return v * torch.clamp(max_norm / n, max=1.0)
            hier_lorentz = [exp_map0(_clamp_norm(h), curv=self.curv) for h in hier_hyp]

        y_new = self.linear_ts(flat_lang.unsqueeze(1))
        lan_hyp = self.linear_ts_hyp(flat_lang.unsqueeze(1))

        x_sup = [l_new, m_new, s_new]
        for i in range(len(self.fusion_manner)):
            x_sup[i] = self.fusion_manner[i](x_sup[i], flat_lang)
        x_sup = self.multi_scale_manner_sup(x_sup)
        seg_emb, _, _ = self.attention_manner(flat_lang, x_sup[0])

        if self.training:
            loss_det = self.head(x_new, y_new, vis_hyp, lan_hyp)

            loss_hier = torch.tensor(0.0, device=x.device)
            if self.use_hier and hier_lorentz is not None:
                i_new_det = i_new.detach()
                v_lorentz = []
                for i in range(len(hier_hyp)):
                    q = hier_feat[:, i, :]
                    attn = torch.softmax(
                        torch.einsum('bd, bkd -> bk', q, i_new_det) * (q.shape[-1] ** -0.5),
                        dim=-1)
                    v_pooled = torch.einsum('bk, bkd -> bd', attn, i_new_det)
                    v_lorentz.append(exp_map0(_clamp_norm(
                        self.linear_hier_hyp(v_pooled.unsqueeze(1)).squeeze(1)), curv=self.curv))
                loss_hier = self.hier_loss_fn(hier_lorentz, y_hier_mask, v_levels=v_lorentz)

            predictions_s = self.head.getPrediction(x_new, y_new, vis_hyp, lan_hyp)
            predictions_list = [predictions_s]
            pred_boxes = self.get_boxes(boxes_sml_new, predictions_list, self.class_num)
            pred_boxes = clip_boxes_to_image(pred_boxes, info_iter)
            prompt, pts_labels = self.generate_prompts(pred_boxes, using_gt=False)
            x = self.reverse_normalization(x)
            predict_masks = self.generate_masks(x, prompt, pts_labels, self.efficientsam)
            predict_masks = self.ensure_float32(predict_masks)
            loss_seg = self.seg_head(seg_emb, box_gt, predict_masks, pred_boxes, epoch)
            return loss_det, loss_seg, loss_hier
        else:
            predictions_s = self.head(x_new, y_new, vis_hyp, lan_hyp)
            predictions_list = [predictions_s]
            box_pred = self.get_boxes(boxes_sml_new, predictions_list, self.class_num)
            _, mask_pred = self.seg_head(seg_emb)
            return box_pred, mask_pred


    def ensure_float32(self, tensor):
        if tensor.dtype != torch.float32:
            tensor = tensor.to(torch.float32)
        return tensor

    def sample_points_in_boxes(self, boxes, num_points=5):

        x1 = boxes[..., 0]
        y1 = boxes[..., 1]
        x2 = boxes[..., 2]
        y2 = boxes[..., 3]


        random_x = x1 + (x2 - x1) * torch.rand(boxes.size(0), num_points).to(boxes.device)
        random_y = y1 + (y2 - y1) * torch.rand(boxes.size(0), num_points).to(boxes.device)


        sampled_points = torch.stack((random_x, random_y), dim=-1)

        return sampled_points

    def get_boxes(self, boxes_sml, predictionslist, class_num):
        batchsize = predictionslist[0].size()[0]
        pred = []
        for i in range(len(predictionslist)):
            mask = predictionslist[i].squeeze(1)
            masked_pred = boxes_sml[i][mask]
            refined_pred = masked_pred.view(batchsize, -1, class_num + 5)
            refined_pred[:, :, 0] = refined_pred[:, :, 0] - refined_pred[:, :, 2] / 2
            refined_pred[:, :, 1] = refined_pred[:, :, 1] - refined_pred[:, :, 3] / 2
            refined_pred[:, :, 2] = refined_pred[:, :, 0] + refined_pred[:, :, 2]
            refined_pred[:, :, 3] = refined_pred[:, :, 1] + refined_pred[:, :, 3]
            pred.append(refined_pred.data)
        boxes = torch.cat(pred, 1)
        score = boxes[:, :, 4]
        max_score, ind = torch.max(score, -1)
        ind_new = ind.unsqueeze(1).unsqueeze(1).repeat(1, 1, 5)
        box_new = torch.gather(boxes, 1, ind_new)
        if self.training:
            box_new = box_new[..., :4]
        return box_new
