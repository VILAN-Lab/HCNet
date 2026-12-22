import argparse, json, os, sys, re
import numpy as np
import torch
from utils import config
from utils.utils import yolobox2label, batch_box_iou, mask_iou, mask_processing
from utils.distributed import seed_everything
from utils.text_hierarchy import TextHierarchyExtractor
from datasets.dataloader import RefCOCODataSet, loader
from importlib import import_module


def count_distinct_levels(extractor, ref_txt):
    levels, mask = extractor.extract(ref_txt)
    distinct = set()
    for i, (lvl, m) in enumerate(zip(levels, mask)):
        if m:
            distinct.add(lvl.strip())
    return len(distinct), levels, mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--split', type=str, default='val')
    parser.add_argument('--output', type=str, default='')
    args = parser.parse_args()

    __C = config.load_cfg_from_cfg_file(args.config)
    __C.GPU = [args.gpu]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    __C.MULTIPROCESSING_DISTRIBUTED = False
    __C.RESUME_PATH = args.checkpoint
    seed_everything(__C.SEED)

    orig_use_hier = getattr(__C, 'USE_HIER', False)

    dataset = RefCOCODataSet(__C, split=args.split)
    model_module = import_module('models.' + __C.MODEL + '.net')
    net = model_module.Net(__C, dataset.pretrained_emb, dataset.token_size)

    __C.USE_HIER = True
    dataset_hier = RefCOCODataSet(__C, split=args.split)
    __C.USE_HIER = orig_use_hier

    data_loader = torch.utils.data.DataLoader(
        dataset_hier, batch_size=__C.BATCH_SIZE, shuffle=False,
        num_workers=__C.NUM_WORKER, pin_memory=False)
    net.cuda()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    new_state = {}
    for k, v in state.items():
        new_k = k.replace('module.', '')
        new_state[new_k] = v
    missing, unexpected = net.load_state_dict(new_state, strict=False)
    if missing:
        print(f"[WARN] Missing keys: {missing[:5]}...")
    print(f"Loaded checkpoint from {args.checkpoint}")

    extractor = TextHierarchyExtractor(parser='auto')

    net.eval()
    all_results = []

    with torch.no_grad():
        for batch_idx, data in enumerate(data_loader):
            ref_iter, image_iter, mask_iter, box_iter, gt_box_iter, mask_id, \
                info_iter, ref_txt_batch, img_path, hier_tokens, hier_mask = data

            ref_iter = ref_iter.cuda(non_blocking=True)
            image_iter = image_iter.cuda(non_blocking=True)
            box_iter = box_iter.cuda(non_blocking=True)
            gt_box_iter = gt_box_iter.cuda(non_blocking=True)
            hier_tokens = hier_tokens.cuda(non_blocking=True)
            hier_mask_t = hier_mask.cuda(non_blocking=True)

            if orig_use_hier:
                box, mask_pred = net(image_iter, ref_iter, box_gt=box_iter,
                                     mask_gt=mask_iter.cuda(), info_iter=info_iter,
                                     y_hier=hier_tokens, y_hier_mask=hier_mask_t)
            else:
                zero_hier = torch.zeros_like(hier_tokens)
                zero_mask = torch.zeros_like(hier_mask_t)
                box, mask_pred = net(image_iter, ref_iter, box_gt=box_iter,
                                     mask_gt=mask_iter.cuda(), info_iter=info_iter,
                                     y_hier=zero_hier, y_hier_mask=zero_mask)

            gt_box_np = gt_box_iter.squeeze(1).cpu().numpy().copy()
            gt_box_np[:, 2] = gt_box_np[:, 0] + gt_box_np[:, 2]
            gt_box_np[:, 3] = gt_box_np[:, 1] + gt_box_np[:, 3]
            info_np = info_iter.cpu().numpy()
            box_np = box.squeeze(1).cpu().numpy()
            mask_np = mask_pred.cpu().numpy().astype(np.uint8)

            for i in range(len(gt_box_np)):
                box_np[i] = yolobox2label(box_np[i], info_np[i])

            box_ious = batch_box_iou(
                torch.from_numpy(gt_box_np), torch.from_numpy(box_np)
            ).cpu().numpy()

            for i in range(len(ref_txt_batch)):
                txt = ref_txt_batch[i]
                ann = dataset.refs_anno[batch_idx * __C.BATCH_SIZE + i]
                n_distinct, levels, lmask = count_distinct_levels(extractor, txt)

                mask_gt = np.load(os.path.join(
                    __C.MASK_PATH[__C.DATASET], '%d.npy' % mask_id[i]))
                mp = mask_processing(mask_np[i], info_np[i])
                seg_iou, _ = mask_iou(mask_gt, mp)

                all_results.append({
                    'box_iou': float(box_ious[i]),
                    'seg_iou': float(seg_iou),
                    'n_distinct': n_distinct,
                    'ref_txt': txt,
                })

            if batch_idx % 50 == 0:
                print(f"  Batch {batch_idx}/{len(data_loader)}")

    groups = {}
    for r in all_results:
        nd = r['n_distinct']
        if nd not in groups:
            groups[nd] = {'box_correct': 0, 'seg_iou_sum': 0.0, 'count': 0}
        groups[nd]['count'] += 1
        groups[nd]['box_correct'] += int(r['box_iou'] > 0.5)
        groups[nd]['seg_iou_sum'] += r['seg_iou']

    print("\n" + "=" * 70)
    print(f"Stratified Results  |  Config: {args.config}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Split: {args.split}  |  Total samples: {len(all_results)}")
    print("=" * 70)
    print(f"{'Distinct Levels':>16} | {'Count':>6} | {'Pct':>6} | {'Acc@0.5':>8} | {'mIoU':>8}")
    print("-" * 70)

    total_correct = 0
    total_iou = 0.0
    for nd in sorted(groups.keys()):
        g = groups[nd]
        acc = g['box_correct'] / g['count'] * 100
        miou = g['seg_iou_sum'] / g['count'] * 100
        pct = g['count'] / len(all_results) * 100
        total_correct += g['box_correct']
        total_iou += g['seg_iou_sum']
        print(f"{nd:>16} | {g['count']:>6} | {pct:>5.1f}% | {acc:>7.2f}% | {miou:>7.2f}%")

    overall_acc = total_correct / len(all_results) * 100
    overall_miou = total_iou / len(all_results) * 100
    print("-" * 70)
    print(f"{'Overall':>16} | {len(all_results):>6} |       | {overall_acc:>7.2f}% | {overall_miou:>7.2f}%")
    print("=" * 70)

    if args.output:
        import json as _json
        out = {'config': args.config, 'checkpoint': args.checkpoint,
               'split': args.split, 'groups': {}, 'overall_acc': overall_acc,
               'overall_miou': overall_miou}
        for nd in sorted(groups.keys()):
            g = groups[nd]
            out['groups'][str(nd)] = {
                'count': g['count'],
                'acc': g['box_correct'] / g['count'] * 100,
                'miou': g['seg_iou_sum'] / g['count'] * 100,
            }
        with open(args.output, 'w') as f:
            _json.dump(out, f, indent=2)
        print(f"\nSaved to {args.output}")


if __name__ == '__main__':
    main()
