# coding=utf-8

import os
import cv2
import json, re, en_vectors_web_lg, random

import numpy as np

import torch
import torch.utils.data as Data
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.transforms import transforms

from utils.utils import label2yolobox
from utils.text_hierarchy import TextHierarchyExtractor, COCO_CATEGORIES





def _aug_bright_contrast(img):
    a = 1.0 + random.uniform(-0.2, 0.2)
    b = random.uniform(-20, 20)
    return np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)

def _aug_hsv(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + random.uniform(-8, 8)) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + random.uniform(-0.2, 0.2)), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * (1.0 + random.uniform(-0.15, 0.15)), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

def _aug_gauss_noise(img):
    noise = np.random.normal(0, random.uniform(4, 14), img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

_AUG_OPS = {'bc': _aug_bright_contrast, 'hsv': _aug_hsv, 'noise': _aug_gauss_noise}


class RefCOCODataSet(Data.Dataset):
    def __init__(self, __C, split):
        super(RefCOCODataSet, self).__init__()
        self.__C = __C
        self.split = split
        assert __C.DATASET in ['refcoco', 'refcoco+', 'refcocog', 'referit']
        stat_refs_list = json.load(open(__C.ANN_PATH[__C.DATASET], 'r'))
        total_refs_list = []
        self.ques_list = []
        splits = split.split('+')
        self.refs_anno = []
        for split_ in splits:
            self.refs_anno += stat_refs_list[split_]
        refs = []
        for split in stat_refs_list:
            for ann in stat_refs_list[split]:
                for ref in ann['refs']:
                    refs.append(ref)
        for split in total_refs_list:
            for ann in total_refs_list[split]:
                for ref in ann['refs']:
                    refs.append(ref)

        self.image_path = __C.IMAGE_PATH[__C.DATASET]
        self.mask_path = __C.MASK_PATH[__C.DATASET]
        self.input_shape = __C.INPUT_SHAPE

        self.data_size = len(self.refs_anno)

        self.use_hier = getattr(__C, 'USE_HIER', False)
        if self.use_hier:
            self.hier_extractor = TextHierarchyExtractor(
                parser=getattr(__C, 'HIER_PARSER', 'auto'),
                v2=bool(getattr(__C, 'PARSE_V2', False)),
                v3=bool(getattr(__C, 'PARSE_V3', False)))
        else:
            self.hier_extractor = None

        print(' ========== Dataset size:', self.data_size)
        self.token_to_ix, self.ix_to_token, self.pretrained_emb, max_token = self.tokenize(stat_refs_list,
                                                                                           __C.USE_GLOVE)
        self.token_size = self.token_to_ix.__len__()
        print(' ========== Question token vocab size:', self.token_size)

        self.max_token = __C.MAX_TOKEN
        if self.max_token == -1:
            self.max_token = max_token
        print('Max token length:', max_token, 'Trimmed to:', self.max_token)
        print('Finished!')
        print('')



        self.candidate_transforms = {}
        if bool(getattr(__C, 'USE_AUG', False)) and self.split == 'train':
            self.candidate_transforms = dict(_AUG_OPS)
            self.aug_prob = float(getattr(__C, 'AUG_PROB', 0.5))
        else:
            self.aug_prob = 0.0
        self.transforms = transforms.Compose([transforms.ToTensor(), transforms.Normalize(__C.MEAN, __C.STD)])

    def tokenize(self, stat_refs_list, use_glove):
        token_to_ix = {
            'PAD': 0,
            'UNK': 1,
            'CLS': 2,
        }

        spacy_tool = None
        pretrained_emb = []
        if use_glove:
            spacy_tool = en_vectors_web_lg.load()
            pretrained_emb.append(spacy_tool('PAD').vector)
            pretrained_emb.append(spacy_tool('UNK').vector)
            pretrained_emb.append(spacy_tool('CLS').vector)

        max_token = 0
        for split in stat_refs_list:
            for ann in stat_refs_list[split]:
                for ref in ann['refs']:
                    words = re.sub(
                        r"([.,'!?\"()*#:;])",
                        '',
                        ref.lower()
                    ).replace('-', ' ').replace('/', ' ').split()

                    if len(words) > max_token:
                        max_token = len(words)

                    for word in words:
                        if word not in token_to_ix:
                            token_to_ix[word] = len(token_to_ix)
                            if use_glove:
                                pretrained_emb.append(spacy_tool(word).vector)

        if getattr(self.__C, 'USE_HIER', False):
            for cat_name in COCO_CATEGORIES.values():
                for word in cat_name.lower().split():
                    if word not in token_to_ix:
                        token_to_ix[word] = len(token_to_ix)
                        if use_glove and spacy_tool is not None:
                            pretrained_emb.append(spacy_tool(word).vector)

        pretrained_emb = np.array(pretrained_emb)
        ix_to_token = {}
        for item in token_to_ix:
            ix_to_token[token_to_ix[item]] = item

        return token_to_ix, ix_to_token, pretrained_emb, max_token

    def proc_ref(self, ref, token_to_ix, max_token):
        ques_ix = np.zeros(max_token, np.int64)

        words = re.sub(
            r"([.,'!?\"()*#:;])",
            '',
            ref.lower()
        ).replace('-', ' ').replace('/', ' ').split()

        for ix, word in enumerate(words):
            if word in token_to_ix:
                ques_ix[ix] = token_to_ix[word]
            else:
                ques_ix[ix] = token_to_ix['UNK']

            if ix + 1 == max_token:
                break

        return ques_ix

    def load_refs(self, idx):
        refs = self.refs_anno[idx]['refs']
        ref_txt = refs[np.random.choice(len(refs))]
        ref = self.proc_ref(ref_txt, self.token_to_ix, self.max_token)
        return ref, ref_txt

    def preprocess_info(self, img, mask, box, iid, lr_flip=False):
        h, w, _ = img.shape
        imgsize = self.input_shape[0]
        new_ar = w / h
        if new_ar < 1:
            nh = imgsize
            nw = nh * new_ar
        else:
            nw = imgsize
            nh = nw / new_ar
        nw, nh = int(nw), int(nh)
        dx = (imgsize - nw) // 2
        dy = (imgsize - nh) // 2
        img = cv2.resize(img, (nw, nh))
        sized = np.ones((imgsize, imgsize, 3), dtype=np.uint8) * 127
        sized[dy:dy + nh, dx:dx + nw, :] = img
        info_img = (h, w, nh, nw, dx, dy, iid)

        mask = np.expand_dims(mask, -1).astype(np.float32)
        mask = cv2.resize(mask, (nw, nh))
        mask = np.expand_dims(mask, -1).astype(np.float32)
        sized_mask = np.zeros((imgsize, imgsize, 1), dtype=np.float32)
        sized_mask[dy:dy + nh, dx:dx + nw, :] = mask
        sized_mask = np.transpose(sized_mask, (2, 0, 1))
        sized_box = label2yolobox(box, info_img, self.input_shape[0], lrflip=lr_flip)
        return sized, sized_mask, sized_box, info_img

    def load_img_feats(self, idx):
        img_path = None
        if self.__C.DATASET in ['refcoco', 'refcoco+', 'refcocog']:
            img_path = os.path.join(self.image_path, 'COCO_train2014_%012d.jpg' % self.refs_anno[idx]['iid'])
        elif self.__C.DATASET == 'referit':
            img_path = os.path.join(self.image_path, '%d.jpg' % self.refs_anno[idx]['iid'])
        else:
            assert NotImplementedError
        image = cv2.imread(img_path)
        if self.__C.DATASET in ['refcoco', 'refcoco+', 'refcocog', 'referit']:
            mask = np.load(os.path.join(self.mask_path, '%d.npy' % self.refs_anno[idx]['mask_id']))
        else:
            mask = np.zeros([image.shape[0], image.shape[1], 1], dtype=np.float)

        box = np.array([self.refs_anno[idx]['bbox']])
        return image, mask, box, self.refs_anno[idx]['mask_id'], self.refs_anno[idx]['iid'], img_path

    def __getitem__(self, idx):
        ref_iter, ref_txt = self.load_refs(idx)
        image_iter, mask_iter, gt_box_iter, mask_id, iid, img_path = self.load_img_feats(idx)
        image_iter_ori = cv2.cvtColor(image_iter, cv2.COLOR_BGR2RGB)



        aug_img = image_iter_ori
        if len(self.candidate_transforms) > 0 and random.random() < self.aug_prob:
            ops = random.choices(list(self.candidate_transforms.keys()), k=1)[0]
            aug_img = self.candidate_transforms[ops](image_iter_ori)
        flip_box = False
        image_iter, mask_iter, box_iter, info_iter = self.preprocess_info(aug_img, mask_iter, gt_box_iter.copy(),
                                                                          iid,
                                                                          flip_box)
        image_iter = self.transforms(image_iter)

        if self.use_hier and self.hier_extractor is not None:

            levels, hier_mask = self.hier_extractor.extract(ref_txt)
            hier_tokens = np.zeros((4, self.max_token), dtype=np.int64)
            for i, lvl_text in enumerate(levels):
                if hier_mask[i]:
                    hier_tokens[i] = self.proc_ref(lvl_text, self.token_to_ix,
                                                   self.max_token)
        else:
            hier_tokens = np.zeros((4, self.max_token), dtype=np.int64)
            hier_mask = [0, 0, 0, 0]

        return \
            torch.from_numpy(ref_iter).long(), \
            image_iter, \
            torch.from_numpy(mask_iter).float(), \
            torch.from_numpy(box_iter).float(), \
            torch.from_numpy(gt_box_iter).float(), \
            mask_id, \
            np.array(info_iter), \
            ref_txt, \
            img_path, \
            torch.from_numpy(hier_tokens).long(), \
            torch.tensor(hier_mask, dtype=torch.float32)

    def __len__(self):
        return self.data_size

    def shuffle_list(self, list):
        random.shuffle(list)


def loader(__C, dataset: torch.utils.data.Dataset, rank: int, shuffle, drop_last=False):
    if __C.MULTIPROCESSING_DISTRIBUTED:
        sampler = DistributedSampler(dataset, shuffle=shuffle)
        data_loader = DataLoader(dataset,
                                 batch_size=__C.BATCH_SIZE // __C.WORLD_SIZE,
                                 sampler=sampler,
                                 num_workers=__C.NUM_WORKER,
                                 pin_memory=False,
                                 drop_last=drop_last)
    else:
        data_loader = DataLoader(dataset,
                                 batch_size=__C.BATCH_SIZE,
                                 shuffle=shuffle,
                                 num_workers=__C.NUM_WORKER,
                                 pin_memory=False,
                                 drop_last=drop_last)
    return data_loader
