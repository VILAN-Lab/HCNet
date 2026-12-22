# coding=utf-8
import re

COCO_CATEGORIES = {
    1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 5: 'airplane',
    6: 'bus', 7: 'train', 8: 'truck', 9: 'boat', 10: 'traffic light',
    11: 'fire hydrant', 13: 'stop sign', 14: 'parking meter', 15: 'bench',
    16: 'bird', 17: 'cat', 18: 'dog', 19: 'horse', 20: 'sheep',
    21: 'cow', 22: 'elephant', 23: 'bear', 24: 'zebra', 25: 'giraffe',
    27: 'backpack', 28: 'umbrella', 31: 'handbag', 32: 'tie', 33: 'suitcase',
    34: 'frisbee', 35: 'skis', 36: 'snowboard', 37: 'sports ball', 38: 'kite',
    39: 'baseball bat', 40: 'baseball glove', 41: 'skateboard', 42: 'surfboard',
    43: 'tennis racket', 44: 'bottle', 46: 'wine glass', 47: 'cup',
    48: 'fork', 49: 'knife', 50: 'spoon', 51: 'bowl', 52: 'banana',
    53: 'apple', 54: 'sandwich', 55: 'orange', 56: 'broccoli', 57: 'carrot',
    58: 'hot dog', 59: 'pizza', 60: 'donut', 61: 'cake', 62: 'chair',
    63: 'couch', 64: 'potted plant', 65: 'bed', 67: 'dining table',
    70: 'toilet', 72: 'tv', 73: 'laptop', 74: 'mouse', 75: 'remote',
    76: 'keyboard', 77: 'cell phone', 78: 'microwave', 79: 'oven',
    80: 'toaster', 81: 'sink', 82: 'refrigerator', 84: 'book', 85: 'clock',
    86: 'vase', 87: 'scissors', 88: 'teddy bear', 89: 'hair drier',
    90: 'toothbrush',
}

_COCO_IDS_SORTED = sorted(COCO_CATEGORIES.keys())
REFCOCO_ID_TO_COCO_ID = {i: _COCO_IDS_SORTED[i] for i in range(len(_COCO_IDS_SORTED))}

_PREP_WORDS = frozenset(
    'on in at near by with to from that which who above below behind '
    'between beside under over next across along around through toward'.split()
)


class TextHierarchyExtractor:
    def __init__(self, parser='auto', v2=False, v3=False):




        self.v3 = v3
        self.v2 = v2 or v3
        self.nlp = None
        if parser in ('auto', 'spacy'):
            try:
                import spacy
                self.nlp = spacy.load('en_core_web_sm')
            except (ImportError, OSError):
                try:
                    import spacy
                    self.nlp = spacy.load('en_vectors_web_lg')
                except (ImportError, OSError):
                    pass

    @staticmethod
    def _clean(text):
        return re.sub(r"([.,'!?\"()*#:;])", '', text.lower()
                       ).replace('-', ' ').replace('/', ' ').strip()

    def extract(self, ref_text):



        ref_clean = self._clean(ref_text)
        l3 = ref_clean
        if self.nlp is not None:
            l0, l1, l2 = self._extract_spacy(ref_clean)
        else:
            l0, l1, l2 = self._extract_rule(ref_clean)
        levels = [l0, l1, l2, l3]
        mask = [1 if l.strip() else 0 for l in levels]
        if not mask[0]:
            words = ref_clean.split()
            levels[0] = words[0] if words else ''
            mask[0] = 1 if levels[0] else 0
        return levels, mask

    _DET_WORDS = ('the', 'a', 'an', 'this', 'that', 'these', 'those')

    @classmethod
    def _strip_det(cls, text):
        ws = text.split()
        while ws and ws[0] in cls._DET_WORDS:
            ws = ws[1:]
        return ' '.join(ws)

    @staticmethod
    def _lemma_or_text(tok):
        lemma = tok.lemma_
        return lemma if (lemma and lemma.isalpha() and lemma != '-PRON-') else tok.text


    _PLURALIA_KEEP = frozenset((
        'glasses', 'sunglasses', 'pants', 'shorts', 'jeans', 'trousers',
        'scissors', 'clothes', 'goggles', 'binoculars', 'headphones',
        'sneakers', 'tights', 'overalls', 'pajamas', 'stripes'))
    _PLURAL_IRREGULAR = {'women': 'woman', 'men': 'man', 'children': 'child'}

    _POSITIONAL = frozenset((
        'back', 'front', 'left', 'right', 'top', 'bottom', 'middle', 'center',
        'side', 'corner', 'rear', 'row', 'closest', 'farthest', 'nearest'))

    @classmethod
    def _lemma_guarded(cls, tok):
        word = tok.text
        if word in cls._PLURALIA_KEEP:
            return word
        if word in cls._PLURAL_IRREGULAR:
            return cls._PLURAL_IRREGULAR[word]
        lemma = tok.lemma_
        if not lemma or not lemma.isalpha() or lemma == '-PRON-':
            return word


        if word in (lemma + 's', lemma + 'es') or \
           (word.endswith('ies') and lemma == word[:-3] + 'y'):
            return lemma
        return word

    def _extract_spacy(self, text):
        doc = self.nlp(text)
        chunks = list(doc.noun_chunks)
        if not chunks:
            if self.v3:



                l0 = None
                tok = next((t for t in doc if t.pos_ in ('NOUN', 'PROPN')
                            and t.text not in self._POSITIONAL), None)
                if tok is not None:
                    l0 = self._lemma_guarded(tok)
                else:
                    skip = self._POSITIONAL | set(self._DET_WORDS) | _PREP_WORDS
                    l0 = next((w for w in reversed(text.split())
                               if w.isalpha() and w not in skip), None)
                if l0 is None:
                    tok = next((t for t in doc if t.pos_ == 'ADJ'), None)
                    l0 = self._lemma_guarded(tok) if tok is not None else None
                if l0:
                    _, l1, l2 = self._extract_rule(text)
                    return l0, self._strip_det(l1), self._strip_det(l2)
            elif self.v2:


                tok = next((t for t in doc if t.pos_ in ('NOUN', 'PROPN')), None) \
                    or next((t for t in doc if t.pos_ == 'ADJ'), None)
                if tok is not None:
                    _, l1, l2 = self._extract_rule(text)
                    return (self._lemma_or_text(tok),
                            self._strip_det(l1), self._strip_det(l2))
            return self._extract_rule(text)
        main = chunks[0]
        if self.v3:
            l0 = self._lemma_guarded(main.root)
            l1 = self._strip_det(main.text) or l0
        elif self.v2:
            l0 = self._lemma_or_text(main.root)
            l1 = self._strip_det(main.text) or l0
        else:
            l0 = main.root.text
            l1 = main.text
        l2 = l1
        end_idx = main.end
        if end_idx < len(doc):
            for tok in doc[end_idx:]:
                if tok.dep_ in ('prep', 'relcl', 'acl', 'amod', 'advmod') or \
                   tok.pos_ in ('ADP', 'SCONJ'):
                    sub_end = max(t.i for t in tok.subtree) + 1
                    l2 = doc[:sub_end].text
                    break
        if l2 == l1:
            words = text.split()
            mid = min(len(words), max(len(l1.split()) + 2, len(words) * 2 // 3))
            l2 = ' '.join(words[:mid])
        if self.v2:
            l2 = self._strip_det(l2) or l1
        return l0, l1, l2

    @staticmethod
    def _extract_rule(text):
        words = text.split()
        n = len(words)

        _DETS = ('the', 'a', 'an', 'this', 'that', 'these', 'those')
        l0 = next((w for w in words if w not in _DETS), words[0] if words else '')
        if n <= 2:
            return l0, text, text
        l1_end = min(5, n)
        for i, w in enumerate(words[:min(6, n)]):
            if w in _PREP_WORDS:
                l1_end = max(i, 1)
                break
        l1 = ' '.join(words[:l1_end])
        l2_end = l1_end
        found = False
        for i in range(l1_end, n):
            if words[i] in _PREP_WORDS:
                if found:
                    l2_end = i
                    break
                found = True
        if l2_end == l1_end:
            l2_end = min(n, l1_end + max(2, (n - l1_end) // 2))
        l2 = ' '.join(words[:l2_end])
        return l0, l1, l2

    @staticmethod
    def get_cat_name(cat_id_info):
        if isinstance(cat_id_info, str):
            return cat_id_info
        if isinstance(cat_id_info, int):
            coco_id = REFCOCO_ID_TO_COCO_ID.get(cat_id_info, cat_id_info)
            return COCO_CATEGORIES.get(coco_id, 'object')
        return 'object'
