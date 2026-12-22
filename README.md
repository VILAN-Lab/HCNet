# <img src="assets/logo.png" alt="HCNet logo" width="72" align="absmiddle"> HCNet (ACM Multimedia 2026)

Hyperbolic Hierarchical Clause Network for weakly supervised multi-task visual grounding.

## Project structure

| Path | Contents |
| --- | --- |
| `config/` | Training and evaluation settings for the three datasets |
| `models/` | Visual and language encoders, hyperbolic layers, and HCNet |
| `data/` and `datasets/` | Annotation processing and data loading |
| `EfficientSAM/` | EfficientSAM model implementation |
| `utils/DCN/` | Deformable convolution extension |
| `train.py` and `eval_stratified.py` | Training and evaluation entry points |

## Installation

Use Linux with Python 3.10, CUDA 11.8, PyTorch 2.0.1, torchvision 0.15.2, and a compatible NVIDIA Apex build. Run the setup commands from the project root. [NVIDIA Apex](https://github.com/NVIDIA/apex)

```bash
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_vectors_web_lg-2.1.0/en_vectors_web_lg-2.1.0.tar.gz
(cd utils/DCN && bash make.sh)
git clone https://github.com/facebookresearch/dinov2.git Dino/facebookresearch_dinov2_main
git -C Dino/facebookresearch_dinov2_main checkout b8931f7bf91576930313be2c6d6af376033b35f0
```

- Place `efficient_sam_vits.pt` in `EfficientSAM/weights/`. [EfficientSAM checkpoints](https://github.com/yformer/EfficientSAM/tree/main/weights)
- Set `TRAIN.PRETRAIN_WEIGHT` to the YOLOv3 checkpoint path. [YOLOv3 checkpoint](https://drive.google.com/file/d/1nxVTx8Zv52VSO-ccHVFe2ggG0HbGnw9g/view?usp=sharing)

## Data preparation

Prepare RefCOCO, RefCOCO+, and RefCOCOg annotations, COCO 2014 images, and segmentation masks. Set `DATA.ANN_PATH`, `DATA.IMAGE_PATH`, and `DATA.MASK_PATH` in the corresponding configuration. [SimREC data preparation](https://github.com/luogen1996/SimREC/blob/main/DATA_PRE_README.md)

## Configurations

Use one checkpoint per dataset for both box and mask evaluation.

| Dataset | Configuration |
| --- | --- |
| RefCOCO | `config/refcoco.yaml` |
| RefCOCO+ | `config/refcoco+.yaml` |
| RefCOCOg | `config/refcocog.yaml` |

## Training

Set `TRAIN.GPU` for your machine and pass the dataset configuration to `train.py`.

```bash
python train.py --config config/refcoco.yaml
```

## Evaluation

Use the same checkpoint for `val`, `testA`, and `testB` on RefCOCO and RefCOCO+. Use `val` for RefCOCOg. The JSON output contains `overall_acc` and `overall_miou`.

```bash
python eval_stratified.py --config config/refcoco.yaml \
  --checkpoint /path/to/seg_best.pth --gpu 0 --split val --output refcoco_val.json
```

## Main Results

Each cell reports localization accuracy at IoU 0.5 and mask mIoU (%), in that order. The RefCOCOg validation split is val-g.

| Dataset | val | testA | testB | Checkpoint |
| --- | ---: | ---: | ---: | --- |
| RefCOCO | 73.03&nbsp;/&nbsp;62.35 | 74.77&nbsp;/&nbsp;63.82 | 69.54&nbsp;/&nbsp;59.66 | [Download](https://huggingface.co/Aadax/HCNet-ACMMM2026-checkpoints/resolve/main/hcnet-refcoco-2301-seg-best.pth?download=true) |
| RefCOCO+ | 55.64&nbsp;/&nbsp;47.33 | 62.05&nbsp;/&nbsp;53.69 | 45.84&nbsp;/&nbsp;39.15 | [Download](https://huggingface.co/Aadax/HCNet-ACMMM2026-checkpoints/resolve/main/hcnet-refcoco-plus-36423-det-best.pth?download=true) |
| RefCOCOg | 57.82&nbsp;/&nbsp;50.95 | — | — | [Download](https://huggingface.co/Aadax/HCNet-ACMMM2026-checkpoints/resolve/main/hcnet-refcocog-8670-seg-best.pth?download=true) |

## Acknowledgments

The implementation builds on WeakMCN, SimREC, EfficientSAM, DINOv2, and Geoopt. [WeakMCN](https://github.com/MRUIL/WeakMCN), [SimREC](https://github.com/luogen1996/SimREC), [EfficientSAM](https://github.com/yformer/EfficientSAM), [DINOv2](https://github.com/facebookresearch/dinov2), [Geoopt](https://github.com/geoopt/geoopt)
