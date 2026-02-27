# Advancing Efficient Vision Foundation Models for Analysis of Multispectral Imagery

An efficient self-supervised learning vision foundation model for multispectral imagery analysis is implemented in this repository.

## Requirements
```shell
conda env create -f env.yml
```
Activate the conda environment as follows:
```shell
conda activate sat_env
```

## 1. Dataset
The pretraining dataset comprises over 880,000 multispectral images derived from Sentinel-2 data with a spatial resolution of 10m and 20m bands (resampled to 10m spatial resolution) [fMoW-Sentinel](https://purl.stanford.edu/vg497cb6002). For downstream evaluation, three representative remote sensing benchmarks are utilized: [EuroSAT](https://github.com/phelber/EuroSAT), [BigEarthNet](https://bigearth.net/), and [SegMunich](https://huggingface.co/datasets/Moonboy12138/SegMunich/blob/main/TUM_128.zip). 
(Note: The datasets fMoW, Sentinel-2, EuroSAT, and BigEarthNet are stored directly under the main dataset directory, while the SegMunich dataset is placed within seg_task/TUM_128.)

## 2. Pretraining
For pretraining, this is the default command:
```shell
torchrun --nproc_per_node=1 main_pretrain.py \
--batch_size 8 --accum_iter 4 --blr 0.0001 \
--epochs 50 --warmup_epochs 20 --num_workers 16 \
--model emae_vit_large_patch16 \
--input_size 96 --patch_size 8 \
--mask_ratio 0.75 \
--model_type EVFM \
--dataset_type sentinel --dropped_bands 0 9 10 \
--grouped_bands 0 1 2 6 --grouped_bands 3 4 5 7 --grouped_bands 8 9 \
--train_path ./dataset/fmow-sentinel/train_updated.csv \
--output_dir ./experiments/EVFM_multispectral \
--log_dir ./experiments/EVFM_multispectral \
--fusion_weight \
--use_ori_img \
--norm_pix_loss
```

## 3. Analysis feature learning characteristics during the pretraining
### 3.1 Attention distance
For attention distance analysis, this is the default command:
```shell
python -m torch.distributed.launch --nproc_per_node=2 --use-env main_eva_distance.py \
--batch_size 30 --accum_iter 16 --blr 0.0002 \
--epochs 1 --num_workers 2 \
--input_size 96 --patch_size 8  \
--weight_decay 0.05 --drop_path 0.2 --reprob 0.25 --mixup 0.8 --cutmix 1.0 \
--model_type group_c  \
--dataset_type sentinel --dropped_bands 0 9 10 \
--train_path ./dataset/fmow-sentinel/train_updated.csv \
--test_path ./dataset/fmow-sentinel/val_updated.csv \
--output_dir ./experiments/finetune \
--log_dir ./experiments/finetune \
--finetune path/to/pretrained_checkpoint.pth \
```
### 3.2 Fourier analysis
For Fourier analysis, this is the default command:
```shell
python -m torch.distributed.launch --nproc_per_node=2 --use-env main_eva_freq.py \
--batch_size 30 --accum_iter 16 --blr 0.0002 \
--epochs 1 --num_workers 2 \
--input_size 96 --patch_size 8  \
--weight_decay 0.05 --drop_path 0.2 --reprob 0.25 --mixup 0.8 --cutmix 1.0 \
--model_type group_c  \
--dataset_type sentinel --dropped_bands 0 9 10 \
--train_path ./dataset/fmow-sentinel/train_updated.csv \
--test_path ./dataset/fmow-sentinel/val_updated.csv \
--output_dir ./experiments/finetune \
--log_dir ./experiments/finetune \
--finetune path/to/pretrained_checkpoint.pth \
```

## 4. Efficient finetuning on downstream tasks
### 4.1 Efficient finetuning on Eurosat dataset
To finetune, the basic command is:
```shell
python -m torch.distributed.launch --nproc_per_node=2 --use-env main_finetune_lora.py \
--batch_size 24 --accum_iter 16 --blr 0.0001 \
--epochs 1 --num_workers 2 \
--input_size 96 --patch_size 8  \
--weight_decay 0.05 --drop_path 0.2 --reprob 0.25 --mixup 0.8 --cutmix 1.0 \
--model_type group_c  \
--dataset_type euro_sat --dropped_bands 0 9 10 \
--train_path ./dataset/eurosat/eurosat_train_dataset.csv \
--test_path ./dataset/eurosat/eurosat_val_dataset.csv \
--output_dir ./experiments/eurosatcrossselfmae_fm_input/finetune_lora_lastlayer \
--log_dir ./experiments/eurosatcrossselfmae_fm_input/finetune_lora_lastlayer \
--finetune path/to/pretrained_checkpoint.pth \
--nb_classes 10 \
--epochs 150
```

To finetune from scratch, simply omit the `--finetune` argument.
To resume a finetuning job, you can replace `--finetune path/to/pretrained_checkpoint.pth` 
with `--resume path/to/finetune_checkpoint.pth` in the command above.

### 4.2 Efficient finetuning on BigEarthNet dataset
To finetune, the basic command is:
```shell
python -m torch.distributed.launch --nproc_per_node=2 --use-env main_finetune_bigearthnet_lora.py \
--batch_size 6 --accum_iter 16 --blr 0.0002 \
--epochs 1 --num_workers 2 \
--input_size 128 --patch_size 8  \
--weight_decay 0.05 --drop_path 0.2 --reprob 0.25 --mixup 0.8 --cutmix 1.0 \
--model_type group_c  \
--dataset_type bigearthnet_finetune --dropped_bands 0 9 \
--train_path dataset/bigearthnet_csv/bigearthnet_train_filtered.txt \
--test_path dataset/bigearthnet_csv/bigearthnet_val_filtered.txt \
--output_dir ./experiments/bigearthnet/finetune_lora \
--log_dir ./experiments/bigearthnet/finetune_lora \
--finetune path/to/pretrained_checkpoint.pth \
--nb_classes 19 \
--epochs 150
```

### 4.3 Efficient finetuning on TumSeg dataset
To finetune, the basic command is:
```shell
torchrun --nproc_per_node=2 --master_port=25643 -m seg_task.train_multi_GPU_multimae_lora --pretrain_path "path/to/pretrained_checkpoint.pth"
```

## Acknowledgements
Our implementation is mainly based on the following codebases and paper. We gratefully thank the authors for their excellent work.

1: https://github.com/facebookresearch/mae

2: https://github.com/sustainlab-group/SatMAE

3: https://github.com/xxxnell/how-do-vits-work

4: https://github.com/danfenghong/IEEE_TPAMI_SpectralGPT


