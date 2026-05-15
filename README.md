# MSCF-SAM

MSCF-SAM 是基于 SAM ViT-B 的医学图像交互式分割工程。当前仓库实现了编码器适配、去模糊辅助分支、跨阶段特征融合和点/框提示迭代训练，支持 Synapse、BTCV、ACDC 与 Kvasir-SEG 四类数据集的训练、在线评估和独立测试。

训练入口是 `train.py`，测试入口是 `test.py`。训练时可开启在线评估，自动维护 `models/<run_name>/best_eval.pth`、`best_eval_report.json` 与 `resume_latest.pth`。

## 1. 环境

所有命令默认在仓库根目录执行。

```bash
conda create -n mscf-sam python=3.8 -y
conda activate mscf-sam
conda install pytorch==2.0.0 torchvision==0.15.1 pytorch-cuda=11.8 -c pytorch -c nvidia -y
pip install -r requirements.txt
```

下载 SAM ViT-B 预训练权重：

```bash
mkdir -p checkpoints
wget -c https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth -P checkpoints
```

## 2. 数据准备

训练和测试统一使用下面的目录格式：

```text
prepared_data/<dataset_name>/
  image2label_train.json
  label2image_test.json
  images/
  masks/
```

`image2label_train.json` 记录训练图像到掩码的映射，`label2image_test.json` 记录测试掩码到原图的映射。数据整理完成后，脚本会在输出目录写入 `dataset_summary.json`，用于核对类别 ID、训练样本数和测试样本数。

常用整理命令：

```bash
python scripts/prepare_ch4_data.py transunet_synapse \
  --input-dir downloads/transunet/Synapse \
  --output-dir prepared_data/synapse_mscf_sam

python scripts/prepare_ch4_data.py btcv_xsam \
  --input-dir /path/to/BTCV \
  --output-dir prepared_data/btcv_mscf_sam \
  --mask-dir-name masks_init \
  --organ-set btcv13 \
  --value-scale 16

python scripts/prepare_ch4_data.py acdc_xsam \
  --input-dir /path/to/ACDC \
  --output-dir prepared_data/acdc_mscf_sam

python scripts/prepare_ch4_data.py kvasir_xsam \
  --input-dir /path/to/kvasir-seg \
  --output-dir prepared_data/kvasir_mscf_sam
```

## 3. 训练

单卡通用模板：

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --data_path prepared_data/<dataset_name> \
  --run_name <run_name> \
  --sam_checkpoint checkpoints/sam_vit_b_01ec64.pth \
  --epochs 300 \
  --batch_size 4 \
  --mask_num 5 \
  --iter_point 5 \
  --error_point_num 3 \
  --initial_prompt random \
  --eval_interval 5 \
  --eval_start_epoch 100 \
  --eval_dataset_type <dataset_type> \
  --eval_metric dice \
  --eval_metric_mode max \
  --cleanup_non_best_epochs false
```

`<dataset_type>` 取值：

| 数据集 | `--eval_dataset_type` | 示例 `--data_path` | 示例 `--run_name` |
|---|---|---|---|
| Synapse | `synapse` | `prepared_data/synapse_mscf_sam` | `synapse_mscf_sam` |
| BTCV | `btcv` | `prepared_data/btcv_mscf_sam` | `btcv_mscf_sam` |
| ACDC | `acdc` | `prepared_data/acdc_mscf_sam` | `acdc_mscf_sam` |
| Kvasir-SEG | `kvasir` | `prepared_data/kvasir_mscf_sam` | `kvasir_mscf_sam` |

训练产物：

- `models/<run_name>/best_eval.pth`：在线评估选出的最优权重
- `models/<run_name>/best_eval_report.json`：最优权重对应的完整指标
- `models/<run_name>/resume_latest.pth`：带 optimizer / scheduler 状态的断点文件
- `models/<run_name>/latest.pth`：最新轻量权重
- `logs/<run_name>_*.log`：训练日志

断点续训：

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --resume models/<run_name>/resume_latest.pth \
  --data_path prepared_data/<dataset_name> \
  --run_name <run_name> \
  --epochs 300
```

双卡训练需要用 `torchrun`，并让 `--gpu_ids` 数量与 `--nproc_per_node` 一致：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 train.py \
  --gpu_ids 0,1 \
  --data_path prepared_data/<dataset_name> \
  --run_name <run_name> \
  --sam_checkpoint checkpoints/sam_vit_b_01ec64.pth \
  --epochs 300 \
  --batch_size 4 \
  --mask_num 5 \
  --iter_point 5 \
  --error_point_num 3 \
  --initial_prompt random \
  --eval_interval 5 \
  --eval_start_epoch 100 \
  --eval_dataset_type <dataset_type>
```

`--batch_size` 是每张 GPU 的 batch size；双卡时全局 batch size 等于 `batch_size * 2`。

## 4. BTCV multi-box 与小器官加权

BTCV 多器官切片中可能存在同类多连通块。仓库支持为每个掩码取面积 Top-K 连通块作为多 box prompt，并支持按类别加权采样。

阶段一：multi-box 训练。

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --data_path prepared_data/btcv_mscf_sam \
  --run_name btcv_mscf_sam \
  --sam_checkpoint checkpoints/sam_vit_b_01ec64.pth \
  --epochs 300 \
  --batch_size 4 \
  --mask_num 5 \
  --iter_point 5 \
  --error_point_num 3 \
  --initial_prompt random \
  --box_num 4 \
  --eval_interval 5 \
  --eval_start_epoch 200 \
  --eval_dataset_type btcv \
  --eval_metric dice \
  --eval_metric_mode max
```

阶段二：小器官加权续训。

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --resume models/btcv_mscf_sam/best_eval.pth \
  --data_path prepared_data/btcv_mscf_sam \
  --run_name btcv_mscf_sam_weighted \
  --epochs 350 \
  --batch_size 4 \
  --mask_num 5 \
  --lr 1e-5 \
  --lr_scheduler false \
  --iter_point 5 \
  --error_point_num 3 \
  --initial_prompt random \
  --box_num 4 \
  --class_weights "left_adrenal_gland=3.0,right_adrenal_gland=3.0,gallbladder=2.5,pancreas=1.8,esophagus=1.3" \
  --eval_interval 5 \
  --eval_start_epoch 300 \
  --eval_dataset_type btcv \
  --eval_metric dice \
  --eval_metric_mode max
```

BTCV multi-box 权重在测试和推理时也要保持 `--box_num 4`。

## 5. 测试

通用测试命令：

```bash
CUDA_VISIBLE_DEVICES=0 python test.py \
  --data_path prepared_data/<dataset_name> \
  --dataset_type <dataset_type> \
  --run_name <run_name> \
  --sam_checkpoint models/<run_name>/best_eval.pth \
  --prompt_type box \
  --iter_point 1
```

BTCV multi-box 测试：

```bash
CUDA_VISIBLE_DEVICES=0 python test.py \
  --data_path prepared_data/btcv_mscf_sam \
  --dataset_type btcv \
  --run_name btcv_mscf_sam \
  --sam_checkpoint models/btcv_mscf_sam/best_eval.pth \
  --prompt_type box \
  --iter_point 1 \
  --box_num 4
```

Synapse 点提示消融：

```bash
CUDA_VISIBLE_DEVICES=0 python test.py \
  --data_path prepared_data/synapse_mscf_sam \
  --dataset_type synapse \
  --run_name synapse_mscf_sam \
  --sam_checkpoint models/synapse_mscf_sam/best_eval.pth \
  --prompt_type point \
  --point_num 1 \
  --point_sampling_mode positive \
  --prompt_seed 42 \
  --iter_point 1
```

把 `--point_num` 改为 `3` 或 `5` 即可测试 3 点和 5 点提示。框提示使用 `--prompt_type box`。

## 6. 二次筛选最优 epoch

在线评估按 `--eval_interval` 间隔运行。若需要复评某个 epoch 区间，可使用：

```bash
python scripts/fine_search_best_epoch.py \
  --run_name <run_name> \
  --dataset_type <dataset_type> \
  --data_path prepared_data/<dataset_name> \
  --epoch_start <start_epoch> \
  --epoch_end <end_epoch> \
  --gpu_ids 0 1 \
  --box_num 1
```

结果写入 `logs/<run_name>_fine_search_<start_epoch>_<end_epoch>.json`。如果是 BTCV multi-box 权重，`--box_num` 要与训练保持一致。

## 7. 补充评估脚本

迁移测试：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_transfer.py \
  --gpu_id 0 \
  --run_name transfer_btcv_to_synapse \
  --source_name btcv_mscf_sam \
  --sam_checkpoint models/btcv_mscf_sam/best_eval.pth \
  --data_path prepared_data/synapse_mscf_sam \
  --dataset_type synapse \
  --prompt_type box \
  --iter_point 1 \
  --box_num 1 \
  --output logs/transfer_btcv_to_synapse.json
```

单卡效率基准：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_efficiency.py \
  --gpu_id 0 \
  --output logs/efficiency_benchmark_rtx3090.json
```

BTCV 每病例诊断：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/diag_btcv_per_case.py \
  --sam_checkpoint models/btcv_mscf_sam/best_eval.pth \
  --box_num 4 \
  --output logs/btcv_per_case.json
```