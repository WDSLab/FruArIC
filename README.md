# FruArIC

Official implementation of **Matching Model Capacity to Format Constraints: A Frugal Architecture for Identifying Container Codes in Port Automation**.

## Usage

Run these commands from the repository root in Bash.

```bash
python -m pip install -r requirements.txt
```

### Prepare the data

Place matching JPG and JSON files in `source_data/images/` and `source_data/json/` (e.g., `001.jpg` and `001.json`). Use a working copy because the cleaning step deletes files in place. Choose fresh output directories.

```bash
mkdir -p datasets
python -m DataProcessing.DataProcessing_Src --src_img source_data/images --src_json source_data/json
python -m DataProcessing.DataProcessing_RegionDet --src_img source_data/images --src_json source_data/json --dir_data "$PWD/datasets/region_detection"
python -m DataProcessing.DataProcessing_CharRec --src_img source_data/images --src_json source_data/json --work_dir datasets/character_recognition
```

### Train TailoredDet

```bash
python -m RegionDet.train --model_cfg RegionDet/cfg/TailoredDet.yaml --data datasets/region_detection/data.yaml --name TailoredDet
```

### Train PureConvSTR

Run the four stages in order. Each distillation stage loads the preceding stage’s best checkpoint.

```bash
data=datasets/character_recognition/lmdb
python -m CharRec.train --train_data "$data/train" --valid_data "$data/validation" \
  --FeatureExtraction DeformableGRCNN_l --output_channel 1280

python -m CharRec.train --train_data "$data/train" --valid_data "$data/validation" \
  --FeatureExtraction DeformableCNN_l --output_channel 1280 --distillation --copy_weights \
  --teacher_backbone DeformableGRCNN_l --teacher_output 1280 \
  --teacher_path saved_models/DeformableGRCNN_l/best_accuracy.pth

python -m CharRec.train --train_data "$data/train" --valid_data "$data/validation" \
  --FeatureExtraction DeformableCNN_s --output_channel 512 --distillation \
  --teacher_backbone DeformableCNN_l --teacher_output 1280 \
  --teacher_path saved_models/DeformableCNN_l_fromDeformableGRCNN_l/best_accuracy.pth

python -m CharRec.train --train_data "$data/train" --valid_data "$data/validation" \
  --FeatureExtraction CNN_s --output_channel 512 --distillation --copy_weights \
  --teacher_backbone DeformableCNN_s --teacher_output 512 \
  --teacher_path saved_models/DeformableCNN_s_fromDeformableCNN_l/best_accuracy.pth
```

### Evaluate the recognizer

```bash
python -m CharRec.test --eval_data datasets/character_recognition/lmdb/test \
  --FeatureExtraction CNN_s --output_channel 512 \
  --saved_model saved_models/CNN_s_fromDeformableCNN_s/best_accuracy.pth
```

### Evaluate the full pipeline

Use full images named after their ground-truth codes (e.g., `ABCU1234567.jpg`). To prepare them from a separate annotated dataset, run the following example with fresh output paths. The script recreates the processed directory.

```bash
python -m DataProcessing.DataProcessing_Experiments \
  --src_img benchmark_source/images --src_json benchmark_source/json \
  --exp_img benchmark_selected/images --exp_json benchmark_selected/json \
  --processed_dir datasets/benchmark/images --mode random --seed 1111
```

Set `--detector_path` to the checkpoint saved by TailoredDet training.

```bash
python -m main --image_folder datasets/benchmark/images \
  --detector_path runs/detect/TailoredDet/weights/best.pt \
  --recognizer_path saved_models/CNN_s_fromDeformableCNN_s/best_accuracy.pth
```
