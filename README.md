# Real-valued network for imaging through multimode fiber

This project provides a PyTorch implementation of the real-valued ANN described in:
"Real-valued network for imaging through multimode fiber" (CLEO 2020).

The code includes:
- Real-valued ANN architecture (3 conv + FC + sigmoid)
- Training and evaluation scripts
- Simulation of speckle patterns using the paper's random transmission matrix equation
- Conversion script for the provided H5 dataset (Data_1m.h5)
- CSV logs and training curves

## 1. Environment
Create a Python 3.9+ environment and install dependencies:

```bash
pip install -r requirements.txt
```

## 2. Data layout
The training pipeline expects paired speckle/target images:

```
D:\Real-valued network for imaging through multimode fiber\code\data\real\
  train\
    speckle\   # input speckle images
    target\    # ground-truth images
  test\
    speckle\
    target\
```

All images should be grayscale or RGB (they will be converted to grayscale).

## 3. Convert Data_1m.h5 to images
If you have the dataset under:
```
D:\Real-valued network for imaging through multimode fiber\code\data_751\Data_751\Data_1m.h5
```
run:

```bash
python src\prepare_data_751.py \
  --h5-path "data_751/Data_751/Data_1m.h5" \
  --out-root data/real \
  --train-limit 30000 \
  --test-total-limit 500 \
  --skip-existing
```

Optional limits (useful for quick tests):
```bash
python src\prepare_data_751.py --h5-path "data_751/Data_751/Data_1m.h5" --out-root data/real --train-limit 2000 --test-total-limit 100 --skip-existing
```

## 4. Configure hyperparameters
All training and evaluation settings are in:
```
D:\Real-valued network for imaging through multimode fiber\code\config.yaml
```

Edit `config.yaml` to change sizes, learning rate, epochs, batch size, device, etc.

## 5. Train (paper protocol)
For Data_1m.h5, the speckle input is 120x120 and the target image is 92x92. The paper uses MSE loss, Adam optimizer, and batch size 16. With the provided `config.yaml`, run:

```bash
python src\train.py --config config.yaml
```

Checkpoints and logs go to:
```
D:\Real-valued network for imaging through multimode fiber\code\runs\
```

Training logs:
- `runs\train_log.csv`
- `runs\curves.png`

## 6. Evaluate

```bash
python src\eval.py --config config.yaml
```

## 7. Export visual samples

```bash
python src\export_samples.py --config config.yaml --num-samples 16
```

Output:
- `runs\samples\*_speckle.png`
- `runs\samples\*_target.png`
- `runs\samples\*_pred.png`
- `runs\samples\*_error.png`
- `runs\samples\*_grid.png` (with labels: Speckle, Target, Prediction, Error)

To disable the combined grid image, add `--no-grid`.

## 8. PyCharm run configs
If you open the project in PyCharm, two run configurations are available:
- `Train (config)`
- `Eval (config)`

## 9. Speckle simulation (paper equation)
Prepare natural images in:
```
D:\Real-valued network for imaging through multimode fiber\code\data\sim\images\
```

Generate simulated speckles and paired targets:

```bash
python src\simulate_speckle.py --image-root data/sim/images --out-root data/sim --size 64 --train-ratio 0.95
```

Then train with:

```bash
python src\train.py --config config.yaml
```

## 10. Notes
- The real dataset uses 120x120 speckles and 92x92 targets; the model supports different input/output sizes.
- The original paper uses 64x64 images for the random transmission simulation. This can be memory-heavy; start with fewer images or smaller size (e.g., 32) if needed.
- For exact reproduction, use the dataset and protocol described in the paper.
