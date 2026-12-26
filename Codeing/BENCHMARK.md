# Compare stock and enhanced YOLOv8

Run from the repository root in the training environment. The benchmark imports
the same feature neck as the Python export. Keep yolov8_head.py available when
loading a new enhanced checkpoint. Neither the published checkpoint nor the
recorded results are used as output paths.

## CPU smoke run

~~~sh
python Codeing/benchmark_yolov8.py --smoke --output Results/benchmark-smoke
~~~

This generates four training images and two validation images with exact
circle boxes. Each variant starts from yolov8n.yaml, trains for one epoch at
64 pixels with batch size 2, and validates the reloaded best checkpoint.
The output directory must be new, including for a repeat run.

One Windows CPU run with Python 3.11, PyTorch 2.8.0, Ultralytics 8.3.230,
Ryzen 7 7840H and eight Torch threads produced the following results.

| Variant | Parameters before fusion | Median forward (ms) | P | R | F1 | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock | 3,011,043 | 6.22 | 0 | 0 | 0 | 0 | 0 |
| Enhanced | 10,272,835 | 13.62 | 0 | 0 | 0 | 0 | 0 |

Zero scores are possible after two training batches. This checks that training,
checkpoint reload, validation and timing work. It cannot establish model quality.

## Full comparison

Complete the grouped split and label audit first. Set --labels to the actual
source of the validation annotations. The example assumes automatic labels
from the low-memory teacher. Use a local initialization checkpoint for an
offline run. Choose a batch size that fits both models on the same device.

~~~sh
python Codeing/benchmark_yolov8.py --data Dataset/yolo_green_apple/green_apple.yaml --labels "Automatic YOLOv8s teacher, confidence 0.15" --model yolov8s.pt --device 0 --size 640 --batch 2 --epochs 300 --seed 42 --warmup 10 --repeats 50 --output Results/paired-s42
~~~

Each pair uses one dataset YAML and validation split, initialization source,
training budget, seed, optimizer and evaluation configuration. Only the
enhanced trainer attaches the neck. Use fresh output directories for more
seeds. Teacher-derived labels measure agreement with that teacher.

The run writes settings.json, stock.json, enhanced.json and comparison.json.
The stock and enhanced directories hold training results, with separate
stock_val and enhanced_val directories for evaluation. Precision and recall
come from the validation box metrics for the single class. F1 is their
harmonic mean, or zero when both are zero.

Latency is the median wall time of 50 FP32 batch-one forward calls after
10 warm-ups by default. Input is a device-resident zero tensor at the selected
resolution. CUDA synchronizes before timing and after each call. Decoding
inside the model is included. File I/O, transfers, preprocessing and NMS are
excluded. Compare times only under matching hardware and software conditions.
