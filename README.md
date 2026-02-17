# YOLOv8 Detection and Segmentation Pipeline

Bu repo, YOLOv8 tabanli `object detection` ve `instance segmentation` is akisini uctan uca yonetmek icin hazirlanmistir.

Ana amaclar:
- Farkli veri kaynaklari ile egitim yapabilmek
- Optuna ile HPO (hyperparameter optimization)
- Modeli ONNX/TensorRT formatlarina export etmek
- mAP, latency ve FPS metriklerini olcmek
- REST API, CLI, stream ve web UI ile modeli test etmek

Not:
- Proje datasetten bagimsizdir.
- Veri, agirlik ve cikti dosyalari `.gitignore` ile dislanir.

## Ozellikler

- YOLOv8 detection ve segmentation egitimi
- Veri kalite kontrolu
- HPO ve en iyi denemeleri yeniden egitme
- Degerlendirme ve hata analizi
- ONNX / TensorRT export
- Latency benchmark (p50/p95/p99 + FPS)
- Sunum katmani:
`CLI`, `FastAPI`, `kamera/video stream`, `Gradio Web UI`

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset Gereksinimi

Proje, YOLO formatinda bir `data.yaml` bekler.

Ornek minimal `data.yaml`:

```yaml
path: /absolute/or/relative/dataset/root
train: images/train
val: images/val
test: images/test
nc: 2
names: ["class0", "class1"]
```

Klasik klasor yapisi:
- `images/train`, `images/val`, `images/test`
- `labels/train`, `labels/val`, `labels/test`

## Hizli Baslangic

### 1. Dataset import veya indirme

Lokal dataset:

```bash
python scripts/run_pipeline.py --phase download --local-dir C:\path\to\dataset --tag v1
```

Roboflow (opsiyonel):

```bash
python scripts/run_pipeline.py --phase download --api-key YOUR_API_KEY --workspace YOUR_WS --project YOUR_PROJECT --version 1 --tag v1
```

### 2. Veri kalite kontrolu

```bash
python scripts/run_pipeline.py --phase data_quality --data datasets/v1/data.yaml
```

### 3. Egitim

```bash
python scripts/run_training.py --config configs/train_central.yaml
```

Opsiyonel override:

```bash
python scripts/run_training.py --config configs/train_central.yaml --epochs 100 --imgsz 640 --batch 16 --device 0
```

### 4. HPO

```bash
python scripts/run_hpo.py run --config configs/hpo_config.yaml --task detect --output outputs/hpo
```

En iyi HPO denemelerini yeniden egitme:

```bash
python scripts/run_hpo.py retrain --hpo-dir outputs/hpo --epochs 150 --top-k 3
```

### 5. Degerlendirme

```bash
python scripts/run_eval.py --model outputs/your_run/weights/best.pt --data datasets/v1/data.yaml --split test
```

### 6. Export

ONNX:

```bash
python scripts/run_export.py --model outputs/your_run/weights/best.pt --format onnx --output exports
```

TensorRT FP16:

```bash
python scripts/run_export.py --model outputs/your_run/weights/best.pt --format tensorrt --precision fp16 --output exports
```

TensorRT INT8:

```bash
python scripts/run_export.py --model outputs/your_run/weights/best.pt --format tensorrt --precision int8 --data datasets/v1/data.yaml --calib-samples 300
```

### 7. Benchmark

```bash
python scripts/run_benchmark.py --model exports/best.onnx --imgsz 640 --n-frames 500 --warmup 50
```

### 8. Serve ve Test

REST API:

```bash
python -m src.serve.api --model outputs/your_run/weights/best.pt --host 0.0.0.0 --port 8000
```

CLI inference:

```bash
python -m src.serve.cli --model outputs/your_run/weights/best.pt --source path\to\image_or_video
```

Kamera/video stream:

```bash
python -m src.serve.stream --model outputs/your_run/weights/best.pt --source 0
```

Web UI (foto/video yukle + webcam):

```bash
python scripts/run_ui.py --model outputs/your_run/weights/best.pt --port 7860
```

## Full Pipeline (Tek Komut)

```bash
python scripts/run_pipeline.py --phase full --config configs/train_central.yaml --data datasets/v1/data.yaml --min-map 0.30 --min-fps 15
```

Mevcut modeli zorla yeniden egitmek icin:

```bash
python scripts/run_pipeline.py --phase full --config configs/train_central.yaml --data datasets/v1/data.yaml --retrain
```

## Proje Yapisi

```text
configs/      Egitim ve HPO ayarlari
scripts/      Pipeline ve entrypoint scriptleri
src/data/     Veri indirme, import, kalite
src/train/    Egitim ve deney yonetimi
src/hpo/      Optuna optimizasyonu
src/eval/     Degerlendirme, benchmark, hata analizi
src/export/   ONNX/TensorRT export ve quantization
src/serve/    API, CLI, stream, web UI
docker/       Docker dosyalari
```

## GitHub Icin Notlar

- `.gitignore` dataset, model agirliklari, export dosyalari ve deney ciktilarini dislar.
- Repoda veri ve buyuk binary dosya tutma.
- Kod, config ve dokumantasyon odakli temiz bir kaynak repo tut.

## Lisans

Istersen `LICENSE` dosyasi ekleyerek lisansini belirt.
