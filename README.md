# CCTV License Plate Blurring

**YOLOv7 기반 CCTV 차량 번호판 비식별화.** OpenCV로 영상을 프레임 단위로 읽고, 탐지 좌표를 원본 해상도로 환산한 뒤 해당 영역에 Gaussian blur 적용.

![CCTV License Plate Blurring 처리 흐름](docs/architecture.svg)

## 연구 개요

- **목적** — CCTV 영상 속 차량 번호판을 자동으로 찾아 비식별화 영상 생성.
- **필요성** — 영상에서 프레임마다 번호판을 수동으로 가리기 어려우며, 원본에는 차량을 식별할 수 있는 정보가 포함될 수 있음.
- **핵심** — YOLOv7 탐지 좌표를 원본 해상도로 환산해 해당 영역만 블러 처리. 학습·검증 데이터는 원본 영상 단위로 분리하고, 합성 데모로 블러 처리 흐름 확인.

### 활용 분야

**CCTV 영상의 공유·검수 전 비식별화**

교통 영상 연구나 관제 영상 검수에서, 외부에 공유할 영상의 번호판 영역을 일괄 블러 처리하는 단계에 활용.

원본 영상과 번호판 탐지 가중치를 입력해 블러 처리 영상을 생성. 공유 전 미탐지 번호판이 남아 있는지 검수.

**예시 시나리오** — 교통 연구팀이 외부 검수자에게 도로 영상을 공유하기 전에 원본 영상을 로컬에서 처리. 번호판을 흐리게 만든 사본에서 차선 변경이나 통행 흐름을 확인하고, 야간·원거리 구간의 미탐지를 검수한 뒤 공유.

**향후 활용** — 대량 영상 일괄 처리와 검수 작업 목록을 연계. 연속 프레임의 차량 추적이나 마스크 보간을 추가해 순간적인 탐지 누락을 줄이고, 얼굴 등 추가 식별 정보는 별도 탐지·처리 대상으로 확장.

### 기술 스택과 구현

- **언어** — Python
- **프레임워크·도구** — PyTorch, YOLOv7, OpenCV, FFmpeg
- **핵심 구현** — 프레임 단위 객체 탐지, 탐지 좌표의 원본 해상도 환산, 번호판 영역 Gaussian blur, 영상 단위 데이터 분할

## 데이터 공개 범위

- 미공개 데이터 — 실제 CCTV 영상, 추출 프레임, 번호판 라벨.
- 합성 데모 — 별도 데이터와 모델 가중치 없이 실행 가능. 생성한 번호판 위치를 사용해 영상 처리와 블러 결과 확인.
- 실제 처리와 학습 — 사용 권한이 있는 영상·이미지와 라벨을 로컬에 준비.

## 개인정보 보호와 검수 범위

번호판은 차량을 구분할 수 있는 정보이며, 영상의 촬영 시각이나 장소와 함께 남으면 차량의 이동을 추적하는 단서가 될 수 있음. 연구·검수용 영상을 공유하기 전, 필요한 영상 내용은 남기면서 번호판 노출을 줄이는 전처리 단계에 활용.

- **처리 범위** — YOLOv7이 탐지한 번호판 영역에만 블러 적용. 얼굴, 화면에 표시된 이름·위치 등 다른 식별 정보는 별도 확인.
- **공유 전 검수** — 야간, 원거리, 모션 블러, 가림 등으로 탐지가 누락되거나 번호판 일부가 남을 수 있음. 결과 영상을 확인하고 필요한 구간에 추가 편집 적용.
- **데이터 공개** — 원본 CCTV와 라벨은 저장소에서 제외. README 이미지는 합성 영상으로 제작.

## 합성 영상으로 실행

실행 환경 — Python 3.10 또는 3.11.

```sh
python -m pip install -r src/requirements.txt
python src/main.py --demo --output artifacts/videos/demo.avi
PYTHONPATH=src python -m unittest discover -s src/tests -v
```

![합성 영상의 번호판 블러 적용 전후](docs/demo.jpg)

## 실제 영상과 학습

```sh
git clone https://github.com/WongKinYiu/yolov7.git
git -C yolov7 checkout a207844b1ce82d204ab36d87d496728d3d2348e7
python -m pip install -r src/requirements-yolo.txt
python src/main.py --source input.avi --weights weights/best.pt --output artifacts/videos/result.avi --device cpu
```

자동 탐지 입력 — 영상과 번호판 단일 클래스(`0=plate`) YOLOv7 가중치. 출력 — 영상 프레임만 저장, 오디오 제외. 미탐지 번호판이 남을 수 있으므로 배포 전 결과 검수 필요.

```sh
python src/dataset.py --train-source /path/to/train_frames --test-source /path/to/test_frames
python src/experiment.py train --execute
python src/experiment.py evaluate --weights artifacts/runs/train/cctv-tiny-960/weights/best.pt --execute
```

- 라벨 — 이미지와 같은 파일명의 YOLO 텍스트. 원본 영상 단위로 분할할 수 있도록 프레임명에 원본 영상명과 `.avi` 유지.
- 체크포인트 — 최초 기본 실행 경로를 예시로 사용. 재실행 시 실제 학습 결과의 `best.pt` 경로 지정.
- 프레임 추출 — `src/prepare.py` 사용 시 FFmpeg 필요.
