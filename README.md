# FAS-Attendance System

Hệ thống điểm danh khuôn mặt tích hợp Face Anti-Spoofing (FAS) cho edge deployment.
Kết quả của bài báo cáo NCKH chủ đề :"Nghiên cứu giải pháp chống ảnh giả mạo cho nhận diện khuôn mặt"

## Architecture

Pipeline 5 trạm xử lý tuần tự:

```
Camera → [1] Capture & Pre-filter
              ↓
         [2] Detection & Alignment (shared module)
              ↓
         [3] FAS Gatekeeper (DualStreamFAS)
              ↓ (chỉ LIVE mới qua)
         [4] Face Recognition (ArcFace/AdaFace)
              ↓
         [5] Vector Matching → Decision
```

```mermaid
sequenceDiagram
    autonumber
    
    participant C as Client (WebSocket)
    
    box rgba(30, 58, 138, 0.1) CPU: Main Thread (Luồng chính)
        participant M as Tiền xử lý (Trạm 0,1,2)
        participant S5 as So khớp ID (Trạm 5)
    end
    
    box rgba(6, 78, 59, 0.1) CPU: Async Worker
        participant CW as FAS Active (Trạm 3)
    end
    
    box rgba(88, 28, 135, 0.1) GPU: ONNX Runtime
        participant GW as Deep Learning (Trạm 3, 4)
    end

    C->>M: Gửi luồng Video (Frames)
    note over M: Dò tìm, Căn chỉnh & Lọc chất lượng
    
    alt Chất lượng kém (Mờ, lệch góc sâu)
        M-->>C: Bỏ qua (Drop Frame)
    else Khung hình đạt chuẩn
        par Đánh giá Chủ động (Active)
            M->>CW: Gửi dữ liệu góc mặt & mắt
            CW-->>M: Điểm tương tác (Pa)
        and Đánh giá Bị động (Passive)
            M->>GW: Gửi ảnh khuôn mặt (FAS Crop)
            note over GW: Chạy DualStreamFAS ONNX
            GW-->>M: Điểm học sâu (Pp)
        end
        
        note over M: Tổng hợp điểm (Score_final)
        
        alt Phân loại: SPOOF (Giả mạo)
            M-->>C: Phản hồi JSON: LỖI GIẢ MẠO
        else Phân loại: LIVE (Người thật)
            M->>GW: Gửi ảnh định danh (ArcFace Crop)
            note over GW: Chạy GlintR18 ONNX
            GW-->>M: Vector đặc trưng (512-dim)
            
            M->>S5: Chuyển Vector đặc trưng
            note over S5: Tính Cosine Similarity với CSDL
            S5-->>M: Kết quả (Tên & Độ tin cậy)
            
            M-->>C: Phản hồi JSON: ĐỊNH DANH THÀNH CÔNG
        end
    end
```
## Project Structure

```
fas_attendance/
├── .gitignore
├── README.md
├── requirements.txt
├── app.py                  # FastAPI WebSocket server
├── main.py                 # CLI pipeline
├── config/
│   ├── __init__.py
│   ├── settings.py         # Pydantic config
│   └── pipeline_config.yaml
├── core/
│   ├── __init__.py
│   ├── tracker.py          # Station 1-2: Detection + Alignment
│   ├── anti_spoof.py       # Station 3: FAS
│   ├── recognizer.py       # Station 4: ArcFace
│   └── matcher.py          # Station 5: Identity Matching
├── utils/
│   ├── __init__.py
│   ├── data_models.py
│   ├── logger.py
│   ├── onnx_runtime.py
│   ├── preprocessing.py
│   └── timer.py
├── scripts/
│   ├── calc_flops.py       # FLOPs calculator
│   ├── download_models.py  # Model downloader
│   ├── eval_dataset.py     # Pipeline eval
│   ├── eval_precropped.py  # Pre-cropped eval
│   ├── eval_onnx_raw.py    # Raw ONNX eval
│   └── ws_client_test.py   # WebSocket test
├── static/
│   ├── index.html          # Web frontend
│   └── pipeline_diagram.html
├── models/                 # .gitignore'd (download via script)
│   ├── fas/.gitkeep
│   ├── detector/.gitkeep
│   ├── fr/.gitkeep
│   └── mediapipe/
├── database/
│   └── embeddings/.gitkeep
└── logs/                   # .gitignore'd

```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Validate config
python -m config.settings config/pipeline_config.yaml

# 3. Run (Phase 2+ khi có model weights)
python main.py --config config/pipeline_config.yaml
```

## Build Phases

- [x] **Phase 1**: Config system, logging, data models, utilities
- [x] **Phase 2**: Face Detection & Alignment (Trạm 2)
- [x] **Phase 3**: FAS Inference wrapper (Trạm 3)
- [x] **Phase 4**: FR + Matching (Trạm 4, 5)
- [x] **Phase 5**: Capture & Pre-filter (Trạm 1)
- [x] **Phase 6**: Pipeline Orchestrator
- [x] **Phase 7**: Optimization & Deployment

## FAS Model

DualStreamFAS trained trên Colab:
- Spatial Stream: CDC-RepVGG (θ=0.7)
- Frequency Stream: MobileViT-XS (3-ch DCT)
- Fusion: Cross-Attention
- Loss: BCE + Depth(SmoothL1+SSIM) + SupCon
- Datasets: OULU-NPU, CASIA-SURF, CASIA-FASD, CelebA-Spoofing, MSU-MFSD
