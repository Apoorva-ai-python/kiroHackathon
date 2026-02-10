# Requirements Document: AI-Powered Surgical Instrument Tracking & Quality Inspection System

## Introduction

The AI-Powered Surgical Instrument Tracking & Quality Inspection System leverages computer vision and machine learning to automate two critical surgical safety processes:

1. **Automated Surgical Tool Counting** - Using object detection AI to count and track surgical instruments, sponges, and needles throughout surgical procedures
2. **AI-Based Quality Inspection** - Using computer vision to detect defects, wear, and damage in surgical instruments (scissors and forceps)

This system addresses a critical healthcare challenge in India and globally: preventing retained surgical items (RSI) and ensuring instrument quality, which currently relies on manual processes prone to human error.

**System Design Philosophy:**
- Optimized for modest hardware (8GB RAM, 2GB GPU, i5 processor)
- Uses lightweight AI models for efficient inference
- Simulation-based development (no physical hardware required)
- Practical for resource-constrained environments

## Problem Statement

**Current Challenges:**
- Manual counting of surgical items is time-consuming and error-prone
- Human fatigue during long surgeries leads to counting mistakes
- Visual inspection of instrument quality is subjective and inconsistent
- No systematic tracking of instrument degradation over time
- Retained surgical items cause serious patient harm and legal liability

**Our AI Solution:**
- Automated real-time counting using lightweight object detection models
- Consistent, objective quality assessment using efficient computer vision
- Predictive maintenance based on instrument condition trends
- Complete audit trail for compliance and safety
- Runs efficiently on standard laptops and workstations

## Glossary

- **Object_Detection_Model**: Lightweight AI model (YOLOv5-small, MobileNet-SSD) that identifies and counts surgical items
- **Defect_Detection_Model**: Efficient CNN model that identifies cracks, wear, and damage in instruments
- **Surgical_Item**: Instruments, sponges, or needles used during surgery
- **Quality_Score**: AI-generated assessment of instrument condition (0-100 scale)
- **Baseline_Inventory**: Initial count of items before surgery begins
- **Reconciliation**: AI-assisted verification that all items are accounted for post-surgery
- **Training_Dataset**: Labeled images used to train AI models (stored efficiently)
- **Inference**: Running trained AI models on new images to make predictions
- **Confidence_Score**: AI model's certainty in its prediction (0-100%)
- **ROI** (Region of Interest): Specific area in image containing the instrument
- **Simulated_Camera**: Software-based camera simulation using pre-captured images or synthetic data
- **Lightweight_Model**: AI model optimized for low-resource hardware (< 50MB size)

## Requirements

### Requirement 1: AI-Powered Automated Item Counting

**User Story:** As a surgical nurse, I want an AI system to automatically count surgical items from camera images, so that I can eliminate manual counting errors and save time.

#### Acceptance Criteria

1. THE system SHALL use a lightweight object detection model (YOLOv5-small, MobileNet-SSD, or EfficientDet-Lite) optimized for 2GB GPU
2. THE system SHALL identify and count four item types: scissors, forceps, sponges, and needles
3. THE system SHALL achieve minimum 90% accuracy in item detection and counting
4. THE system SHALL process images and provide counts within 3 seconds on i5 processor
5. THE system SHALL handle multiple items in a single image (up to 30 items to conserve memory)
6. THE system SHALL work with simulated camera input (pre-captured images or synthetic data)
7. THE system SHALL provide bounding boxes around detected items for visual verification
8. THE system SHALL display confidence scores for each detected item
9. THE system SHALL flag low-confidence detections (< 75%) for manual review
10. THE system SHALL support batch processing of images with memory-efficient loading
11. THE model size SHALL not exceed 50MB to fit in GPU memory
12. THE system SHALL use CPU fallback if GPU memory is insufficient

### Requirement 2: AI Model Training and Dataset Management

**User Story:** As a data scientist, I want to train and improve the AI models using labeled datasets, so that the system maintains high accuracy.

#### Acceptance Criteria

1. THE system SHALL support training on custom datasets of surgical instrument images
2. THE system SHALL provide a simple annotation tool for labeling training images
3. THE system SHALL use transfer learning from lightweight pre-trained models (MobileNet, EfficientNet-Lite) to reduce training time and memory
4. THE system SHALL support data augmentation (rotation, scaling, brightness adjustment) to improve model robustness
5. THE system SHALL track model performance metrics (precision, recall, F1-score)
6. THE system SHALL allow model versioning and comparison of different model versions
7. THE system SHALL support incremental learning to improve models with new data
8. THE system SHALL provide visualization of model predictions vs ground truth
9. THE system SHALL export trained models in ONNX format for efficient inference
10. THE system SHALL require minimum 300 labeled images per item type for initial training (reduced dataset size)
11. THE training process SHALL use batch size of 8 or less to fit in 8GB RAM
12. THE system SHALL support training on CPU if GPU memory is insufficient
13. THE system SHALL implement model quantization to reduce model size by 50-75%

### Requirement 3: Computer Vision-Based Quality Inspection

**User Story:** As a surgical technician, I want an AI system to inspect instruments for defects and wear, so that damaged instruments are identified before use.

#### Acceptance Criteria

1. THE system SHALL use a lightweight CNN model (MobileNetV2, EfficientNet-Lite0) to detect defects in scissors and forceps
2. THE system SHALL detect the following defect types:
   - Cracks and fractures in instrument body
   - Edge wear and dulling on cutting instruments
   - Rust and corrosion
   - Bent or misaligned components
   - Damaged joints and pivot points
3. THE system SHALL achieve minimum 85% accuracy in defect detection (adjusted for lightweight model)
4. THE system SHALL generate a Quality_Score (0-100) based on detected defects
5. THE system SHALL classify instruments as:
   - APPROVED (Score ≥ 75): Safe for use
   - MAINTENANCE REQUIRED (Score 50-74): Needs servicing
   - REJECTED (Score < 50): Unsafe, remove from service
6. THE system SHALL highlight defect locations on the instrument image
7. THE system SHALL provide defect severity classification (Critical, High, Medium, Low)
8. THE system SHALL complete inspection within 4 seconds per instrument on i5 processor
9. THE system SHALL maintain inspection history for trend analysis (limited to last 100 inspections per instrument)
10. THE system SHALL support batch processing of up to 10 instrument images at a time
11. THE model size SHALL not exceed 30MB
12. THE system SHALL use image resizing (max 512x512) to reduce memory usage

### Requirement 4: Image Preprocessing and Enhancement

**User Story:** As a system user, I want the AI to work with various image qualities, so that the system is practical in real-world conditions.

#### Acceptance Criteria

1. THE system SHALL automatically preprocess images before AI inference
2. THE system SHALL perform the following preprocessing steps:
   - Noise reduction using efficient filters
   - Contrast and brightness adjustment
   - Edge enhancement
   - Background removal/segmentation
   - Image resizing to model input dimensions (max 640x640 for object detection, 512x512 for defect detection)
3. THE system SHALL detect and handle poor quality images (blur, low light, obstruction)
4. THE system SHALL provide feedback when image quality is insufficient
5. THE system SHALL support simulated camera input (loading from test image directory)
6. THE system SHALL handle different image formats (JPEG, PNG)
7. THE system SHALL work with images of varying resolutions (minimum 480x480, maximum 1920x1920)
8. THE system SHALL normalize images for consistent AI model performance
9. THE system SHALL extract region of interest (ROI) automatically using efficient algorithms
10. THE system SHALL complete preprocessing within 1 second
11. THE system SHALL use memory-efficient image loading (load one image at a time)
12. THE system SHALL compress images if they exceed 5MB to conserve memory

### Requirement 5: Pre-Surgery Baseline Establishment

**User Story:** As a surgical nurse, I want to use AI to establish baseline counts before surgery, so that I have accurate starting inventory.

#### Acceptance Criteria

1. WHEN pre-surgery setup begins, THE system SHALL capture images of all surgical items
2. THE system SHALL use object detection AI to automatically count all items
3. THE system SHALL generate a baseline inventory report with:
   - Item counts by type
   - Images with bounding boxes
   - Confidence scores for each detection
   - Timestamp and case ID
4. THE system SHALL allow manual correction of AI counts if needed
5. THE system SHALL require staff confirmation before finalizing baseline
6. THE system SHALL automatically trigger quality inspection for all scissors and forceps
7. THE system SHALL prevent case start if any instrument fails quality inspection
8. THE system SHALL save baseline data with all images for audit trail
9. THE system SHALL support multiple image captures for comprehensive coverage
10. THE system SHALL detect duplicate items and flag for review

### Requirement 6: Post-Surgery AI-Assisted Reconciliation

**User Story:** As a surgical nurse, I want AI to help verify all items are accounted for after surgery, so that I can ensure patient safety.

#### Acceptance Criteria

1. WHEN surgery ends, THE system SHALL capture images of all remaining items
2. THE system SHALL use object detection AI to count current items
3. THE system SHALL compare AI-detected counts with baseline counts
4. THE system SHALL highlight discrepancies with visual indicators
5. IF all items match, THE system SHALL display "RECONCILIATION PASSED - Safe to close"
6. IF items are missing, THE system SHALL display "RECONCILIATION FAILED - Items missing"
7. THE system SHALL list specific missing items with last known images
8. THE system SHALL prevent case closure until all discrepancies are resolved
9. THE system SHALL re-inspect all instruments for damage that occurred during surgery
10. THE system SHALL generate a comprehensive reconciliation report with:
    - Before/after item counts
    - AI confidence scores
    - Images with annotations
    - Quality inspection results
    - Digital signatures

### Requirement 7: Alert System and Notifications

**User Story:** As surgical staff, I want immediate AI-generated alerts for problems, so that I can take corrective action.

#### Acceptance Criteria

1. WHEN AI detects missing items, THE system SHALL generate high-priority alerts
2. WHEN AI detects instrument defects, THE system SHALL generate quality alerts
3. THE system SHALL use color-coded severity levels:
   - RED: Critical (missing items, unsafe instruments)
   - ORANGE: High (low confidence detections, maintenance needed)
   - YELLOW: Medium (minor discrepancies)
   - BLUE: Info (successful operations)
4. THE system SHALL display alert details including:
   - Alert type and severity
   - AI confidence score
   - Relevant images with annotations
   - Recommended actions
5. THE system SHALL maintain an alert log with timestamps
6. THE system SHALL allow alert acknowledgment and resolution tracking
7. THE system SHALL escalate unresolved critical alerts after 5 minutes
8. THE system SHALL provide alert summary dashboard
9. THE system SHALL support alert filtering and search
10. THE system SHALL export alert reports for compliance

### Requirement 8: User Interface and Visualization

**User Story:** As surgical staff, I want an intuitive interface to interact with the AI system, so that I can use it efficiently during surgery.

#### Acceptance Criteria

1. THE system SHALL provide a web-based interface accessible from any device
2. THE system SHALL display real-time AI predictions with visual overlays
3. THE system SHALL show bounding boxes and labels on detected items
4. THE system SHALL display confidence scores for each AI prediction
5. THE system SHALL provide side-by-side comparison of baseline and current images
6. THE system SHALL show quality inspection results with defect highlights
7. THE system SHALL display Quality_Score with visual gauge (green/yellow/red)
8. THE system SHALL allow image zoom and pan for detailed inspection
9. THE system SHALL provide a dashboard showing:
   - Current item counts
   - Quality inspection status
   - Active alerts
   - Recent AI predictions
10. THE system SHALL support touch-screen interaction for tablet/mobile use
11. THE system SHALL provide clear instructions and help text
12. THE system SHALL show AI processing status and progress indicators

### Requirement 9: Data Management and Storage

**User Story:** As a system administrator, I want all AI predictions and images stored efficiently, so that we have complete audit trails without excessive storage use.

#### Acceptance Criteria

1. THE system SHALL store all captured images with metadata (compressed to JPEG quality 85%)
2. THE system SHALL store all AI predictions with confidence scores
3. THE system SHALL store model versions used for each prediction
4. THE system SHALL use SQLite database for structured data (lightweight, no server required)
5. THE system SHALL organize data by surgical case ID
6. THE system SHALL maintain data for minimum 1 year (adjustable based on storage)
7. THE system SHALL support data export in standard formats (CSV, JSON, PDF)
8. THE system SHALL implement automatic data cleanup for old records (> 1 year)
9. THE system SHALL ensure data integrity with checksums
10. THE system SHALL provide data search and filtering capabilities
11. THE system SHALL track data access with user logs
12. THE system SHALL limit total storage usage to maximum 50GB
13. THE system SHALL compress old images (> 3 months) to reduce storage
14. THE system SHALL archive or delete data when storage exceeds 45GB

## Technical Specifications

### Hardware Constraints and Optimizations

**Target Hardware:**
- CPU: Intel i5 (4 cores)
- RAM: 8GB
- GPU: 2GB VRAM
- Storage: 400GB total (max 50GB for application data)

**Optimization Strategies:**
- Use lightweight AI models (< 50MB each)
- Implement model quantization (INT8) to reduce memory usage
- Process images at reduced resolution (640x640 max)
- Use batch size of 1-4 for inference
- Implement CPU fallback for GPU memory overflow
- Use efficient image compression (JPEG quality 85%)
- Limit concurrent operations to conserve memory

### AI/ML Technology Stack

**Computer Vision Framework:**
- OpenCV for image processing and preprocessing (lightweight operations only)
- PIL/Pillow for image manipulation

**Deep Learning Frameworks:**
- PyTorch (recommended) or TensorFlow Lite for efficient inference
- ONNX Runtime for optimized model execution

**Object Detection Models (Choose One):**
- **YOLOv5-small** (7MB, fastest, recommended for 2GB GPU)
- **YOLOv5-nano** (4MB, ultra-lightweight for CPU fallback)
- **MobileNet-SSD** (20MB, good balance)
- **EfficientDet-Lite0** (15MB, efficient)

**Defect Detection Models (Choose One):**
- **MobileNetV2** (14MB, recommended)
- **EfficientNet-Lite0** (20MB, better accuracy)
- **SqueezeNet** (5MB, ultra-lightweight)

**Model Training:**
- Transfer learning from lightweight pre-trained models
- Data augmentation using Albumentations (memory-efficient)
- Training with mixed precision (FP16) to reduce memory
- Gradient accumulation for effective larger batch sizes
- Model pruning and quantization post-training

**Backend Framework:**
- FastAPI for REST API and web interface (lightweight)
- SQLite for database (no server required, < 1GB)
- No Redis (to save memory)

**Frontend:**
- Simple HTML/CSS/JavaScript (no heavy frameworks)
- Vanilla JS or lightweight library (Alpine.js, Petite Vue)
- Chart.js for visualization (lightweight)

### Simulation Components

**Camera Simulation:**
- Load images from a test dataset directory
- Support for synthetic image generation using simple augmentation
- No real-time video processing (to conserve resources)
- Batch image processing with configurable delays

**Image Dataset:**
- Store sample images in organized folders
- Use compressed JPEG format (quality 85%)
- Maximum 1000 images in test dataset (< 500MB total)

**Simulation Benefits:**
- No physical hardware required
- Reproducible test scenarios
- Faster development without hardware setup
- Easy to share and demonstrate

### Dataset Requirements (Reduced for Hardware Constraints)

**Object Detection Dataset:**
- Minimum 300 images per item type (scissors, forceps, sponges, needles)
- Total: ~1200 images with bounding box annotations
- Images resized to max 640x640 pixels
- Dataset size: ~500MB compressed

**Defect Detection Dataset:**
- Minimum 600 images of instruments (300 per type: scissors, forceps)
- Images labeled with defect types and locations
- Mix of defective and non-defective instruments
- Images resized to max 512x512 pixels
- Dataset size: ~300MB compressed

**Data Augmentation:**
- Rotation (±20 degrees)
- Scaling (0.9x to 1.1x)
- Brightness/contrast adjustment (±15%)
- Horizontal flipping
- Light Gaussian noise

### Model Performance Targets (Adjusted for Hardware)

**Object Detection:**
- Accuracy ≥ 90% (reduced from 95% for lightweight model)
- Inference time < 3 seconds per image on i5 CPU
- Inference time < 1 second per image on 2GB GPU
- False positive rate < 8%
- False negative rate < 5%
- Model size < 50MB

**Defect Detection:**
- Accuracy ≥ 85% (reduced from 90% for lightweight model)
- Precision ≥ 83%
- Recall ≥ 87%
- Inference time < 4 seconds per image on i5 CPU
- Inference time < 2 seconds per image on 2GB GPU
- Model size < 30MB

### Memory Management

**RAM Usage Guidelines:**
- Application base: ~500MB
- Model loading: ~100MB (both models)
- Image processing: ~200MB (single image pipeline)
- Database: ~50MB
- UI/Frontend: ~150MB
- Total: ~1GB (leaving 7GB for OS and other processes)

**GPU Memory Usage:**
- Model: ~100MB
- Image batch (4 images): ~400MB
- Inference overhead: ~500MB
- Total: ~1GB (leaving 1GB buffer)

**Storage Management:**
- Application code: ~100MB
- AI models: ~80MB (both models)
- Training dataset: ~800MB
- Test images: ~500MB
- Database and logs: ~500MB
- User data (1 year): ~20GB
- Total: ~22GB (well within 50GB limit)

### Hardware Requirements Summary

**Minimum (Development):**
- CPU: Intel i5 or equivalent (4 cores)
- RAM: 8GB
- GPU: 2GB VRAM (NVIDIA with CUDA support)
- Storage: 25GB free space
- OS: Windows 10/11, Linux, or macOS

**Recommended (Production):**
- CPU: Intel i5 or better
- RAM: 8GB
- GPU: 2GB+ VRAM
- Storage: 50GB free space
- SSD for faster image loading

## Success Metrics

1. **AI Accuracy**: 90%+ for object detection, 85%+ for defect detection (optimized for lightweight models)
2. **Speed**: < 3 seconds for counting, < 4 seconds for quality inspection (on i5 CPU)
3. **GPU Utilization**: < 1.5GB VRAM usage during inference
4. **RAM Usage**: < 2GB application memory footprint
5. **Storage Efficiency**: < 50GB total storage usage
6. **User Adoption**: 80%+ of surgical cases use the system within 6 months
7. **Safety Impact**: Zero retained surgical items in cases using the system
8. **Quality Detection**: 95%+ detection of critical instrument defects
9. **False Positive Rate**: < 8% (instruments incorrectly flagged)
10. **False Negative Rate**: < 5% (defects missed by AI)
11. **User Satisfaction**: 85%+ staff approval rating
12. **System Responsiveness**: UI remains responsive during AI inference

## Hackathon Deliverables

### Minimum Viable Product (MVP)

**Core Features:**
1. ✅ Lightweight object detection model for counting surgical items (YOLOv5-small or MobileNet-SSD)
2. ✅ Lightweight defect detection model for quality inspection (MobileNetV2 or EfficientNet-Lite0)
3. ✅ Simple web interface for image upload and results display
4. ✅ Simulated camera input (load from test image directory)
5. ✅ Baseline creation and reconciliation workflow
6. ✅ Alert system for missing items and defects
7. ✅ SQLite database for data storage
8. ✅ Basic reporting and export functionality

**Demo Scenarios:**
1. Pre-surgery baseline with AI counting (using simulated images)
2. Quality inspection of instruments with defect detection
3. Post-surgery reconciliation with discrepancy detection
4. Alert generation for missing items
5. Performance demonstration on modest hardware (8GB RAM, 2GB GPU)

**Model Deliverables:**
- Trained YOLOv5-small model (< 50MB) for object detection
- Trained MobileNetV2 model (< 30MB) for defect detection
- ONNX exported models for efficient inference
- Sample test dataset (~500MB)

### Bonus Features (If Time Permits)

- Model quantization for even faster inference
- Advanced data augmentation during training
- Multi-language support (Hindi, Tamil, Telugu, etc.)
- Batch processing of multiple images
- Export reports to PDF
- Simple analytics dashboard

### What's NOT Included (Due to Hardware Constraints)

❌ Real-time video feed processing (too memory intensive)
❌ Large-scale models (ResNet-50, YOLOv8-large, etc.)
❌ High-resolution image processing (> 640x640)
❌ Complex database systems (PostgreSQL, Redis)
❌ Heavy frontend frameworks (React, Vue with large bundles)
❌ Concurrent processing of many images
❌ Real-time model retraining
❌ Advanced 3D visualization

## Innovation Highlights for AI for Bharat

1. **Addresses Critical Healthcare Challenge**: Prevents surgical errors that cause patient harm
2. **AI-First Approach**: Leverages cutting-edge computer vision and deep learning
3. **Practical Impact**: Solves real problem faced by hospitals across India
4. **Scalable Solution**: Can be deployed in hospitals of all sizes
5. **Cost-Effective**: Uses standard cameras, no expensive specialized hardware
6. **Open for Enhancement**: Extensible architecture for future AI capabilities
7. **Social Impact**: Improves patient safety and healthcare quality in India

## Future Enhancements

- Integration with surgical robots and IoT devices
- Predictive analytics for instrument lifecycle management
- Multi-hospital data sharing for collaborative AI improvement
- AR/VR visualization for surgical planning
- Natural language processing for voice-based interaction
- Federated learning for privacy-preserving model training across hospitals
