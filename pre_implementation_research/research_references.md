# Pre-Implementation Research and Technical References

## 1. Project Overview

**Project Title:** AI-Powered Vehicle Detection, Tracking and Conversational Traffic Analytics System

The objective of this project is to develop an intelligent traffic monitoring system that detects and tracks vehicles in video footage, analyses traffic movement, identifies parking and entry/exit events, stores analytics in a database, and provides natural-language access to traffic information through an AI chatbot.

## 2. Dataset Research

### UA-DETRAC Dataset

**Dataset:** UA-DETRAC (DEtection and TRACking of vehicles)

**Dataset URL:** https://www.kaggle.com/datasets/bratjay/ua-detrac-orig

UA-DETRAC is a benchmark dataset designed for vehicle detection and tracking research. It contains traffic videos captured from real-world road scenes under different weather, illumination and traffic conditions.

The dataset provides vehicle annotations, including bounding-box coordinates, object identifiers and vehicle categories.

**Categories observed in the training annotations:**
- Car
- Bus
- Van
- Others

**Dataset usage in this project:**
- Inspecting ground-truth vehicle annotations.
- Visualizing annotated bounding boxes.
- Evaluating vehicle detection predictions.
- Providing traffic video frames for detection and tracking.

The dataset is not included in the GitHub repository because of its size. Users should download it separately using the provided dataset reference.

## 3. Vehicle Detection Research

### YOLO11

**Technology:** Ultralytics YOLO11

**Documentation:** https://docs.ultralytics.com/models/yolo11/

YOLO (You Only Look Once) is a real-time object detection approach that predicts object locations and classes in a single forward pass through a neural network.

The project uses the pretrained YOLO11n model.

**Why YOLO11n?**

- Lightweight model architecture.
- Suitable for real-time detection experiments.
- Provides bounding boxes, class predictions and confidence scores.
- Can be integrated with OpenCV video processing.

**Implementation:**

The detector processes individual video frames and extracts:
- Vehicle class.
- Confidence score.
- Bounding-box coordinates (x1, y1, x2, y2).

The current implementation uses the pretrained COCO vehicle classes car, bus and truck. It does not directly provide a dedicated van class.

The pretrained model was not fine-tuned on UA-DETRAC.

## 4. Vehicle Tracking Research

### ByteTrack

**Research paper:** ByteTrack: Multi-Object Tracking by Associating Every Detection Box

**Paper:** https://arxiv.org/abs/2110.06864

**Implementation:** https://github.com/FoundationVision/ByteTrack

ByteTrack is a multi-object tracking algorithm that associates detected objects across consecutive video frames to maintain consistent track identities.

It uses both high-confidence and lower-confidence detections during association to improve tracking continuity.

**Why ByteTrack?**

- Maintains vehicle identities across frames.
- Supports multi-object tracking.
- Helps reduce missed associations.
- Integrates with the Ultralytics tracking interface.

**Implementation:**

The system uses ByteTrack through Ultralytics with persistent tracking enabled.

Each tracked vehicle contains:
- Track ID.
- Vehicle category.
- Confidence score.
- Bounding-box coordinates.

Track IDs are scoped to an individual video-processing session. They are not guaranteed to represent permanently unique physical vehicles.

## 5. Vehicle Counting

A virtual counting line is used to identify vehicles crossing a configured horizontal boundary.

The system compares the vehicle's previous and current bottom-centre positions to detect a crossing.

A set of previously counted track IDs prevents the same tracker ID from being counted repeatedly.

Category-wise crossing counts are maintained for cars, buses and trucks.

## 6. Parking Detection

Parking detection uses a configurable Region of Interest (ROI).

A vehicle is considered parked when:
- Its reference point remains inside the configured ROI.
- Its movement stays below a defined movement threshold.
- It remains stationary for the configured duration.

The system maintains separate values for currently parked vehicles and vehicles that have been parked at least once.

The current implementation uses frame-to-frame position changes and a stationary-duration threshold. More advanced motion filtering and recovery from temporary tracking loss can improve robustness.

## 7. Entry and Exit Detection

Entry and exit detection uses a virtual horizontal boundary.

The system analyses vehicle movement across the boundary:
- Top-to-bottom crossing is classified as entry.
- Bottom-to-top crossing is classified as exit.

The direction is configurable according to camera orientation and the monitored region.

The current implementation records one entry and one exit at most per tracker ID.

## 8. Database Research

### SQLite

**Documentation:** https://www.sqlite.org/docs.html

SQLite is a lightweight relational database that stores structured information locally without requiring a separate database server.

**Why SQLite?**

- Simple local deployment.
- Supports SQL queries.
- Suitable for structured traffic records.
- Supports persistent storage and indexing.

**Database tables:**
1. `video_sessions` – video processing session information.
2. `detections` – frame-level tracked vehicle observations.
3. `vehicle_events` – entry, exit, line-crossing and parking events.
4. `traffic_summaries` – final analytics summaries.

The chatbot retrieves analytics from the stored database rather than processing the original video again.

## 9. Conversational AI Research

### OpenAI API and Function Calling

**Documentation:** https://platform.openai.com/docs/guides/function-calling

The project uses OpenAI's `gpt-4o-mini` model with function calling.

Function calling allows the language model to select predefined application functions to retrieve relevant information.

**Implemented database tools:**
- Retrieve traffic summary.
- Retrieve event counts.
- Retrieve vehicle category counts.
- Retrieve total detection records.
- Retrieve currently parked vehicle count.
- Retrieve vehicles currently inside the monitored region.

The application executes only predefined database functions. The model does not generate arbitrary SQL queries or independently invent traffic statistics.

This approach separates natural-language interpretation from database-backed analytics retrieval.

## 10. Development and Testing Technologies

| Technology | Purpose |
|---|---|
| Python | Application development |
| OpenCV | Video and image processing |
| Ultralytics YOLO11 | Vehicle detection |
| ByteTrack | Multi-object tracking |
| NumPy | Numerical operations |
| Pandas | Data analysis and dashboard tables |
| SQLite | Persistent traffic data storage |
| OpenAI API | Natural-language chatbot |
| Streamlit | Interactive dashboard |
| Pytest | Automated testing |
| uv | Python environment and dependency management |
| Git and GitHub | Version control and submission |

## 11. References

1. UA-DETRAC Dataset – https://www.kaggle.com/datasets/bratjay/ua-detrac-orig
2. Ultralytics YOLO11 Documentation – https://docs.ultralytics.com/models/yolo11/
3. ByteTrack Research Paper – https://arxiv.org/abs/2110.06864
4. ByteTrack GitHub Repository – https://github.com/FoundationVision/ByteTrack
5. SQLite Documentation – https://www.sqlite.org/docs.html
6. OpenAI Function Calling Documentation – https://platform.openai.com/docs/guides/function-calling
7. OpenCV Documentation – https://docs.opencv.org/
8. Streamlit Documentation – https://docs.streamlit.io/

## 12. Research Conclusion

The selected technologies provide an integrated approach to traffic monitoring.

YOLO11 performs vehicle detection, ByteTrack maintains vehicle identities, custom analytics modules identify traffic events, SQLite stores the results, and OpenAI function calling enables natural-language interaction with the stored information.

The architecture separates computer vision, analytics, database management and conversational AI into independent modules, improving maintainability and allowing future enhancements.