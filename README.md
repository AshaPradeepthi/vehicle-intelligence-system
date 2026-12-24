# 🚦 AI-Powered Vehicle Detection, Tracking and Conversational Traffic Analytics System

An intelligent traffic monitoring application that combines computer vision, multi-object tracking, traffic analytics, database management and conversational AI.

The system detects and tracks vehicles from traffic video footage, identifies line crossings, parking and entry/exit events, stores the results in SQLite, and enables users to query traffic information through an AI-powered chatbot.

---

## 1. Project Objectives

The primary objectives are:

- Detect vehicles from traffic video frames.
- Track vehicles across consecutive frames using unique tracking IDs.
- Count vehicles crossing a configurable virtual line.
- Identify stationary and parked vehicles within a configured region.
- Detect vehicle entry and exit events.
- Generate traffic activity summaries and category-wise analytics.
- Store vehicle observations and events in a relational database.
- Provide natural-language traffic analytics using an LLM-powered chatbot.
- Display traffic analytics through an interactive dashboard.

---

## 2. System Architecture

```text
              Traffic Video
                    |
                    v
             OpenCV Frame
              Extraction
                    |
                    v
             YOLO11n Model
             Vehicle Detection
                    |
                    v
              ByteTrack
             Vehicle Tracking
                    |
          +---------+---------+
          |         |         |
          v         v         v
       Vehicle   Parking   Entry/Exit
       Counting  Detection  Detection
          |         |         |
          +---------+---------+
                    |
                    v
             Traffic Analytics
                    |
                    v
              SQLite Database
                    |
             +------+------+
             |             |
             v             v
        AI Chatbot    Streamlit
       OpenAI API     Dashboard
             |             |
             +------+------+
                    |
                    v
             Traffic Insights
```

---

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Application development |
| OpenCV | Video processing |
| YOLO11n | Vehicle detection |
| ByteTrack | Multi-object tracking |
| NumPy | Numerical operations |
| Pandas | Data handling and analytics |
| SQLite | Database storage |
| OpenAI API | Conversational AI |
| GPT-4o-mini | Natural-language understanding |
| Streamlit | Interactive dashboard |
| Pytest | Automated testing |
| uv | Dependency management |
| Git and GitHub | Version control |

---

## 4. Dataset

**Dataset:** UA-DETRAC

**Source:** https://www.kaggle.com/datasets/bratjay/ua-detrac-orig

UA-DETRAC is a vehicle detection and tracking dataset containing traffic video sequences and annotated vehicle bounding boxes.

The dataset includes the following annotation categories:

- Car
- Bus
- Van
- Others

The project uses the dataset to inspect ground-truth annotations, evaluate vehicle detection and process traffic video sequences.

**Note:** The current pretrained YOLO11n configuration detects COCO classes car, bus and truck. These are not an exact match for the UA-DETRAC categories. The model has not been fine-tuned on UA-DETRAC.

The complete dataset is not included in this repository. Refer to `data/README.md` for dataset preparation instructions.

---

## 5. Project Structure

```text
vehicle-intelligence-system/
│
├── pre_implementation_research/
│   └── research_references.md
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── annotations/
│   └── README.md
│
├── src/
│   ├── detection/
│   │   ├── vehicle_detector.py
│   │   ├── dataset_loader.py
│   │   ├── visualize_annotations.py
│   │   ├── evaluate_detection.py
│   │   └── evaluate_sequence.py
│   │
│   ├── tracking/
│   │   ├── vehicle_tracker.py
│   │   └── run_tracking.py
│   │
│   ├── counting/
│   │   ├── vehicle_counter.py
│   │   └── run_counting.py
│   │
│   ├── parking/
│   │   ├── parking_detector.py
│   │   └── run_parking.py
│   │
│   ├── entry_exit/
│   │   ├── entry_exit_detector.py
│   │   └── run_entry_exit.py
│   │
│   ├── analytics/
│   │   ├── traffic_analytics.py
│   │   └── run_analytics.py
│   │
│   ├── database/
│   │   ├── db_manager.py
│   │   ├── analytics_queries.py
│   │   └── test_database.py
│   │
│   └── chatbot/
│       └── traffic_chatbot.py
│
├── tests/
│   └── test_traffic_logic.py
│
├── outputs/
│   ├── videos/
│   ├── reports/
│   └── visualizations/
│
├── docs/
├── configs/
│
├── app.py
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
├── README.md
└── FINAL_PROJECT_REPORT.md
```

---

## 6. Installation and Setup

### Prerequisites

- Python 3.12
- uv package manager
- Git
- OpenAI API key
- UA-DETRAC dataset

### Step 1: Clone the repository

```bash
git clone https://github.com/AshaPradeepthi/vehicle-intelligence-system.git
cd vehicle-intelligence-system
```

### Step 2: Create the Python environment

```bash
uv sync
```

If the project dependencies are maintained in `requirements.txt`, install them using:

```bash
uv pip install -r requirements.txt
```

### Step 3: Configure environment variables

Create a `.env` file in the project root.

```env
OPENAI_API_KEY=your_openai_api_key
```

Do not commit your actual API key to GitHub.

### Step 4: Download the dataset

Download UA-DETRAC from:

https://www.kaggle.com/datasets/bratjay/ua-detrac-orig

Extract the dataset under:

```text
data/raw/UA-DETRAC/
```

Check `data/README.md` for the expected directory structure.

---

## 7. Running the Application

Run commands from the project root.

### Vehicle detection

```bash
uv run python -m src.detection.vehicle_detector
```

### Vehicle tracking

```bash
uv run python -m src.tracking.run_tracking
```

### Vehicle counting

```bash
uv run python -m src.counting.run_counting
```

### Parking detection

```bash
uv run python -m src.parking.run_parking
```

### Entry and exit detection

```bash
uv run python -m src.entry_exit.run_entry_exit
```

### Integrated traffic analytics and database storage

```bash
uv run python -m src.analytics.run_analytics
```

### AI traffic chatbot

```bash
uv run python -m src.chatbot.traffic_chatbot
```

### Streamlit dashboard

```bash
uv run streamlit run app.py
```

Open the local URL displayed by Streamlit, normally:

`http://localhost:8501`

---

## 8. Database Design

The system uses SQLite for persistent traffic analytics.

### Tables

**video_sessions**

Stores video-processing session information, including sequence ID, processed frames and session status.

**detections**

Stores frame-level tracked vehicle observations, including:

- Frame number
- Tracking ID
- Vehicle category
- Confidence score
- Bounding-box coordinates

**vehicle_events**

Stores:

- Entry events
- Exit events
- Line-crossing events
- Parking events

**traffic_summaries**

Stores the final analytics summary for each video session.

The chatbot accesses this database through predefined query functions.

---

## 9. AI-Powered Conversational Analytics

The system integrates OpenAI GPT-4o-mini using function calling.

The language model interprets natural-language questions and selects predefined database functions to retrieve traffic information.

Example questions:

- How many vehicles crossed the counting line?
- How many cars, buses and trucks crossed?
- How many vehicles are currently parked?
- How many vehicles have ever been parked?
- How many vehicles are currently inside?
- How many vehicles entered and exited?
- Give me a complete traffic summary.
- What is the average vehicle speed?

If the required information is unavailable, the chatbot indicates that it cannot provide the value rather than inventing a statistic.

The chatbot does not reprocess the original video.

---

## 10. Experimental Results

The following results were obtained from a 300-frame processing run of sequence `MVI_20011`.

### Traffic analytics

| Metric | Result |
|---|---:|
| Frames processed | 300 |
| Unique tracker IDs | 86 |
| Frame-level detection records | 5,947 |
| Total line crossings | 15 |
| Car crossings | 13 |
| Bus crossings | 1 |
| Truck crossings | 1 |
| Total entries | 13 |
| Total exits | 0 |
| Vehicles currently inside | 13 |
| Currently parked vehicles | 0 |
| Vehicles ever parked | 1 |

These results describe the configured demonstration video and are not general performance guarantees.

### Detection evaluation

A preliminary evaluation was performed on sequence `MVI_20011`, sampling every tenth frame.

| Metric | Result |
|---|---:|
| Frames evaluated | 67 |
| True positives | 558 |
| False positives | 45 |
| False negatives | 158 |
| Ignored predictions | 367 |
| Precision | 92.54% |
| Recall | 77.93% |
| F1-score | 84.61% |

The evaluation used a custom one-to-one IoU matching procedure with an IoU threshold of 0.5 and filtering of predictions overlapping annotated ignored regions.

This is a preliminary car-class evaluation, not an official UA-DETRAC benchmark result. The detector uses pretrained COCO weights and has not been fine-tuned on the dataset.

### Automated testing

Pytest was used to validate core functionality.

**Current test result: 17 passed.**


The tests cover:
- Vehicle line crossing and duplicate-count prevention.
- Opposite-direction crossing and independent vehicle counting.
- Parking classification and moving-vehicle rejection.
- Entry and exit detection.
- Database operations.
- Tracking ID extraction across consecutive mocked frames.
- Chatbot database-tool dispatch for summary, event counts, category counts,
  total detections, current parking and vehicles inside.
- Handling of unsupported tool names.

Run tests using:

```bash
uv run pytest tests/test_traffic_logic.py -v
```

---

## 11. Limitations and Future Improvements

### Current limitations

- Vehicle detection uses pretrained COCO classes and is not fine-tuned on UA-DETRAC.
- The current model does not provide a dedicated van class.
- Tracking IDs may fragment or change during long-term tracking.
- Counting and entry/exit currently use configured horizontal boundaries.
- Parking detection uses a fixed ROI and frame-to-frame displacement.
- Parking and tracking recovery can be improved for temporary occlusion.
- Average speed is not currently calculated.
- Tracking metrics such as MOTA, IDF1 and HOTA have not yet been measured.
- The current entry/exit implementation allows at most one entry and one exit per tracking ID.

### Future enhancements

- Fine-tune a vehicle detector on UA-DETRAC.
- Improve tracking robustness using trajectory analysis.
- Support multiple configurable counting lines and parking regions.
- Add speed estimation using camera calibration.
- Evaluate tracking using standard MOT metrics.
- Introduce real-time video streaming.
- Add dashboard visualizations for vehicle trajectories and traffic trends.
- Support multiple cameras and concurrent video sessions.

---

## 12. Project Conclusion

The AI-Powered Vehicle Detection, Tracking and Conversational Traffic Analytics System demonstrates an integrated approach to intelligent traffic monitoring.

By combining computer vision, multi-object tracking, event-based analytics, relational database storage and conversational AI, the system converts traffic video into structured and queryable information.

The modular architecture supports further improvements in detection accuracy, tracking robustness, analytics capabilities and real-time deployment.

---

## 13. Author and Repository

**Project:** AI-Powered Vehicle Detection, Tracking and Conversational Traffic Analytics System

**Repository:** <https://github.com/AshaPradeepthi/vehicle-intelligence-system></https://github.com/AshaPradeepthi/vehicle-intelligence-system>

**Technologies:** Python, YOLO11, ByteTrack, OpenCV, SQLite, OpenAI API and Streamlit.