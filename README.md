# 🚦 AI-Powered Vehicle Detection, Tracking and Conversational Traffic Analytics System

An intelligent traffic monitoring application that combines computer vision, multi-object tracking, traffic analytics, database management and conversational AI.

The system detects and tracks vehicles from traffic video footage, identifies line crossings, parking and entry/exit events, stores the results in SQLite, and enables users to query traffic information through an AI-powered chatbot and interactive dashboard.

## 🚀 Live Demo

**Live Application:** [AI-Powered Vehicle Intelligence Dashboard](https://vehicle-intelligence-system-xmuqkwxd93k4saxwuicc8l.streamlit.app/)

**GitHub Repository:** [Vehicle Intelligence System](https://github.com/AshaPradeepthi/vehicle-intelligence-system)

The application is publicly deployed using Streamlit Community Cloud.

The deployed dashboard provides access to 100 processed video sessions, interactive traffic analytics, vehicle event history and an AI-powered conversational chatbot.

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
- Process multiple traffic video sequences through an automated batch analytics pipeline.
- Deploy the analytics application for public access through Streamlit Community Cloud.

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
              +--------+--------+
              |                 |
              v                 v
         AI Chatbot         Streamlit
        OpenAI API          Dashboard
              |                 |
              +--------+--------+
                       |
                       v
                Traffic Insights
```

### Deployment Architecture

```text
                 GitHub Repository
                        |
                        v
              Streamlit Community Cloud
                        |
                        v
                   app.py
                        |
                        v
              Database Initialization
                        |
                        v
             Deployment ZIP Extraction
                        |
                        v
                SQLite Database
                        |
              +---------+---------+
              |                   |
              v                   v
        Analytics Dashboard   AI Chatbot
              |                   |
              v                   v
         Traffic Insights    OpenAI GPT-4o-mini
```

---

## 3. Application Screenshots

### 1. Traffic Analytics Dashboard

![Traffic Analytics Dashboard](docs/screenshots/dashboard.png)

### 2. Vehicle Analytics

![Vehicle Analytics](docs/screenshots/vehicle_analytics.png)

### 3. Traffic Events

![Traffic Events](docs/screenshots/traffic_events.png)

### 4. Session Analytics

![Session Analytics](docs/screenshots/session_analytics.png)

### 5. AI Traffic Analytics Chatbot

![AI Traffic Analytics Chatbot](docs/screenshots/chatbot.png)

## 4. Technologies Used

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
| Streamlit | Interactive dashboard and deployment |
| Pytest | Automated testing |
| uv | Dependency management |
| Git and GitHub | Version control |
| Streamlit Community Cloud | Cloud application hosting |

---

## 5. Dataset

**Dataset:** UA-DETRAC

**Source:** https://www.kaggle.com/datasets/bratjay/ua-detrac-orig

UA-DETRAC is a vehicle detection and tracking dataset containing traffic video sequences and annotated vehicle bounding boxes.

The dataset includes the following annotation categories:

- Car
- Bus
- Van
- Others

The project uses the dataset to inspect ground-truth annotations, evaluate vehicle detection and process traffic video sequences.

### Model and Dataset Compatibility

The current pretrained YOLO11n configuration detects COCO classes car, bus and truck. These categories do not exactly match the UA-DETRAC annotation categories.

The model has not been fine-tuned on UA-DETRAC. Therefore, the current implementation does not provide dedicated van or UA-DETRAC Others classification.

The complete dataset is not included in this repository. Refer to `data/README.md` for dataset preparation instructions.

---

## 6. Project Structure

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
│   ├── traffic_analytics_deploy.zip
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
│   │   ├── run_analytics.py
│   │   └── run_batch_analytics.py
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

## 7. Installation and Setup

### Prerequisites

- Python 3.12
- uv package manager
- Git
- OpenAI API key
- UA-DETRAC dataset (required for local video processing)

### Step 1: Clone the repository

```bash
git clone https://github.com/AshaPradeepthi/vehicle-intelligence-system.git

cd vehicle-intelligence-system
```

### Step 2: Create the Python environment

Install project dependencies:

```bash
uv sync
```

Alternatively, if dependencies are maintained in `requirements.txt`:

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

## 8. Running the Application

Run commands from the project root.

### Vehicle Detection

```bash
uv run python -m src.detection.vehicle_detector
```

### Vehicle Tracking

```bash
uv run python -m src.tracking.run_tracking
```

### Vehicle Counting

```bash
uv run python -m src.counting.run_counting
```

### Parking Detection

```bash
uv run python -m src.parking.run_parking
```

### Entry and Exit Detection

```bash
uv run python -m src.entry_exit.run_entry_exit
```

### Integrated Traffic Analytics and Database Storage

```bash
uv run python -m src.analytics.run_analytics
```

### Batch Processing of Dataset Sequences

Process a specific sequence:

```bash
uv run python -m src.analytics.run_batch_analytics --sequences MVI_20011
```

Process all available dataset sequences:

```bash
uv run python -m src.analytics.run_batch_analytics --all
```

Limit processing to a maximum number of frames per sequence:

```bash
uv run python -m src.analytics.run_batch_analytics --all --max-frames 100
```

Batch analytics results are stored in:

```text
data/traffic_analytics_final.db
```

The batch processor maintains independent analytics sessions for each sequence and can skip sequences that have already been completely processed.

### AI Traffic Chatbot

Run the chatbot using a completed database session ID:

```bash
uv run python -m src.chatbot.traffic_chatbot --session-id 2
```

Replace `2` with the session ID you want to query.

The chatbot validates the session before starting. Nonexistent sessions and sessions that are not completed are rejected.

### Streamlit Dashboard

```bash
uv run streamlit run app.py
```

Open the local URL displayed by Streamlit, normally:

`http://localhost:8501`

### Automated Tests

Run the complete test suite:

```bash
uv run pytest -v
```

---

## 9. Database Design

The system uses SQLite for persistent traffic analytics.

### Tables

**video_sessions**

Stores video-processing session information, including:

- Session ID
- Sequence ID
- Number of processed frames
- Session start time
- Processing status

**detections**

Stores frame-level tracked vehicle observations, including:

- Frame number
- Tracking ID
- Vehicle category
- Confidence score
- Bounding-box coordinates

**vehicle_events**

Stores traffic events such as:

- Entry events
- Exit events
- Line-crossing events
- Parking events

**traffic_summaries**

Stores the final analytics summary for each video-processing session.

### Database Statistics

The deployed database contains:

| Table | Records |
|---|---:|
| video_sessions | 100 |
| detections | 1,685,580 |
| vehicle_events | 8,332 |
| traffic_summaries | 100 |

The chatbot accesses this database through predefined query functions. Database queries are scoped to the selected session.

---

## 10. AI-Powered Conversational Analytics

The system integrates OpenAI GPT-4o-mini using function calling.

The language model interprets natural-language questions and selects predefined database functions to retrieve traffic information.

The chatbot supports queries for:

- Traffic summary.
- Total line crossings.
- Vehicle category-wise crossing counts.
- Total frame-level detection records.
- Number of unique tracked vehicles.
- Currently parked vehicles.
- Vehicles that have ever been parked.
- Vehicles currently inside.
- Total entry and exit events.

### Example Questions

- How many vehicles crossed the counting line?
- How many cars, buses and trucks crossed?
- How many unique vehicles were detected?
- How many vehicles are currently parked?
- How many vehicles have ever been parked?
- How many vehicles are currently inside?
- How many vehicles entered and exited?
- Give me a complete traffic summary.
- How many frame-level detection records are stored?

The chatbot distinguishes between unique tracked vehicles, frame-level detection records and traffic events.

If the required information is unavailable, the chatbot indicates that it cannot provide the value rather than inventing a statistic.

The chatbot does not reprocess the original video. It retrieves information from the SQLite database using predefined functions.

---

## 11. Experimental Results

### 11.1 Full Dataset Batch Processing

The batch analytics pipeline was executed successfully across all 100 available UA-DETRAC sequences.

| Metric | Result |
|---|---:|
| Total sequences processed | 100 |
| Total frames processed | 140,131 |
| Vehicle detection records | 1,685,580 |
| Vehicle events recorded | 8,332 |
| Traffic summaries generated | 100 |
| Completed sessions | 100 |

All 100 sequences were recorded with completed status in the SQLite database.

These results demonstrate successful dataset processing and database integration. They do not represent detection or tracking accuracy.

### 11.2 Individual Sequence Analytics

A detailed processing run was performed on sequence `MVI_20011`.

| Metric | Result |
|---|---:|
| Frames processed | 664 |
| Unique tracker IDs | 148 |
| Frame-level detection records | 13,127 |
| Total line crossings | 31 |
| Car crossings | 29 |
| Bus crossings | 1 |
| Truck crossings | 1 |
| Total entries | 26 |
| Total exits | 0 |
| Vehicles currently inside | 26 |
| Currently parked vehicles | 0 |
| Vehicles ever parked | 1 |

These results describe one configured demonstration sequence and are not general performance guarantees.

Frame-level detection records represent vehicle observations across video frames, not unique vehicles.

### 11.3 Detection Evaluation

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

### 11.4 Automated Testing

Pytest was used to validate core functionality.

**Latest verified test result: 18 passed.**

The tests cover:

- Vehicle line crossing and duplicate-count prevention.
- Opposite-direction crossing and independent vehicle counting.
- Parking classification and moving-vehicle rejection.
- Entry and exit detection.
- Database operations.
- Tracking ID extraction across consecutive mocked frames.
- Chatbot database-tool dispatch for summary, event counts, category counts, total detections, unique vehicles, current parking and vehicles inside.
- Handling of unsupported tool names.

Run the tests using:

```bash
uv run pytest -v
```

The tracking test uses mocked frame results and does not establish benchmark-level identity-tracking accuracy.

---

## 12. Streamlit Cloud Deployment

The interactive dashboard is deployed using Streamlit Community Cloud and connected to the project's GitHub repository.

**Live Application:**

https://vehicle-intelligence-system-xmuqkwxd93k4saxwuicc8l.streamlit.app/

### Deployment Configuration

| Configuration | Value |
|---|---|
| Hosting platform | Streamlit Community Cloud |
| Source control | GitHub |
| Repository | AshaPradeepthi/vehicle-intelligence-system |
| Deployment branch | main |
| Main application file | app.py |
| Database | SQLite |
| Database deployment | Compressed ZIP archive |

### Database Deployment

The processed SQLite database is approximately 123.45 MB.

Since the complete database exceeds GitHub's ordinary 100 MB per-file limit, a separate compressed deployment archive is used:

```text
data/traffic_analytics_deploy.zip
```

The archive contains:

```text
traffic_analytics_final.db
```

During application startup:

1. The application checks whether the deployment archive exists.
2. It checks whether the SQLite database exists and matches the expected uncompressed file size.
3. If the database is missing or incomplete, the application extracts the database from the ZIP archive.
4. The database connection is initialized.
5. The dashboard loads the available video sessions and analytics.

This allows the deployed application to access the processed traffic analytics without committing the uncompressed database file.

### Cloud Environment Configuration

Configure the OpenAI API key in Streamlit Community Cloud under:

**App Settings → Secrets**

Add:

```toml
OPENAI_API_KEY = "your_openai_api_key"
```

Never upload actual API keys or `.env` files to GitHub.

### Deployment Verification

The deployed application was tested successfully for:

- Public application access.
- Loading all 100 processed video sessions.
- Session selection.
- Traffic overview and vehicle analytics.
- Parking analytics.
- Entry and exit analytics.
- Traffic event history.
- AI chatbot responses using database-backed queries.

---

## 13. Limitations and Future Improvements

### Current Limitations

- Vehicle detection uses pretrained COCO classes and is not fine-tuned on UA-DETRAC.
- The current model does not provide a dedicated van class.
- COCO truck predictions are not equivalent to the UA-DETRAC Others category.
- Tracking IDs may fragment or change during long-term tracking and occlusion.
- Counting and entry/exit detection currently use configured horizontal boundaries.
- Parking detection uses a fixed ROI and frame-to-frame displacement.
- Counting lines and parking regions require camera-specific calibration.
- Tracking metrics such as MOTA, IDF1 and HOTA have not yet been measured.
- Average vehicle speed is not currently calculated.
- The current entry/exit implementation allows at most one entry and one exit per tracking ID.
- Detection evaluation is limited to a sampled subset of one sequence rather than the complete dataset.
- The dashboard uses preprocessed database records and does not perform real-time video processing.

### Future Enhancements

- Fine-tune a vehicle detector on UA-DETRAC.
- Improve tracking robustness using trajectory analysis.
- Support multiple configurable counting lines and parking regions.
- Add speed estimation using camera calibration.
- Evaluate tracking using standard MOT metrics.
- Introduce real-time video streaming.
- Add dashboard visualizations for vehicle trajectories and traffic trends.
- Support multiple cameras and concurrent video sessions.
- Improve parking detection and recovery during temporary occlusion.

---

## 14. Project Conclusion

The AI-Powered Vehicle Detection, Tracking and Conversational Traffic Analytics System demonstrates an integrated approach to intelligent traffic monitoring.

By combining computer vision, multi-object tracking, event-based analytics, relational database storage and conversational AI, the system converts traffic video into structured and queryable information.

The implementation includes:

- YOLO11n-based vehicle detection.
- ByteTrack-based multi-object tracking.
- Vehicle counting, parking and entry/exit analytics.
- Automated batch processing across 100 UA-DETRAC sequences.
- Session-based SQLite database storage.
- GPT-4o-mini function-calling chatbot.
- Interactive Streamlit dashboard.
- Public cloud deployment through Streamlit Community Cloud.

The modular architecture supports further improvements in detection accuracy, tracking robustness, analytics capabilities and real-time deployment.

---

## 15. Author and Repository

**Project:** AI-Powered Vehicle Detection, Tracking and Conversational Traffic Analytics System

**Repository:** https://github.com/AshaPradeepthi/vehicle-intelligence-system

**Live Application:** https://vehicle-intelligence-system-xmuqkwxd93k4saxwuicc8l.streamlit.app/

**Technologies:** Python, YOLO11, ByteTrack, OpenCV, SQLite, OpenAI API, GPT-4o-mini and Streamlit.