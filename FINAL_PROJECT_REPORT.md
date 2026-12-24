# Final Project Report

# AI-Powered Vehicle Detection, Tracking and Conversational Traffic Analytics System

## 1. Project Overview

This project implements an AI-powered traffic analytics system that detects vehicles in traffic video footage, tracks their movement, counts line crossings, identifies potential parking activity, monitors entry and exit events, and provides traffic information through a conversational AI chatbot.

The system combines computer vision, multi-object tracking, event processing, database management, and Large Language Model (LLM) function calling.

The chatbot retrieves information from the database through predefined analytics functions. Numerical answers are therefore based on recorded traffic data rather than generated or assumed values.

The implementation also includes a batch-processing pipeline that processes multiple UA-DETRAC sequences and stores independent analytics sessions in SQLite.

## 2. Project Objectives

The main objectives are:

- Detect vehicles in traffic video frames.
- Identify and track vehicles using unique tracking IDs.
- Count vehicles crossing a virtual counting line.
- Identify stationary vehicles within a configurable region of interest.
- Record vehicle entry and exit events.
- Generate traffic activity summaries.
- Store detection records and traffic events in a database.
- Enable natural-language queries using an LLM-powered chatbot.
- Present traffic analytics through an interactive dashboard.
- Process multiple traffic sequences through an automated batch pipeline.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| Computer vision | OpenCV |
| Object detection | YOLO11n |
| Object tracking | ByteTrack |
| Data processing | NumPy, Pandas |
| Database | SQLite |
| Conversational AI | OpenAI API |
| LLM | GPT-4o-mini |
| Dashboard | Streamlit |
| Testing | Pytest |
| Environment and dependencies | uv |
| Version control | Git and GitHub |

## 4. Dataset Description

### 4.1 UA-DETRAC Dataset

The project uses the UA-DETRAC traffic surveillance dataset.

Dataset source:

https://www.kaggle.com/datasets/bratjay/ua-detrac-orig

The dataset contains traffic video frames and XML annotations describing vehicle locations and categories.

The annotation categories include:

- Car
- Bus
- Van
- Others

The XML annotations provide vehicle bounding-box coordinates, target IDs, frame information and additional attributes.

### 4.2 Dataset Processing

The XML annotations were parsed to extract:

- Frame numbers
- Vehicle IDs
- Vehicle categories
- Bounding-box coordinates
- Ignored regions

OpenCV was used to load and visualize the corresponding images.

Sample ground-truth visualizations were generated to verify that the extracted annotations correctly correspond to vehicles in the images.

The dataset contains 100 sequences and 140,131 frames in the processed dataset directory.

### 4.3 Dataset and Model Compatibility

The pretrained YOLO model uses COCO class labels, whereas UA-DETRAC uses its own annotation categories.

The current implementation filters the following COCO classes:

- Car
- Bus
- Truck

The model has not been fine-tuned on UA-DETRAC. The COCO truck class is not equivalent to the UA-DETRAC Others category, and the implementation does not provide a dedicated van class.

The quantitative detection evaluation focuses on the car category to avoid claiming an unsupported category mapping.

## 5. System Architecture

The system follows a modular processing pipeline.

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
         AI Chatbot        Streamlit
        OpenAI API         Dashboard
             |                 |
             +--------+--------+
                      |
                      v
               Traffic Insights
```

The batch analytics module executes the processing pipeline independently for each selected sequence and maintains separate database sessions.

## 6. Implementation Details

### 6.1 Vehicle Detection

YOLO11n was used for vehicle detection.

The detector processes individual video frames and extracts:

- Vehicle class
- Confidence score
- Bounding-box coordinates

The detection output contains:

- `class_id`
- `vehicle_type`
- `confidence`
- `x1`, `y1`, `x2`, `y2`

OpenCV is used for video-frame processing and visualization.

### 6.2 Vehicle Tracking

ByteTrack was integrated through the Ultralytics tracking interface.

The tracking module:

- Assigns tracking IDs to detected vehicles.
- Maintains IDs across consecutive frames.
- Associates detections with existing tracks.
- Maintains vehicle identity during short-term detection variations where possible.

Persistent tracking is used across frames within a sequence.

The tracker is reset between independent sequences so that tracking state is not unintentionally carried over.

Tracking IDs are scoped to a processing session. They should not be interpreted as permanent real-world vehicle identities.

### 6.3 Vehicle Counting

A virtual horizontal counting line was implemented.

The bottom-centre point of each vehicle's bounding box is used to determine its position relative to the line.

The system compares previous and current positions to identify a crossing.

A set of already-counted tracking IDs prevents the same tracking ID from being counted repeatedly.

The counter maintains:

- Total line crossings
- Category-wise crossing counts
- Counted tracking IDs

The current implementation counts each tracking ID only once, regardless of crossing direction.

### 6.4 Parking Detection

Parking detection uses a configurable rectangular region of interest (ROI).

The system monitors vehicle positions within the ROI and calculates movement between consecutive observations.

If a vehicle remains sufficiently stationary inside the ROI for the configured duration, it is classified as potentially parked.

The implementation maintains:

- Currently parked tracking IDs
- Historical parked tracking IDs
- Stationary duration
- Current parked count
- Total vehicles ever classified as parked

The demonstration configuration uses a five-second stationary threshold and a predefined ROI.

This is a rule-based parking approximation, not a fully validated parking-space occupancy system.

### 6.5 Entry and Exit Detection

A virtual horizontal boundary is used to identify vehicle movement across a monitored area.

The system compares the vehicle's previous and current positions.

- Top-to-bottom crossing is treated as an entry.
- Bottom-to-top crossing is treated as an exit.

The system records:

- Tracking ID
- Vehicle category
- Event type
- Frame number

The current implementation supports at most one entry and one exit event per tracking ID. Boundary direction must be configured according to the camera's actual orientation.

### 6.6 Traffic Analytics

The analytics module combines information from the counting, parking and entry/exit modules.

It generates:

- Total unique tracker IDs observed
- Total line crossings
- Vehicle category-wise crossing counts
- Most frequent crossing category
- Currently parked vehicles
- Vehicles ever classified as parked
- Total entry events
- Total exit events
- Vehicles currently inside

The system distinguishes between unique tracker IDs, line-crossing events and frame-level detection records. These represent different measurements and should not be treated as interchangeable.

### 6.7 Batch Analytics

A batch-processing module was implemented to process individual or all available dataset sequences.

The module:

1. Retrieves available sequences and their frame counts.
2. Validates the requested sequence IDs.
3. Resets tracker state between independent sequences.
4. Creates a separate database session for each sequence.
5. Processes video frames and extracts vehicle detections.
6. Executes counting, parking and entry/exit analytics.
7. Stores detections and traffic events.
8. Generates and stores a traffic summary.
9. Records the final session status.

The implementation supports:

- Processing selected sequences.
- Processing all available sequences.
- Limiting the number of frames per sequence.
- Skipping sequences that already have a completed session with the expected frame count.
- Restarting incomplete or outdated sessions.

The final batch results are stored in `data/traffic_analytics_final.db`.

## 7. Database Design

SQLite was used to persist traffic information.

The implementation contains four main tables.

### 7.1 video_sessions

Stores video-processing session information.

Important fields include:

- Session ID
- Sequence ID
- Number of processed frames
- Session start time
- Session status

### 7.2 detections

Stores frame-level tracked vehicle observations.

Important information includes:

- Session ID
- Frame number
- Tracking ID
- Vehicle category
- Confidence score
- Bounding-box coordinates

A single tracking ID can have multiple records because the vehicle is observed across multiple frames.

### 7.3 vehicle_events

Stores traffic events such as:

- Entry
- Exit
- Line crossing
- Parking

### 7.4 traffic_summaries

Stores the final analytics summary for each processing session.

The summary is stored as structured JSON.

### 7.5 Database Validation

The final database was verified after full dataset batch processing.

| Database metric | Result |
|---|---:|
| Video sessions | 100 |
| Completed sessions | 100 |
| Processed frames | 140,131 |
| Detection records | 1,685,580 |
| Vehicle events | 8,332 |
| Traffic summaries | 100 |
| Unique sequences | 100 |

The database was also checked for individual session retrieval and session-specific analytics queries.

The chatbot validates the requested session ID and rejects nonexistent or incomplete sessions.

## 8. Conversational AI Chatbot

An LLM-powered chatbot was implemented using the OpenAI API and GPT-4o-mini.

The chatbot accepts natural-language questions and retrieves relevant information through predefined function calls.

### 8.1 Available Analytics Functions

The chatbot can retrieve:

- Complete traffic summaries
- Event counts
- Vehicle category counts
- Total frame-level detection records
- Unique tracked vehicle count
- Currently parked vehicle count
- Vehicles ever classified as parked
- Vehicles currently inside the monitored region

### 8.2 Function-Calling Workflow

1. The user submits a natural-language question.
2. GPT-4o-mini interprets the question.
3. The model selects an available analytics function.
4. The Python application executes the function.
5. The function retrieves information from SQLite.
6. The database result is returned to the model.
7. The model generates a natural-language response.

### 8.3 Preventing Hallucinated Statistics

The chatbot is instructed to use database-backed analytics functions for numerical answers.

It distinguishes between:

- Unique tracked vehicles
- Frame-level detection records
- Traffic events

If a requested metric is unavailable, the chatbot communicates that the information is unavailable rather than generating an unsupported value.

For example, average vehicle speed is not currently calculated.

### 8.4 Session Validation

The chatbot requires a session ID when launched.

Before starting, it checks whether:

- The requested session exists.
- The session has completed processing.

Nonexistent and incomplete sessions are rejected.

This ensures that chatbot queries are associated with a valid processing session.

### 8.5 Example Questions

- How many vehicles crossed the line?
- How many cars, buses and trucks crossed?
- How many unique vehicles were detected?
- How many frame-level detection records are stored?
- How many vehicles are currently parked?
- How many vehicles entered the monitored area?
- How many vehicles are currently inside?
- Give me a complete traffic summary.

## 9. Streamlit Dashboard

An interactive dashboard was developed using Streamlit.

The dashboard retrieves information from the SQLite database without reprocessing the original video.

It displays:

- Unique tracker IDs
- Total line crossings
- Entry and exit counts
- Frame-level tracked vehicle records
- Vehicle category counts
- Parking statistics
- Traffic event records
- AI chatbot interface

The dashboard allows the user to select a processing session and view the corresponding analytics.

## 10. Experimental Results

### 10.1 Full Dataset Batch Processing

The batch analytics pipeline was executed successfully across all 100 available UA-DETRAC sequences.

| Metric | Result |
|---|---:|
| Total sequences processed | 100 |
| Total frames processed | 140,131 |
| Vehicle detection records | 1,685,580 |
| Vehicle events recorded | 8,332 |
| Traffic summaries generated | 100 |
| Completed sessions | 100 |

All 100 sequences were recorded with completed status in the final SQLite database.

These results demonstrate successful dataset processing and database integration. They do not represent detection or tracking accuracy.

### 10.2 Individual Sequence Analytics

A detailed processing run was performed on sequence `MVI_20011`.

| Metric | Result |
|---|---:|
| Frames processed | 664 |
| Unique tracker IDs | 148 |
| Frame-level detection records | 13,127 |
| Total line crossings | 31 |
| Car line crossings | 29 |
| Bus line crossings | 1 |
| Truck line crossings | 1 |
| Entry events | 26 |
| Exit events | 0 |
| Vehicles currently inside | 26 |
| Currently parked vehicles | 0 |
| Vehicles ever classified as parked | 1 |

These results describe one configured demonstration sequence and are not general performance guarantees.

The 13,127 detection records represent frame-level observations, not unique physical vehicles.

### 10.3 Detection Evaluation

Detection evaluation was performed on sequence `MVI_20011`.

The evaluation sampled every tenth annotated frame. A total of 67 frames were evaluated.

The evaluation used:

- IoU threshold of 0.50
- One-to-one greedy matching between predictions and ground-truth boxes
- Ignored-region filtering using intersection-over-prediction-area overlap

The results were:

| Metric | Result |
|---|---:|
| True Positives | 558 |
| False Positives | 45 |
| False Negatives | 158 |
| Ignored Predictions | 367 |
| Precision | 92.54% |
| Recall | 77.93% |
| F1-score | 84.61% |

The metrics are calculated as:

**Precision**

Precision = TP / (TP + FP)

**Recall**

Recall = TP / (TP + FN)

**F1-score**

F1 = 2 × (Precision × Recall) / (Precision + Recall)

These are preliminary results for the car category using the project's custom evaluation procedure. They are not official UA-DETRAC benchmark scores.

### 10.4 Chatbot Validation

The chatbot was tested using session ID 2, corresponding to the completed `MVI_20011` processing session.

The following database-backed results were verified:

| Query | Verified result |
|---|---:|
| Unique tracked vehicles | 148 |
| Total line crossings | 31 |
| Car crossings | 29 |
| Bus crossings | 1 |
| Truck crossings | 1 |
| Entry events | 26 |
| Exit events | 0 |
| Frame-level detection records | 13,127 |

Session validation was also tested:

- Valid session ID 2 successfully started the chatbot.
- Invalid session ID 99999 was rejected with an appropriate error.

The chatbot tests use mocked database query results and do not constitute a full live OpenAI API integration test.

## 11. Automated Testing

Pytest was used to validate the traffic-processing logic, database operations and chatbot tool execution.

**Final test result: 18 passed.**

The implemented tests cover:

1. Vehicle crossing detection.
2. Prevention of repeated counting.
3. Parking classification after the stationary threshold.
4. Prevention of parking classification for moving vehicles.
5. Vehicle entry detection.
6. Vehicle exit detection.
7. Database creation and retrieval operations.
8. Prevention of recounting in the opposite direction.
9. Independent counting of multiple vehicles.
10. Tracking ID extraction across consecutive mocked frames.
11. Chatbot traffic summary tool execution.
12. Chatbot event-count tool execution.
13. Chatbot vehicle-category tool execution.
14. Chatbot total-detections tool execution.
15. Chatbot unique-vehicle-count tool execution.
16. Chatbot current-parking tool execution.
17. Chatbot vehicles-inside tool execution.
18. Handling of unknown chatbot tool names.

Test execution command:

```bash
uv run pytest -v
```

Final result:

```text
18 passed in 6.89s
```

The tracking test uses simulated YOLO results. Chatbot tool tests use mocked database query results and do not call the OpenAI API. These tests validate selected module-level behavior, not exhaustive end-to-end detection, tracking or LLM integration.

## 12. Challenges and Solutions

### Challenge 1: Dataset Annotation Structure

The dataset contained XML annotations rather than directly usable detection labels.

**Solution:** Developed an XML parsing module to extract frame-level vehicle information and bounding boxes.

### Challenge 2: Dataset and YOLO Category Differences

The UA-DETRAC categories differ from the COCO categories used by the pretrained YOLO model.

**Solution:** Documented the category mismatch and restricted the preliminary quantitative detection evaluation to the car category.

### Challenge 3: Maintaining Vehicle Identity

Repeated detections across frames could result in duplicate vehicle counts.

**Solution:** Integrated ByteTrack and maintained a set of already-counted tracking IDs.

### Challenge 4: Tracker State Between Sequences

Persistent tracking can unintentionally carry state between independent video sequences.

**Solution:** Implemented tracker-state reset functionality between sequences while retaining the loaded detection model.

### Challenge 5: Distinguishing Historical and Current Parking Information

A historical parking event does not necessarily mean that a vehicle is currently parked.

**Solution:** Implemented separate analytics for currently parked vehicles and historical parking events.

### Challenge 6: Preventing Chatbot Hallucinations

An LLM may generate unsupported numerical answers if it is not connected to reliable data.

**Solution:** Implemented controlled function calling with predefined database-backed analytics functions.

### Challenge 7: Database Consistency

Traffic events and analytics summaries needed to remain associated with the correct video-processing session.

**Solution:** Introduced session-based storage using SQLite and associated detection records and events with session IDs.

### Challenge 8: Processing Multiple Dataset Sequences

Processing multiple independent sequences requires correct session management and tracker-state handling.

**Solution:** Implemented a batch-processing pipeline with sequence validation, independent sessions, completion tracking and restart handling.

## 13. Limitations

The current implementation has the following limitations:

- The detection model uses pretrained COCO weights and has not been fine-tuned on UA-DETRAC.
- Detection evaluation is limited to the car category and a sampled subset of one sequence.
- The counting line and parking ROI are demonstration configurations and require calibration for different camera views.
- Tracking IDs can change because of occlusion or tracking fragmentation.
- The tracking test does not establish benchmark-level identity consistency.
- Parking detection uses a stationary-duration heuristic and may mistake temporary stops for parking.
- Entry/exit detection currently uses a single horizontal boundary.
- The current entry/exit logic does not support repeated trips by the same tracking ID.
- Zero exit events in the evaluated sequence should not be interpreted as proof that the system works for every exit scenario.
- The system does not currently calculate vehicle speed or perform complete multi-camera tracking.
- The 18 automated tests cover selected traffic logic, database operations and chatbot tool dispatch, not every end-to-end component.
- Full dataset processing results demonstrate successful execution and storage, not model accuracy across all frames.

## 14. Future Enhancements

Possible improvements include:

- Fine-tuning YOLO on UA-DETRAC annotations.
- Evaluating all supported vehicle categories with an explicit class-mapping strategy.
- Implementing more robust tracking evaluation and ID-switch analysis.
- Using configurable polygon-based parking regions.
- Improving parking detection with longer observation histories.
- Supporting multiple entry and exit boundaries.
- Supporting repeated entry and exit events.
- Adding speed estimation and congestion analysis.
- Adding integration tests for detection, tracking and live chatbot interactions.
- Supporting multiple cameras and concurrent video sessions.
- Adding downloadable analytics reports and historical comparisons.

## 15. Conclusion

The project demonstrates an end-to-end vehicle intelligence pipeline integrating object detection, multi-object tracking, traffic event processing, database storage, conversational AI and dashboard visualization.

YOLO11n and ByteTrack provide the computer-vision foundation, while custom Python modules implement counting, parking and entry/exit logic.

SQLite stores the resulting observations and events. GPT-4o-mini uses controlled function calling to retrieve database-backed analytics and respond to natural-language questions.

The completed implementation processed all 100 available UA-DETRAC sequences, covering 140,131 frames, and stored the resulting analytics in 100 completed database sessions.

The project also includes preliminary detection evaluation, an individual sequence analytics demonstration, session-aware chatbot validation and an automated test suite with 18 passing tests.

The modular architecture provides a foundation for further development into a more comprehensive intelligent traffic monitoring system.