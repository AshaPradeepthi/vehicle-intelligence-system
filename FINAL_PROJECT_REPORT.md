# Final Project Report

# AI-Powered Vehicle Detection, Tracking and Conversational Traffic Analytics System

## 1. Project Overview

This project implements an AI-powered traffic analytics system that detects vehicles in video footage, tracks their movement, counts line crossings, identifies potential parking activity, monitors entry and exit events, and provides traffic information through a conversational AI chatbot.

The system combines computer vision, object tracking, event processing, database management, and Large Language Model (LLM) function calling.

The chatbot retrieves information from the database through predefined analytics functions. This ensures that numerical answers are based on recorded traffic data rather than generated or assumed values.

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

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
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

The XML annotations provide bounding-box coordinates and vehicle attributes.

### 4.2 Dataset Processing

The XML annotations were parsed to extract:

- Frame numbers
- Vehicle IDs
- Vehicle categories
- Bounding-box coordinates
- Ignored regions

OpenCV was used to load and visualize the corresponding images.

A sample ground-truth visualization was generated to verify that the extracted annotations correctly correspond to the vehicles in the image.

### 4.3 Dataset and Model Compatibility

The pretrained YOLO model uses COCO class labels, whereas UA-DETRAC uses its own annotation categories.

For the current implementation, the detector filters the COCO classes:

- Car
- Bus
- Truck

The model was not fine-tuned on UA-DETRAC. Therefore, the pretrained model's predictions are not treated as a perfect category mapping to all UA-DETRAC categories.

The quantitative detection evaluation described below focuses on the car category.

## 5. System Architecture

The system follows a modular processing pipeline.

```text
              Traffic Video
                    |
                    v
          Vehicle Detection
              YOLO11n
                    |
                    v
           Vehicle Tracking
              ByteTrack
                    |
                    v
          Traffic Event Processing
          /         |          \
         v          v           v
      Counting    Parking    Entry / Exit
          \         |          /
           \        |         /
                    v
             SQLite Database
                    |
                    v
           Analytics Query Layer
                    |
                    v
             OpenAI GPT-4o-mini
              Function Calling
                    |
                    v
          Conversational Chatbot
                    |
                    v
           Streamlit Dashboard
```

## 6. Implementation Details

### 6.1 Vehicle Detection

YOLO11n was used for vehicle detection.

The detector processes individual video frames and extracts:

- Vehicle class
- Confidence score
- Bounding-box coordinates

The detection output is represented using the following information:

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
- Uses previous tracking information to associate detections.
- Maintains vehicle identity during short-term detection variations where possible.

The tracker uses persistent tracking across frames.

Tracking IDs are scoped to a video-processing session. They should not be interpreted as permanent real-world vehicle identities.

### 6.3 Vehicle Counting

A virtual horizontal counting line was implemented.

The bottom-centre point of each vehicle's bounding box is used to determine its position relative to the line.

The system compares the previous and current positions to identify a crossing.

A set of already-counted tracking IDs prevents the same tracking ID from being counted repeatedly.

The counter maintains:

- Total line crossings
- Category-wise crossing counts
- Counted tracking IDs

The current implementation counts each tracking ID only once, regardless of crossing direction.

### 6.4 Parking Detection

Parking detection uses a configurable rectangular region of interest (ROI).

The system monitors the vehicle's position within the ROI and calculates its movement between consecutive observations.

If the vehicle remains sufficiently stationary inside the ROI for the configured duration, it is classified as parked.

The implementation maintains:

- Currently parked tracking IDs
- Historical parked tracking IDs
- Stationary duration
- Current parked count
- Total vehicles ever classified as parked

The current demonstration uses a five-second stationary threshold and a predefined ROI.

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

The current implementation supports one entry and one exit event per tracking ID. The boundary direction must be configured according to the camera's actual orientation.

### 6.6 Traffic Analytics

The analytics module combines information from the counting, parking, and entry/exit modules.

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

The system distinguishes between unique tracker IDs, line-crossing events, and frame-level detection records.

These represent different measurements and should not be treated as interchangeable.

## 7. Database Design

SQLite was used to persist traffic information.

The implementation contains the following main tables:

### 7.1 video_sessions

Stores video-processing session information.

Important fields include:

- Session ID
- Video or sequence name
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

Stores the final analytics summary for a completed processing session.

The summary is stored as structured JSON.

### 7.5 Database Validation

The database was verified after processing 300 frames.

The following records were retrieved successfully:

- 1 completed video session
- 5,947 frame-level tracked vehicle records
- 13 entry events
- 15 line-crossing events
- 1 parking event

The final analytics summary was also successfully stored and retrieved.

## 8. Conversational AI Chatbot

An LLM-powered chatbot was implemented using the OpenAI API and GPT-4o-mini.

The chatbot accepts natural-language questions and retrieves relevant information through predefined function calls.

### 8.1 Available Analytics Functions

The chatbot can retrieve:

- Complete traffic summaries
- Event counts
- Vehicle category counts
- Total frame-level detection records
- Currently parked vehicle count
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

It does not rely on the LLM to calculate or invent traffic statistics.

If a requested metric is unavailable, the chatbot communicates that the information is not available in the current dataset or analytics functions.

For example, average vehicle speed is not currently calculated, so the chatbot does not invent an average speed.

### 8.4 Example Questions

- How many vehicles crossed the line?
- How many cars, buses and trucks crossed the line?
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

The dashboard also allows the user to select a completed video-processing session.

## 10. Experimental Results

### 10.1 Detection Evaluation

Detection evaluation was performed on sequence `MVI_20011`.

The evaluation sampled every tenth annotated frame.

A total of 67 frames were evaluated.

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

### 10.2 Tracking and Traffic Analytics

The integrated pipeline was executed on 300 frames.

| Metric | Result |
|---|---:|
| Frames processed | 300 |
| Unique tracker IDs observed | 86 |
| Frame-level tracked vehicle records | 5,947 |
| Total line crossings | 15 |
| Car line crossings | 13 |
| Bus line crossings | 1 |
| Truck line crossings | 1 |
| Entry events | 13 |
| Exit events | 0 |
| Vehicles currently inside | 13 |
| Currently parked vehicles | 0 |
| Vehicles ever classified as parked | 1 |
| Most frequent crossing category | Car |

The number of unique tracker IDs is not necessarily the number of unique physical vehicles because tracking fragmentation and ID reassignment can occur.

### 10.3 Chatbot Validation

The chatbot was tested with different natural-language questions.

| Question | Expected database-backed answer |
|---|---|
| How many vehicles crossed the line? | 15 |
| How many cars crossed the line? | 13 |
| How many buses crossed the line? | 1 |
| How many trucks crossed the line? | 1 |
| How many vehicles are currently parked? | 0 |
| How many vehicles were ever parked? | 1 |
| How many vehicles are currently inside? | 13 |

The chatbot also correctly indicated that average vehicle speed was unavailable instead of generating an unsupported value.

## 11. Automated Testing

Pytest was used to validate the traffic-processing logic and database operations.

The implemented tests cover:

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
15. Chatbot current-parking tool execution.
16. Chatbot vehicles-inside tool execution.
17. Handling of unknown chatbot tool names.

Test execution command:

`uv run pytest tests/test_traffic_logic.py -v`

Result: 17 tests passed.

The tracking test uses simulated YOLO results. Chatbot tool tests use mocked database query results and do not call the OpenAI API. These tests validate selected module-level behavior, not exhaustive end-to-end tracking or LLM integration.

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

### Challenge 4: Distinguishing Historical and Current Parking Information

A historical parking event does not necessarily mean that a vehicle is currently parked.

**Solution:** Implemented separate queries for currently parked vehicles and historical parking events.

### Challenge 5: Preventing Chatbot Hallucinations

An LLM may generate unsupported numerical answers if it is not connected to reliable data.

**Solution:** Implemented controlled function calling with predefined database-backed analytics functions.

### Challenge 6: Database Consistency

Traffic events and analytics summaries needed to remain associated with the correct video-processing session.

**Solution:** Introduced session-based storage using SQLite and associated detection records and events with session IDs.

## 13. Limitations

The current implementation has the following limitations:

- The detection model uses pretrained COCO weights and has not been fine-tuned on UA-DETRAC.
- Detection evaluation is limited to the car category and a sampled subset of one sequence.
- The counting line and parking ROI are demonstration configurations and require calibration for different camera views.
- Tracking IDs can change because of occlusion or tracking fragmentation.
- Parking detection uses a stationary-duration heuristic and may mistake temporary stops for parking.
- Entry/exit detection currently uses a single horizontal boundary.
- The current entry/exit logic does not support repeated trips by the same tracking ID.
- Zero exit events in the evaluated sequence should not be interpreted as proof that the system works for every exit scenario.
- The system does not currently calculate vehicle speed or perform complete multi-camera tracking.
- The 17 automated tests cover traffic logic and database operations, not every end-to-end component.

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
- Adding more comprehensive integration tests for detection, tracking, and chatbot tools.
- Supporting multiple cameras and concurrent video sessions.
- Adding downloadable analytics reports and historical comparisons.
- The existing integration-testing item can remain, since comprehensive end-to-end tests are still not present.

## 15. Conclusion

The project demonstrates an end-to-end vehicle intelligence pipeline integrating object detection, multi-object tracking, traffic event processing, database storage, conversational AI, and dashboard visualization.

YOLO11n and ByteTrack provide the computer-vision foundation, while custom Python modules implement counting, parking, and entry/exit logic.

SQLite stores the resulting observations and events. GPT-4o-mini uses controlled function calling to retrieve database-backed analytics and respond to natural-language questions.

The completed implementation was tested on a 300-frame traffic sequence, generated traffic analytics, persisted the results, and successfully provided conversational responses through the chatbot and Streamlit dashboard.

The project provides a modular foundation for further development into a more comprehensive intelligent traffic monitoring system.