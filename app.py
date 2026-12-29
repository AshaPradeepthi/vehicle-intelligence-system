import json
import sqlite3
import zipfile
from pathlib import Path
from contextlib import closing

import pandas as pd
import streamlit as st

from src.database.db_manager import DatabaseManager
from src.chatbot.traffic_chatbot import TrafficChatbot


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Traffic Analytics Dashboard",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 AI-Powered Vehicle Intelligence System")
st.caption(
    "Vehicle detection, tracking, parking and conversational traffic analytics"
)


# --------------------------------------------------
# 2. DATABASE CONNECTION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "traffic_analytics_final.db"
DB_ARCHIVE_PATH = DATA_DIR / "traffic_analytics_deploy.zip"

# Ensure the data directory exists.
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Restore the deployment database if it is missing or incomplete.
if DB_ARCHIVE_PATH.exists():

    with zipfile.ZipFile(DB_ARCHIVE_PATH, "r") as archive:

        db_info = archive.getinfo("traffic_analytics_final.db")

        if (
            not DB_PATH.exists()
            or DB_PATH.stat().st_size != db_info.file_size
        ):
            print("Restoring database from deployment archive...")
            archive.extract(db_info, path=DATA_DIR)
            print("Database restored successfully.")

elif not DB_PATH.exists():

    raise FileNotFoundError(
        "Database not found. Expected traffic_analytics_final.db "
        "or traffic_analytics_deploy.zip inside the data directory."
    )

# Initialize the database connection.
db = DatabaseManager(db_path=str(DB_PATH))

# --------------------------------------------------
# 3. DATABASE QUERY HELPER
# --------------------------------------------------

def fetch_data(query, params=None):
    """Execute a SQL query and return results as a DataFrame."""

    with closing(sqlite3.connect(DB_PATH)) as connection:
        return pd.read_sql_query(
            query,
            connection,
            params=params
        )

# --------------------------------------------------
# 4. GET COMPLETED VIDEO SESSIONS
# --------------------------------------------------

sessions = fetch_data("""
    SELECT
        session_id,
        sequence_id,
        total_frames,
        start_time,
        status
    FROM video_sessions
    WHERE status IN ('completed', 'partial')
    ORDER BY session_id DESC
""")

if sessions.empty:
    st.warning(
        "No completed video-processing sessions were found. "
        "Run the traffic analytics pipeline first."
    )
    st.stop()


# --------------------------------------------------
# 5. SESSION SELECTION
# --------------------------------------------------

session_options = {
    f"Session {row.session_id} - {row.sequence_id}":
    int(row.session_id)
    for row in sessions.itertuples()
}

selected_session_label = st.sidebar.selectbox(
    "Select Video Session",
    options=list(session_options.keys())
)

session_id = session_options[selected_session_label]

selected_session = sessions[
    sessions["session_id"] == session_id
].iloc[0]

st.sidebar.markdown("---")
st.sidebar.write(f"**Sequence:** {selected_session['sequence_id']}")
st.sidebar.write(f"**Frames processed:** {selected_session['total_frames']}")
st.sidebar.write(f"**Status:** {selected_session['status']}")


# --------------------------------------------------
# 6. LOAD ANALYTICS SUMMARY
# --------------------------------------------------

summary_data = fetch_data("""
    SELECT summary_json
    FROM traffic_summaries
    WHERE session_id = ?
    ORDER BY summary_id DESC
    LIMIT 1
""", (session_id,))

if summary_data.empty:
    st.warning("No analytics summary is available for this session.")
    st.stop()

summary = json.loads(summary_data.iloc[0]["summary_json"])


# --------------------------------------------------
# 7. LOAD DATABASE COUNTS
# --------------------------------------------------

detection_data = fetch_data("""
    SELECT COUNT(*) AS total
    FROM detections
    WHERE session_id = ?
""", (session_id,))

total_detection_records = int(
    detection_data.iloc[0]["total"]
)

event_data = fetch_data("""
    SELECT
        event_id,
        track_id,
        vehicle_type,
        event_type,
        frame_number,
        event_time
    FROM vehicle_events
    WHERE session_id = ?
    ORDER BY event_id DESC
""", (session_id,))


# --------------------------------------------------
# 8. TRAFFIC OVERVIEW
# --------------------------------------------------

st.header("Traffic Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Unique Tracker IDs",
    summary.get("total_detected_vehicles", 0)
)

col2.metric(
    "Line Crossings",
    summary.get("total_line_crossings", 0)
)

col3.metric(
    "Total Entries",
    summary.get("total_entries", 0)
)

col4.metric(
    "Total Exits",
    summary.get("total_exits", 0)
)

st.caption(
    f"Database contains {total_detection_records:,} "
    "frame-level tracked vehicle records. "
    "This is different from the number of unique tracker IDs."
)


# --------------------------------------------------
# 9. VEHICLE ANALYTICS
# --------------------------------------------------

st.divider()
st.header("Vehicle Category Analytics")

category_counts = summary.get(
    "vehicle_category_counts", {}
)

if category_counts:

    category_df = pd.DataFrame(
        list(category_counts.items()),
        columns=["Vehicle Type", "Line Crossings"]
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Category-wise Line Crossings")
        st.bar_chart(
            category_df.set_index("Vehicle Type")
        )

    with col2:
        st.subheader("Category Details")
        st.dataframe(
            category_df,
            use_container_width=True,
            hide_index=True
        )

    st.info(
        "These category counts represent vehicles that crossed "
        "the configured virtual counting line, not every vehicle "
        "detected in the video."
    )

else:
    st.info("No vehicle category counts are available.")


# --------------------------------------------------
# 10. PARKING ANALYTICS
# --------------------------------------------------

st.divider()
st.header("Parking Analytics")

parked_col1, parked_col2 = st.columns(2)

parked_col1.metric(
    "Currently Parked",
    summary.get("currently_parked_vehicles", 0)
)

parked_col2.metric(
    "Ever Parked",
    summary.get("total_vehicles_ever_parked", 0)
)


# --------------------------------------------------
# 11. ENTRY AND EXIT ANALYTICS
# --------------------------------------------------

st.divider()
st.header("Entry and Exit Analytics")

entry_col1, entry_col2, entry_col3 = st.columns(3)

entry_col1.metric(
    "Vehicles Entered",
    summary.get("total_entries", 0)
)

entry_col2.metric(
    "Vehicles Exited",
    summary.get("total_exits", 0)
)

entry_col3.metric(
    "Currently Inside",
    summary.get("vehicles_currently_inside", 0)
)


# --------------------------------------------------
# 12. TRAFFIC EVENT HISTORY
# --------------------------------------------------

st.divider()
st.header("Traffic Event History")

if not event_data.empty:

    event_filter = st.selectbox(
        "Filter Events",
        [
            "All Events",
            "entry",
            "exit",
            "line_crossing",
            "parked"
        ]
    )

    if event_filter != "All Events":
        displayed_events = event_data[
            event_data["event_type"] == event_filter
        ]
    else:
        displayed_events = event_data

    st.dataframe(
        displayed_events,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Showing {len(displayed_events)} of "
        f"{len(event_data)} recorded events."
    )

else:
    st.info("No traffic events have been recorded.")


# --------------------------------------------------
# 13. AI TRAFFIC CHATBOT
# --------------------------------------------------

st.divider()
st.header("🤖 AI Traffic Analytics Chatbot")

st.write(
    "Ask questions about vehicle counts, parking, entries, "
    "exits and traffic activity stored in the database."
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}

if session_id not in st.session_state.chat_history:
    st.session_state.chat_history[session_id] = []

# Display previous messages for the selected session.
for message in st.session_state.chat_history[session_id]:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


question = st.chat_input(
    "Ask a question about the traffic data..."
)

if question:

    st.session_state.chat_history[session_id].append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Analysing traffic data..."):

            try:
                chatbot = TrafficChatbot(
                    session_id=session_id,
                    db_path=str(DB_PATH)
                )

                answer = chatbot.ask(question)

                if not answer:
                    answer = "I could not generate an answer."

            except Exception as error:
                answer = (
                    "Unable to process the question. "
                    f"Error: {error}"
                )

            st.markdown(answer)

    st.session_state.chat_history[session_id].append({
        "role": "assistant",
        "content": answer
    })


# --------------------------------------------------
# 13. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Powered Vehicle Detection, Tracking and "
    "Conversational Traffic Analytics System"
)