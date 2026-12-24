
import os
import json
import argparse

from openai import OpenAI
from dotenv import load_dotenv

from src.database.analytics_queries import AnalyticsQueries
from src.database.db_manager import DatabaseManager


# Load API key from the .env file.
load_dotenv()


class TrafficChatbot:

    def __init__(self, session_id=1, db_path="data/traffic_analytics_final.db"):

        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found. "
                "Please configure it in your .env file."
            )

        self.client = OpenAI(api_key=api_key)

        self.queries = AnalyticsQueries(
            session_id=session_id, db_path=db_path
        )

        self.model = "gpt-4o-mini"

        # Define the tools available to the LLM.
        self.tools = [

            {
                "type": "function",
                "function": {
                    "name": "get_traffic_summary",
                    "description": (
                        "Retrieve the complete traffic analytics "
                        "summary for the selected video session."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": False
                    },
                    "strict": True
                }
            },

            {
                "type": "function",
                "function": {
                    "name": "get_event_count",
                    "description": (
                        "Get the number of recorded events "
                        "of a specified type."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "event_type": {
                                "type": "string",
                                "enum": [
                                    "entry",
                                    "exit",
                                    "line_crossing",
                                    "parked"
                                ]
                            }
                        },
                        "required": ["event_type"],
                        "additionalProperties": False
                    },
                    "strict": True
                }
            },

            {
                "type": "function",
                "function": {
                    "name": "get_vehicle_category_counts",
                    "description": (
                        "Get vehicle category counts from "
                        "the traffic line-crossing analytics."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": False
                    },
                    "strict": True
                }
            },

            {
                "type": "function",
                "function": {
                    "name": "get_total_detections",
                    "description": (
                        "Get the total number of tracked "
                        "vehicle detection records stored "
                        "in the database."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": False
                    },
                    "strict": True
                }
            },

            {
                "type": "function",
                "function": {
                    "name": "get_unique_vehicle_count",
                    "description": (
                    "Get the number of unique vehicles detected, "
                        "based on unique tracker IDs. Use this tool "
                        "when asked how many unique vehicles were detected. "
                        "Do not use total frame-level detection records."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": False
                    },
                    "strict": True
                }
            },

            {
                "type": "function",
                "function" : {
                    "name": "get_currently_parked_count",
                    "description": "Get the number of vehicles currently parked.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": False
                    },
                    "strict": True
                }
            },

            {
                "type": "function",
                "function": {
                    "name": "get_vehicles_inside",
                    "description": "Get the current number of vehicles inside the monitored region.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": False
                    },
                    "strict": True
                }
            }
        ]

    # Execute only the database functions defined above.
    def execute_tool(self, tool_name, arguments):

        if tool_name == "get_traffic_summary":

            return self.queries.get_summary()

        elif tool_name == "get_event_count":

            return {
                "event_type": arguments["event_type"],
                "count": self.queries.get_event_count(
                    arguments["event_type"]
                )
            }

        elif tool_name == "get_vehicle_category_counts":

            return self.queries.get_vehicle_category_counts()

        elif tool_name == "get_total_detections":

            return self.queries.get_total_detections()

        elif tool_name == "get_unique_vehicle_count":

            return self.queries.get_unique_vehicle_count()

        elif tool_name == "get_currently_parked_count":

            return self.queries.get_currently_parked_count()

        elif tool_name == "get_vehicles_inside":

            return self.queries.get_vehicles_inside()



        return {"error": "Unknown tool requested."}



    # Process the user's natural-language question.
    def ask(self, question):

        messages = [

            {
                "role": "system",
                "content": (
                    "You are an AI-powered traffic analytics assistant. "
                    "Answer questions using the database tools provided. "
                    "Never invent traffic counts or statistics. "
                    "If database information is unavailable, say so. "
                    "Clearly distinguish line-crossing counts from "
                    "total detection records and unique tracker IDs. "
                    "The vehicle category counts represent line crossings, "
                    "not all vehicles detected in the video."
                )
            },

            {
                "role": "user",
                "content": question
            }
        ]

        # First LLM call: understand the question and select a tool.
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=self.tools,
            tool_choice="auto"
        )

        message = response.choices[0].message

        # Continue if the model requests a database tool.
        if message.tool_calls:

            messages.append(message)

            for tool_call in message.tool_calls:

                tool_name = tool_call.function.name

                arguments = json.loads(
                    tool_call.function.arguments
                )

                # Execute the selected database function.
                result = self.execute_tool(
                    tool_name,
                    arguments
                )

                # Return the real database result to the LLM.
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result)
                })

            # Second LLM call: formulate the final answer.
            final_response = self.client.chat.completions.create(
                model=self.model,
                messages=messages
            )

            return final_response.choices[0].message.content

        return message.content


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="AI-powered traffic analytics chatbot"
    )

    parser.add_argument(
        "--session-id",
        type=int,
        required=True,
        help="Database session ID to query"
    )

    args = parser.parse_args()

    db_path = "data/traffic_analytics_final.db"

    db = DatabaseManager(db_path=db_path)
    session = db.get_session(args.session_id)

    if session is None:
        parser.error(f"Session ID {args.session_id} does not exist.")

    if session["status"] != "completed":
        parser.error(
            f"Session {args.session_id} is not completed. "
            f"Current status: {session['status']}"
        )

    chatbot = TrafficChatbot(
        session_id=args.session_id,
        db_path=db_path
    )

    print("\nAI TRAFFIC ANALYTICS CHATBOT")
    print("============================")
    print(f"Selected session ID: {args.session_id}")
    print(f"Sequence ID: {session['sequence_id']}")
    print(f"Session status: {session['status']}")

    while True:
        question = input("\nAsk a traffic question (type exit to quit): ")

        if question.lower().strip() == "exit":
            print("Exiting chatbot.")
            break

        try:
            answer = chatbot.ask(question)
            print(f"\nChatbot: {answer}")
        except Exception as error:
            print(f"\nError: {error}")
