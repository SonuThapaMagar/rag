import os
from datetime import datetime,timezone
from pymongo import MongoClient,UpdateOne
from dotenv import load_dotenv

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
    SystemMessage
)

load_dotenv()

client=MongoClient(os.getenv("MONGODB_URI"))
db=client["rag_database"]
collection=db["chat_history"]
collection.create_index([("thread_id",1),("message_id",1)],unique=True)

def parse_message(message,thread_id):
    if isinstance(message,HumanMessage):
        role="Human"
    elif isinstance(message,AIMessage):
        role="assistant"
    elif isinstance(message,ToolMessage):
        role="tool"
    elif isinstance(message,SystemMessage):
        role="system"
    else:
        role="unknown"

    document={
        "thread_id":thread_id,
        "message_id":message.id,
        "role":role,
        "message_type":message.__class__.__name__,
        "content":message.content,
        "created_at":datetime.now(timezone.utc)
    }

    if isinstance(message,AIMessage):
        document["tool_calls"]=message.tool_calls

    if isinstance(message,ToolMessage):
        document["tool_name"]=message.tool_calls

    if isinstance(message,ToolMessage):
        document["tool_name"]=message.name
        document["tool_call_id"]=message.tool_call_id

    return document


def save_messages(messages,thread_id):
    operations=[]
    for message in messages:
        document=parse_message(message,thread_id)
        operations.append(
            UpdateOne(
                {
                        "thread_id":thread_id,
                        "message_id":message.id
                },
                {
                        "$setOnInsert":document
                },
                upsert=True
            )
        )
    if operations:
        collection.bulk_write(operations)
        print(f"Saved {len(operations)} messages to MongoDB")
            