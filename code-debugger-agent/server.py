# server.py

import asyncio
from fastapi import FastAPI
from pydantic import BaseModel

# Import our reusable agent creation function from main.py
from main import create_debugging_agent

# Initialize the FastAPI app
app = FastAPI(
    title="AI Coding Assistant Server",
    description="An API server for the AI Coding Assistant.",
    version="1.0.0",
)

# Define the data model for incoming requests to ensure type safety
class DebugRequest(BaseModel):
    file_path: str

# Define a root endpoint for simple health checks
@app.get("/")
def read_root():
    return {"status": "AI assistant server is online"}

# Define the main /debug endpoint
@app.post("/debug")
async def debug_code_endpoint(request: DebugRequest):
    """
    Receives a file path, runs the debugging agent on it,
    and returns the corrected code.
    """
    print(f"Received request to debug file: {request.file_path}")
    
    # Create the agent executor
    agent_executor = create_debugging_agent(request.file_path)
    
    # LangChain's .invoke is synchronous, so we run it in a separate
    # thread to avoid blocking the asynchronous FastAPI server.
    result = await asyncio.to_thread(
        agent_executor.invoke, 
        {"input": f"Debug the python script at {request.file_path}"}
    )

    # Return the agent's final output
    return {"corrected_code": result['output']}