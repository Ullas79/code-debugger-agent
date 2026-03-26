# Code Debugger Agent & AI Coding Assistant

An intelligent, full-stack AI Coding Assistant designed to automatically debug Python scripts, understand project context, and provide seamless interaction via a VS Code extension and a powerful Python backend agent.

## 🚀 Features

- **Automated Code Debugging:** Utilizes LangChain and OpenAI-compatible models (like Mistral via OpenRouter) to automatically identify and patch bugs in your code.
- **Advanced Agent Tools:** Includes custom tools for:
  - Code Execution (`CodeExecutorTool`)
  - File Reading & Writing (`FileReaderTool`, `FileWriterTool`)
  - Intelligent Code Patching (`PatchTool`)
  - AST-based Variable Renaming (`RenameTool`)
- **VS Code Integration:** Comes with a native VS Code extension (`ai-coding-assistant`) to interact directly within your development environment.
- **REST API Backend:** A FastAPI-driven server (`code-debugger-agent`) to handle agent execution and debugging tasks asynchronously.

## 📁 Repository Structure

```text
├── ai-coding-assistant/       # The VS Code extension (TypeScript/Node.js)
├── code-debugger-agent/       # The Python LangChain agent & FastAPI server
└── README.md                  # This documentation file
```

## 🛠️ Installation & Setup

### 1. Python Backend Agent (`code-debugger-agent`)

This component requires Python 3.9+.

```bash
cd code-debugger-agent
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install langchain fastapi pydantic python-dotenv
```

Set up your environment variables. Create a `.env` file in `code-debugger-agent/`:
```env
OPENROUTER_API_KEY=your_api_key_here
```

Run the backend server:
```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

### 2. VS Code Extension (`ai-coding-assistant`)

Ensure you have Node.js and npm installed.

```bash
cd ai-coding-assistant
npm install
npm run compile
```

To run the extension, open the `ai-coding-assistant` folder in VS Code and press `F5` to launch a new Extension Development Host window.

## 🧠 How it Works

The backend utilizes a **LangChain ReAct Agent** with access to a specific suite of file manipulation and execution tools. When a request is made to debug a file, the agent:
1. **Reads** the target file.
2. **Executes** the code to reproduce the error or gather stdout/stderr.
3. **Thinks** through the stack trace and logically traces the bug.
4. **Patches/Edits** the file directly to fix the issue using standard diffing.
5. Verifies the fix by executing it again.

## 📄 License

This project is licensed under the MIT License.