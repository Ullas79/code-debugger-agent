# AI Coding Assistant - VS Code Extension

An AI-powered VS Code extension designed to help you debug Python scripts directly within your editor. It works in conjunction with the [Code Debugger Agent](https://github.com/your-username/code-debugger-agent) backend.

## 🚀 Features

- **Debug File Command:** Launch an AI-led debugging session for your current Python script.
- **Context-Aware Debugging:** The assistant understands your project structure and dependencies.
- **Real-time Interaction:** Communicates with a FastAPI backend to provide intelligent patches.

## 🛠️ Installation

1. **Prerequisites:**
   - [VS Code](https://code.visualstudio.com/) version 1.87.0 or higher.
   - [Node.js](https://nodejs.org/) and `npm` installed.
2. **Setup:**
   ```bash
   cd ai-coding-assistant
   npm install
   ```
3. **Compile:**
   ```bash
   npm run compile
   ```
4. **Run:**
   - Open this folder in VS Code.
   - Press `F5` to open a new Extension Development Host window with the extension enabled.

## ⚙️ Configuration

Make sure your backend server is running (usually at `http://localhost:8000`). The extension communicates with the backend via `axios`.

## 📄 License

MIT License
