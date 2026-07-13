# Inline Edit (Copilot-style) Design

## Goal
Implement a Copilot-style inline edit feature in the VS Code extension where users can highlight code, press a shortcut (e.g., `Ctrl+Shift+I`), input an instruction, and have the AI modify the code in-place.

## Architecture
The feature involves both the VS Code extension frontend and the Python backend.

1.  **Frontend (VS Code Extension):**
    *   Register a new command: `ai-assistant.inlineEdit`.
    *   Bind a default shortcut (e.g., `Ctrl+Shift+I`).
    *   When triggered, get the user's current selection in the active editor. If there's no selection, optionally use the whole file or the current line.
    *   Prompt the user for an instruction using `vscode.window.showInputBox`.
    *   Show a progress indicator.
    *   Send a request to the backend with the file path, the selected text, the line range, and the user's instruction.
    *   Receive the modified code from the backend.
    *   Apply the modified code to the editor using a `WorkspaceEdit` to replace the selected range.

2.  **Backend (Python FastAPI):**
    *   Add a new endpoint `/inline-edit` to handle these specific, scoped requests.
    *   The payload should include: `file_path`, `instruction`, `selected_text`, `start_line`, `end_line`.
    *   Create a new prompt template specifically for inline edits. The prompt needs to instruct the LLM to *only* return the modified block of code, not the whole file, and without conversational filler.
    *   The backend doesn't necessarily need the full `AgentExecutor` with file read/write tools for this specific endpoint, as it's a direct transformation task. A simple LLM chain might be sufficient and faster. We will use a direct LLM call to modify the snippet.

## Data Flow
1.  User selects code and triggers command.
2.  VS Code prompts for instruction.
3.  Extension sends POST request to `/inline-edit`.
4.  Backend formats prompt with instruction and code snippet.
5.  Backend calls LLM (Mistral via OpenRouter).
6.  Backend extracts the code block from the LLM response.
7.  Backend sends modified snippet back to Extension.
8.  Extension replaces the selected text in the editor.

## Error Handling
*   **Extension:** Handle network errors gracefully, showing a notification if the server is unreachable. Handle cases where no text is selected or the instruction is empty.
*   **Backend:** Handle API errors from OpenRouter. Ensure the LLM response is robustly parsed to extract just the code.

## Testing Strategy
*   **Backend:** Write unit tests for the `/inline-edit` endpoint using `TestClient` from FastAPI, mocking the LLM response.
*   **Frontend:** Manual testing within VS Code Extension Development Host to ensure the UI flow, input box, and text replacement work smoothly.