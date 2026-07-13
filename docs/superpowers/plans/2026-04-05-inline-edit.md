# Inline Edit Feature Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Copilot-style inline edit feature to the VS Code extension that allows users to modify selected code in place using an AI prompt.

**Architecture:** We will create a new `/inline-edit` endpoint on the FastAPI backend that takes selected code and an instruction, uses a direct LLM chain (bypassing the slow ReAct agent loop), and returns the modified snippet. The VS Code extension will register a new command (`ai-assistant.inlineEdit`) mapped to `Ctrl+Shift+I` (on Windows/Linux) or `Cmd+Shift+I` (on Mac), prompt for user input, and replace the selected text with the result.

**Tech Stack:** Python, FastAPI, LangChain, TypeScript, VS Code API

---

### Task 1: Implement the Backend `/inline-edit` Endpoint

**Files:**
- Create: `code-debugger-agent/inline_edit.py`
- Modify: `code-debugger-agent/server.py:10-39`

- [ ] **Step 1: Create the LLM chain for inline editing**

Create a new file `code-debugger-agent/inline_edit.py` with the following content:

```python
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

def run_inline_edit(file_path: str, selected_text: str, instruction: str) -> str:
    """
    Runs a direct LLM call to modify a specific code snippet based on an instruction.
    """
    api_key_env = os.getenv("OPENROUTER_API_KEY")

    llm = ChatOpenAI(
        model="mistralai/mistral-7b-instruct:free",
        api_key=api_key_env,
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
    )

    template = """
    You are an expert coding assistant. The user wants to modify a specific snippet of code from the file '{file_path}'.
    
    Here is the original snippet:
    ```
    {selected_text}
    ```

    Instruction:
    {instruction}

    Please rewrite the snippet to fulfill the instruction. 
    IMPORTANT: 
    1. Only return the modified code block. Do NOT include any explanations, greetings, or conversational filler.
    2. Format your response as a markdown code block (e.g., ```python\n...\n```).
    3. Keep the original indentation level if possible.
    """
    
    prompt = PromptTemplate.from_template(template)
    chain = prompt | llm
    
    response = chain.invoke({
        "file_path": file_path,
        "selected_text": selected_text,
        "instruction": instruction
    })
    
    return response.content
```

- [ ] **Step 2: Add the endpoint to `server.py`**

Modify `code-debugger-agent/server.py` to import and use the new function.

Add the `InlineEditRequest` model below `DebugRequest`:

```python
class InlineEditRequest(BaseModel):
    file_path: str
    selected_text: str
    instruction: str
    start_line: int
    end_line: int
```

Import `run_inline_edit` at the top:
```python
from inline_edit import run_inline_edit
```

Add the endpoint below `debug_code_endpoint`:

```python
@app.post("/inline-edit")
async def inline_edit_endpoint(request: InlineEditRequest):
    """
    Receives a code snippet and an instruction, and returns the modified code.
    """
    print(f"Received request for inline edit in: {request.file_path}")
    
    # Run the LLM chain in a separate thread
    result = await asyncio.to_thread(
        run_inline_edit,
        request.file_path,
        request.selected_text,
        request.instruction
    )

    return {"corrected_code": result}
```

- [ ] **Step 3: Run the backend server to verify it starts**

Run: `cd code-debugger-agent && uvicorn server:app --host 0.0.0.0 --port 8000 --reload`
Expected: Server starts successfully on port 8000. (You can stop it with Ctrl+C).

- [ ] **Step 4: Commit**

```bash
git add code-debugger-agent/inline_edit.py code-debugger-agent/server.py
git commit -m "feat: add /inline-edit endpoint to backend"
```

---

### Task 2: Implement the VS Code Extension Command

**Files:**
- Modify: `ai-coding-assistant/package.json:15-30`
- Modify: `ai-coding-assistant/src/extension.ts:1-55`

- [ ] **Step 1: Register the command and shortcut in `package.json`**

Modify `ai-coding-assistant/package.json` to add the new command and its keybinding. 
Find the `contributes` section and update it:

```json
  "contributes": {
    "commands": [
      {
        "command": "ai-assistant.debugFile",
        "title": "AI Assistant: Debug Current File"
      },
      {
        "command": "ai-assistant.inlineEdit",
        "title": "AI Assistant: Inline Edit"
      }
    ],
    "keybindings": [
      {
        "command": "ai-assistant.inlineEdit",
        "key": "ctrl+shift+i",
        "mac": "cmd+shift+i",
        "when": "editorTextFocus"
      }
    ]
  },
```

- [ ] **Step 2: Add the `inlineEdit` command logic to `extension.ts`**

Open `ai-coding-assistant/src/extension.ts` and add the new command registration inside the `activate` function, right below the existing `ai-assistant.debugFile` command.

```typescript
	let inlineEditDisposable = vscode.commands.registerCommand('ai-assistant.inlineEdit', async () => {
		const editor = vscode.window.activeTextEditor;

		if (!editor) {
			vscode.window.showErrorMessage('No active text editor found.');
			return;
		}

		const selection = editor.selection;
		const selectedText = editor.document.getText(selection);

		if (!selectedText) {
			vscode.window.showInformationMessage('Please select some code to edit first.');
			return;
		}

		const instruction = await vscode.window.showInputBox({
			prompt: "What would you like the AI to do with the selected code?",
			placeHolder: "e.g., Fix the bug, Add comments, Refactor to use map()"
		});

		if (!instruction) {
			return; // User cancelled
		}

		const document = editor.document;
		const fileName = document.fileName;
		const backendUrl = 'http://127.0.0.1:8000/inline-edit';

		await vscode.window.withProgress({
			location: vscode.ProgressLocation.Notification,
			title: "AI Assistant is rewriting your code...",
			cancellable: false
		}, async (progress) => {
			try {
				const response = await axios.post(backendUrl, {
					file_path: fileName,
					selected_text: selectedText,
					instruction: instruction,
					start_line: selection.start.line + 1,
					end_line: selection.end.line + 1
				});
				
				let rawCode = response.data.corrected_code;

				// Extract code from markdown blocks
				const codeBlockRegex = /```[\w]*\n([\s\S]*?)\n```/;
				const match = rawCode.match(codeBlockRegex);
				const correctedCode = match ? match[1].trim() : rawCode.trim();

				// Replace the selected text
				await editor.edit(editBuilder => {
					editBuilder.replace(selection, correctedCode);
				});

			} catch (error) {
				console.error(error);
				vscode.window.showErrorMessage('Failed to connect to the AI Assistant server. Is it running?');
			}
		});
	});

	context.subscriptions.push(inlineEditDisposable);
```

- [ ] **Step 3: Compile the extension**

Run: `cd ai-coding-assistant && npm run compile`
Expected: Compilation succeeds with no errors.

- [ ] **Step 4: Commit**

```bash
git add ai-coding-assistant/package.json ai-coding-assistant/src/extension.ts
git commit -m "feat: add inline edit command and shortcut to VS Code extension"
```