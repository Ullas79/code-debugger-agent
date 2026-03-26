"use strict";
// src/extension.ts
Object.defineProperty(exports, "__esModule", { value: true });
exports.activate = activate;
exports.deactivate = deactivate;
const vscode = require("vscode");
const axios_1 = require("axios");
function activate(context) {
    console.log('Congratulations, your extension "ai-coding-assistant" is now active!');
    let disposable = vscode.commands.registerCommand('ai-assistant.debugFile', async () => {
        const editor = vscode.window.activeTextEditor;
        if (!editor) {
            vscode.window.showErrorMessage('No active text editor found.');
            return;
        }
        const document = editor.document;
        const fileName = document.fileName;
        const backendUrl = '[http://127.0.0.1:8000/debug](http://127.0.0.1:8000/debug)';
        await vscode.window.withProgress({
            location: vscode.ProgressLocation.Notification,
            title: "AI Assistant is debugging your file...",
            cancellable: false
        }, async (progress) => {
            try {
                const response = await axios_1.default.post(backendUrl, {
                    file_path: fileName
                });
                // Get the raw response from the LLM
                let rawCode = response.data.corrected_code;
                // --- NEW CODE ADDED HERE ---
                // Use a regular expression to find and extract code inside a python markdown block
                const codeBlockRegex = /```python\n([\s\S]*?)\n```/;
                const match = rawCode.match(codeBlockRegex);
                // If a match is found, use the extracted code. Otherwise, use the raw response.
                const correctedCode = match ? match[1].trim() : rawCode.trim();
                // --- END OF NEW CODE ---
                // Open a new document with the CLEANED code
                const newDocument = await vscode.workspace.openTextDocument({
                    content: correctedCode,
                    language: document.languageId
                });
                await vscode.window.showTextDocument(newDocument, vscode.ViewColumn.Beside);
            }
            catch (error) {
                console.error(error);
                vscode.window.showErrorMessage('Failed to connect to the AI Assistant server. Is it running?');
            }
        });
    });
    context.subscriptions.push(disposable);
}
function deactivate() { }
//# sourceMappingURL=extension.js.map