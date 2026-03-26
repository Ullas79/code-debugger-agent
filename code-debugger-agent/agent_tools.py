# agent_tools.py

import difflib
import json
import logging
import os
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

from langchain.tools import BaseTool

# Configure module-level logging for diagnostics.
# Enable debug-level logs by default for development troubleshooting.
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger("agent_tools")
logger.setLevel(logging.DEBUG)


# Tool 1: Code Executor
class CodeExecutorTool(BaseTool):
    # ADD TYPE HINTS HERE
    name: str = "CodeExecutor"
    description: str = "Use this to execute a python file. Input should be the file path. The tool will return the standard output and standard error."

    def _run(self, file_path: str) -> str:
        try:
            process = subprocess.run(
                ["python", file_path],
                capture_output=True,
                text=True,
                timeout=10,  # Safety timeout
            )
            output = f"STDOUT:\n{process.stdout}\nSTDERR:\n{process.stderr}"
            return output
        except Exception as e:
            return f"An error occurred: {e}"

    async def _arun(self, file_path: str) -> str:
        return self._run(file_path)


# Tool 2: File Reader
class FileReaderTool(BaseTool):
    # AND ADD TYPE HINTS HERE
    name: str = "FileReader"
    description: str = "Use this to read the contents of a file. Input should be the file path. The tool will return the file's content."

    def _run(self, file_path: str) -> str:
        try:
            with open(file_path, "r") as f:
                content = f.read()
            return content
        except Exception as e:
            return f"An error occurred while reading the file: {e}"

    async def _arun(self, file_path: str) -> str:
        return self._run(file_path)


# Tool 3: File Writer
class FileWriterTool(BaseTool):
    """
    Use this to write corrected code to a file and produce a unified diff.
    Input can be:
     - A JSON string like '{"path": "file.py", "content": "new content", "backup": true, "diff": true, "force": false}'
     - A Python dict with the same keys.
    Keys:
     - path (str): relative path of the file inside the repository.
     - content (str): new content to write to the file.
     - backup (bool): whether to create a .bak backup of the old file (default True).
     - diff (bool): whether to generate and return the unified diff (default True).
     - force (bool): whether to overwrite even if content is unchanged (default False).
    Returns a string summarizing the action and a unified diff if requested.
    """

    name: str = "FileWriter"
    description: str = (
        "Write corrected code to a file. Input should be a JSON string or dictionary "
        "with 'path' and 'content', optional 'backup', 'diff', and 'force' flags. "
        "Returns a unified diff and a status message."
    )

    def _run(self, input_data: Any) -> str:
        try:
            # Parse input which may be a JSON string or a dict
            parsed: Dict[str, Any]
            if isinstance(input_data, str):
                try:
                    parsed = json.loads(input_data)
                except json.JSONDecodeError:
                    # Accept a fallback 'path::content' format for convenience.
                    if "::" in input_data:
                        path_raw, content_raw = input_data.split("::", 1)
                        parsed = {"path": path_raw.strip(), "content": content_raw}
                    else:
                        return "Invalid input format. Provide JSON with 'path' and 'content'."
            elif isinstance(input_data, dict):
                parsed = input_data
            else:
                return "Invalid input type. Provide a JSON string or dict."

            path = parsed.get("path")
            content = parsed.get("content")
            if not path or content is None:
                return "Missing 'path' or 'content' in input."

            backup = bool(parsed.get("backup", True))
            write_diff = bool(parsed.get("diff", True))
            force = bool(parsed.get("force", False))

            # Resolve a safe absolute path within the repository
            repo_root = os.path.abspath(os.path.dirname(__file__))
            candidate = os.path.abspath(os.path.join(repo_root, path))
            # Prevent writing outside repository path
            if os.path.commonpath([repo_root, candidate]) != repo_root:
                return "Refusing to write outside the repository."

            # Ensure directory exists
            target_dir = os.path.dirname(candidate)
            if target_dir and not os.path.exists(target_dir):
                os.makedirs(target_dir, exist_ok=True)

            # Read previous content if exists
            old_content = ""
            if os.path.exists(candidate):
                with open(candidate, "r", encoding="utf-8") as f:
                    old_content = f.read()

            # If no change and not forced, don't write
            if old_content == content and not force:
                return "No changes required."

            # Backup old file if requested
            backup_path = None
            if backup and os.path.exists(candidate):
                backup_path = f"{candidate}.bak"
                with open(backup_path, "w", encoding="utf-8") as b:
                    b.write(old_content)

            # Write the new content
            with open(candidate, "w", encoding="utf-8") as f:
                f.write(content)

            # Generate unified diff if requested
            diff_text = ""
            if write_diff:
                old_lines = old_content.splitlines(keepends=True)
                new_lines = content.splitlines(keepends=True)
                diff_iter = difflib.unified_diff(
                    old_lines, new_lines, fromfile=f"a/{path}", tofile=f"b/{path}"
                )
                diff_text = "".join(diff_iter)

            status = f"Wrote file: {candidate}"
            if backup_path:
                status += f" (backup: {backup_path})"

            if write_diff:
                return f"{status}\n\nDIFF:\n{diff_text}"
            else:
                return status

        except Exception as e:
            return f"An error occurred while writing the file: {e}"

    async def _arun(self, input_data: Any) -> str:
        return self._run(input_data)


# Tool 4: Patch Tool (cursor-style edits)
class PatchTool(BaseTool):
    """
    A cursor-style patch tool that supports line-range replacements, inserts, deletes,
    previewing diffs, and optionally applying changes with a backup.
    Input accepts a JSON string or a Python dict with keys:
      - path (str): Rel path to the file (repo safe)
      - edits (List): sequence of edits (each an object):
         - action: 'replace' | 'insert' | 'delete'
         - start_line (int): 1-based index for replace/delete
         - end_line (int): 1-based inclusive for replace/delete
         - line (int): 1-based index for insert (line number to insert relative to)
         - position: 'before' | 'after' for insert (default 'after')
         - new_text: str with replacement/insert text
      - apply (bool): whether to apply the changes (default False, preview only)
      - backup (bool): whether to create <file>.bak before applying (default True)
      - force (bool): force apply even if no changes (default False)
    Behavior:
      - Validates all edits and ensures file path is within the repository.
      - Applies edits in stable manner (sorted reverse by line to keep indices correct).
      - Computes a unified diff (unified diff style).
      - If apply == True, writes the file and creates backup if requested.
    """

    name: str = "PatchTool"
    description: str = "Do cursor-style line-based edits (replace/insert/delete) to file; preview or apply changes; returns diff."

    def _parse_patch_input(self, raw_input: Any) -> Optional[Dict[str, Any]]:
        parsed: Dict[str, Any]
        if isinstance(raw_input, str):
            try:
                parsed = json.loads(raw_input)
            except json.JSONDecodeError:
                return None
        elif isinstance(raw_input, dict):
            parsed = raw_input
        else:
            return None
        return parsed

    def _is_within_repo(self, path: str) -> bool:
        repo_root = os.path.abspath(os.path.dirname(__file__))
        candidate = os.path.abspath(os.path.join(repo_root, path))
        try:
            return os.path.commonpath([repo_root, candidate]) == repo_root
        except Exception:
            return False

    def _apply_edits_to_lines(
        self, lines: List[str], edits: List[Dict[str, Any]]
    ) -> List[str]:
        # We apply edits from highest start_line to lowest so indices remain valid
        # Normalize edits and sort by a computed key
        normalized = []
        logger.debug(
            "PatchTool._apply_edits_to_lines called with edits=%r and initial line count=%d",
            edits,
            len(lines),
        )

        for e in edits:
            action = e.get("action")
            if action == "replace" or action == "delete":
                start_line = int(e.get("start_line", 1))
                end_line = int(e.get("end_line", start_line))
                normalized.append(
                    (
                        start_line,
                        {
                            "type": action,
                            "start": start_line,
                            "end": end_line,
                            "text": e.get("new_text", e.get("new_content", "")),
                        },
                    )
                )
            elif action == "insert":
                line = int(e.get("line", 1))
                position = e.get("position", "after")
                normalized.append(
                    (
                        line,
                        {
                            "type": action,
                            "line": line,
                            "position": position,
                            "text": e.get("new_text", e.get("new_content", "")),
                        },
                    )
                )
            else:
                # Treat unknown as a replace operation into nothing
                start_line = int(e.get("start_line", 1))
                end_line = int(e.get("end_line", start_line))
                normalized.append(
                    (
                        start_line,
                        {
                            "type": "replace",
                            "start": start_line,
                            "end": end_line,
                            "text": e.get("new_text", e.get("new_content", "")),
                        },
                    )
                )

        # Sort descending to avoid index shift
        normalized.sort(key=lambda t: t[0], reverse=True)

        for key_line, op in normalized:
            # debug info for each operation:
            logger.debug(
                "PatchTool applying op: key_line=%s type=%s start=%s end=%s text_len=%s",
                key_line,
                op.get("type"),
                op.get("start"),
                op.get("end"),
                len(op.get("text", "")),
            )
            if op["type"] == "replace":
                start_index = max(0, op["start"] - 1)
                end_index = max(0, op["end"])
                if start_index > len(lines):
                    start_index = len(lines)
                if end_index > len(lines):
                    end_index = len(lines)
                new_lines = op["text"].splitlines(keepends=True)
                # If `new_lines` came without newline endings, ensure it's newline-terminated
                if new_lines and not new_lines[-1].endswith("\n"):
                    new_lines[-1] = new_lines[-1] + (
                        "\n" if new_lines[-1] != "" else ""
                    )
                logger.debug(
                    "PatchTool.replace replacing lines %d:%d with %d new lines",
                    start_index,
                    end_index,
                    len(new_lines),
                )
                lines[start_index:end_index] = new_lines
            elif op["type"] == "delete":
                start_index = max(0, op["start"] - 1)
                end_index = max(0, op["end"])
                if start_index > len(lines):
                    start_index = len(lines)
                if end_index > len(lines):
                    end_index = len(lines)
                logger.debug(
                    "PatchTool.delete removing lines %d:%d", start_index, end_index
                )
                lines[start_index:end_index] = []
            elif op["type"] == "insert":
                # Insert at position (non-conflicting variable name)
                insert_at = max(0, op["line"] - 1)
                if op["position"] == "after":
                    insert_at = insert_at + 1
                if insert_at > len(lines):
                    insert_at = len(lines)
                new_lines = op["text"].splitlines(keepends=True)
                if new_lines and not new_lines[-1].endswith("\n"):
                    new_lines[-1] = new_lines[-1] + (
                        "\n" if new_lines[-1] != "" else ""
                    )
                logger.debug(
                    "PatchTool.insert inserting %d lines at %d",
                    len(new_lines),
                    insert_at,
                )
                lines[insert_at:insert_at] = new_lines
            else:
                # Unknown op => skip
                logger.debug("PatchTool skipping unknown op %r", op)
                continue

        logger.debug(
            "PatchTool._apply_edits_to_lines completed; final line count=%d", len(lines)
        )
        return lines

    def _compute_diff(self, old: str, new: str, file_path: str) -> str:
        old_lines = old.splitlines(keepends=True)
        new_lines = new.splitlines(keepends=True)
        diff_iter = difflib.unified_diff(
            old_lines, new_lines, fromfile=f"a/{file_path}", tofile=f"b/{file_path}"
        )
        return "".join(diff_iter)

    def _run(self, raw_input: Any) -> str:
        try:
            parsed = self._parse_patch_input(raw_input)
            logger.debug("PatchTool._run parsed input: %r", parsed)
            if not parsed:
                return "Invalid input format. Provide JSON with 'path' and 'edits'."

            path = parsed.get("path")
            edits = parsed.get("edits", [])
            apply_flag = bool(parsed.get("apply", False))
            backup = bool(parsed.get("backup", True))
            force = bool(parsed.get("force", False))

            if not path or not isinstance(edits, list):
                return "Missing 'path' or 'edits' must be a list."

            # Resolve safe repo path
            repo_root = os.path.abspath(os.path.dirname(__file__))
            candidate = os.path.abspath(os.path.join(repo_root, path))
            logger.debug("PatchTool candidate path resolved: %s", candidate)
            if os.path.commonpath([repo_root, candidate]) != repo_root:
                return f"Refusing to operate outside repo root: {path}"

            # Read old content if exists (empty for new files)
            old_content = ""
            if os.path.exists(candidate):
                with open(candidate, "r", encoding="utf-8") as f:
                    old_content = f.read()

            old_lines = old_content.splitlines(keepends=True)

            # Validate edits lines
            # We'll allow out-of-range indices but will clamp safely.

            # Create an in-memory copy for new lines
            working_lines = old_lines.copy()
            logger.debug(
                "PatchTool using %d working lines, %d edits",
                len(working_lines),
                len(edits),
            )

            # Apply edits
            working_lines = self._apply_edits_to_lines(working_lines, edits)
            new_content = "".join(working_lines)

            if new_content == old_content and not force:
                return "No changes required."

            diff_text = self._compute_diff(old_content, new_content, path)

            if not apply_flag:
                logger.debug("PatchTool preview ready, diff length=%d", len(diff_text))
                return f"PREVIEW: Changes for {path}\n\nDIFF:\n{diff_text}"

            # apply_flag == True: write the file safely
            backup_path = None
            if backup and os.path.exists(candidate):
                backup_path = f"{candidate}.bak.{int(time.time())}"
                try:
                    shutil.copy(candidate, backup_path)
                except Exception:
                    # Fallback backup by writing file content copy
                    try:
                        with open(backup_path, "w", encoding="utf-8") as b:
                            b.write(old_content)
                    except Exception as e:
                        return f"Failed to create backup: {e}"

            # Ensure parent dir exists
            parent_dir = os.path.dirname(candidate)
            if parent_dir and not os.path.exists(parent_dir):
                os.makedirs(parent_dir, exist_ok=True)

            with open(candidate, "w", encoding="utf-8") as f:
                f.write(new_content)
            logger.debug(
                "PatchTool wrote new content to disk at %s (size=%d bytes)",
                candidate,
                len(new_content.encode("utf-8")),
            )

            result = f"APPLIED: Changes written to {candidate}"
            if backup_path:
                result += f" (backup: {backup_path})"
            if diff_text:
                result += "\n\nDIFF:\n" + diff_text
            return result

        except Exception as e:
            return f"An error occurred while patching the file: {e}"

    async def _arun(self, raw_input: Any) -> str:
        return self._run(raw_input)


# Tool 5: Rename tool
class RenameTool(BaseTool):
    """A tool to rename variables across one or multiple files, optionally limited to a line range.

    Expected input (JSON or dict):
    {
        "old_name": "messege",
        "new_name": "message",
        "paths": ["file1.py", "dir/file2.py"],  # optional; if omitted, all repo files (*.py) are scanned
        "start_line": 1,    # optional
        "end_line": 100,    # optional
        "apply": false,     # preview by default; set to true to apply
        "backup": true      # whether to create backups for modified files
    }

    Behavior:
    - Scans target files for exact matches of `old_name` as a standalone token and only renames tokens that match variable naming (not inside strings or comments).
    - If `start_line` / `end_line` are provided, the rename is restricted to that inclusive range per file.
    - Returns a preview that includes file diffs for the proposed rename.
    - If `apply=True`, writes changes to disk and optionally creates backups.
    """

    name: str = "RenameTool"
    description: str = (
        "Rename a variable across one or more files in the repository. Provide 'old_name' and 'new_name',"
        " and optional 'paths' list and 'start_line'/'end_line' range. Set 'apply' to true to write changes."
    )

    def _parse_rename_input(self, raw: Any) -> Optional[Dict[str, Any]]:
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                return parsed
            except Exception:
                return None
        elif isinstance(raw, dict):
            return raw
        else:
            return None

    def _is_valid_name(self, name: Optional[str]) -> bool:
        # Basic validation: python identifier style (allows underscores and alphanumeric, not starting with digit)
        if not name or not isinstance(name, str):
            return False
        return name.isidentifier()

    def _find_python_files(self, paths: Optional[List[str]] = None) -> List[str]:
        repo_root = os.path.abspath(os.path.dirname(__file__))
        files: List[str] = []
        if paths:
            for p in paths:
                candidate = os.path.abspath(os.path.join(repo_root, p))
                if os.path.isdir(candidate):
                    for root, _, filenames in os.walk(candidate):
                        for fn in filenames:
                            if fn.endswith(".py"):
                                files.append(os.path.join(root, fn))
                else:
                    if os.path.exists(candidate) and candidate.endswith(".py"):
                        files.append(candidate)
        else:
            # Scan repo for all .py files
            for root, _, filenames in os.walk(repo_root):
                for fn in filenames:
                    if fn.endswith(".py"):
                        files.append(os.path.join(root, fn))
        return files

    def _rename_in_text(
        self,
        text: str,
        old_name: Optional[str],
        new_name: Optional[str],
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
    ) -> Tuple[str, List[str]]:
        """
        Safely rename tokens in `text`, restricted to [start_line, end_line] if provided.
        Returns (new_text, list_of_changed_lines) where changed lines are presented for diff preview.
        The method tries to avoid renaming inside string literals and comments roughly by token scanning.
        """
        # Guard invalid names - bail out safely if inputs are missing
        if not isinstance(old_name, str) or not isinstance(new_name, str):
            return text, []
        # Split into lines and determine range
        lines = text.splitlines(keepends=True)
        s = 0 if start_line is None else max(0, start_line - 1)
        e = len(lines) if end_line is None else min(len(lines), end_line)
        changed_indices = []
        for i in range(s, e):
            line = lines[i]
            # Quick heuristic: skip if old_name not in line
            if old_name not in line:
                continue
            # Avoid naive replacements in quotes: skip if appears within quotes (very basic)
            out_line = ""
            idx = 0
            in_single = False
            in_double = False
            while idx < len(line):
                ch = line[idx]
                # Toggle quote states
                if ch == '"' and not in_single:
                    in_double = not in_double
                    out_line += ch
                    idx += 1
                    continue
                if ch == "'" and not in_double:
                    in_single = not in_single
                    out_line += ch
                    idx += 1
                    continue
                # If we are inside a string or comment, just copy the rest and break
                if in_single or in_double:
                    out_line += line[idx:]
                    break
                if ch == "#":
                    # comment begins; copy rest and break
                    out_line += line[idx:]
                    break
                # If the old_name matches at this position and is a standalone token, replace
                if line.startswith(old_name, idx):
                    # Check token boundaries: char before and after (if present) are not part of identifier
                    before_ok = idx == 0 or not (
                        line[idx - 1].isalnum() or line[idx - 1] == "_"
                    )
                    after_idx = idx + len(old_name)
                    after_ok = after_idx == len(line) or not (
                        line[after_idx].isalnum() or line[after_idx] == "_"
                    )
                    if before_ok and after_ok:
                        out_line += new_name
                        idx += len(old_name)
                        changed_indices.append(
                            i + 1
                        )  # line numbers are 1-indexed for reporting
                        continue
                out_line += ch
                idx += 1
            if out_line != line:
                lines[i] = out_line
        new_text = "".join(lines)
        return new_text, [str(li) for li in sorted(set(changed_indices))]

    def _run(self, raw_input: Any) -> str:
        parsed = self._parse_rename_input(raw_input)
        if not parsed:
            return "Invalid input. Provide JSON with old_name and new_name."

        old_name = parsed.get("old_name")
        new_name = parsed.get("new_name")
        paths = parsed.get("paths")
        start_line = parsed.get("start_line")
        end_line = parsed.get("end_line")
        apply_flag = bool(parsed.get("apply", False))
        backup = bool(parsed.get("backup", True))

        if not (self._is_valid_name(old_name) and self._is_valid_name(new_name)):
            return "Invalid old_name or new_name. Must be valid Python identifiers."

        files = self._find_python_files(paths)

        if not files:
            return "No target files found for renaming."

        repo_root = os.path.abspath(os.path.dirname(__file__))

        diffs = []
        files_changed = []
        for fpath in files:
            if os.path.commonpath([repo_root, os.path.abspath(fpath)]) != repo_root:
                # skip files outside repo
                continue

            try:
                with open(fpath, "r", encoding="utf-8") as fh:
                    original = fh.read()
            except Exception as e:
                logger.debug(
                    "RenameTool: skipping file %s due to read error: %s", fpath, e
                )
                continue

            new_text, changed_lines = self._rename_in_text(
                original, old_name, new_name, start_line, end_line
            )
            if new_text != original:
                # create a unified diff snippet
                old_lines = original.splitlines(keepends=True)
                new_lines = new_text.splitlines(keepends=True)
                diff_text = "".join(
                    difflib.unified_diff(
                        old_lines,
                        new_lines,
                        fromfile=f"a/{os.path.relpath(fpath, repo_root)}",
                        tofile=f"b/{os.path.relpath(fpath, repo_root)}",
                    )
                )
                diffs.append((fpath, diff_text))
                files_changed.append(fpath)
                if apply_flag:
                    # create backup (bak is initialized to None so it's always defined in the scope)
                    bak = None
                    if backup:
                        try:
                            bak = f"{fpath}.bak.{int(time.time())}"
                            shutil.copy(fpath, bak)
                        except Exception as e:
                            logger.debug(
                                "RenameTool: failed to backup %s: %s", fpath, e
                            )
                    # write file
                    try:
                        with open(fpath, "w", encoding="utf-8") as fh:
                            fh.write(new_text)
                    except Exception as e:
                        logger.debug("RenameTool: failed to write %s: %s", fpath, e)
                        # If write fails, attempt restore from backup if present
                        if bak and os.path.exists(bak):
                            shutil.copy(bak, fpath)
                # continue scanning other files

        if not diffs:
            return "No occurrences of the target identifier were found."

        # Build a result summary
        if apply_flag:
            res = [
                f"APPLIED: Renamed '{old_name}' to '{new_name}' in {len(files_changed)} files:"
            ]
        else:
            res = [
                f"PREVIEW: Proposed rename of '{old_name}' to '{new_name}' in {len(diffs)} files:"
            ]

        for fpath, d in diffs:
            res.append(f"--- {os.path.relpath(fpath, repo_root)}\n")
            res.append(d)
        return "\\n".join(res)

    async def _arun(self, raw_input: Any) -> str:
        return self._run(raw_input)
