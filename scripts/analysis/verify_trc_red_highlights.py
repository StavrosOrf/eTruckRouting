"""Verify that every addition or modification in latex/main.tex vs. original_1459e54.tex is marked in red."""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BodyToken:
    text: str
    line: int
    is_red: bool


def _strip_comments_preserve_lines(text: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.split("\n"))


def _extract_body_span(text: str) -> tuple[str, int]:
    start_m = re.search(r"\\begin\{document\}", text)
    end_m = re.search(r"\\end\{document\}", text)
    if not start_m or not end_m or end_m.start() <= start_m.end():
        raise ValueError("Could not locate \\begin{document}...\\end{document}")
    start_line = text.count("\n", 0, start_m.end()) + 1
    return text[start_m.end() : end_m.start()], start_line


def _compute_red_mask(body: str) -> list[bool]:
    """Return per-character boolean mask where True means inside a red wrapper."""
    n = len(body)
    red = [False] * n
    env_stack: list[tuple[str, int]] = []
    brace_red_depths: list[int] = []
    brace_depth = 0
    i = 0
    while i < n:
        if body[i] == "\\":
            m_macro = re.match(r"\\(revmath|rev)\s*\{", body[i:])
            if m_macro:
                i += len(m_macro.group(0)) - 1
                brace_depth += 1
                brace_red_depths.append(brace_depth)
                red[i] = True
                i += 1
                continue
            m_begin = re.match(r"\\begin\{(revblock|revfloat)\}", body[i:])
            if m_begin:
                env_stack.append((m_begin.group(1), i))
                i += len(m_begin.group(0))
                continue
            m_end = re.match(r"\\end\{(revblock|revfloat)\}", body[i:])
            if m_end:
                env_name = m_end.group(1)
                if not env_stack or env_stack[-1][0] != env_name:
                    line = body.count("\n", 0, i) + 1
                    raise ValueError(f"Mismatched \\end{{{env_name}}} at body line {line}")
                env_stack.pop()
                i += len(m_end.group(0))
                continue
            if i + 1 < n and body[i + 1] in "{}":
                in_red = bool(env_stack or brace_red_depths)
                red[i] = in_red
                red[i + 1] = in_red
                i += 2
                continue
        ch = body[i]
        if ch == "{":
            brace_depth += 1
            red[i] = bool(env_stack or brace_red_depths)
        elif ch == "}":
            red[i] = bool(env_stack or brace_red_depths)
            if brace_red_depths and brace_depth == brace_red_depths[-1]:
                brace_red_depths.pop()
            brace_depth = max(0, brace_depth - 1)
        else:
            red[i] = bool(env_stack or brace_red_depths)
        i += 1
    if env_stack:
        raise ValueError(f"Unclosed red environment: {env_stack[-1][0]}")
    if brace_red_depths:
        raise ValueError("Unclosed \\rev{...} or \\revmath{...} brace group")
    return red


_WRAPPER_RE = re.compile(
    r"\\(?:revmath|rev)\s*\{|\\(?:begin|end)\{(?:revblock|revfloat)\}"
)

# Structural LaTeX boilerplate that wraps red content or sits between align cells
# and therefore cannot itself sit inside \rev{...} / \revmath{...}.
_STRUCTURAL_TOKENS = {
    "\\begin",
    "\\end",
    "\\section",
    "\\subsection",
    "\\subsubsection",
    "\\caption",
    "\\subfloat",
    "\\centering",
    "\\appendix",
    "\\sep",
    "\\label",
    "\\\\",
    "&",
    "~",
    "{",
    "}",
    "[",
    "]",
    "(",
    ")",
    ".",
    ",",
    ":",
    ";",
    "-",
    "table",
    "figure",
    "highlights",
    "abstract",
    "t",
    "*",
}
_TOKEN_RE = re.compile(r"\\(?:[A-Za-z@]+\*?|[^A-Za-z\s])|[A-Za-z0-9_]+|[^\s\w]")


def _strip_labels(text: str, mask: list[bool]) -> tuple[str, list[bool]]:
    """Remove \\label{...} metadata without altering prose alignment."""
    chars = list(text)
    keep = [True] * len(chars)
    for m in re.finditer(r"\\label\{[^}]*\}", text):
        for k in range(m.start(), m.end()):
            keep[k] = False
    out_chars = [c for c, ok in zip(chars, keep) if ok]
    out_mask = [r for r, ok in zip(mask, keep) if ok]
    return "".join(out_chars), out_mask


def _tokenize_body(raw_text: str, *, track_red: bool) -> list[BodyToken]:
    clean = _strip_comments_preserve_lines(raw_text)
    body, line_offset = _extract_body_span(clean)
    red_mask = _compute_red_mask(body) if track_red else [False] * len(body)

    keep = [True] * len(body)
    for m in _WRAPPER_RE.finditer(body):
        for k in range(m.start(), m.end()):
            keep[k] = False
    if track_red:
        for m in re.finditer(r"\\(?:revmath|rev)\s*\{", body):
            depth = 1
            pos = m.end()
            while pos < len(body) and depth > 0:
                if body[pos] == "\\" and pos + 1 < len(body) and body[pos + 1] in "{}":
                    pos += 2
                    continue
                if body[pos] == "{":
                    depth += 1
                elif body[pos] == "}":
                    depth -= 1
                    if depth == 0:
                        keep[pos] = False
                        break
                pos += 1

    # Track line numbers using the original indices before compaction.
    orig_lines = []
    cur_line = line_offset
    for ch, ok in zip(body, keep):
        if ok:
            orig_lines.append(cur_line)
        if ch == "\n":
            cur_line += 1

    compact_str = "".join(ch for ch, ok in zip(body, keep) if ok)
    compact_mask = [r for r, ok in zip(red_mask, keep) if ok]
    # Also filter \label{...} cleanly while maintaining line numbers
    keep_lbl = [True] * len(compact_str)
    for m in re.finditer(r"\\label\{[^}]*\}", compact_str):
        for k in range(m.start(), m.end()):
            keep_lbl[k] = False
    final_str = "".join(c for c, ok in zip(compact_str, keep_lbl) if ok)
    final_mask = [r for r, ok in zip(compact_mask, keep_lbl) if ok]
    final_lines = [ln for ln, ok in zip(orig_lines, keep_lbl) if ok]

    tokens: list[BodyToken] = []
    for m in _TOKEN_RE.finditer(final_str):
        tok_str = m.group(0)
        if tok_str in _STRUCTURAL_TOKENS:
            continue
        span_red = all(final_mask[k] for k in range(m.start(), m.end()))
        tokens.append(BodyToken(text=tok_str, line=final_lines[m.start()], is_red=span_red))
    return tokens


def audit_red_highlights(original_path: Path, revised_path: Path) -> tuple[bool, list[str]]:
    orig_tokens = _tokenize_body(original_path.read_text(), track_red=False)
    rev_tokens = _tokenize_body(revised_path.read_text(), track_red=True)

    orig_strs = [t.text for t in orig_tokens]
    black_tokens = [t for t in rev_tokens if not t.is_red]
    red_tokens = [t for t in rev_tokens if t.is_red]
    black_strs = [t.text for t in black_tokens]

    # Exact black-subsequence invariant: every non-red token in the revised body
    # claims to be unchanged text from original_1459e54.tex, so black_tokens
    # must form an exact in-order subsequence of orig_tokens.
    matcher = difflib.SequenceMatcher(a=orig_strs, b=black_strs, autojunk=False)
    unhighlighted: list[BodyToken] = []
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "insert"):
            unhighlighted.extend(black_tokens[j1:j2])

    total = len(rev_tokens)
    red_pct = (100.0 * len(red_tokens) / total) if total else 0.0
    report = [
        f"Original body tokens: {len(orig_tokens)}",
        f"Revised body tokens:  {total} (red={len(red_tokens)} [{red_pct:.2f}%], black={len(black_tokens)})",
        f"Unmatched black tokens (not in original subsequence): {len(unhighlighted)}",
    ]
    if unhighlighted:
        report.append(f"UNHIGHLIGHTED tokens ({len(unhighlighted)}):")
        for tok in unhighlighted[:40]:
            report.append(f"  line {tok.line}: {tok.text!r}")
        if len(unhighlighted) > 40:
            report.append(f"  ... and {len(unhighlighted) - 40} more")
    return len(unhighlighted) == 0, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", default="latex/original_1459e54.tex")
    parser.add_argument("--revised", default="latex/main.tex")
    args = parser.parse_args()

    ok, lines = audit_red_highlights(Path(args.original), Path(args.revised))
    for line in lines:
        print(line)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
