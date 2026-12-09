/**
 * Markdown + KaTeX rendering pipeline.
 * Sets window.ICS.render global.
 *
 * Depends on CDN globals: marked, DOMPurify, renderMathInElement
 *
 * Pipeline: stash formulas → marked → restore formulas → DOMPurify → KaTeX
 * We stash formula delimiters before marked.parse() because characters like
 * * and _ inside $...$ LaTeX (e.g. D^*, P_n, \sum_{i=1}) would otherwise
 * be treated as markdown emphasis and break the formula structure.
 */

window.ICS = window.ICS || {};

var _FORMULA_PLACEHOLDER_PREFIX = "\uE000";
var _FORMULA_PLACEHOLDER_SUFFIX = "\uE001";
var _CODE_PLACEHOLDER_PREFIX = "\uE002";
var _CODE_PLACEHOLDER_SUFFIX = "\uE003";
var _ESCAPED_DOLLAR_TOKEN = "\uE004";
var _SNIPPET_SCAN_LIMIT = 6000;
var _MARKDOWN_RENDER_LIMIT = 80000;
var _MARKDOWN_PAGE_SIZE = 40000;
var _PLAIN_FALLBACK_LIMIT = 200000;
var _MAX_SAFE_LINE_LENGTH = 50000;
var _MAX_DISPLAY_MATH_LINES = 80;

function _escapeHtml(text) {
  return String(text || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function _renderLimitNotice(originalLen, renderedLen) {
  return [
    '<p class="text-xs text-amber-700 bg-amber-50 border border-amber-100 rounded-lg px-3 py-2">',
    "内容过长，已先渲染前 ",
    renderedLen.toLocaleString(),
    " / ",
    originalLen.toLocaleString(),
    " 字，避免浏览器卡死。完整文本仍保留在数据库和导出里。",
    "</p>",
  ].join("");
}

function _renderLongPlainPreview(source) {
  var preview = source.slice(0, _MARKDOWN_RENDER_LIMIT);
  var html = [
    _renderLimitNotice(source.length, _MARKDOWN_RENDER_LIMIT),
    '<pre class="whitespace-pre-wrap font-sans text-sm bg-white border border-gray-100 rounded-lg p-3 overflow-x-auto">',
    _escapeHtml(preview),
    "\n...",
    "</pre>",
  ].join("");
  return DOMPurify.sanitize(html);
}

function _renderPlainChunk(source, start, end) {
  var chunk = source.slice(start, end);
  var html = [
    '<pre class="whitespace-pre-wrap font-sans text-sm bg-white border border-gray-100 rounded-lg p-3 overflow-x-auto">',
    _escapeHtml(chunk),
    "</pre>",
  ].join("");
  return DOMPurify.sanitize(html);
}

function _compactDisplaySource(source) {
  return String(source || "")
    .split(/\r?\n/)
    .map(function (line) {
      return line.replace(/[ \t]+/g, " ").trimEnd();
    })
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function _countPrecedingBackslashes(str, idx) {
  var count = 0;
  for (var i = idx - 1; i >= 0 && str.charAt(i) === "\\"; i--) {
    count++;
  }
  return count;
}

/**
 * Strip LaTeX text-mode commands (\text{...}, \mathrm{...}, etc.) so prose
 * checks ignore legitimate Chinese labels inside text wrappers.
 */
function _stripLatexTextCommands(str) {
  var re = /\\(?:text(?:rm|bf|it|sf|tt)?|mathrm|mathbf|operatorname|mbox|hbox|tag|label)\s*\{/g;
  var out = "";
  var lastIdx = 0;
  var m;
  while ((m = re.exec(str)) !== null) {
    out += str.slice(lastIdx, m.index) + " ";
    var depth = 1;
    var j = re.lastIndex;
    while (j < str.length && depth > 0) {
      var ch = str.charAt(j);
      if (ch === "\\" && j + 1 < str.length) {
        j += 2;
        continue;
      }
      if (ch === "{") depth++;
      else if (ch === "}") depth--;
      j++;
    }
    lastIdx = j;
    re.lastIndex = j;
  }
  return out + str.slice(lastIdx);
}

/**
 * Guard against stray/unpaired $ or $$ accidentally swallowing Chinese prose
 * or Markdown structure (headings, tables, bold, code spans) across tokens.
 */
function _isPlausibleMath(inner, isDisplay) {
  var trimmed = String(inner || "").trim();
  if (!trimmed) return false;
  if (inner.indexOf(_CODE_PLACEHOLDER_PREFIX) !== -1) return false;
  if (/^\s*#{1,6}\s+/m.test(inner)) return false;
  if (/^\s*\|?\s*:?-{2,}:?\s*\|/m.test(inner)) return false;
  if (/^\s*([-*_])\1{2,}\s*$/m.test(inner)) return false;
  if (/\*\*/.test(inner)) return false;

  var bare = _stripLatexTextCommands(inner);
  if (/[。！？]/.test(bare)) return false;

  var cjkMatches = bare.match(/[\u4e00-\u9fff]/g);
  var cjkCount = cjkMatches ? cjkMatches.length : 0;
  if (cjkCount >= 1 && /[，；、：]/.test(bare)) return false;

  var hasMathSignal = /[\\=+\-*/^_<>|()[\]{}]/.test(bare);
  if (!isDisplay) {
    // Reject currency + prose (e.g. "$5美元，公式$" or "$500万训练成本$")
    if (/^\d+(?:[.,]\d+)?\s*[kKmMbBtT万亿千百元刀美]/.test(trimmed) && !/[\\=^_{}]/.test(bare)) {
      return false;
    }
    if (cjkCount >= 6 && !hasMathSignal) return false;
    if (cjkCount >= 12 && !/[\\=]/.test(bare)) return false;
  } else {
    if (cjkCount >= 12 && !hasMathSignal) return false;
  }
  return true;
}

function _isDisplayBlockStopLine(stripped) {
  if (stripped.indexOf(_CODE_PLACEHOLDER_PREFIX) !== -1) return true;
  if (/^\s*#{1,6}\s+/.test(stripped)) return true;
  if (/^\s*([-*_])\1{2,}\s*$/.test(stripped)) return true;
  if (/^\s*\|?\s*:?-{2,}:?\s*\|/.test(stripped)) return true;
  return false;
}

function _isLikelyChineseProseLine(stripped) {
  var bare = _stripLatexTextCommands(stripped);
  if (/[。！？]/.test(bare)) return true;
  var cjkMatches = bare.match(/[\u4e00-\u9fff]/g);
  var cjkCount = cjkMatches ? cjkMatches.length : 0;
  if (cjkCount >= 1 && /[，；、：]/.test(bare)) return true;
  if (cjkCount >= 10 && !/[\\=+\-*/^_<>|()[\]{}]/.test(bare)) return true;
  return false;
}

function _stripBlockquotePrefix(line, bqCount) {
  if (bqCount <= 0) return line;
  var pos = 0;
  for (var c = 0; c < bqCount; c++) {
    while (pos < line.length && (line.charAt(pos) === " " || line.charAt(pos) === "\t")) pos++;
    if (line.charAt(pos) !== ">") return null;
    pos++;
    if (line.charAt(pos) === " ") pos++;
  }
  return line.slice(pos);
}

/**
 * Temporarily mask fenced code blocks (``` / ~~~) and inline code spans (`...`)
 * so formula stashing never touches $, $$, \(, or \[ inside code.
 */
function _maskCodeSegments(text) {
  var blocks = [];
  function pushCode(raw) {
    var key = _CODE_PLACEHOLDER_PREFIX + blocks.length + _CODE_PLACEHOLDER_SUFFIX;
    blocks.push(raw);
    return key;
  }

  // Pass 1: Fenced code blocks (line-by-line)
  var lines = text.split("\n");
  var outLines = [];
  var i = 0;
  while (i < lines.length) {
    var openMatch = /^([ \t]*(?:>[ \t]*)*)(`{3,}|~{3,})(.*)$/.exec(lines[i]);
    if (openMatch) {
      var fenceChar = openMatch[2].charAt(0);
      var fenceLen = openMatch[2].length;
      var info = openMatch[3];
      // CommonMark: backtick fence info strings cannot contain backticks (inline code instead).
      if (fenceChar !== "`" || info.indexOf("`") === -1) {
        var blockLines = [lines[i]];
        var j = i + 1;
        while (j < lines.length) {
          blockLines.push(lines[j]);
          var closeMatch = /^[ \t]*(?:>[ \t]*)*(`{3,}|~{3,})[ \t]*$/.exec(lines[j]);
          if (closeMatch && closeMatch[1].charAt(0) === fenceChar && closeMatch[1].length >= fenceLen) {
            j++;
            break;
          }
          j++;
        }
        outLines.push(pushCode(blockLines.join("\n")));
        i = j;
        continue;
      }
    }
    outLines.push(lines[i]);
    i++;
  }

  // Pass 2: Inline code spans (`...`, ``...``, etc.) within same paragraph
  var joined = outLines.join("\n");
  var out = "";
  var pos = 0;
  var len = joined.length;
  while (pos < len) {
    if (joined.charAt(pos) !== "`") {
      out += joined.charAt(pos);
      pos++;
      continue;
    }
    var runEnd = pos;
    while (runEnd < len && joined.charAt(runEnd) === "`") runEnd++;
    var runLen = runEnd - pos;

    // Search forward for a matching run of exactly runLen backticks before a blank line.
    var search = runEnd;
    var searchLimit = Math.min(len, runEnd + 4000);
    var closeStart = -1;
    while (search < searchLimit) {
      if (joined.charAt(search) === "\n" && joined.charAt(search + 1) === "\n") break;
      if (joined.charAt(search) === "`") {
        var cEnd = search;
        while (cEnd < len && joined.charAt(cEnd) === "`") cEnd++;
        if (cEnd - search === runLen) {
          closeStart = search;
          break;
        }
        search = cEnd;
        continue;
      }
      search++;
    }

    if (closeStart !== -1) {
      out += pushCode(joined.slice(pos, closeStart + runLen));
      pos = closeStart + runLen;
    } else {
      out += joined.slice(pos, runEnd);
      pos = runEnd;
    }
  }

  return { text: out, blocks: blocks };
}

/** Replace unescaped-odd-backslash \$ with a temporary token so it never acts as a math delimiter. */
function _maskEscapedDollars(text) {
  var out = "";
  var i = 0;
  while (i < text.length) {
    if (text.charAt(i) === "$" && _countPrecedingBackslashes(text, i) % 2 === 1) {
      out = out.slice(0, -1) + _ESCAPED_DOLLAR_TOKEN;
      i++;
      continue;
    }
    out += text.charAt(i);
    i++;
  }
  return out;
}

/** Stash existing \[...\] and \(...\) safely without crossing paragraph/heading boundaries. */
function _stashLatexDelimited(text, stash) {
  // 1a. \[...\] (display math; bounded to same block, no headings/tables/blank-line prose)
  var out = "";
  var i = 0;
  var len = text.length;
  while (i < len) {
    if (text.charAt(i) === "\\" && text.charAt(i + 1) === "[" && _countPrecedingBackslashes(text, i + 1) % 2 === 1) {
      var search = i + 2;
      var closeIdx = -1;
      var lineCount = 0;
      while (search < len - 1 && lineCount <= _MAX_DISPLAY_MATH_LINES) {
        if (text.charAt(search) === "\n") {
          lineCount++;
          if (text.charAt(search + 1) === "\n") break;
        }
        if (text.charAt(search) === "\\" && text.charAt(search + 1) === "]" && _countPrecedingBackslashes(text, search + 1) % 2 === 1) {
          closeIdx = search;
          break;
        }
        search++;
      }
      if (closeIdx !== -1) {
        var innerBlock = text.slice(i + 2, closeIdx);
        if (_isPlausibleMath(innerBlock, true)) {
          out += stash("\\[" + innerBlock + "\\]");
          i = closeIdx + 2;
          continue;
        }
      }
      out += "\\[";
      i += 2;
      continue;
    }
    out += text.charAt(i);
    i++;
  }

  // 1b. \(...\) (inline math; strictly single-line)
  var lines = out.split("\n");
  for (var li = 0; li < lines.length; li++) {
    var line = lines[li];
    if (line.indexOf("\\(") === -1) continue;
    var lOut = "";
    var p = 0;
    while (p < line.length) {
      if (line.charAt(p) === "\\" && line.charAt(p + 1) === "(" && _countPrecedingBackslashes(line, p + 1) % 2 === 1) {
        var c = p + 2;
        var foundClose = -1;
        while (c < line.length - 1) {
          if (line.charAt(c) === "\\" && line.charAt(c + 1) === ")" && _countPrecedingBackslashes(line, c + 1) % 2 === 1) {
            foundClose = c;
            break;
          }
          c++;
        }
        if (foundClose !== -1) {
          var innerInline = line.slice(p + 2, foundClose);
          if (_isPlausibleMath(innerInline, false)) {
            lOut += stash("\\(" + innerInline + "\\)");
            p = foundClose + 2;
            continue;
          }
        }
        lOut += "\\(";
        p += 2;
        continue;
      }
      lOut += line.charAt(p);
      p++;
    }
    lines[li] = lOut;
  }
  return lines.join("\n");
}

function _findExactDoubleDollar(str, fromIdx) {
  var pos = fromIdx || 0;
  while (pos < str.length) {
    if (str.charAt(pos) === "$") {
      var runEnd = pos;
      while (runEnd < str.length && str.charAt(runEnd) === "$") runEnd++;
      if (runEnd - pos === 2) return pos;
      pos = runEnd;
      continue;
    }
    pos++;
  }
  return -1;
}

/** Stash same-line $$...$$ occurrences on a single line. */
function _stashSingleLineDisplayDollars(line, stash) {
  if (line.indexOf("$$") === -1) return line;
  var out = "";
  var pos = 0;
  while (pos < line.length) {
    if (line.charAt(pos) === "$") {
      var runEnd = pos;
      while (runEnd < line.length && line.charAt(runEnd) === "$") runEnd++;
      if (runEnd - pos === 2) {
        var closePos = _findExactDoubleDollar(line, runEnd);
        if (closePos !== -1) {
          var inner = line.slice(runEnd, closePos);
          if (_isPlausibleMath(inner, true)) {
            out += stash("\\[" + inner + "\\]");
            pos = closePos + 2;
            continue;
          }
        }
      }
      out += line.slice(pos, runEnd);
      pos = runEnd;
      continue;
    }
    out += line.charAt(pos);
    pos++;
  }
  return out;
}

/** Stash single-line and bounded multi-line $$...$$ display math blocks. */
function _stashDisplayDollars(text, stash) {
  var lines = text.split("\n");
  var outLines = [];
  var i = 0;

  while (i < lines.length) {
    var line = _stashSingleLineDisplayDollars(lines[i], stash);
    if (line.indexOf("$$") === -1) {
      outLines.push(line);
      i++;
      continue;
    }

    // Check if this line opens a multi-line $$ block:
    // Case A: starts with optional indent/blockquote/list marker + exact $$
    // Case B: ends with exact $$ after text (only allowed if next line is non-blank math)
    var prefix = "";
    var afterOpen = "";
    var bqCount = 0;
    var openedAfterProse = false;
    var canOpenMultiline = false;

    var startMatch = /^([ \t]*(?:>[ \t]*)*)((?:[-*+][ \t]+|\d+\.[ \t]+)?)\$\$(?!\$)(.*)$/.exec(line);
    if (startMatch && _findExactDoubleDollar(startMatch[3], 0) === -1) {
      prefix = startMatch[1] + startMatch[2];
      afterOpen = startMatch[3];
      bqCount = (startMatch[1].match(/>/g) || []).length;
      canOpenMultiline = true;
    } else {
      var endMatch = /^([ \t]*(?:>[ \t]*)*)(.*?[^$])\$\$(?!\$)[ \t]*$/.exec(line);
      if (endMatch && endMatch[2].trim().length > 0 && _findExactDoubleDollar(endMatch[2], 0) === -1) {
        prefix = endMatch[1] + endMatch[2];
        afterOpen = "";
        bqCount = (endMatch[1].match(/>/g) || []).length;
        openedAfterProse = true;
        canOpenMultiline = true;
      }
    }

    if (!canOpenMultiline) {
      outLines.push(line);
      i++;
      continue;
    }

    var innerLines = afterOpen.trim().length > 0 ? [afterOpen] : [];
    var seenContent = afterOpen.trim().length > 0;
    var closeIdx = -1;
    var candidate = "";
    var trailingAfterClose = "";
    var maxJ = Math.min(lines.length, i + _MAX_DISPLAY_MATH_LINES);

    for (var j = i + 1; j < maxJ; j++) {
      var stripped = _stripBlockquotePrefix(lines[j], bqCount);
      if (stripped === null) break;
      if (_isDisplayBlockStopLine(stripped)) break;

      var closePos = _findExactDoubleDollar(stripped, 0);
      if (closePos !== -1) {
        var beforeClose = stripped.slice(0, closePos);
        var afterClose = stripped.slice(closePos + 2);
        if (beforeClose.trim().length > 0) {
          innerLines.push(beforeClose);
        }
        var joinedCandidate = innerLines.join("\n");
        if (_isPlausibleMath(joinedCandidate, true)) {
          candidate = joinedCandidate;
          trailingAfterClose = afterClose;
          closeIdx = j;
        }
        break;
      }

      if (stripped.trim() === "") {
        if (openedAfterProse) break;
        // Allow a single blank line only right after opening $$ or right before closing $$.
        var nextNonBlank = -1;
        for (var k = j + 1; k < maxJ; k++) {
          var peek = _stripBlockquotePrefix(lines[k], bqCount);
          if (peek === null) break;
          if (peek.trim() !== "") {
            nextNonBlank = k;
            break;
          }
        }
        if (nextNonBlank === -1) break;
        var peekLine = _stripBlockquotePrefix(lines[nextNonBlank], bqCount);
        var peekIsClosingFence = /^\s*\$\$(?!\$)[ \t]*$/.test(peekLine);
        var afterPeekRaw = nextNonBlank + 1 < lines.length ? _stripBlockquotePrefix(lines[nextNonBlank + 1], bqCount) : null;
        var afterPeekEndsBlock =
          afterPeekRaw === null ||
          afterPeekRaw.trim() === "" ||
          _isDisplayBlockStopLine(afterPeekRaw) ||
          _isLikelyChineseProseLine(afterPeekRaw);
        if (!seenContent || (peekIsClosingFence && afterPeekEndsBlock)) {
          innerLines.push("");
          continue;
        }
        break;
      }

      if (_isLikelyChineseProseLine(stripped)) break;
      innerLines.push(stripped);
      seenContent = true;
    }

    if (closeIdx !== -1) {
      outLines.push(prefix + stash("\\[" + candidate + "\\]") + trailingAfterClose);
      i = closeIdx + 1;
    } else {
      outLines.push(line);
      i++;
    }
  }

  return outLines.join("\n");
}

/** Stash inline $...$ strictly within single lines using Pandoc/GFM delimiter rules. */
function _stashInlineDollars(text, stash) {
  var lines = text.split("\n");
  for (var li = 0; li < lines.length; li++) {
    var line = lines[li];
    if (line.indexOf("$") === -1) continue;
    var out = "";
    var i = 0;
    var len = line.length;
    while (i < len) {
      if (line.charAt(i) !== "$") {
        out += line.charAt(i);
        i++;
        continue;
      }
      // Skip multi-dollar runs (leftover unpaired $$ or $$$) as literal text.
      var runEnd = i;
      while (runEnd < len && line.charAt(runEnd) === "$") runEnd++;
      if (runEnd - i > 1) {
        out += line.slice(i, runEnd);
        i = runEnd;
        continue;
      }

      // Opening $ cannot be at EOL or immediately followed by whitespace.
      var nextCh = line.charAt(i + 1);
      if (!nextCh || nextCh === " " || nextCh === "\t") {
        out += "$";
        i++;
        continue;
      }

      // Find the very next $ on this line; abort if it's part of $$ or fails closing rules.
      var j = i + 1;
      var closePos = -1;
      while (j < len) {
        if (line.charAt(j) === "$") {
          if (line.charAt(j + 1) === "$") {
            // Hit $$ before closing single $ -> abort this opener.
            break;
          }
          closePos = j;
          break;
        }
        j++;
      }

      if (closePos !== -1) {
        var prevOfClose = line.charAt(closePos - 1);
        var afterClose = line.charAt(closePos + 1);
        var validClosingBoundary =
          prevOfClose !== " " &&
          prevOfClose !== "\t" &&
          !(afterClose >= "0" && afterClose <= "9");
        var inner = line.slice(i + 1, closePos);
        if (validClosingBoundary && _isPlausibleMath(inner, false)) {
          out += stash("\\(" + inner + "\\)");
          i = closePos + 1;
          continue;
        }
      }

      // Abandon unpaired/invalid opening $ as literal and keep scanning from i + 1.
      out += "$";
      i++;
    }
    lines[li] = out;
  }
  return lines.join("\n");
}

/** Replace valid $...$, $$...$$, \(...\), \[...\] with placeholders so marked won't touch them. */
function _stashFormulas(mdText) {
  var formulas = [];
  function stash(replacement) {
    var key = _FORMULA_PLACEHOLDER_PREFIX + formulas.length + _FORMULA_PLACEHOLDER_SUFFIX;
    formulas.push(replacement);
    return key;
  }

  var normalized = String(mdText || "").replace(/\r\n?/g, "\n");
  // 1. Mask fenced code blocks & inline code spans so $ inside code is untouched.
  var maskedCode = _maskCodeSegments(normalized);
  // 2. Mask escaped \$ so literal currency escapes never open/close math.
  var text = _maskEscapedDollars(maskedCode.text);
  // 3. Stash existing \[...\] and \(...\) (bounded, no cross-paragraph runaway).
  text = _stashLatexDelimited(text, stash);
  // 4. Stash $$...$$ (single-line and bounded multi-line display blocks).
  text = _stashDisplayDollars(text, stash);
  // 5. Stash inline $...$ (strictly single-line, Pandoc/GFM boundary + prose guard).
  text = _stashInlineDollars(text, stash);

  // Restore escaped \$ inside stashed formulas (for KaTeX) and remaining markdown (for marked).
  for (var fi = 0; fi < formulas.length; fi++) {
    if (formulas[fi].indexOf(_ESCAPED_DOLLAR_TOKEN) !== -1) {
      formulas[fi] = formulas[fi].split(_ESCAPED_DOLLAR_TOKEN).join("\\$");
    }
  }
  if (text.indexOf(_ESCAPED_DOLLAR_TOKEN) !== -1) {
    text = text.split(_ESCAPED_DOLLAR_TOKEN).join("\\$");
  }

  // Restore masked code segments verbatim before marked.parse().
  if (maskedCode.blocks.length > 0) {
    text = text.replace(/\uE002(\d+)\uE003/g, function (_, idx) {
      var block = maskedCode.blocks[Number(idx)];
      return block === undefined ? "" : block;
    });
  }

  return { text: text, formulas: formulas };
}

function _escapeFormulaHtml(formula) {
  return String(formula || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

/** Restore stashed formulas in the HTML output after marked.parse(), escaping <, >, & for DOMPurify. */
function _restoreFormulas(html, formulas) {
  if (!formulas || !formulas.length) return html;
  return String(html || "").replace(/\uE000(\d+)\uE001/g, function (_, idx) {
    var formula = formulas[Number(idx)];
    return formula === undefined ? "" : _escapeFormulaHtml(formula);
  });
}

function _hasPathologicalLine(source) {
  var lines = String(source || "").split(/\r?\n/);
  for (var i = 0; i < lines.length; i++) {
    if (lines[i].length > _MAX_SAFE_LINE_LENGTH) return true;
  }
  return false;
}

/**
 * Split a long Markdown document into pages near targetSize chars without
 * breaking inside fenced code blocks (``` / ~~~) or display math blocks ($$).
 */
function _splitMarkdownPages(source, targetSize) {
  var lines = String(source || "").split(/\r?\n/);
  var pages = [];
  var buf = [];
  var bufLen = 0;
  var startChar = 0;
  var cursor = 0;
  var inFence = false;
  var fenceChar = "";
  var inDisplayMath = false;

  for (var i = 0; i < lines.length; i++) {
    var line = lines[i];
    var trimmed = line.trim();
    var lineWithNl = i < lines.length - 1 ? line + "\n" : line;

    // Prefer breaking right before a heading or after a blank line once
    // the current page has grown past targetSize and we are outside blocks.
    var safeBoundary =
      !inFence &&
      !inDisplayMath &&
      buf.length > 0 &&
      bufLen >= targetSize &&
      (trimmed === "" || /^#{1,6}\s+/.test(trimmed));
    if (safeBoundary) {
      var text = buf.join("\n");
      pages.push({
        text: text,
        startChar: startChar + 1,
        endChar: startChar + text.length,
      });
      startChar = cursor;
      buf = [];
      bufLen = 0;
    }

    // Guard against unpaired $$ locking inDisplayMath across headings or code fences.
    if (inDisplayMath && (/^#{1,6}\s+/.test(trimmed) || /^(`{3,}|~{3,})/.test(trimmed))) {
      inDisplayMath = false;
    }

    // Track fenced code blocks and $$ display math blocks so we don't split them.
    var fenceMatch = trimmed.match(/^(`{3,}|~{3,})/);
    if (fenceMatch && !inDisplayMath) {
      if (!inFence) {
        inFence = true;
        fenceChar = fenceMatch[1][0];
      } else if (fenceMatch[1][0] === fenceChar) {
        inFence = false;
        fenceChar = "";
      }
    } else if (!inFence && /^\$\$/.test(trimmed)) {
      // Single-line $$...$$ opens and closes on the same line.
      var dollarBlocks = trimmed.match(/\$\$/g) || [];
      if (dollarBlocks.length % 2 === 1) {
        inDisplayMath = !inDisplayMath;
      }
    }

    buf.push(line);
    bufLen += lineWithNl.length;
    cursor += lineWithNl.length;
  }

  if (buf.length > 0 || pages.length === 0) {
    var tail = buf.join("\n");
    pages.push({
      text: tail,
      startChar: tail.length ? startChar + 1 : 0,
      endChar: startChar + tail.length,
    });
  }
  return pages;
}

function _renderMarkdownUnchecked(source) {
  if (!source) return "";
  var stashed = _stashFormulas(source);
  var rawHtml = marked.parse(stashed.text, { breaks: true });
  var restored = _restoreFormulas(rawHtml, stashed.formulas);
  return DOMPurify.sanitize(restored);
}

function _renderMarkdown(mdText) {
  if (!mdText) return "";
  var source = String(mdText);
  if (source.length > _MARKDOWN_RENDER_LIMIT || _hasPathologicalLine(source)) {
    return _renderLongPlainPreview(source);
  }
  return _renderMarkdownUnchecked(source);
}

function _renderMarkdownPage(mdText, page, pageSize) {
  var source = String(mdText || "");
  var size = Math.max(1000, Number(pageSize) || _MARKDOWN_PAGE_SIZE);
  var pathological = _hasPathologicalLine(source);
  if (source.length <= _MARKDOWN_RENDER_LIMIT && !pathological) {
    return {
      html: _renderMarkdownUnchecked(source),
      page: 1,
      pageCount: 1,
      startChar: source.length ? 1 : 0,
      endChar: source.length,
      totalChars: source.length,
      rawTotalChars: source.length,
      isCompacted: false,
      isPaged: false,
    };
  }
  var compactedSource = _compactDisplaySource(source);
  var compactedPathological = _hasPathologicalLine(compactedSource);
  if (compactedSource.length <= _MARKDOWN_RENDER_LIMIT && !compactedPathological) {
    return {
      html: _renderMarkdownUnchecked(compactedSource),
      page: 1,
      pageCount: 1,
      startChar: compactedSource.length ? 1 : 0,
      endChar: compactedSource.length,
      totalChars: compactedSource.length,
      rawTotalChars: source.length,
      isCompacted: compactedSource.length !== source.length,
      isPaged: false,
    };
  }
  // Structured Markdown paging for extra-long valid summaries (80k-200k chars).
  if (compactedSource.length <= _PLAIN_FALLBACK_LIMIT && !compactedPathological) {
    var pages = _splitMarkdownPages(compactedSource, size);
    var mdPageCount = Math.max(1, pages.length);
    var safeMdPage = Math.min(Math.max(1, Number(page) || 1), mdPageCount);
    var slice = pages[safeMdPage - 1];
    return {
      html: _renderMarkdownUnchecked(slice.text),
      page: safeMdPage,
      pageCount: mdPageCount,
      startChar: slice.startChar,
      endChar: slice.endChar,
      totalChars: compactedSource.length,
      rawTotalChars: source.length,
      isCompacted: compactedSource.length !== source.length,
      isPaged: mdPageCount > 1,
    };
  }
  // Plain-text fallback reserved strictly for pathological/malformed >200k blobs.
  var fallbackSize = Math.min(size, 12000);
  var isPaged = compactedSource.length > fallbackSize;
  var displaySource = isPaged ? compactedSource : source;
  var pageCount = Math.max(1, Math.ceil(displaySource.length / fallbackSize));
  var safePage = Math.min(Math.max(1, Number(page) || 1), pageCount);
  var start = (safePage - 1) * fallbackSize;
  var end = Math.min(displaySource.length, start + fallbackSize);
  var chunk = displaySource.slice(start, end);
  return {
    html: isPaged ? _renderPlainChunk(displaySource, start, end) : _renderMarkdown(chunk),
    page: safePage,
    pageCount: pageCount,
    startChar: displaySource.length ? start + 1 : 0,
    endChar: end,
    totalChars: displaySource.length,
    rawTotalChars: source.length,
    isCompacted: isPaged && displaySource.length !== source.length,
    isPaged: isPaged,
  };
}

function _activateKaTeX(element) {
  if (typeof renderMathInElement !== "function") return;
  renderMathInElement(element, {
    delimiters: [
      { left: "\\[", right: "\\]", display: true },
      { left: "\\(", right: "\\)", display: false },
      // NOTE: $...$ and $$...$$ intentionally omitted — converted to \(...\) and \[...\] in _stashFormulas
    ],
    throwOnError: false,
    strict: "ignore",
  });
}

function _plainSnippet(mdText, maxLen) {
  maxLen = maxLen || 100;
  if (!mdText) return "";
  var text = String(mdText).slice(0, Math.max(_SNIPPET_SCAN_LIMIT, maxLen * 20))
    .replace(/\$\$.+?\$\$/gs, "...")
    .replace(/\\\[.+?\\\]/gs, "...")
    .replace(/\$[^$]+?\$/g, "...")
    .replace(/\\\(.+?\\\)/g, "...")
    .replace(/#{1,6}\s+/g, "")
    .replace(/\*{1,3}(.+?)\*{1,3}/g, "$1")
    .replace(/`{1,3}[^`]*`{1,3}/g, "")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/[|:\-]+/g, " ")
    .replace(/\n+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return text.length > maxLen ? text.slice(0, maxLen) + "..." : text;
}

window.ICS.render = {
  renderMarkdown: _renderMarkdown,
  renderMarkdownPage: _renderMarkdownPage,
  activateKaTeX: _activateKaTeX,
  plainSnippet: _plainSnippet,
};
