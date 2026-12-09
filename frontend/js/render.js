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

var _FORMULA_PLACEHOLDER_PREFIX = "";
var _FORMULA_PLACEHOLDER_SUFFIX = "";
var _SNIPPET_SCAN_LIMIT = 6000;
var _MARKDOWN_RENDER_LIMIT = 80000;
var _MARKDOWN_PAGE_SIZE = 40000;
var _PLAIN_FALLBACK_LIMIT = 200000;
var _MAX_SAFE_LINE_LENGTH = 50000;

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

/** Replace $...$ and $$...$$ with placeholders so marked won't touch them. */
function _stashFormulas(mdText) {
  var formulas = [];
  function stash(replacement) {
    var key = _FORMULA_PLACEHOLDER_PREFIX + formulas.length + _FORMULA_PLACEHOLDER_SUFFIX;
    formulas.push(replacement);
    return key;
  }

  var text = mdText;

  // 1. Stash existing \(...\) and \[...\] (already-LaTeX, protect from double-processing)
  text = text.replace(/(\\\([\s\S]*?\\\))|(\\\[[\s\S]*?\\\])/g, function (m) {
    return stash(m);
  });

  // 2. Stash $$...$$ (must run before $ → to avoid consuming individual $ chars of $$)
  text = text.replace(/\$\$([\s\S]*?)\$\$/g, function (_, f) {
    return stash("\\[" + f + "\\]");
  });

  // 3. Stash $...$ (inline math — non-greedy to pair nearest closing $)
  text = text.replace(/\$([\s\S]+?)\$/g, function (_, f) {
    return stash("\\(" + f + "\\)");
  });

  return { text: text, formulas: formulas };
}

/** Restore stashed formulas in the HTML output after marked.parse(). */
function _restoreFormulas(html, formulas) {
  for (var i = 0; i < formulas.length; i++) {
    html = html.split(_FORMULA_PLACEHOLDER_PREFIX + i + _FORMULA_PLACEHOLDER_SUFFIX).join(formulas[i]);
  }
  return html;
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
      { left: "$$", right: "$$", display: true },
      { left: "\\[", right: "\\]", display: true },
      { left: "\\(", right: "\\)", display: false },
      // NOTE: $...$ intentionally omitted from KaTeX — converted to \(...\) in _stashFormulas
    ],
    throwOnError: false,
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
