const fs = require("fs");
const path = require("path");
const vm = require("vm");

const renderPath = path.join(__dirname, "..", "frontend", "js", "render.js");
const code = fs.readFileSync(renderPath, "utf8");

let parseCalls = [];
const ctx = {
  window: { ICS: {} },
  marked: {
    parse: (source) => {
      parseCalls.push(source.length);
      return "<article data-len=\"" + source.length + "\">" + source + "</article>";
    },
  },
  DOMPurify: { sanitize: (source) => source },
  renderMathInElement: () => {},
};
ctx.window.window = ctx.window;
vm.createContext(ctx);
vm.runInContext(code, ctx);

function assert(condition, message) {
  if (!condition) {
    throw new Error(message);
  }
}

const render = ctx.window.ICS.render;
const longSummary = [
  "### 复习优先级判断\n\n",
  "| 级别 | 内容 |\n|---|---|\n| 必须掌握 | 线粒体、叶绿体、ATP 合成 |\n\n",
  "A".repeat(55000),
].join("");

assert(
  typeof render.renderMarkdownPage === "function",
  "renderMarkdownPage should be exported for paged summary rendering",
);

parseCalls = [];
const firstPage = render.renderMarkdownPage(longSummary, 1, 12000);
assert(firstPage.isPaged === true, "long summary should be paged");
assert(firstPage.page === 1, "first page should stay on page 1");
assert(firstPage.pageCount === 5, "page count should be ceil(total/pageSize)");
assert(firstPage.startChar === 1, "first page should start at char 1");
assert(firstPage.endChar === 12000, "first page should end at page size");
assert(firstPage.html.includes("<pre"), "paged long summaries should render as visible text chunks");
assert(firstPage.html.includes("复习优先级判断"), "first page should show summary content");
assert(parseCalls.length === 0, "paged long summaries should not call markdown renderer");

parseCalls = [];
const lastPage = render.renderMarkdownPage(longSummary, 99, 12000);
assert(lastPage.page === 5, "page should clamp to last page");
assert(lastPage.endChar === longSummary.length, "last page should end at total chars");
assert(lastPage.html.includes("<pre"), "last page should also render as visible text");
assert(parseCalls.length === 0, "last page should not call markdown renderer");

parseCalls = [];
const singleLine = "| 级别 | 内容 |" + "B".repeat(55000);
const secondPage = render.renderMarkdownPage(singleLine, 2, 12000);
assert(secondPage.page === 2, "single-line content should move to page 2");
assert(secondPage.html.includes("B"), "page 2 of a long single line should not be blank");
assert(parseCalls.length === 0, "single-line long page should not call markdown renderer");

const padded = "| 级别 | 内容 |" + " ".repeat(55000) + "核心内容";
const paddedPage = render.renderMarkdownPage(padded, 1, 12000);
assert(paddedPage.html.includes("核心内容"), "display chunks should compact excessive padding");
assert(paddedPage.rawTotalChars === padded.length, "raw total should preserve original length metadata");
assert(paddedPage.totalChars < paddedPage.rawTotalChars, "display total should reflect compacted text length");

parseCalls = [];
const compactableMarkdown = [
  "### 复习优先级判断\n\n",
  "| 复习优先级 | 内容 | 判断依据 |\n",
  "| :--------- | ",
  "-".repeat(5000),
  " | ",
  "-".repeat(5000),
  " |\n",
  "| 必须掌握 | 细胞膜跨膜转运、骨骼肌兴奋-收缩耦联、反射弧。 | 老师重点讲解。 |\n\n",
  " ".repeat(90000),
  "正文笔记",
].join("");
const compactablePage = render.renderMarkdownPage(compactableMarkdown, 1, 12000);
assert(compactablePage.isPaged === false, "compactable markdown should render as markdown after whitespace compaction");
assert(compactablePage.isCompacted === true, "compactable markdown should report compaction");
assert(compactablePage.rawTotalChars === compactableMarkdown.length, "compacted markdown should preserve raw length metadata");
assert(compactablePage.totalChars < compactablePage.rawTotalChars, "compacted markdown display length should be shorter than raw length");
assert(parseCalls.length === 1, "compactable markdown should call markdown renderer");
assert(parseCalls[0] === compactablePage.totalChars, "markdown renderer should receive compacted display text");

parseCalls = [];
const mediumMarkdown = [
  "### 复习优先级判断\n\n",
  "| 类别 | 知识点 |\n|---|---|\n| 必须掌握 | 显微镜技术、FRET、FRAP |\n\n",
  "正文笔记\n",
  "C".repeat(13000),
].join("");
const mediumPage = render.renderMarkdownPage(mediumMarkdown, 1, 12000);
assert(mediumPage.isPaged === false, "medium summaries under render limit should render as markdown");
assert(mediumPage.pageCount === 1, "medium markdown should not be split into plain-text pages");
assert(parseCalls.length === 1, "medium markdown should call markdown renderer");
assert(parseCalls[0] === mediumMarkdown.length, "medium markdown renderer should receive the full summary");

const normal = render.renderMarkdownPage("N".repeat(45000), 1, 12000);
assert(!normal.isPaged && normal.html.includes("<article"), "45k notes stay formatted");
const structured = render.renderMarkdownPage(("### 课程重点\n" + "C".repeat(3000) + "\n\n").repeat(30), 2, 12000);
assert(structured.page === 2 && structured.html.includes("<article"), "structured long notes preserve Markdown");
console.log("frontend render paging ok");
