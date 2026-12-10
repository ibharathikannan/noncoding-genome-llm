// Build the journal report in the Elsevier research-article layout used by
// Chemometrics and Intelligent Laboratory Systems:
//   full-width title, authors with superscript letter affiliations in italics,
//   a ruled ARTICLE INFO / ABSTRACT band, then an airy two-column body in
//   Times New Roman 9.5 pt at 1.15x line spacing, italic H2 subheadings,
//   hanging-indent references, and running header + centered page numbers on p. 2+.
//
// Publisher furniture (journal masthead, DOI block, "Check for updates" badge)
// is deliberately NOT reproduced: this is an unsubmitted manuscript.
//
//   node build_journal_docx_elsevier.js <input.md> <output.docx>

const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, AlignmentType,
  Table, TableRow, TableCell, WidthType, BorderStyle,
  convertInchesToTwip, ImageRun, SectionType,
  Header, Footer, PageNumber, TabStopType, Tab,
} = require('docx');

const SRC = process.argv[2], OUT = process.argv[3];
const md = fs.readFileSync(SRC, 'utf8').replace(/\r\n/g, '\n');

const F = "Times New Roman";
const PT = n => Math.round(n * 2);
const INK = "111111", GREY = "444444";

const MARGIN = { top: 1224, right: 1008, bottom: 1224, left: 1008 }; // 0.85 / 0.70 in
const PAGE_W = convertInchesToTwip(8.27) - MARGIN.left - MARGIN.right; // 6.87 in
const COL_GAP = convertInchesToTwip(0.28);                              // airy gutter
const COL_W = Math.floor((PAGE_W - COL_GAP) / 2);
const INDENT = convertInchesToTwip(0.18);
const BODY_PT = 9.5;
const BODY_LINE = 276; // 1.15x line spacing (clean 10-page Elsevier layout)

const MATH_RE = /([ℝ∈∑√∩∪⊕⊤𝟙ŷεσΔ]+)/g;
function pushStyledText(out, s, base) {
  if (!s) return;
  let last = 0, mm;
  MATH_RE.lastIndex = 0;
  while ((mm = MATH_RE.exec(s)) !== null) {
    if (mm.index > last) out.push(new TextRun({ text: s.slice(last, mm.index), font: F, color: INK, ...base }));
    out.push(new TextRun({ text: mm[0], color: INK, ...base, font: "Cambria Math" }));
    last = mm.index + mm[0].length;
  }
  if (last < s.length) out.push(new TextRun({ text: s.slice(last), font: F, color: INK, ...base }));
}

// ---- inline markdown -> runs -------------------------------------------
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*\*[^*]+\*\*\*|\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|<sup>[^<]*<\/sup>|<sub>[^<]*<\/sub>)/g;
  let last = 0, m;
  const plain = s => pushStyledText(out, s, base);
  while ((m = re.exec(text)) !== null) {
    plain(text.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith('***')) pushStyledText(out, tok.slice(3, -3), { bold: true, italics: true, ...base });
    else if (tok.startsWith('**')) pushStyledText(out, tok.slice(2, -2), { bold: true, ...base });
    else if (tok.startsWith('`')) out.push(new TextRun({ text: tok.slice(1, -1), font: "Consolas", color: INK, ...base, size: (base.size || PT(BODY_PT)) - 2 }));
    else if (tok.startsWith('<sup>')) pushStyledText(out, tok.slice(5, -6), { superScript: true, ...base });
    else if (tok.startsWith('<sub>')) pushStyledText(out, tok.slice(5, -6), { subScript: true, ...base });
    else pushStyledText(out, tok.slice(1, -1), { italics: true, ...base });
    last = m.index + tok.length;
  }
  plain(text.slice(last));
  return out.length ? out : [new TextRun({ text: "", font: F, color: INK, ...base })];
}

const spaced = s => s.split('').join(' ');
const LETTERS = "abcdefghijklmnop";
const toLetters = s => s.replace(/\d+/g, d => LETTERS[parseInt(d, 10) - 1] || d);

function para(children, o = {}) {
  return new Paragraph({
    children, alignment: o.align || AlignmentType.JUSTIFIED,
    spacing: { before: o.before || 0, after: o.after || 0, line: o.line || BODY_LINE },
    indent: o.indent, keepNext: o.keepNext, border: o.border,
  });
}

// =========================================================================
// split the source into front matter and body
// =========================================================================
const lines = md.split('\n');
let title = '', authorLine = '', corresp = '', keywords = '';
const affils = [], abstractParas = [];
let i = 0, seenAbstract = false;

for (; i < lines.length; i++) {
  const L = lines[i].trim();
  if (!L || L === '---') continue;
  if (L.startsWith('# ')) { title = L.slice(2); continue; }
  if (/^## 1\./.test(L)) break;
  if (L === '## Abstract') { seenAbstract = true; continue; }
  if (L.startsWith('**Keywords:**')) { keywords = L.replace('**Keywords:**', '').trim(); continue; }
  if (L.startsWith('**Article Type:**')) continue;
  if (/^<sup>\*<\/sup>/.test(L)) { corresp = L.replace(/^<sup>\*<\/sup>\s*/, ''); continue; }
  if (/^<sup>\d+<\/sup>/.test(L)) {
    const n = parseInt(L.match(/^<sup>(\d+)<\/sup>/)[1], 10);
    affils.push([LETTERS[n - 1], L.replace(/^<sup>\d+<\/sup>\s*/, '')]);
    continue;
  }
  if (!authorLine && L.startsWith('**')) { authorLine = L; continue; }
  if (seenAbstract) abstractParas.push(L);
}
const bodyLines = lines.slice(i);

// =========================================================================
// front matter
// =========================================================================
const front = [];

// Regular weight, not bold: Elsevier research-article titles are set in a
// large regular face (the MaskDNA-PGD reference paper sets its title at 13.4pt
// regular, left-aligned), unlike the AIJR template's 16pt bold centred.
front.push(para(runs(title, { size: PT(16.5), bold: false }),
  { align: AlignmentType.LEFT, after: 180, line: 288 }));

front.push(para(runs(toLetters(authorLine).replace(/\*\*/g, ''), { size: PT(11) }),
  { align: AlignmentType.LEFT, after: 100, line: 252 }));

affils.forEach(([letter, text], k) => {
  front.push(new Paragraph({
    children: [
      new TextRun({ text: letter, superScript: true, italics: true, font: F, size: PT(8), color: GREY }),
      new TextRun({ text: " " + text, italics: true, font: F, size: PT(8), color: GREY }),
    ],
    alignment: AlignmentType.LEFT,
    spacing: { after: k === affils.length - 1 ? 60 : 20, line: 228 },
  }));
});
if (corresp) {
  front.push(new Paragraph({
    children: [
      new TextRun({ text: "*", superScript: true, font: F, size: PT(8), color: GREY }),
      new TextRun({ text: " " + corresp, italics: true, font: F, size: PT(8), color: GREY }),
    ],
    alignment: AlignmentType.LEFT, spacing: { after: 180, line: 228 },
  }));
}

// ---- the ruled ARTICLE INFO / ABSTRACT band ----
const RULE = { style: BorderStyle.SINGLE, size: 6, color: "222222" };
const LIGHT_RULE = { style: BorderStyle.SINGLE, size: 4, color: "BBBBBB" };
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const infoW = Math.floor(PAGE_W * 0.28), absW = PAGE_W - infoW;

function bandCell(children, w) {
  return new TableCell({
    width: { size: w, type: WidthType.DXA },
    margins: { top: 150, bottom: 160, left: 0, right: w === infoW ? 280 : 0 },
    borders: { top: RULE, bottom: RULE, left: NONE, right: NONE },
    children,
  });
}

const infoCell = [
  para([new TextRun({ text: spaced("ARTICLE INFO"), font: F, size: PT(8.5), bold: true, color: INK })],
    { align: AlignmentType.LEFT, after: 140, line: 240 }),
  para([new TextRun({ text: "Keywords:", italics: true, font: F, size: PT(8.5), color: INK })],
    { align: AlignmentType.LEFT, after: 40, line: 228 }),
  ...keywords.split(',').map(k => {
    const w = k.trim();
    return para([new TextRun({ text: w.charAt(0).toUpperCase() + w.slice(1), font: F, size: PT(8.5), color: GREY })],
      { align: AlignmentType.LEFT, after: 25, line: 228 });
  }),
];

const absCell = [
  para([new TextRun({ text: spaced("ABSTRACT"), font: F, size: PT(8.5), bold: true, color: INK })],
    { align: AlignmentType.LEFT, after: 140, line: 240 }),
  ...abstractParas.map(t => para(runs(t, { size: PT(8.8) }), { after: 90, line: 252 })),
];

const band = new Table({
  width: { size: PAGE_W, type: WidthType.DXA },
  columnWidths: [infoW, absW],
  borders: { top: RULE, bottom: RULE, left: NONE, right: NONE,
             insideHorizontal: NONE, insideVertical: NONE },
  rows: [new TableRow({ children: [bandCell(infoCell, infoW), bandCell(absCell, absW)] })],
});
front.push(band);
front.push(para([new TextRun({ text: "", font: F, size: PT(8) })], { after: 160 }));

// =========================================================================
// body
// =========================================================================
const kids = [], wide = [];
const push = (el, w = false) => { kids.push(el); wide.push(!!w); };
let firstInSection = true;

function pngSize(p) { const b = fs.readFileSync(p); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }

function tableFrom(blk) {
  const sepLine = blk.find(l => /^\|[\s:|-]+\|$/.test(l)) || '';
  const aligns = sepLine
    ? sepLine.replace(/^\||\|$/g, '').split('|').map(c => c.trim().endsWith(':') ? AlignmentType.RIGHT : AlignmentType.LEFT)
    : [];
  const rows = blk.filter(l => !/^\|[\s:|-]+\|$/.test(l))
    .map(l => l.replace(/^\||\|$/g, '').split('|').map(c => c.trim()));
  const n = Math.max(...rows.map(r => r.length));
  const colW = Math.floor(PAGE_W / n);
  return new Table({
    width: { size: PAGE_W, type: WidthType.DXA },
    columnWidths: Array(n).fill(colW),
    rows: rows.map((cells, ri) => new TableRow({
      tableHeader: ri === 0, cantSplit: true,
      children: Array.from({ length: n }, (_, ci) => new TableCell({
        width: { size: colW, type: WidthType.DXA },
        margins: { top: 75, bottom: 75, left: 90, right: 90 },
        borders: ri === 0
          ? { top: RULE, bottom: RULE, left: NONE, right: NONE }
          : { top: NONE, bottom: ri === rows.length - 1 ? RULE : LIGHT_RULE, left: NONE, right: NONE },
        // A short table is bound together with keepNext so it moves whole to
        // the next page rather than stranding a row or two under its caption.
        // A long one is left free to break: its header row repeats
        // (tableHeader above), which is the normal journal treatment and costs
        // no extra page.
        children: [para(runs(cells[ci] || '', { size: PT(8.5), bold: ri === 0 }),
          { align: aligns[ci] || (ci === 0 ? AlignmentType.LEFT : AlignmentType.RIGHT), line: 240,
            keepNext: rows.length <= 8 && ri < rows.length - 1 })],
      })),
    })),
  });
}

function equationTable(formula, num) {
  const eqW = Math.floor(COL_W * 0.86), numW = COL_W - eqW;
  return new Table({
    width: { size: COL_W, type: WidthType.DXA },
    columnWidths: [eqW, numW],
    borders: { top: NONE, bottom: NONE, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE },
    rows: [new TableRow({
      cantSplit: true,
      children: [
        new TableCell({
          width: { size: eqW, type: WidthType.DXA },
          borders: { top: NONE, bottom: NONE, left: NONE, right: NONE },
          margins: { top: 80, bottom: 80, left: 20, right: 20 },
          // ' // ' in the source splits a long formula over stacked centred
          // lines sharing one equation number, rather than letting Word wrap it
          // arbitrarily and strand a fragment such as '+ e)' on its own line.
          children: formula.split(' // ').map((part) =>
            para(runs(part.trim(), { font: "Cambria Math", size: PT(9) }),
              { align: AlignmentType.CENTER, before: 20, after: 20, line: 252 })),
        }),
        new TableCell({
          width: { size: numW, type: WidthType.DXA },
          borders: { top: NONE, bottom: NONE, left: NONE, right: NONE },
          margins: { top: 80, bottom: 80, left: 10, right: 10 },
          children: [para([new TextRun({ text: num, font: F, size: PT(9), color: INK })],
            { align: AlignmentType.RIGHT, before: 20, after: 20, line: 252 })],
        }),
      ],
    })],
  });
}

for (let j = 0; j < bodyLines.length; j++) {
  const L = bodyLines[j];
  if (/^\s*$/.test(L) || /^---+$/.test(L.trim())) continue;
  let m;

  if ((m = L.match(/^\$\$\s*(.+?)\s*\|\s*(\(\d+\))\s*\$\$\s*$/))) {
    push(equationTable(m[1], m[2]), false);
    firstInSection = true;
    continue;
  }

  if (L.startsWith('|')) {
    const blk = [];
    while (j < bodyLines.length && bodyLines[j].startsWith('|')) blk.push(bodyLines[j++]);
    j--;
    push(tableFrom(blk), true);
    push(para([new TextRun({ text: "", font: F, size: PT(6) })], { after: 140 }), true);
    firstInSection = true;
    continue;
  }

  if ((m = L.match(/^!\[[^\]]*\]\(([^)]+)\)\s*$/))) {
    const abs = path.resolve(path.dirname(SRC), m[1]);
    const { w: pw, h: ph } = pngSize(abs);
    let W = 640, H = Math.round(640 * ph / pw);
    if (H > 460) { H = 460; W = Math.round(460 * pw / ph); }
    push(new Paragraph({
      children: [new ImageRun({ type: 'png', data: fs.readFileSync(abs),
                                transformation: { width: W, height: H } })],
      alignment: AlignmentType.CENTER,
      spacing: { before: 180, after: 80, line: 240 },
      keepNext: true,
    }), true);
    firstInSection = true;
    continue;
  }

  if ((m = L.match(/^## (.+)$/))) {
    push(para(runs(m[1], { size: PT(10.5), bold: true }),
      { align: AlignmentType.LEFT, before: 260, after: 100, keepNext: true, line: 264 }));
    firstInSection = true;
    continue;
  }
  if ((m = L.match(/^### (.+)$/))) {
    // Italic H2 subsection headings, matching Elsevier Chemometrics style
    push(para(runs(m[1], { size: PT(9.5), italics: true }),
      { align: AlignmentType.LEFT, before: 180, after: 70, keepNext: true, line: 252 }));
    firstInSection = true;
    continue;
  }
  if ((m = L.match(/^[-*]\s+(.+)$/))) {
    push(para([new TextRun({ children: ["•", new Tab()], font: F, size: PT(BODY_PT), color: INK }), ...runs(m[1], { size: PT(BODY_PT) })],
      { indent: { left: convertInchesToTwip(0.20), hanging: convertInchesToTwip(0.20) }, after: 55, line: BODY_LINE }));
    firstInSection = true;
    continue;
  }
  if ((m = L.match(/^(\d+)\.\s+(.+)$/)) && !/^\d+\.\s*$/.test(L)) {
    push(para([new TextRun({ children: [m[1] + ".", new Tab()], font: F, size: PT(BODY_PT), color: INK }), ...runs(m[2], { size: PT(BODY_PT) })],
      { indent: { left: convertInchesToTwip(0.22), hanging: convertInchesToTwip(0.22) }, after: 55, line: BODY_LINE }));
    firstInSection = true;
    continue;
  }
  if (L.startsWith('> ')) {
    const blk = [];
    while (j < bodyLines.length && bodyLines[j].startsWith('>')) blk.push(bodyLines[j++].replace(/^>\s?/, ''));
    j--;
    push(para(runs(blk.join(' '), { size: PT(8.8) }),
      { indent: { left: 180, right: 180 }, before: 100, after: 140, line: 252 }));
    firstInSection = true;
    continue;
  }

  const isCaption = /^\*\*(Table|Figure)\s+\d+:\*\*/.test(L);
  const isRef = /^\[\d+\]/.test(L);
  if (isRef) {
    const refMatch = L.match(/^(\[\d+\])\s+(.+)$/);
    if (refMatch) {
      push(para([
        new TextRun({ children: [refMatch[1], new Tab()], font: F, size: PT(8), color: GREY }),
        ...runs(refMatch[2], { size: PT(8) }),
      ], {
        align: AlignmentType.LEFT,
        indent: { left: 360, hanging: 360 },
        after: 55,
        line: 240,
      }), false);
      firstInSection = true;
      continue;
    }
  }

  push(para(runs(L, { size: isCaption ? PT(8.5) : PT(BODY_PT) }), {
    align: isCaption ? AlignmentType.LEFT : AlignmentType.JUSTIFIED,
    indent: (firstInSection || isCaption) ? undefined : { firstLine: INDENT },
    before: isCaption && L.startsWith('**Table') ? 140 : 0,
    after: isCaption ? 140 : 50,
    keepNext: isCaption && L.startsWith('**Table'),
    line: isCaption ? 240 : BODY_LINE,
  }), isCaption);
  firstInSection = false;
}

// group runs of equal width into continuous sections
const runsOf = [];
for (let k = 0; k < kids.length;) {
  const w = wide[k], chunk = [];
  while (k < kids.length && wide[k] === w) chunk.push(kids[k++]);
  runsOf.push({ wide: w, children: chunk });
}

// Running header & footer for pages 2+ (clean first page, matching Zheng et al. 2023)
const runningHeader = new Header({
  children: [new Paragraph({
    tabStops: [{ type: TabStopType.RIGHT, position: PAGE_W }],
    children: [
      new TextRun({ text: "B. Ilanchezhiyan et al.", italics: true, font: F, size: PT(8), color: GREY }),
      new TextRun({ children: [new Tab(), "Composition Shortcuts and Verbatim Leakage in iEnhancer-2L"], italics: true, font: F, size: PT(8), color: GREY }),
    ],
    spacing: { after: 100 },
  })],
});

const emptyHeader = new Header({ children: [new Paragraph({ children: [] })] });

const pageFooter = new Footer({
  children: [new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ children: [PageNumber.CURRENT], font: F, size: PT(8.5), color: GREY })],
  })],
});

const doc = new Document({
  creator: "Bharathikannan Ilanchezhiyan",
  title: title,
  // Justified 9pt text in a narrow two-column measure opens ugly word gaps
  // whenever a line holds a long unbreakable token (a path, a URL, a model id).
  // Hyphenation is what the journals themselves use to close them.
  hyphenation: { autoHyphenation: true, hyphenationZone: 170, consecutiveHyphenLimit: 3, doNotHyphenateCaps: true },
  styles: { default: { document: { run: { font: F, size: PT(BODY_PT), color: INK },
                                   paragraph: { spacing: { after: 50, line: BODY_LINE } } } } },
  sections: [
    {
      properties: {
        page: { margin: MARGIN },
        titlePage: true,
      },
      headers: { default: runningHeader, first: emptyHeader },
      footers: { default: pageFooter, first: pageFooter },
      children: front,
    },
    ...runsOf.map(r => ({
      properties: {
        type: SectionType.CONTINUOUS,
        page: { margin: MARGIN },
        ...(r.wide ? {} : { column: { count: 2, space: COL_GAP, equalWidth: true } }),
      },
      children: r.children,
    })),
  ],
});

Packer.toBuffer(doc).then(b => { fs.writeFileSync(OUT, b); console.log('wrote', OUT, b.length, 'bytes'); });
