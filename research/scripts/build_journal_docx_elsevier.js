// Build the journal report in the Elsevier research-article layout used by
// Chemometrics and Intelligent Laboratory Systems:
//   full-width title, authors with superscript letter affiliations in italics,
//   a ruled ARTICLE INFO / ABSTRACT band, then a two-column body in Times at
//   9 pt with first-line indents and no inter-paragraph space.
//
// Publisher furniture (journal masthead, DOI block, "Check for updates" badge)
// is deliberately NOT reproduced: this is an unsubmitted manuscript and that
// branding would imply it had been published there.
//
//   node build_elsevier.js <input.md> <output.docx>

const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, AlignmentType, HeadingLevel,
  Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle,
  LevelFormat, convertInchesToTwip, ImageRun, SectionType,
} = require('docx');

const SRC = process.argv[2], OUT = process.argv[3];
const md = fs.readFileSync(SRC, 'utf8').replace(/\r\n/g, '\n');

const F = "Times New Roman";
const PT = n => Math.round(n * 2);
const INK = "000000", GREY = "3C3C3C";

const MARGIN = { top: 1296, right: 1080, bottom: 1296, left: 1080 }; // 0.9 / 0.75 in
const PAGE_W = convertInchesToTwip(8.27) - MARGIN.left - MARGIN.right;
const COL_GAP = convertInchesToTwip(0.22);
const INDENT = convertInchesToTwip(0.17);

// ---- inline markdown -> runs -------------------------------------------
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*\*[^*]+\*\*\*|\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|<sup>[^<]*<\/sup>|<sub>[^<]*<\/sub>)/g;
  let last = 0, m;
  const plain = s => { if (s) out.push(new TextRun({ text: s, font: F, ...base })); };
  while ((m = re.exec(text)) !== null) {
    plain(text.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith('***')) out.push(new TextRun({ text: tok.slice(3, -3), bold: true, italics: true, font: F, ...base }));
    else if (tok.startsWith('**')) out.push(new TextRun({ text: tok.slice(2, -2), bold: true, font: F, ...base }));
    else if (tok.startsWith('`')) out.push(new TextRun({ text: tok.slice(1, -1), font: "Courier New", ...base, size: (base.size || PT(9)) - 1 }));
    else if (tok.startsWith('<sup>')) out.push(new TextRun({ text: tok.slice(5, -6), superScript: true, font: F, ...base }));
    else if (tok.startsWith('<sub>')) out.push(new TextRun({ text: tok.slice(5, -6), subScript: true, font: F, ...base }));
    else out.push(new TextRun({ text: tok.slice(1, -1), italics: true, font: F, ...base }));
    last = m.index + tok.length;
  }
  plain(text.slice(last));
  return out.length ? out : [new TextRun({ text: "", font: F, ...base })];
}

const spaced = s => s.split('').join(' ');          // A R T I C L E   I N F O
const LETTERS = "abcdefghijklmnop";
const toLetters = s => s.replace(/\d+/g, d => LETTERS[parseInt(d, 10) - 1] || d);

function para(children, o = {}) {
  return new Paragraph({
    children, alignment: o.align || AlignmentType.JUSTIFIED,
    spacing: { before: o.before || 0, after: o.after || 0, line: o.line || 218 },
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
  if (/^## 1\./.test(L)) break;                       // body starts here
  if (L === '## Abstract') { seenAbstract = true; continue; }
  if (L.startsWith('**Keywords:**')) { keywords = L.replace('**Keywords:**', '').trim(); continue; }
  if (L.startsWith('**Article Type:**')) continue;    // not shown in this layout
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

front.push(para(runs(title, { size: PT(17) }),
  { align: AlignmentType.LEFT, after: 200, line: 264 }));

front.push(para(runs(toLetters(authorLine).replace(/\*\*/g, ''), { size: PT(11) }),
  { align: AlignmentType.LEFT, after: 90, line: 240 }));

affils.forEach(([letter, text], k) => {
  front.push(new Paragraph({
    children: [
      new TextRun({ text: letter, superScript: true, italics: true, font: F, size: PT(7.5) }),
      new TextRun({ text: " " + text, italics: true, font: F, size: PT(7.5) }),
    ],
    alignment: AlignmentType.LEFT,
    spacing: { after: k === affils.length - 1 ? 60 : 10, line: 200 },
  }));
});
if (corresp) {
  front.push(new Paragraph({
    children: [
      new TextRun({ text: "*", superScript: true, font: F, size: PT(7.5) }),
      new TextRun({ text: " " + corresp, italics: true, font: F, size: PT(7.5) }),
    ],
    alignment: AlignmentType.LEFT, spacing: { after: 160, line: 200 },
  }));
}

// ---- the ruled ARTICLE INFO / ABSTRACT band ----
const RULE = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const infoW = Math.floor(PAGE_W * 0.30), absW = PAGE_W - infoW;

function bandCell(children, w) {
  return new TableCell({
    width: { size: w, type: WidthType.DXA },
    margins: { top: 140, bottom: 160, left: 0, right: w === infoW ? 300 : 0 },
    borders: { top: RULE, bottom: RULE, left: NONE, right: NONE },
    children,
  });
}

const infoCell = [
  para([new TextRun({ text: spaced("ARTICLE INFO"), font: F, size: PT(8.5) })],
    { align: AlignmentType.LEFT, after: 160, line: 240 }),
  para([new TextRun({ text: "Keywords:", italics: true, font: F, size: PT(8) })],
    { align: AlignmentType.LEFT, after: 30, line: 200 }),
  ...keywords.split(',').map(k => {
    const w = k.trim();
    return para([new TextRun({ text: w.charAt(0).toUpperCase() + w.slice(1), font: F, size: PT(8) })],
      { align: AlignmentType.LEFT, after: 10, line: 200 });
  }),
];

const absCell = [
  para([new TextRun({ text: spaced("ABSTRACT"), font: F, size: PT(8.5) })],
    { align: AlignmentType.LEFT, after: 160, line: 240 }),
  ...abstractParas.map(t => para(runs(t, { size: PT(8.5) }), { after: 90, line: 212 })),
];

const band = new Table({
  width: { size: PAGE_W, type: WidthType.DXA },
  columnWidths: [infoW, absW],
  borders: { top: RULE, bottom: RULE, left: NONE, right: NONE,
             insideHorizontal: NONE, insideVertical: NONE },
  rows: [new TableRow({ children: [bandCell(infoCell, infoW), bandCell(absCell, absW)] })],
});
front.push(band);
front.push(para([new TextRun({ text: "", font: F, size: PT(9) })], { after: 180 }));

// =========================================================================
// body
// =========================================================================
const kids = [], wide = [];
const push = (el, w = false) => { kids.push(el); wide.push(!!w); };
let firstInSection = true;

function pngSize(p) { const b = fs.readFileSync(p); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }

function tableFrom(blk) {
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
        margins: { top: 50, bottom: 50, left: 80, right: 80 },
        borders: ri === 0
          ? { top: RULE, bottom: RULE, left: NONE, right: NONE }
          : { top: NONE, bottom: ri === rows.length - 1 ? RULE : NONE, left: NONE, right: NONE },
        children: [para(runs(cells[ci] || '', { size: PT(8), bold: ri === 0 }),
          { align: ci === 0 ? AlignmentType.LEFT : AlignmentType.RIGHT, line: 200 })],
      })),
    })),
  });
}

for (let j = 0; j < bodyLines.length; j++) {
  const L = bodyLines[j];
  if (/^\s*$/.test(L) || /^---+$/.test(L.trim())) continue;
  let m;

  if (L.startsWith('|')) {
    const blk = [];
    while (j < bodyLines.length && bodyLines[j].startsWith('|')) blk.push(bodyLines[j++]);
    j--;
    push(tableFrom(blk), true);
    push(para([new TextRun({ text: "", font: F, size: PT(8) })], { after: 140 }), true);
    firstInSection = true;
    continue;
  }

  if ((m = L.match(/^!\[[^\]]*\]\(([^)]+)\)\s*$/))) {
    const abs = path.resolve(path.dirname(SRC), m[1]);
    const { w: pw, h: ph } = pngSize(abs);
    let W = 640, H = Math.round(640 * ph / pw);
    if (H > 360) { H = 360; W = Math.round(360 * pw / ph); }
    push(new Paragraph({
      children: [new ImageRun({ type: 'png', data: fs.readFileSync(abs),
                                transformation: { width: W, height: H } })],
      alignment: AlignmentType.CENTER,
      spacing: { before: 140, after: 60, line: 240 },   // 0.9-line default clips the image
      keepNext: true,
    }), true);
    firstInSection = true;
    continue;
  }

  if ((m = L.match(/^## (.+)$/))) {
    push(para(runs(m[1], { size: PT(9.5), bold: true }),
      { align: AlignmentType.LEFT, before: 200, after: 80, keepNext: true, line: 220 }));
    firstInSection = true;
    continue;
  }
  if ((m = L.match(/^### (.+)$/))) {
    push(para(runs(m[1], { size: PT(9), bold: true }),
      { align: AlignmentType.LEFT, before: 160, after: 60, keepNext: true, line: 220 }));
    firstInSection = true;
    continue;
  }
  if ((m = L.match(/^[-*]\s+(.+)$/))) {
    push(para([new TextRun({ text: "•	", font: F, size: PT(9) }), ...runs(m[1], { size: PT(9) })],
      { indent: { left: convertInchesToTwip(0.18), hanging: convertInchesToTwip(0.18) }, after: 20 }));
    firstInSection = true;
    continue;
  }
  if ((m = L.match(/^(\d+)\.\s+(.+)$/)) && !/^\d+\.\s*$/.test(L)) {
    push(para([new TextRun({ text: m[1] + ".	", font: F, size: PT(9) }), ...runs(m[2], { size: PT(9) })],
      { indent: { left: convertInchesToTwip(0.22), hanging: convertInchesToTwip(0.22) }, after: 20 }));
    firstInSection = true;
    continue;
  }
  if (L.startsWith('> ')) {
    const blk = [];
    while (j < bodyLines.length && bodyLines[j].startsWith('>')) blk.push(bodyLines[j++].replace(/^>\s?/, ''));
    j--;
    push(para(runs(blk.join(' '), { size: PT(8.5) }),
      { indent: { left: 180, right: 180 }, before: 80, after: 120 }));
    firstInSection = true;
    continue;
  }

  // captions ride full width with the table or figure they belong to
  const isCaption = /^\*\*(Table|Figure)\s+\d+:\*\*/.test(L);
  const isRef = /^\[\d+\]/.test(L);
  push(para(runs(L, { size: isCaption ? PT(8) : PT(9) }), {
    align: isRef ? AlignmentType.LEFT : AlignmentType.JUSTIFIED,
    indent: (firstInSection || isCaption || isRef) ? undefined : { firstLine: INDENT },
    after: (isCaption || isRef) ? 80 : 0,
    line: isRef ? 200 : 218,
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

const doc = new Document({
  creator: "Bharathikannan Ilanchezhiyan",
  title: title,
  styles: { default: { document: { run: { font: F, size: PT(9), color: INK },
                                   paragraph: { spacing: { after: 0, line: 218 } } } } },
  sections: [
    { properties: { page: { margin: MARGIN } }, children: front },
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
