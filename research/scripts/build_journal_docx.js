const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle,
  LevelFormat, convertInchesToTwip, ExternalHyperlink, ImageRun, SectionType,
} = require('docx');

const SRC = process.argv[2], OUT = process.argv[3];
const md = fs.readFileSync(SRC, 'utf8').replace(/\r\n/g, '\n');

const COLS = Number(process.argv[4] || 1);     // 1 = single column, 2 = double
const BODY = "Garamond", TITLEFONT = "Times New Roman";
const PT = n => n * 2;                         // half-points
const PAGE_W   = convertInchesToTwip(6.27);     // A4 minus 1" margins
const COL_GAP  = convertInchesToTwip(0.25);
const COL_W    = COLS === 2 ? Math.floor((PAGE_W - COL_GAP) / 2) : PAGE_W;
const TBL_W    = PAGE_W;   // tables span both columns
const BODY_PT  = COLS === 2 ? 10 : 11;
const TBL_PT   = 9;
const IMG_MAXW = 600;                          // px at 96 dpi, spans both columns
const IMG_MAXH = 380;

// ---- inline markdown -> TextRun[] -------------------------------------
function runs(text, base = {}) {
  const out = [];
  // links first, then bold / italic / code
  const re = /(\[([^\]]+)\]\(([^)]+)\))|(\*\*([^*]+)\*\*)|(\*([^*]+)\*)|(`([^`]+)`)|(<sup>([^<]*)<\/sup>)/g;
  let last = 0, m;
  const plain = s => { if (s) out.push(new TextRun({ text: s, font: BODY, size: PT(11), ...base })); };
  while ((m = re.exec(text)) !== null) {
    plain(text.slice(last, m.index));
    if (m[1])      out.push(new ExternalHyperlink({ link: m[3], children: [new TextRun({ text: m[2], font: BODY, size: PT(11), style: "Hyperlink", ...base })] }));
    else if (m[4]) out.push(new TextRun({ text: m[5], font: BODY, size: PT(11), bold: true, ...base }));
    else if (m[6]) out.push(new TextRun({ text: m[7], font: BODY, size: PT(11), italics: true, ...base }));
    else if (m[8]) out.push(new TextRun({ text: m[9], font: "Consolas", size: PT(10), ...base }));
    else if (m[10])out.push(new TextRun({ text: m[11], font: BODY, size: PT(11), superScript: true, ...base }));
    last = re.lastIndex;
  }
  plain(text.slice(last));
  return out.length ? out : [new TextRun({ text: "", font: BODY, size: PT(11) })];
}

const P = (text, opts = {}) => new Paragraph({
  children: runs(text),
  alignment: ragged ? AlignmentType.LEFT : AlignmentType.JUSTIFIED,
  spacing: { after: 120, line: 259 }, ...opts,
});

function tableFrom(lines) {
  const rows = lines.filter(l => !/^\|[\s:|-]+\|$/.test(l))
    .map(l => l.replace(/^\||\|$/g, '').split('|').map(c => c.trim()));
  const n = Math.max(...rows.map(r => r.length));
  const colW = Math.floor(TBL_W / n);
  return new Table({
    width: { size: TBL_W, type: WidthType.DXA },
    columnWidths: Array(n).fill(colW),
    rows: rows.map((cells, i) => new TableRow({
      tableHeader: i === 0,
      cantSplit: true,
      children: Array.from({ length: n }, (_, j) => new TableCell({
        width: { size: colW, type: WidthType.DXA },
        shading: i === 0 ? { type: ShadingType.CLEAR, fill: "EFEFEF" } : undefined,
        margins: { top: 60, bottom: 60, left: 90, right: 90 },
        children: [new Paragraph({
          children: runs(cells[j] || '', i === 0 ? { bold: true, size: PT(TBL_PT) } : { size: PT(TBL_PT) }),
          alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.RIGHT,
          spacing: { after: 0, line: 240 },
        })],
      })),
    })),
  });
}

// ---- block parse -------------------------------------------------------
// ---- PNG dimensions from the IHDR chunk ----
function pngSize(p){const b=fs.readFileSync(p);return {w:b.readUInt32BE(16),h:b.readUInt32BE(20)};}
function imageParagraph(rel){
  const abs = path.resolve(path.dirname(SRC), rel);
  const {w,h} = pngSize(abs);
  const MAXW = IMG_MAXW, MAXH = IMG_MAXH;
  let W = MAXW, H = Math.round(h * MAXW / w);
  if (H > MAXH) { H = MAXH; W = Math.round(w * MAXH / h); }
  return new Paragraph({
    children: [ new ImageRun({ type: 'png', data: fs.readFileSync(abs),
                               transformation: { width: W, height: H } }) ],
    alignment: AlignmentType.CENTER,
    spacing: { before: 160, after: 80 }, keepNext: true,
  });
}

let ragged = true;             // front matter, then again in References
const kids = [];
const wide = [];               // parallel to kids: true = must span both columns
let splitAt = null;
const push = (el, w = false) => { kids.push(el); wide.push(!!w); };
const lines = md.split('\n');
for (let i = 0; i < lines.length; i++) {
  const L = lines[i];
  if (/^\s*$/.test(L)) continue;
  if (/^---+$/.test(L.trim())) continue;

  const im = L.match(/^!\[[^\]]*\]\(([^)]+)\)\s*$/);
  if (im) { push(imageParagraph(im[1]), true); continue; }

  if (L.startsWith('|')) {                       // table
    const blk = [];
    while (i < lines.length && lines[i].startsWith('|')) blk.push(lines[i++]);
    i--;
    push(tableFrom(blk), true);
    push(new Paragraph({ text: "", spacing: { after: 160 } }), true);
    continue;
  }
  if (L.startsWith('> ')) {                      // blockquote -> boxed note
    const blk = [];
    while (i < lines.length && lines[i].startsWith('>')) blk.push(lines[i++].replace(/^>\s?/, ''));
    i--;
    push(new Paragraph({
      children: runs(blk.join(' ')), alignment: AlignmentType.JUSTIFIED,
      spacing: { before: 120, after: 160, line: 259 },
      indent: { left: 240, right: 240 },
      border: { top: { style: BorderStyle.SINGLE, size: 4, color: "999999", space: 6 },
                bottom: { style: BorderStyle.SINGLE, size: 4, color: "999999", space: 6 },
                left: { style: BorderStyle.SINGLE, size: 4, color: "999999", space: 6 },
                right: { style: BorderStyle.SINGLE, size: 4, color: "999999", space: 6 } },
    }));
    continue;
  }
  let m;
  if ((m = L.match(/^# (.+)$/))) {
    push(new Paragraph({
      children: runs(m[1]).map(r => r), alignment: AlignmentType.CENTER,
      spacing: { after: 240 }, heading: HeadingLevel.TITLE,
    }));
    continue;
  }
  if ((m = L.match(/^## (.+)$/))) {
    ragged = /^(Abstract|References|Declarations)$/i.test(m[1]) ? /References/i.test(m[1]) : ragged;
    if (/^Abstract$/i.test(m[1])) ragged = false;
    if (/^References$/i.test(m[1])) ragged = true;
    push(new Paragraph({ text: m[1], heading: HeadingLevel.HEADING_1 })); continue;
  }
  if ((m = L.match(/^### (.+)$/))) { push(new Paragraph({ text: m[1], heading: HeadingLevel.HEADING_2 })); continue; }
  if ((m = L.match(/^(\d+)\.\s+(.+)$/))) {
    push(new Paragraph({ children: runs(m[2]), numbering: { reference: "num", level: 0 },
                              alignment: AlignmentType.JUSTIFIED, spacing: { after: 100, line: 259 } }));
    continue;
  }
  if ((m = L.match(/^[-*]\s+(.+)$/))) {
    push(new Paragraph({ children: runs(m[1]), numbering: { reference: "bul", level: 0 },
                              alignment: AlignmentType.JUSTIFIED, spacing: { after: 100, line: 259 } }));
    continue;
  }
  push(P(L), /^\*\*(Table|Figure)\s+\d+:/.test(L));
  if (L.startsWith('**Keywords:**')) splitAt = kids.length;
}
if (splitAt === null) splitAt = 0;
// group consecutive children of the same width into sections
function sectionRuns(from) {
  const out = [];
  for (let i = from; i < kids.length; ) {
    const w = wide[i]; const chunk = [];
    while (i < kids.length && wide[i] === w) chunk.push(kids[i++]);
    out.push({ wide: w, children: chunk });
  }
  return out;
}

const heading = (size) => ({
  run: { font: BODY, size: PT(size), bold: true, color: "000000" },
  paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, alignment: AlignmentType.LEFT },
});

const doc = new Document({
  creator: "Bharathikannan Ilanchezhiyan",
  title: "Composition Shortcuts and Verbatim Train-Test Leakage in a Widely Used Enhancer Benchmark",
  styles: {
    default: {
      document: { run: { font: BODY, size: PT(BODY_PT) }, paragraph: { spacing: { after: 120, line: 259 } } },
      title: { run: { font: TITLEFONT, size: PT(16), bold: true, color: "000000" },
               paragraph: { spacing: { after: 240 }, alignment: AlignmentType.CENTER, keepNext: true } },
      heading1: heading(13),
      heading2: heading(11.5),
      heading3: heading(11),
    },
  },
  numbering: {
    config: [
      { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022",
          alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] },
      { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.",
          alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] },
    ],
  },
  sections: COLS === 2 ? [
    { // title, authors, abstract and keywords run full width
      properties: { page: { margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
      children: kids.slice(0, splitAt),
    },
    ...sectionRuns(splitAt).map(r => ({
      properties: {
        type: SectionType.CONTINUOUS,
        page: { margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } },
        ...(r.wide ? {} : { column: { count: 2, space: COL_GAP, equalWidth: true } }),
      },
      children: r.children,
    })),
  ] : [{
    properties: { page: { margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    children: kids,
  }],
});

Packer.toBuffer(doc).then(b => { fs.writeFileSync(OUT, b); console.log('wrote', OUT, b.length, 'bytes'); });
