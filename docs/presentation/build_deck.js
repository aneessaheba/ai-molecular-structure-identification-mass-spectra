// Builds the final presentation: node docs/presentation/build_deck.js <out.pptx>
// Needs pptxgenjs (npm install pptxgenjs) and, for the theme colors, the pptx skill's apply_theme.js
// passed as APPLY_THEME=/path/to/apply_theme.js. Numbers come from the final report's tables.
const path = require("path");
const pptxgen = require("pptxgenjs");

const OUT = process.argv[2] || path.join(__dirname, "Final_Presentation.pptx");
const FIG = path.join(__dirname, "..", "report", "final", "figures");
const fig = (name) => path.join(FIG, name);

const THEME = {
  name: "CASMI Group 1",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "15302B", lt1: "FFFFFF", dk2: "0F5C4D", lt2: "E4F4EC",
    accent1: "2E8B57", accent2: "E0703F", accent3: "8FD3B6", accent4: "F2C14E",
    accent5: "5C7A70", accent6: "B23A48", hlink: "2E8B57", folHlink: "5C7A70",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Molecular Structure Identification from Tandem Mass Spectra";
pres.author = "DATA 266 Project Group 1";
const C = pres.SchemeColor;
const W = 13.33;
const M = 0.6;

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 6.9, y: 1.7, w: W - 6.9 - M, h: 2.3, fontSize: 34, bold: true, color: C.background1, align: "left", valign: "top" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 6.9, y: 4.1, w: W - 6.9 - M, h: 2.6, fontSize: 16, color: C.background2, align: "left", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  margin: [1.5, M, 0.7, M],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M + 1.0, y: 0.35, w: W - 2 * M - 2.5, h: 0.95, fontSize: 28, bold: true, color: C.text2, align: "left", valign: "middle" }, text: "" } },
    { text: { text: "DATA 266 Group 1 · Enveda CASMI 2026", options: { x: M, y: 7.02, w: 6, h: 0.3, fontSize: 10, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.02, w: 0.6, h: 0.3, fontSize: 10, color: HEX.accent5, align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.55, w: 8.0, h: 1.3, fontSize: 30, bold: true, color: C.background1, align: "left", valign: "middle" }, text: "" } },
  ],
});

// ---- chemistry motif: hexagonal rings, atoms and bonds, a stick spectrum -----------------------
const HEXH = 0.866; // height of a flat-top hexagon relative to its width
function hex(s, x, y, w, o = {}) {
  const opt = { x, y, w, h: w * HEXH, objectName: o.name || "ring" };
  if (o.fill) opt.fill = { color: o.fill, transparency: o.ft || 0 };
  opt.line = o.line ? { color: o.line, width: o.lw || 1, transparency: o.lt || 0 } : { type: "none" };
  s.addShape(pres.shapes.HEXAGON, opt);
}
function atom(s, cx, cy, r, color, t) {
  s.addShape(pres.shapes.OVAL, { x: cx - r, y: cy - r, w: 2 * r, h: 2 * r, fill: { color, transparency: t || 0 }, line: { type: "none" }, objectName: "atom" });
}
function bond(s, x1, y1, x2, y2, color, lw, t) {
  s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipV: (x2 - x1) * (y2 - y1) < 0, line: { color, width: lw || 1.5, transparency: t || 0 }, objectName: "bond" });
}
// honeycomb of fused rings; `skip` lists "col,row" cells left empty so it reads as a molecule, not a grid
function lattice(s, x0, y0, cols, rows, w, o = {}) {
  const h = w * HEXH, skip = new Set(o.skip || []);
  for (let c = 0; c < cols; c++) for (let r = 0; r < rows; r++) {
    if (skip.has(`${c},${r}`)) continue;
    const filled = (o.filled || []).includes(`${c},${r}`);
    hex(s, x0 + c * 0.75 * w, y0 + r * h + (c % 2) * h / 2, w, { line: o.line, lw: o.lw || 1.25, lt: o.lt || 0, fill: filled ? o.fillColor : undefined, ft: o.ft || 0 });
  }
}
// a stick spectrum: [relative m/z position, relative intensity]
const PEAKS = [[0.04, 0.12], [0.10, 0.3], [0.16, 0.18], [0.24, 0.55], [0.29, 0.22], [0.37, 0.35], [0.45, 0.14], [0.52, 0.72], [0.58, 0.26], [0.66, 0.4], [0.73, 0.16], [0.81, 1.0], [0.88, 0.3], [0.95, 0.1]];
function spectrum(s, x, y, w, h, color, t) {
  PEAKS.forEach(([px, ph]) => s.addShape(pres.shapes.RECTANGLE, { x: x + px * w, y: y + h * (1 - ph), w: 0.045, h: h * ph, fill: { color, transparency: t || 0 }, line: { type: "none" }, objectName: "peak" }));
}
const NAVY = HEX.dk1, MINT = HEX.accent3;
const PANEL = "17715E";                                   // the lighter wave on the navy slides
const LIGHT = { stroke: HEX.dk2, glass: HEX.lt1, liquid: MINT, atoms: [MINT, HEX.accent4, HEX.accent1], lw: 1.75 };
const DARK = { stroke: "FFFFFF", glass: PANEL, liquid: MINT, atoms: [MINT, HEX.accent4, "FFFFFF"], lw: 2 };
let ART = LIGHT;
const STROKE = () => ({ color: ART.stroke, width: ART.lw });
function ringBadge(s, x, y, w, label) {
  hex(s, x, y, w, { fill: HEX.dk2, name: "section ring" });
  s.addText(label, { isTextBox: true, margin: 0, x, y, w, h: w * HEXH, align: "center", valign: "middle", fontSize: 18, bold: true, color: C.background1, fontFace: THEME.headFontFace });
}
// two oversized pale rings running off the bottom-right corner, behind the content
function backdrop(s) {
  hex(s, W - 2.55, 5.05, 2.9, { fill: HEX.lt2, ft: 35, name: "backdrop ring" });
  hex(s, W - 4.6, 6.2, 2.2, { fill: HEX.lt2, ft: 55, name: "backdrop ring" });
}
// ball-and-stick molecule: a centre atom with satellites at the given angles (degrees)
function molecule(s, cx, cy, r, angles, centre) {
  const len = r * 2.7;
  angles.forEach((deg) => { const a = (deg * Math.PI) / 180; bond(s, cx, cy, cx + len * Math.cos(a), cy + len * Math.sin(a), ART.stroke, ART.lw + 1); });
  angles.forEach((deg, i) => { const a = (deg * Math.PI) / 180, rr = r * 0.72;
    s.addShape(pres.shapes.OVAL, { x: cx + len * Math.cos(a) - rr, y: cy + len * Math.sin(a) - rr, w: 2 * rr, h: 2 * rr, fill: { color: ART.atoms[(i + 1 + (centre || 0)) % ART.atoms.length] }, line: STROKE(), objectName: "atom" }); });
  s.addShape(pres.shapes.OVAL, { x: cx - r, y: cy - r, w: 2 * r, h: 2 * r, fill: { color: ART.atoms[(centre || 0) % ART.atoms.length] }, line: STROKE(), objectName: "atom" });
}
function atomSymbol(s, cx, cy, r) {
  [0, 60, 120].forEach((rot) => s.addShape(pres.shapes.OVAL, { x: cx - r, y: cy - r * 0.38, w: 2 * r, h: r * 0.76, rotate: rot, line: STROKE(), objectName: "orbit" }));
  s.addShape(pres.shapes.OVAL, { x: cx - r * 0.22, y: cy - r * 0.22, w: r * 0.44, h: r * 0.44, fill: { color: ART.atoms[1] }, line: STROKE(), objectName: "nucleus" });
  atom(s, cx + r * 0.93, cy - r * 0.1, r * 0.1, ART.atoms[2]);
  atom(s, cx - r * 0.5, cy + r * 0.82, r * 0.1, ART.atoms[0]);
}
// parts of a tilted piece of glassware share one axis: place each part's centre along it
function along(cx, cy, deg, d) { const a = (deg * Math.PI) / 180; return [cx + d * Math.sin(a), cy - d * Math.cos(a)]; }
function part(s, shape, cx, cy, w, h, deg, o = {}) {
  const opt = { x: cx - w / 2, y: cy - h / 2, w, h, rotate: deg, objectName: o.name || "glass" };
  if (o.fill) opt.fill = { color: o.fill };
  opt.line = o.noLine ? { type: "none" } : STROKE();
  if (shape === pres.shapes.ROUNDED_RECTANGLE) opt.rectRadius = o.radius || 0.08;
  s.addShape(shape, opt);
}
function testTube(s, cx, cy, len, deg) {
  const w = len * 0.26;
  part(s, pres.shapes.ROUNDED_RECTANGLE, cx, cy, w, len, deg, { fill: ART.glass, radius: w / 2 });
  const [lx, ly] = along(cx, cy, deg, -len * 0.17);
  part(s, pres.shapes.ROUNDED_RECTANGLE, lx, ly, w * 0.58, len * 0.52, deg, { fill: ART.liquid, noLine: true, radius: w * 0.29 });
  const [tx, ty] = along(cx, cy, deg, len / 2);
  part(s, pres.shapes.ROUNDED_RECTANGLE, tx, ty, w * 1.4, len * 0.09, deg, { fill: ART.glass, radius: len * 0.04 });
}
function roundFlask(s, cx, cy, r, deg) {
  const neck = r * 1.05, [nx, ny] = along(cx, cy, deg, r + neck / 2 - r * 0.18);
  part(s, pres.shapes.RECTANGLE, nx, ny, r * 0.6, neck, deg, { fill: ART.glass });
  s.addShape(pres.shapes.OVAL, { x: cx - r, y: cy - r, w: 2 * r, h: 2 * r, fill: { color: ART.glass }, line: STROKE(), objectName: "flask" });
  s.addShape(pres.shapes.OVAL, { x: cx - r * 0.76, y: cy - r * 0.42, w: r * 1.52, h: r * 1.24, fill: { color: ART.liquid }, line: { type: "none" }, objectName: "liquid" });
  const [tx, ty] = along(cx, cy, deg, r + neck - r * 0.18);
  part(s, pres.shapes.ROUNDED_RECTANGLE, tx, ty, r * 0.92, r * 0.2, deg, { fill: ART.glass, radius: r * 0.09 });
}
function coneFlask(s, cx, cy, w, h, deg) {
  const neck = h * 0.5, [nx, ny] = along(cx, cy, deg, h / 2 + neck / 2 - h * 0.04);
  part(s, pres.shapes.RECTANGLE, nx, ny, w * 0.42, neck, deg, { fill: ART.glass });
  part(s, pres.shapes.TRAPEZOID, cx, cy, w, h, deg, { fill: ART.glass, name: "flask" });
  const [lx, ly] = along(cx, cy, deg, -h * 0.26);
  part(s, pres.shapes.ROUNDED_RECTANGLE, lx, ly, w * 0.74, h * 0.3, deg, { fill: ART.liquid, noLine: true, radius: h * 0.06 });
  const [tx, ty] = along(cx, cy, deg, h / 2 + neck - h * 0.04);
  part(s, pres.shapes.ROUNDED_RECTANGLE, tx, ty, w * 0.62, h * 0.13, deg, { fill: ART.glass, radius: h * 0.06 });
}
// one small molecule in the top-right corner of every content slide
function cornerRings(s) {
  ART = LIGHT;
  molecule(s, W - M - 0.6, 0.72, 0.125, [200, 320, 80]);
}
// navy slides: a lighter wave on one side holding a few large pieces that run off the edge
function wave(s, side) {
  const left = side === "left";
  s.addShape(pres.shapes.OVAL, { x: left ? -5.2 : W - 4.6, y: -2.6, w: 11.4, h: 12.7, fill: { color: PANEL }, line: { type: "none" }, objectName: "wave" });
}
function titleArt(s) {
  wave(s, "left");
  ART = DARK;
  roundFlask(s, 1.55, 5.95, 1.0, 22);
  testTube(s, 3.6, 2.95, 1.85, -32);
  atomSymbol(s, 4.55, 5.25, 0.62);
  molecule(s, 1.35, 1.45, 0.18, [20, 200], 1);
  molecule(s, 4.95, 1.55, 0.15, [150, 30, 270], 0);
  molecule(s, 3.35, 6.55, 0.14, [150, 330], 2);
  ART = LIGHT;
}
function closingArt(s) {
  wave(s, "right");
  ART = DARK;
  coneFlask(s, 11.6, 5.6, 1.75, 1.42, 12);
  atomSymbol(s, 10.35, 2.75, 0.55);
  molecule(s, 12.25, 1.45, 0.16, [200, 320, 80], 0);
  molecule(s, 9.85, 4.75, 0.14, [30, 210], 1);
  ART = LIGHT;
}

// ---- helpers --------------------------------------------------------------------------------
let section = "", sectionNo = 0;
function startSection(title) { section = title; sectionNo += 1; pres.addSection({ title }); }
function content(title, presenter, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  backdrop(s);
  s.addText(title, { placeholder: "title" });
  ringBadge(s, M, 0.47, 0.82, String(sectionNo));
  cornerRings(s);
  s.addNotes((presenter ? `Presenter: ${presenter}. ` : "") + (notes || ""));
  return s;
}
function text(s, t, o) { s.addText(t, Object.assign({ isTextBox: true, margin: 0, fontSize: 15, color: C.text1, valign: "top" }, o)); }
function bullets(s, items, o) {
  const runs = items.map((it, i) => ({ text: it, options: { bullet: true, breakLine: i < items.length - 1 } }));
  s.addText(runs, Object.assign({ isTextBox: true, margin: 0, fontSize: 15, color: C.text1, valign: "top", paraSpaceAfter: 8 }, o));
}
function card(s, x, y, w, h, head, body, opts = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: opts.fill || C.background2 }, line: { color: opts.fill || C.background2 }, objectName: "card" });
  hex(s, x + 0.2, y + 0.26, 0.24, { fill: HEX.accent1, name: "card ring" });
  text(s, head, { x: x + 0.56, y: y + 0.15, w: w - 0.76, h: 0.45, fontSize: opts.headSize || 16, bold: true, color: opts.headColor || C.text2 });
  text(s, body, { x: x + 0.2, y: y + 0.62, w: w - 0.4, h: h - 0.75, fontSize: opts.bodySize || 14, color: opts.bodyColor || C.text1 });
}
function stat(s, x, y, w, value, label, color, size) {
  text(s, value, { x, y, w, h: 0.9, fontSize: size || 44, bold: true, color: color || C.accent1, fontFace: THEME.headFontFace });
  text(s, label, { x, y: y + 0.92, w, h: 0.7, fontSize: 13, color: C.accent5 });
}
function image(s, name, x, y, w, h, pxW, pxH) {
  const r = Math.min(w / pxW, h / pxH);
  const iw = pxW * r, ih = pxH * r;
  s.addImage({ path: fig(name), x: x + (w - iw) / 2, y: y + (h - ih) / 2, w: iw, h: ih, objectName: name });
}
function table(s, rows, o) {
  const head = rows[0].map((t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } }));
  const body = rows.slice(1).map((r) => r.map((t) => (typeof t === "string" ? { text: t } : t)));
  s.addTable([head, ...body], Object.assign({ x: M, w: W - 2 * M, fontSize: 13, color: C.text1, border: { type: "solid", pt: 0.75, color: "C9D3D2" }, valign: "middle", margin: [0.05, 0.1, 0.05, 0.1] }, o));
}
const hi = (t) => ({ text: t, options: { bold: true, color: C.accent2 } });

// ---- 1. Introduction ------------------------------------------------------------------------
startSection("Introduction");
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: section });
  titleArt(s);
  s.addText("Molecular Structure Identification from Tandem Mass Spectra", { placeholder: "title" });
  s.addText([
    { text: "Library search, fingerprint prediction and database re-ranking for Enveda CASMI 2026", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "DATA 266, Fall 2026 · Project Group 1", options: { breakLine: true, fontSize: 15, bold: true } },
    { text: "Anees Saheba Guddi, Cyril Goud Bhooma Goud, Nikhil Kanaparthi, Prakhar Kumar Singh, Praveen Seera, Srinidhi Gowda Jayaramegowda, Vrishin Dharmesh Kunnatham Parambath, Yash Shevkar", options: { fontSize: 13 } },
  ], { placeholder: "body" });
  s.addNotes("Presenter: Anees. Two Kaggle teams, GROUP_PROGRAMMING_01_a and _b, one group, one report.");
}
{
  const s = content("From a fragment spectrum to a ranked list of structures", "Anees",
    "The instrument breaks a molecule apart; we get fragment masses and intensities. For each unknown molecule we return up to 25 candidate structures, best first. Score is 1/rank of the correct one.");
  image(s, "image1.png", M, 1.5, 8.0, 4.2, 2160, 1035);
  card(s, 9.0, 1.5, W - M - 9.0, 2.0, "The task", "For each unknown molecule: up to 25 candidate structures as SMILES, best guess first. One molecule has 1 to 16 spectra.");
  card(s, 9.0, 3.7, W - M - 9.0, 2.0, "The metric: MRR@25", "A correct structure at rank r earns 1/r. Rank 1 = 1.0, rank 2 = 0.5, outside the top 25 = 0.");
  text(s, "Only atom connectivity counts: a guess is correct when the first block of its InChIKey matches.", { x: M, y: 5.95, w: W - 2 * M, h: 0.6, fontSize: 14, color: C.accent5 });
}
{
  const s = content("Three hidden classes of test molecule decide what can work", "Anees",
    "The mix of classes is not disclosed. This turned out to be the whole story of the project: our validation set only had Class 1.");
  const w = (W - 2 * M - 0.8) / 3;
  card(s, M, 1.6, w, 2.7, "Class 1", "The structure has public reference spectra.\n\nSolved by: spectral library search against the training data.");
  card(s, M + w + 0.4, 1.6, w, 2.7, "Class 2", "A known structure (PubChem, COCONUT) with no public spectra.\n\nSolved by: retrieving candidates from a structure database and ranking them without a reference spectrum.");
  card(s, M + 2 * (w + 0.4), 1.6, w, 2.7, "Class 3", "A new structure that is in no database.\n\nSolved by: generating structures.");
  text(s, [{ text: "Our validation molecules are all Class 1. Most test molecules are not. ", options: { bold: true, color: C.accent2 } }, { text: "Everything else in this talk follows from that." }], { x: M, y: 4.75, w: W - 2 * M, h: 0.8, fontSize: 18 });
}

// ---- 2. Related work ------------------------------------------------------------------------
startSection("Related Work");
{
  const s = content("Four families of prior work, and where our models sit", "Cyril",
    "Library search is the standard. Fingerprint prediction (CSI:FingerID, MIST) handles molecules without spectra. Generation (MSNovelist) handles novel ones. Pretrained and contrastive encoders learn spectrum representations.");
  const w = (W - 2 * M - 0.4) / 2, h = 2.0;
  card(s, M, 1.55, w, h, "Spectral library search", "Cosine on intensity-weighted peaks; spectral entropy similarity (Li et al., 2021); GNPS molecular networking.\nOurs: E002, E006, E501, E601.");
  card(s, M + w + 0.4, 1.55, w, h, "Fingerprint prediction and database search", "CSI:FingerID / SIRIUS, MIST: predict a fingerprint, rank database candidates.\nOurs: E101, E102, E201, E202, E106.");
  card(s, M, 1.55 + h + 0.3, w, h, "Structure generation", "MSNovelist; SELFIES strings that always decode to a valid molecule.\nOurs: E701 analog enumeration, E702 spectrum-to-SELFIES.");
  card(s, M + w + 0.4, 1.55 + h + 0.3, w, h, "Pretrained and contrastive encoders", "DreaMS self-supervised embeddings; InfoNCE / CLIP-style paired encoders.\nOurs: E401 to E403, E301, E302.");
}

// ---- 3. Data --------------------------------------------------------------------------------
startSection("Data");
{
  const s = content("The data: 2.5 million spectra, but only 250 molecules like the test set", "Anees",
    "enveda-180 is 45 percent of the spectra but drug-like chemistry. enveda-np-examples is the only data from the test instrument and chemistry, so it became our validation set.");
  const w = (W - 2 * M) / 4;
  stat(s, M, 1.5, w, "2.54M", "labelled training spectra");
  stat(s, M + w, 1.5, w, "275,810", "unique structures, 11 libraries");
  stat(s, M + 2 * w, 1.5, w, "250", "validation molecules from the test instrument", C.accent2);
  stat(s, M + 3 * w, 1.5, w, "~400", "hidden test molecules");
  image(s, "image3.png", M, 3.3, W - 2 * M, 3.5, 1789, 651);
}
{
  const s = content("Each exploration finding set one design decision", "Anees",
    "Validation by structure not spectrum; same-mode comparison; a 15 ppm window; peak cleaning; aggregation per molecule.");
  table(s, [
    ["Finding", "Decision"],
    ["All 250 validation structures also occur in another library", "The validation set measures Class 1 only; local scores will overstate the leaderboard"],
    ["10% of structures occur in more than one library", "Every split is by structure, never by spectrum"],
    ["Mass alone leaves a median of 15 candidates; 38% of molecules have more than 25", "Candidates must be re-ranked by spectral evidence"],
    ["100% of timsTOF spectra are within 15 ppm of the formula mass", "A 15 ppm candidate window is safe"],
    ["93% of peaks are below 1% of the base peak", "Clean every spectrum: 1% floor, top peaks, square-root intensity"],
    ["Molecules have a median of 3 spectra", "Aggregate evidence per molecule"],
  ], { y: 1.55, colW: [5.6, W - 2 * M - 5.6], fontSize: 14 });
}
{
  const s = content("One shared pipeline made every model comparable", "Anees",
    "Each member replaced only the scorer. Same candidates, same validation molecules, same metric code. A model may also add candidates of its own.");
  image(s, "image2.png", M, 1.5, 8.3, 4.6, 2160, 1065);
  bullets(s, ["Estimate the neutral mass from precursor m/z and adduct", "Retrieve candidates within 15 ppm", "Score each candidate against the molecule's spectra", "Return the top 25 without duplicates"], { x: 9.2, y: 1.6, w: W - M - 9.2, h: 3.2, fontSize: 15 });
  text(s, "Second evaluation mode: hide the true structure, so only a model that proposes it can score.", { x: 9.2, y: 4.9, w: W - M - 9.2, h: 1.2, fontSize: 14, color: C.accent5 });
}

// ---- 4. Models ------------------------------------------------------------------------------
startSection("Proposed Solution and Models");
{
  const s = content("The baseline scored 0.879 locally and 0.135 on Kaggle", "Anees",
    "E001 mass only 0.824. E002 library cosine 0.879 locally. First Kaggle submission on Nov 15: 0.135. Tuning to 0.929 locally left Kaggle at 0.135.");
  stat(s, M, 1.7, 3.6, "0.879", "E002 library cosine, local validation MRR@25");
  stat(s, M + 4.0, 1.7, 3.6, "0.135", "the same model on the public leaderboard", C.accent2);
  stat(s, M + 8.0, 1.7, 4.1, "0.929 → 0.135", "E006 tuned search: +0.050 locally, +0.000 on Kaggle", C.accent2, 32);
  image(s, "image6.png", M, 3.6, 5.0, 3.2, 1350, 1050);
  bullets(s, ["Sweep of the baseline's settings, one factor at a time", "Largest gain: comparing against all reference spectra, not the first 50", "A whole tuning effort was worth nothing on the leaderboard: ranking was not the bottleneck"], { x: 6.1, y: 3.8, w: W - M - 6.1, h: 2.9 });
}
{
  const s = content("Better similarity and a learned re-ranker (Srinidhi)", "Srinidhi",
    "E501 entropy similarity 0.929, at least as good as cosine. E502 LightGBM LambdaRank on 15 features scored 0.911, below its own input, because 85 percent of the gain sat on a rank computed from the weaker cosine.");
  image(s, "image7.png", M, 1.5, 6.4, 4.2, 1600, 1000);
  table(s, [["Model", "Local", "Kaggle"], ["E501 entropy similarity", "0.929", "0.134"], ["E502 LambdaRank, 15 features", "0.911", "0.133"], ["Baseline E002", "0.879", "0.135"]], { x: 7.3, y: 1.6, w: W - M - 7.3, colW: [3.4, 1.0, 1.03] });
  text(s, "The re-ranker scored below one of its own features: 85% of its gain sat on a rank taken from the weaker cosine. A tree model needs list-relative features for its strongest signal.", { x: 7.3, y: 3.8, w: W - M - 7.3, h: 2.0, fontSize: 14 });
}
{
  const s = content("Predicting a fingerprint from the spectrum (Cyril)", "Cyril",
    "E101 and E102 MLPs predict a 2048-bit Morgan fingerprint. Far below library search on Class 1, but the best thing we had on Class 2. A blend cannot work when one score is structurally zero; a gate can.");
  image(s, "image9.png", M, 1.5, 5.6, 4.1, 1080, 780);
  table(s, [["Model", "Class 1", "Class 2 split", "Kaggle"], ["Library cosine", "0.891", "0.129", "0.135"], ["E102 MLP alone", "0.471", "0.469", "0.098"], ["E103 blend", "0.896", "0.164", "0.137"], ["E105 cosine gate", "0.930", "0.291", "—"]], { x: 6.6, y: 1.6, w: W - M - 6.6, colW: [2.3, 1.2, 1.5, 1.13] });
  text(s, "The same model was the wrong tool for the validation set and the right one for most of the test set.", { x: 6.6, y: 4.4, w: W - M - 6.6, h: 1.2, fontSize: 15, bold: true, color: C.accent2 });
}
{
  const s = content("Peak-set transformers and contrastive retrieval (Nikhil, Prakhar)", "Nikhil, then Prakhar",
    "Nikhil: transformer over peaks with Fourier m/z encoding, trained on a tenth of the data; found the 64 vs 32 peak mismatch. Prakhar: dual encoders with InfoNCE; hard negatives improved the loss and hurt the ranking.");
  const w = (W - 2 * M - 0.4) / 2;
  text(s, "Peak-set transformer → fingerprint (Nikhil)", { x: M, y: 1.5, w, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
  table(s, [["Model", "Local", "Kaggle"], ["E201 peak-set transformer", "0.301", "0.063"], ["E202 + neutral losses, metadata", "0.315", "0.073"]], { x: M, y: 2.0, w, colW: [3.5, 1.2, w - 4.7] });
  bullets(s, ["No binning: exact m/z through Fourier features", "Trained on 70k spectra, a tenth of the MLPs' data", "Found a silent mismatch: 64 peaks in training, 32 at inference"], { x: M, y: 3.6, w, h: 2.6, fontSize: 14 });
  text(s, "Contrastive spectrum–molecule retrieval (Prakhar)", { x: M + w + 0.4, y: 1.5, w, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
  table(s, [["Model", "Local", "Kaggle"], ["E301 dual encoders, InfoNCE", "0.648", "0.130"], ["E302 + same-formula negatives", "0.611", "0.125"]], { x: M + w + 0.4, y: 2.0, w, colW: [3.5, 1.2, w - 4.7] });
  bullets(s, ["Spectrum and molecule encoders share a 256-d space", "Hard negatives lowered the loss (1.688 → 1.599) and the ranking", "Lesson: select on a mass-matched ranking metric, not the training loss"], { x: M + w + 0.4, y: 3.6, w, h: 2.6, fontSize: 14 });
}
{
  const s = content("Pretrained DreaMS embeddings (Praveen)", "Praveen",
    "E401 uses pretrained DreaMS embeddings with no training: 0.864. E402 trains a small fingerprint head on 20k spectra: 0.498, overfits. E403 blend 0.885. Best top-10 accuracy of the Class 1 scorers.");
  table(s, [["Model", "Training", "MRR@25", "Top-1", "Top-10"], ["E401 DreaMS similarity", "none (pretrained)", "0.864", "0.788", "0.988"], ["E402 DreaMS → fingerprint head", "20,000 spectra", "0.498", "0.332", "0.844"], ["E403 70% DreaMS + 30% cosine", "weight sweep", "0.885", "0.824", "0.988"], ["Library cosine, same run", "none", "0.897", "—", "—"]], { y: 1.6, colW: [4.4, 3.0, 1.6, 1.5, W - 2 * M - 10.5] });
  const w = (W - 2 * M - 0.4) / 2;
  card(s, M, 4.2, w, 1.8, "What worked", "The pretrained embedding is a strong similarity measure with no training: the right structure is in the top 10 for 98.8% of molecules.");
  card(s, M + w + 0.4, 4.2, w, 1.8, "What did not", "A small supervised head on 20k spectra overfits after five epochs and throws the embedding's advantage away.");
}
{
  const s = content("Adding candidates from COCONUT moved the leaderboard (Vrishin)", "Vrishin",
    "E601: analog search at any precursor mass, scoring candidates by similarity to analog structures. E602: add every COCONUT structure within 15 ppm. Same scorer, only the candidate source changes: 0.144 to 0.235.");
  stat(s, M, 1.6, 3.6, "0.144", "E601 analog search, library candidates only");
  stat(s, M + 4.0, 1.6, 3.9, "0.235", "E602: the same scorer plus COCONUT candidates", C.accent2);
  stat(s, M + 8.2, 1.6, 3.9, "+0.091", "from the candidate source alone", C.accent2);
  bullets(s, ["Find the 20 most similar training spectra at any mass, same ionisation mode", "Score each candidate by fingerprint similarity to those analog structures", "E602 adds 479,694 COCONUT structures as candidates"], { x: M, y: 3.6, w: 6.4, h: 2.8 });
  card(s, 7.4, 3.6, W - M - 7.4, 2.8, "A leak we found and fixed", "Hiding the true structure from the candidates was not enough: the analog search still found the molecule's own spectra. The first hidden score was 0.891. With those spectra removed it is 0.508.");
}
{
  const s = content("Generating structures that are in no library (Yash)", "Yash",
    "E701/E711: library molecule plus one small edit, at every site. Generates the true structure for 50.8 percent of hidden molecules. E702: spectrum-to-SELFIES transformer: 100 percent valid, 6.9 percent right mass. Best own-model score on team _a.");
  image(s, "image8.png", M, 1.5, W - 2 * M, 3.3, 3000, 880);
  table(s, [["Model", "Hidden-structure MRR", "Kaggle"], ["E711 analog + modification enumeration", "0.207", "0.130"], ["E702 spectrum → SELFIES transformer", "0.034", "0.153"]], { y: 5.0, colW: [6.4, 3.0, W - 2 * M - 9.4] });
}
{
  const s = content("E106: a fingerprint network and a learned re-ranker over database candidates (Cyril)", "Cyril",
    "Our best own model. Wider candidate list with COCONUT; Track A evidence score; Track B LambdaRank on 47 list-relative features. Both tracks tuned by an automated experiment loop: 243 steps, 34 kept, and it caught its own leak.");
  image(s, "image10.png", M, 1.5, 7.3, 4.6, 2160, 1350);
  stat(s, 8.3, 1.5, W - M - 8.3, "0.291", "public leaderboard: our best own model, 2.2 times the baseline", C.accent2);
  bullets(s, ["Candidates: training library plus 471,132 COCONUT structures", "Track A: prior-corrected bit likelihood, mass error, fragments, analog votes", "Track B: LambdaRank on 47 list-relative features", "Tuned by an automated loop: 243 changes proposed, 34 kept"], { x: 8.3, y: 3.2, w: W - M - 8.3, h: 3.2, fontSize: 14 });
}
{
  const s = content("Model 3 for team _a: a community pipeline plus our re-ranking stage (Anees)", "Anees",
    "Other class teams reached 0.51 with public notebooks. The instructor confirmed building on one is fine if we add something. We added a stage built from Vrishin's analog search. It ran correctly and did not change the score: the pipeline was already saturated.");
  table(s, [["Run", "Ranks our stage may move", "Local Class 2 split", "Kaggle"],
    ["Community pipeline, unchanged", "none", "—", "0.512"],
    ["E007 team tail re-rank", "3–25", "0.129 → 0.147", "0.512"],
    ["E008", "2–25", "0.129 → 0.157", "scoring"],
    ["E009 selective leader change", "1–25", "0.129 → 0.143", "scoring"]], { y: 1.6, colW: [4.2, 3.2, 2.6, W - 2 * M - 10.0] });
  const w = (W - 2 * M - 0.4) / 2;
  card(s, M, 4.3, w, 1.8, "What is ours", "One stage after the pipeline's last step: analog search over 1.2M training spectra, candidates scored by similarity to analog structures, fused by reciprocal rank. Fails closed.");
  card(s, M + w + 0.4, 4.3, w, 1.8, "What it shows", "The 0.512 belongs to the community pipeline. Our stage re-ordered every tail and the score did not move: under MRR@25, nothing below rank 2 is visible.");
}

// ---- 5. Evaluation --------------------------------------------------------------------------
startSection("Evaluation and Results");
{
  const s = content("Why local validation overstated every library model by 6.5 times", "Cyril",
    "Three facts: validation is all Class 1; until E106 candidates came only from training structures; the public board is about 124 molecules so differences under 0.02 are noise. A two-coefficient proxy fitted to our own scores predicted two later submissions within 0.01.");
  image(s, "image11.png", M, 1.5, 4.6, 4.6, 1680, 1620);
  bullets(s, ["Every validation molecule has reference spectra; most test molecules do not", "Until E106, every pipeline drew candidates only from training structures", "About 124 public molecules: differences under 0.02 are not evidence"], { x: 5.6, y: 1.6, w: W - M - 5.6, h: 2.6 });
  card(s, 5.6, 4.3, W - M - 5.6, 1.9, "Leaderboard proxy", "public ≈ 0.157 × Class 1 + 0.256 × Class 2, fitted to our own submissions. It predicted two later submissions within 0.01 and missed two by about 0.05.");
}
{
  const s = content("Local validation and the leaderboard rank the models almost in reverse", "Cyril",
    "Blue is local Class 1, orange is Kaggle. The models at the top of the leaderboard are the ones that add database candidates, not the ones with the best local score.");
  image(s, "fig13_local_vs_public.png", M, 1.45, 6.9, 5.3, 1386, 1066);
  text(s, "What produced the improvement", { x: 7.9, y: 1.6, w: W - M - 7.9, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
  table(s, [["Same scorer", "Library only", "+ COCONUT"], ["Analog search", "0.144", "0.235"], ["MLP + cosine", "0.137", "0.178"], ["Best train-only vs E106", "0.137", "0.291"]], { x: 7.9, y: 2.1, w: W - M - 7.9, colW: [2.5, 1.2, 1.13], fontSize: 13 });
  text(s, "Every model that stayed inside the training library is within noise of the baseline or below it.", { x: 7.9, y: 4.6, w: W - M - 7.9, h: 1.4, fontSize: 15, bold: true, color: C.accent2 });
}
{
  const s = content("Kaggle performance over time for both teams", "Anees",
    "Team _b: 0.135 to 0.291 from our own models. Team _a: 0.153 from our own models, 0.512 with the community pipeline. Submissions were concentrated in the last four days, which cost us.");
  image(s, "fig12_score_over_time.png", M, 1.45, 7.3, 5.3, 1425, 1026);
  table(s, [["", "Team _a", "Team _b"], ["Baseline", "0.135", "0.135"], ["Best, own models", "0.153", "0.291"], ["Best overall", "0.512", "0.291"], ["Submissions", "12", "12"], ["Public rank", "241", "4,706"]], { x: 8.3, y: 1.6, w: W - M - 8.3, colW: [1.9, 1.25, 1.28], fontSize: 13 });
  text(s, "Rank out of 6,403 teams on Dec 1. Team _a's 0.512 is the community pipeline.", { x: 8.3, y: 4.9, w: W - M - 8.3, h: 0.9, fontSize: 12, color: C.accent5 });
}
{
  const s = content("A worked example: cyclic AMP scored as a Class 2 molecule", "Cyril",
    "Library entry hidden, so the structure returns only from COCONUT. Cosine ranks an isomer with spectra first and leaves the truth outside the top 25. E106 ranks it first.");
  image(s, "image14.png", M, 1.5, W - 2 * M, 4.4, 3000, 1500);
  text(s, "Library cosine leaves the true structure tied in last place at cosine 0. E106 ranks it first.", { x: M, y: 6.1, w: W - 2 * M, h: 0.6, fontSize: 15, bold: true, color: C.accent2 });
}
{
  const s = content("What did not work, and what each failure taught us", "All",
    "Each member can speak to their own item.");
  const items = [
    ["Tuning library search", "+0.050 locally, +0.000 on Kaggle. Ranking was not the bottleneck."],
    ["Blending an MLP into cosine", "The gain vanished under cross-validation. A blend fails when one score is zero for the molecules that matter."],
    ["Re-ranker below its own feature", "0.911 vs 0.929. It trusted a rank from the weaker cosine."],
    ["Hard negatives", "Lower loss, worse ranking. The loss did not measure the task."],
    ["SELFIES generation", "100% valid molecules, 6.9% with the right mass."],
    ["A popularity prior", "Strong on well-studied validation molecules, negative on the hidden test."],
  ];
  const w = (W - 2 * M - 0.8) / 3, h = 1.95;
  items.forEach((it, i) => card(s, M + (i % 3) * (w + 0.4), 1.55 + Math.floor(i / 3) * (h + 0.3), w, h, it[0], it[1], { headSize: 15, bodySize: 13 }));
}

// ---- 6. Conclusion --------------------------------------------------------------------------
startSection("Conclusion");
{
  const s = content("Challenges, trade-offs and compute", "Anees",
    "Validation that does not match the test; Class 1 vs Class 2 trade-off; more candidates vs more decoys; five submissions a day shared by four people; free T4 GPUs.");
  const w = (W - 2 * M - 0.8) / 3;
  card(s, M, 1.55, w, 4.9, "Challenges", "The only test-like data is 250 molecules, all Class 1\n\nWhat share of test molecules any candidate pool contains cannot be measured locally\n\nThe same code gave 0.879 on one machine and 0.891 on another (unstable sort)\n\nAbout 124 public molecules: most differences are noise");
  card(s, M + w + 0.4, 1.55, w, 4.9, "Trade-offs", "Class 1 against Class 2: no single setting was best for both\n\nMore candidates against more decoys: COCONUT cost 0.022 locally and gained 0.091 on Kaggle\n\nHand-set rules were more robust than models fitted on 250 molecules");
  card(s, M + 2 * (w + 0.4), 1.55, w, 4.9, "Compute", "Free Kaggle and Colab T4 GPUs\n\nOffline notebooks: weights, code and RDKit wheels uploaded as datasets\n\nFive submissions per team per day, shared by four people\n\nTransformers trained on a tenth of the data to fit the budget");
}
{
  const s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: section });
  closingArt(s);
  s.addText("Where the candidates come from mattered more than how they were ranked", { placeholder: "title" });
  const w = 3.85;
  const list = (items) => items.map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1 } }));
  s.addText("Lessons", { isTextBox: true, margin: 0, x: M, y: 2.15, w, h: 0.45, fontSize: 20, bold: true, color: C.accent3 });
  s.addText(list(["Build the validation set for the test you will get", "Submit early and regularly: the first 0.135 already told us", "Calibrate local scores against the leaderboard", "Check where a gain comes from before trusting it"]), { isTextBox: true, margin: 0, x: M, y: 2.7, w, h: 3.0, fontSize: 15, color: C.background1, paraSpaceAfter: 9, valign: "top" });
  s.addText("Next steps", { isTextBox: true, margin: 0, x: M + w + 0.4, y: 2.15, w, h: 0.45, fontSize: 20, bold: true, color: C.accent3 });
  s.addText(list(["Enlarge the candidate pool beyond COCONUT and measure reach", "Fuse E106 with analog search to recover Class 1", "Condition the SELFIES decoder on precursor mass", "Train the transformers and the DreaMS head on the full data"]), { isTextBox: true, margin: 0, x: M + w + 0.4, y: 2.7, w, h: 3.0, fontSize: 15, color: C.background1, paraSpaceAfter: 9, valign: "top" });
  s.addText("Baseline 0.135  →  0.291 with our own models  ·  0.512 with a community pipeline", { isTextBox: true, margin: 0, x: M, y: 6.2, w: 8.2, h: 0.7, fontSize: 17, bold: true, color: C.accent3 });
  s.addNotes("Presenter: Anees. Close with the one-line finding and the numbers.");
}
{
  const s = content("Who did what", "Anees", "Contribution table from the report.");
  table(s, [["Member", "Kaggle team", "Models", "Best public score"],
    ["Anees Saheba Guddi", "_a (leader)", "Shared pipeline, EDA, baselines E001/E002, tuned search E006, Model 3 E007–E009", "0.135 own; 0.512 with pipeline"],
    ["Cyril Goud Bhooma Goud", "_b (leader)", "MLPs E101/E102, blend E103, E106, E107, E112, proxy, experiment loop", "0.291"],
    ["Nikhil Kanaparthi", "_a", "Peak-set transformers E201, E202", "0.073"],
    ["Prakhar Kumar Singh", "_b", "Contrastive retrieval E301, E302, E303", "0.130"],
    ["Praveen Seera", "_b", "DreaMS models E401, E402, E403", "local only so far"],
    ["Srinidhi Gowda Jayaramegowda", "_a", "Entropy similarity E501, LambdaRank E502", "0.134"],
    ["Vrishin D. Kunnatham Parambath", "_b", "Analog search E601, COCONUT expansion E602", "0.235"],
    ["Yash Shevkar", "_a", "Analog enumeration E711, SELFIES transformer E702", "0.153"]],
    { y: 1.5, colW: [3.3, 1.5, 5.0, W - 2 * M - 9.8], fontSize: 12 });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (process.env.APPLY_THEME) {
    const { applyTheme } = require(process.env.APPLY_THEME);
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})();
