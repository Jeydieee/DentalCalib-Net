// Checks that the Degradation page's in-browser Spearman (TS) reproduces thesis
// Table 18. It evaluates the real functions from frontend/script.js on the real
// frontend/data/calibration_results.json (no DOM needed).
//
// Run from the repo root:  node data_prep/verify_degradation_stats.js
const fs = require("fs");
const path = require("path");

const root = path.resolve(__dirname, "..");
const src = fs.readFileSync(path.join(root, "frontend", "script.js"), "utf8");
const rows = JSON.parse(fs.readFileSync(path.join(root, "frontend", "data", "calibration_results.json"), "utf8"));

const from = src.indexOf("// ---- Spearman rank correlation");
const to = src.indexOf("let degChart;");
if (from < 0 || to < 0) throw new Error("could not locate the Spearman block in script.js");
const ALPHA = 0.05; // same constant as script.js
const api = new Function(
  "ALPHA",
  `${src.slice(from, to)}; return { degSpearman, decouplingStatus };`
)(ALPHA);

const series = (model, corruption, method) => {
  const ece = [], map = [];
  for (let s = 1; s <= 5; s++) {
    const r = rows.find(x => x.model === model && x.condition === `${corruption}_S${s}` && x.confidence_type === method);
    ece.push(r.ece);
    map.push(r.map50);
  }
  return { ece, map };
};

// thesis Table 18 (Temperature Scaling): [model, corruption, rho, p (null = "< .001")]
const thesis = [
  ["yolov8", "gaussian_noise", 0.7071, 0.1817],
  ["yolov8", "motion_blur", 0.9, 0.0374],
  ["yolov8", "brightness_variation", 0.7, 0.1881],
  ["yolov8", "jpeg_compression", 1.0, null],
  ["rtdetr", "gaussian_noise", 0.0, 1.0],
  ["rtdetr", "motion_blur", 0.7, 0.1881],
  ["rtdetr", "brightness_variation", -0.6, 0.2848],
  ["rtdetr", "jpeg_compression", 0.3, 0.6238],
];

let failed = 0;
for (const [model, corruption, rho, p] of thesis) {
  const { ece, map } = series(model, corruption, "ts");
  const got = api.degSpearman(ece, map);
  const gotRho = Math.round(got.rho * 1e4) / 1e4;
  const gotP = Math.round(got.p * 1e4) / 1e4;
  const okRho = Math.abs(gotRho - rho) < 1e-9 || (rho === 0 && Math.abs(gotRho) < 1e-9);
  const okP = p === null ? got.p < 0.001 : Math.abs(gotP - p) < 1e-9;
  const status = api.decouplingStatus(got.rho, got.p).label;
  console.log(
    `${okRho && okP ? "PASS" : "FAIL"}  ${model} ${corruption}: rho ${gotRho.toFixed(4)} (thesis ${rho.toFixed(4)}), ` +
    `p ${p === null ? (got.p < 0.001 ? "<.001" : gotP) : gotP.toFixed(4)} (thesis ${p === null ? "<.001" : p.toFixed(4)}) -> ${status}`
  );
  if (!(okRho && okP)) failed++;
}
console.log(failed ? `${failed} FAILED` : "all 8 Table 18 rows reproduced");
process.exit(failed ? 1 : 0);
