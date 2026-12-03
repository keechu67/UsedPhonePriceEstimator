const SAMPLE = `age,storage,launch,price
3,128,79900,66000
6,128,79900,59500
9,256,89900,58000
12,128,79900,49000
15,256,89900,50500
18,128,79900,42000
24,64,49900,23000
24,256,89900,41000
30,128,49900,22500
36,64,29900,10500
36,128,49900,17500
42,256,59900,19500
10,128,29900,19000
20,128,34900,17500
14,64,24900,13500
28,128,39900,18000`;

const inr = (n, d = 0) => "₹" + n.toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d });
const $ = (id) => document.getElementById(id);
$("data").value = SAMPLE;

function parseRows(text) {
  return text.trim().split("\n")
    .map((line) => line.split(",").map((v) => v.trim()))
    .filter((parts) => parts.length === 4 && parts.every((v) => v !== "" && !isNaN(v)))
    .map(([age, storage, launch, price]) => ({ age: +age, storage: +storage, launch: +launch, price: +price }));
}

function describe(w) {
  const f = (v) => Math.round(Math.abs(v)).toLocaleString("en-IN");
  const sg = (v) => (v < 0 ? "-" : "+");
  return `price = ₹${Math.round(w[0]).toLocaleString("en-IN")} ${sg(w[1])} ₹${f(w[1])}·age ${sg(w[2])} ₹${f(w[2])}·GB ${sg(w[3])} ${Math.abs(w[3]).toFixed(2)}×launch`;
}

function drawLoss(losses) {
  const c = $("chart"), ctx = c.getContext("2d");
  const style = getComputedStyle(document.documentElement);
  const pad = 36, w = c.width - pad * 2, h = c.height - pad * 2;
  ctx.clearRect(0, 0, c.width, c.height);
  const logs = losses.map((l) => Math.log10(Math.max(l, 1e-9)));
  const lo = Math.min(...logs), hi = Math.max(...logs);
  ctx.strokeStyle = style.getPropertyValue("--line"); ctx.strokeRect(pad, pad, w, h);
  ctx.fillStyle = style.getPropertyValue("--muted"); ctx.font = "12px sans-serif";
  ctx.fillText("mean squared error (log scale)", pad, 20);
  ctx.fillText("iterations →", c.width - pad - 70, c.height - 10);
  ctx.beginPath();
  logs.forEach((v, i) => {
    const x = pad + (i / (logs.length - 1)) * w;
    const y = pad + (1 - (v - lo) / (hi - lo || 1)) * h;
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.strokeStyle = style.getPropertyValue("--accent"); ctx.lineWidth = 2.5; ctx.stroke();
}

async function estimate() {
  $("error").textContent = "";
  const rows = parseRows($("data").value);
  const body = { rows, age: $("age").value, storage: $("storage").value, launch: $("launch").value };
  try {
    const res = await fetch("/api/estimate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error);
    $("p-ne").textContent = inr(out.normal.prediction);
    $("p-gd").textContent = inr(out.gradient.prediction);
    $("m-ne").textContent = describe(out.normal.weights) + ` · RMSE ${inr(out.normal.rmse)}`;
    $("m-gd").textContent = describe(out.gradient.weights) + ` · RMSE ${inr(out.gradient.rmse)}`;
    const gap = Math.abs(out.normal.prediction - out.gradient.prediction);
    $("verdict").textContent = out.max_weight_diff < 0.01
      ? `The two methods agree: predictions differ by ${inr(gap, 4)}. Both minimise the same squared-error loss, which has one lowest point. The normal equation jumps straight to it and gradient descent walks there.`
      : `The methods differ by ${inr(gap, 2)}. Gradient descent may need more iterations or a smaller learning rate to reach the exact solution.`;
    lastLosses = out.losses;
    $("results").classList.remove("show");
    $("more").hidden = false;
    $("results").hidden = false;
  } catch (e) {
    $("error").textContent = e.message;
  }
}
let lastLosses = [];
$("more").addEventListener("click", () => {
  $("results").classList.add("show");
  $("more").hidden = true;
  drawLoss(lastLosses);
});
$("go").addEventListener("click", estimate);
