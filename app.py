import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logistic.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# ---------------------------------------------------------------------------
# Form definition. Order must match the model's training columns.
# Adjust min / max / step to the real scales used in your dataset.
# ---------------------------------------------------------------------------
FIELDS = [
    # (name, label, group, kind, min, max, step, placeholder)
    ("scholarship",             "Scholarship",                 "Background", "select", None, None, None, None),
    ("high_school_gpa",         "High school GPA",             "Background", "number", 0, 4,   0.01, "e.g. 3.2"),
    ("admission_score",         "Admission score",             "Background", "number", 0, 100, 0.1,  "e.g. 78"),
    ("attendance_pct",          "Attendance (%)",              "Engagement", "number", 0, 100, 0.1,  "e.g. 88"),
    ("study_hours_week",        "Study hours / week",          "Engagement", "number", 0, 100, 0.5,  "e.g. 14"),
    ("part_time_job_hours",     "Part-time job hours / week",  "Engagement", "number", 0, 80,  0.5,  "e.g. 10"),
    ("lms_logins_week",         "LMS logins / week",           "Engagement", "number", 0, 200, 1,    "e.g. 12"),
    ("stress_index",            "Stress index",                "Engagement", "number", 0, 10,  0.1,  "e.g. 5"),
    ("sem1_gpa",                "Semester 1 GPA",              "Academic performance", "number", 0, 4,   0.01, "e.g. 3.0"),
    ("sem1_credits_passed_pct", "Semester 1 credits passed (%)", "Academic performance", "number", 0, 100, 0.1,  "e.g. 90"),
    ("sem2_gpa",                "Semester 2 GPA",              "Academic performance", "number", 0, 4,   0.01, "e.g. 3.1"),
    ("final_gpa",               "Final GPA",                   "Academic performance", "number", 0, 4,   0.01, "e.g. 3.0"),
]
FEATURES = [f[0] for f in FIELDS]
FIELD_MAP = {f[0]: f for f in FIELDS}
GROUPS = list(dict.fromkeys(f[2] for f in FIELDS))

SCHOLARSHIP_OPTIONS = [("No", 0), ("Yes", 1)]

# Edit these to match what class 0 / class 1 mean in your model.
# (Negative weights on GPA suggest class 1 = higher risk.)
OUTCOMES = {
    1: {"title": "At risk", "emoji": "⚠️", "tone": "bad",
        "msg": "The model flags this student as being at risk."},
    0: {"title": "On track", "emoji": "✅", "tone": "good",
        "msg": "The model sees this student as on track."},
}

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student Outcome Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  :root {
    --bg:#f1f5f9; --surface:#ffffff; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0;
    --brand:#4f46e5; --brand-d:#4338ca; --brand-l:#eef2ff;
    --good:#047857; --good-bg:#ecfdf5; --good-line:#a7f3d0;
    --bad:#b91c1c; --bad-bg:#fef2f2; --bad-line:#fecaca;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:"Inter",system-ui,sans-serif; background:var(--bg); color:var(--ink); }
  header {
    background:linear-gradient(120deg,#1e1b4b,#4338ca 60%,#6366f1); color:#fff; padding:44px 20px 90px;
    text-align:center;
  }
  header .logo { width:56px;height:56px;border-radius:16px;background:rgba(255,255,255,.15);
    display:inline-grid;place-items:center;font-size:28px;margin-bottom:14px;backdrop-filter:blur(4px); }
  header h1 { margin:0; font-size:clamp(1.5rem,4vw,2.1rem); font-weight:800; letter-spacing:-.02em; }
  header p { margin:8px auto 0; max-width:520px; color:#c7d2fe; font-size:.95rem; }
  .wrap { max-width:860px; margin:-60px auto 40px; padding:0 16px; }
  .panel { background:var(--surface); border-radius:20px; padding:32px; border:1px solid var(--line);
    box-shadow:0 20px 50px rgba(15,23,42,.12); }
  .group { margin-bottom:26px; }
  .group h2 { display:flex; align-items:center; gap:10px; margin:0 0 14px; font-size:.78rem;
    text-transform:uppercase; letter-spacing:.09em; color:var(--brand); font-weight:700; }
  .group h2::after { content:""; flex:1; height:1px; background:var(--line); }
  .grid { display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }
  @media (max-width:720px){ .grid{grid-template-columns:repeat(2,1fr)} .panel{padding:22px 16px} }
  @media (max-width:460px){ .grid{grid-template-columns:1fr} }
  label { display:block; font-size:.8rem; font-weight:600; margin-bottom:6px; color:#334155; }
  input, select { width:100%; padding:11px 13px; font:inherit; font-size:.92rem; color:var(--ink);
    background:#f8fafc; border:1.5px solid var(--line); border-radius:10px; transition:.15s; }
  input:hover, select:hover { border-color:#cbd5e1; }
  input:focus, select:focus { outline:none; border-color:var(--brand); background:#fff;
    box-shadow:0 0 0 4px rgba(79,70,229,.14); }
  .actions { display:flex; gap:12px; margin-top:8px; }
  button, .btn { font:inherit; font-weight:600; font-size:.95rem; padding:13px 22px; border-radius:10px;
    cursor:pointer; border:0; transition:.15s; text-align:center; text-decoration:none; }
  .primary { flex:1; color:#fff; background:linear-gradient(135deg,var(--brand),var(--brand-d));
    box-shadow:0 8px 18px rgba(79,70,229,.35); }
  .primary:hover { transform:translateY(-2px); box-shadow:0 12px 24px rgba(79,70,229,.45); }
  .ghost { background:var(--brand-l); color:var(--brand-d); }
  .ghost:hover { background:#e0e7ff; }
  .result { margin-top:26px; padding:22px 24px; border-radius:16px; display:flex; gap:18px; align-items:center;
    border:1.5px solid; animation:pop .35s ease both; }
  @keyframes pop { from{opacity:0;transform:translateY(10px)} to{opacity:1;transform:none} }
  .result.good { background:var(--good-bg); border-color:var(--good-line); color:var(--good); }
  .result.bad  { background:var(--bad-bg);  border-color:var(--bad-line);  color:var(--bad); }
  .result.err  { background:#fffbeb; border-color:#fde68a; color:#92400e; }
  .result .emoji { font-size:2.4rem; }
  .result .label { font-size:.72rem; text-transform:uppercase; letter-spacing:.09em; opacity:.75; font-weight:600; }
  .result .title { font-size:1.4rem; font-weight:800; letter-spacing:-.01em; }
  .result .msg { font-size:.88rem; opacity:.9; margin-top:2px; }
  .meter { height:8px; background:rgba(0,0,0,.08); border-radius:99px; margin-top:10px; overflow:hidden; max-width:320px; }
  .meter > div { height:100%; background:currentColor; border-radius:99px; }
  footer { text-align:center; color:var(--muted); font-size:.78rem; padding:0 16px 34px; }
</style>
</head>
<body>
<header>
  <div class="logo">🎓</div>
  <h1>Student Outcome Predictor</h1>
  <p>Enter a student's academic and engagement profile to get an instant, model-based assessment.</p>
</header>

<div class="wrap">
  <form class="panel" method="post" action="/" id="form">
    {% for g in groups %}
    <section class="group">
      <h2>{{ g }}</h2>
      <div class="grid">
        {% for f in fields if f[2] == g %}
        <div>
          <label for="{{ f[0] }}">{{ f[1] }}</label>
          {% if f[3] == 'select' %}
            <select id="{{ f[0] }}" name="{{ f[0] }}">
              {% for text, val in scholarship %}
                <option value="{{ val }}" {{ 'selected' if values.get(f[0]) == val|string }}>{{ text }}</option>
              {% endfor %}
            </select>
          {% else %}
            <input id="{{ f[0] }}" name="{{ f[0] }}" type="number" required
                   min="{{ f[4] }}" max="{{ f[5] }}" step="{{ f[6] }}"
                   placeholder="{{ f[7] }}" value="{{ values.get(f[0], '') }}">
          {% endif %}
        </div>
        {% endfor %}
      </div>
    </section>
    {% endfor %}

    <div class="actions">
      <button type="submit" class="primary">Predict outcome</button>
      <a class="btn ghost" href="/">Reset</a>
    </div>

    {% if error %}
      <div class="result err"><div class="emoji">⚠️</div>
        <div><div class="title">{{ error }}</div></div></div>
    {% elif result %}
      <div class="result {{ result.tone }}" id="result">
        <div class="emoji">{{ result.emoji }}</div>
        <div style="flex:1">
          <div class="label">Prediction</div>
          <div class="title">{{ result.title }}</div>
          <div class="msg">{{ result.msg }}</div>
          <div class="meter"><div style="width:{{ result.confidence }}%"></div></div>
          <div class="msg">Model confidence: {{ result.confidence }}%</div>
        </div>
      </div>
      <script>document.getElementById('result').scrollIntoView({behavior:'smooth',block:'center'});</script>
    {% endif %}
  </form>
</div>
<footer>Logistic Regression model · Predictions are estimates and should support, not replace, human judgement.</footer>
</body>
</html>
"""


def parse_inputs(source):
    row = {}
    for name in FEATURES:
        _, label, _, kind, lo, hi, _, _ = FIELD_MAP[name]
        raw = source.get(name)
        if raw is None or str(raw).strip() == "":
            raise ValueError(f"Please provide a value for {label}.")
        try:
            val = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{label} must be a number.")
        if kind == "select":
            if val not in {v for _, v in SCHOLARSHIP_OPTIONS}:
                raise ValueError(f"Invalid choice for {label}.")
        elif not (lo <= val <= hi):
            raise ValueError(f"{label} must be between {lo} and {hi}.")
        row[name] = val
    return row


def predict(row: dict) -> dict:
    X = pd.DataFrame([[row[c] for c in FEATURES]], columns=FEATURES)
    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    confidence = round(float(proba.max()) * 100, 1)
    info = OUTCOMES.get(pred, {"title": f"Class {pred}", "emoji": "🔎", "tone": "good", "msg": ""})
    return {"prediction": pred, "confidence": confidence,
            "probability_class_1": round(float(proba[1]) * 100, 1), **info}


@app.route("/", methods=["GET", "POST"])
def index():
    result = error = None
    values = {}
    if request.method == "POST":
        values = {k: request.form.get(k, "") for k in FEATURES}
        try:
            result = predict(parse_inputs(request.form))
        except ValueError as e:
            error = str(e)
    return render_template_string(PAGE, fields=FIELDS, groups=GROUPS, scholarship=SCHOLARSHIP_OPTIONS,
                                  values=values, result=result, error=error)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        return jsonify(predict(parse_inputs(request.get_json(silent=True) or {})))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
