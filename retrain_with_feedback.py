"""
retrain_with_feedback.py — FIXED version
=========================================
Key fix: STRICT context-to-app mapping.
Only contextually valid apps are promoted as alternatives.

Example: STOPPED_EN_ROUTE can ONLY suggest anti_stress or music.
If user says No to music → promote anti_stress (not commute_to_work!)
If user says No to both → promote "none" (no suggestion)
"""

import json
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from collections import Counter

ORIGINAL_CSV = "app_suggestion_training_data.csv"
META_FILE = "context_model_metadata_v2.json"
TFLITE_OUT = "app_suggestion_v1.tflite"

AMPLIFY_FACTOR = 15  # Each feedback entry generates this many rows

APP_CLASSES = [
    "anti_stress", "commute_to_home", "commute_to_work",
    "mespace", "music", "navigation", "none"
]

# ═══════════════════════════════════════════════════════
# STRICT: Which apps are VALID for each context
# This is the ONLY source of truth for alternatives.
# If an app is not listed here, it will NEVER be suggested.
# ═══════════════════════════════════════════════════════
VALID_APPS_PER_CONTEXT = {
    "IDLE_HOME":           ["mespace"],
    "COMMUTING_TO_WORK":   ["commute_to_work", "music"],
    "COMMUTING_HOME":      ["commute_to_home", "music"],
    "STOPPED_EN_ROUTE":    ["anti_stress", "music"],
    "COMMUTING_OUTING":    ["navigation", "music"],
    "OUTING_IDLE":         ["mespace"],
    "ARRIVED_WORK":        [],   # no suggestion
    "ARRIVED_HOME":        [],   # no suggestion
    "IDLE_WORK":           [],   # no suggestion
}


def load_feedback(path):
    with open(path) as f:
        data = json.load(f)
    entries = data.get("feedback", [])
    print(f"Loaded {len(entries)} feedback entries")
    return entries


def generate_feedback_rows(entries):
    rows = []

    # Count per (context, app, action)
    counts = {}
    for e in entries:
        key = (e["context"], e["app"], e["action"])
        counts[key] = counts.get(key, 0) + 1

    # Group by (context, app)
    app_feedback = {}
    for (ctx, app, action), count in counts.items():
        if (ctx, app) not in app_feedback:
            app_feedback[(ctx, app)] = {"yes": 0, "no": 0}
        app_feedback[(ctx, app)][action] = count

    print("\nFeedback summary:")
    for (ctx, app), fb in app_feedback.items():
        print(f"  {ctx} → {app}: {fb['yes']} yes, {fb['no']} no")

    # Step 1: Find which apps are COMPLETELY rejected per context
    rejected_per_ctx = {}  # ctx → set of rejected apps
    for (ctx, app), fb in app_feedback.items():
        if fb["no"] >= 3 and fb["yes"] == 0:
            if ctx not in rejected_per_ctx:
                rejected_per_ctx[ctx] = set()
            rejected_per_ctx[ctx].add(app)

    for e in entries:
        ctx = e["context"]
        app = e["app"]
        action = e["action"]
        hour = e.get("hour", 12)
        weekday = e.get("weekday", 0)
        is_wk = e.get("is_weekend", weekday >= 5)
        prev = e.get("prev_context", "NONE")
        dwell = e.get("dwell", 0)
        fb = e.get("is_first_boot", False)

        if action == "no":
            valid = VALID_APPS_PER_CONTEXT.get(ctx, [])
            rejected = rejected_per_ctx.get(ctx, set())

            # Alternatives = valid apps that have NOT been fully rejected
            alternatives = [a for a in valid if a != app and a not in rejected]

            no_count = app_feedback.get((ctx, app), {}).get("no", 1)
            amp = AMPLIFY_FACTOR * no_count

            if alternatives:
                per_alt = amp // len(alternatives)
                for alt in alternatives:
                    for _ in range(per_alt):
                        rows.append((ctx, hour, weekday, is_wk, prev, dwell, fb, alt))
                    for h_off in [-1, 1]:
                        for _ in range(per_alt // 2):
                            rows.append((ctx, (hour+h_off)%24, weekday, is_wk, prev, dwell, fb, alt))
                print(f"  NO {app} in {ctx} → promoting {alternatives}")
            else:
                # ALL valid apps rejected → "none"
                for _ in range(amp * 2):  # Extra strong push to none
                    rows.append((ctx, hour, weekday, is_wk, prev, dwell, fb, "none"))
                for h_off in [-2, -1, 1, 2]:
                    for _ in range(amp):
                        rows.append((ctx, (hour+h_off)%24, weekday, is_wk, prev, dwell, fb, "none"))
                print(f"  NO {app} in {ctx} → ALL valid apps rejected → strong 'none'")

        elif action == "yes":
            yes_count = app_feedback.get((ctx, app), {}).get("yes", 1)
            amp = AMPLIFY_FACTOR * yes_count

            for _ in range(amp):
                rows.append((ctx, hour, weekday, is_wk, prev, dwell, fb, app))
            for h_off in [-2, -1, 1, 2]:
                for _ in range(amp // 3):
                    rows.append((ctx, (hour+h_off)%24, weekday, is_wk, prev, dwell, fb, app))
            print(f"  YES {app} in {ctx} → reinforced with {amp} rows")

    print(f"\nGenerated {len(rows)} feedback training rows")

    cols = ["context", "hour", "weekday", "is_weekend",
            "prev_context", "dwell_sec", "is_first_boot", "app_label"]
    return pd.DataFrame(rows, columns=cols)


def retrain(original_csv, feedback_df, meta):
    df_orig = pd.read_csv(original_csv)
    print(f"\nOriginal rows: {len(df_orig)}")
    print(f"Feedback rows: {len(feedback_df)}")

    df = pd.concat([df_orig, feedback_df], ignore_index=True)
    print(f"Total rows:    {len(df)}")
    print(f"\nLabel distribution:\n{df['app_label'].value_counts().to_string()}")

    cn = meta["class_names"]
    psc = meta["prev_state_classes"]

    def one_hot(indices, n):
        out = np.zeros((indices.shape[0], n), dtype=np.float32)
        out[np.arange(indices.shape[0]), indices] = 1.0
        return out

    ctx_to_idx = {s:i for i,s in enumerate(cn)}
    prev_to_idx = {s:i for i,s in enumerate(psc)}

    X_ctx = one_hot(df["context"].map(ctx_to_idx).values.astype(np.int32), len(cn))
    hr = (df["hour"].values / 23.0).reshape(-1,1).astype(np.float32)
    wd = (df["weekday"].values / 6.0).reshape(-1,1).astype(np.float32)
    wk = df["is_weekend"].astype(float).values.reshape(-1,1).astype(np.float32)
    X_prev = one_hot(df["prev_context"].map(lambda s: prev_to_idx.get(s, prev_to_idx.get("NONE",0))).values.astype(np.int32), len(psc))
    dw = (df["dwell_sec"].values / 3600.0).reshape(-1,1).astype(np.float32)
    fb = df["is_first_boot"].astype(float).values.reshape(-1,1).astype(np.float32)

    X = np.concatenate([X_ctx, hr, wd, wk, X_prev, dw, fb], axis=1).astype(np.float32)

    le = LabelEncoder()
    y = le.fit_transform(df["app_label"].values).astype(np.int32)
    assert le.classes_.tolist() == APP_CLASSES

    counts = Counter(y.tolist())
    cw = {c: len(y)/(len(APP_CLASSES)*n) for c,n in counts.items()}

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print(f"\nTraining... (input_dim={X.shape[1]}, classes={len(APP_CLASSES)})")

    tf.random.set_seed(42)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X.shape[1],)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.15),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(len(APP_CLASSES), activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_tr, y_tr, epochs=25, batch_size=64, validation_split=0.2,
              class_weight=cw, verbose=0)

    _, acc = model.evaluate(X_te, y_te, verbose=0)
    print(f"Test accuracy: {acc:.4f}")

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite = conv.convert()
    with open(TFLITE_OUT, "wb") as f:
        f.write(tflite)
    print(f"Saved: {TFLITE_OUT} ({len(tflite)} bytes)")

    return model


def verify(model, meta, entries):
    cn = meta["class_names"]
    psc = meta["prev_state_classes"]

    def pred(ctx, hr, wd, is_wk, prev, dw, fb):
        ctxoh = np.zeros(len(cn), dtype=np.float32)
        ctxoh[cn.index(ctx)] = 1.0
        prevoh = np.zeros(len(psc), dtype=np.float32)
        try: prevoh[psc.index(prev)] = 1.0
        except: prevoh[psc.index("NONE")] = 1.0
        x = np.concatenate([ctxoh, [hr/23.0, wd/6.0, 1.0 if is_wk else 0.0],
                           prevoh, [dw/3600.0, 1.0 if fb else 0.0]]).reshape(1,-1).astype(np.float32)
        p = model.predict(x, verbose=0)[0]
        idx = int(np.argmax(p))
        return APP_CLASSES[idx], float(p[idx])

    print("\n" + "="*55)
    print("  VERIFICATION")
    print("="*55)

    # Test each context that got feedback
    tested = set()
    for e in entries:
        ctx = e["context"]
        if ctx in tested:
            continue
        tested.add(ctx)

        valid = VALID_APPS_PER_CONTEXT.get(ctx, [])
        result, conf = pred(ctx, e.get("hour",12), e.get("weekday",0),
                           e.get("is_weekend",False), e.get("prev_context","NONE"),
                           e.get("dwell",0), e.get("is_first_boot",False))

        is_valid = result in valid or result == "none"
        status = "✓ VALID" if is_valid else "✗ INVALID"

        print(f"\n  Context: {ctx}")
        print(f"  Valid apps: {valid}")
        print(f"  Model suggests: {result} (conf={conf:.3f}) {status}")

        if not is_valid:
            print(f"  ⚠ WARNING: {result} is NOT valid for {ctx}!")

    print("\n" + "="*55)


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 retrain_with_feedback.py <feedback.json>")
        print("       python3 retrain_with_feedback.py --demo")
        sys.exit(1)

    with open(META_FILE) as f:
        meta = json.load(f)

    if sys.argv[1] == "--demo":
        demo = {"feedback": [
            {"context":"COMMUTING_OUTING","app":"navigation","action":"no","hour":21,"weekday":4,"is_weekend":False,"prev_context":"IDLE_WORK","dwell":0,"is_first_boot":False},
            {"context":"COMMUTING_OUTING","app":"navigation","action":"no","hour":21,"weekday":4,"is_weekend":False,"prev_context":"IDLE_WORK","dwell":0,"is_first_boot":False},
            {"context":"COMMUTING_OUTING","app":"navigation","action":"no","hour":21,"weekday":4,"is_weekend":False,"prev_context":"IDLE_WORK","dwell":0,"is_first_boot":False},
        ]}
        with open("feedback.json","w") as f:
            json.dump(demo, f, indent=2)
        print("Created feedback.json"); return

    entries = load_feedback(sys.argv[1])
    if not entries:
        print("No entries"); return

    feedback_df = generate_feedback_rows(entries)
    model = retrain(ORIGINAL_CSV, feedback_df, meta)
    verify(model, meta, entries)
    print("\nDone!")


if __name__ == "__main__":
    main()
