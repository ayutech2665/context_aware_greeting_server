"""
train_dual_models.py
====================
Trains TWO TFLite models:

  Model 1: Context Classifier (existing — predicts WHERE you are)
           Input:  11 numeric + 10 prev_state one-hot = 21
           Output: 9 context classes

  Model 2: App Suggestion Classifier (NEW — predicts WHICH app)
           Input:  9 context one-hot + hour + weekday + is_weekend
                   + 10 prev_context one-hot + dwell + is_first_boot = 24
           Output: 7 app classes (including "none")

WHY TWO MODELS:
  - Context model learns location/movement patterns (hard ML problem)
  - App model learns user preference patterns (different features entirely)
  - Keeping them separate means:
    * Adding new apps = retrain only Model 2 (fast, small dataset)
    * Improving location accuracy = retrain only Model 1
    * Each model can be updated independently
    * App model can be retrained on-device in the future

USAGE:
  pip install numpy pandas tensorflow scikit-learn
  python3 train_dual_models.py

OUTPUTS:
  context_classifier_v2.tflite      — Model 1
  app_suggestion_v1.tflite          — Model 2
  context_model_metadata_v2.json    — shared metadata for both
  app_suggestion_training_data.csv  — training CSV for Model 2
"""

import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from collections import Counter

# ===================================================================
# MODEL 1: Context Classifier (unchanged from v3)
# ===================================================================

FEATURES_NUM = [
    "distance_from_home_m", "distance_from_office_m",
    "delta_dist_home_m", "delta_dist_office_m",
    "hour_of_day", "weekday", "movement_delta_m", "dwell_sec",
]
FEATURES_DERIVED = ["is_weekend", "is_near_home", "is_near_office"]
FEATURE_PREV_STATE = "prev_state"
LABEL_COL = "label"


def build_context_dataset():
    rows = []
    def R(dh,do_,ddh,ddo,hr,wd,mv,dw,prev,label):
        rows.append([dh,do_,ddh,ddo,hr,wd,mv,dw,prev,label])

    # IDLE_HOME
    for hr in [6,7,8,9,10,11,14,15,16,19,20,21,22,23,0,1,2]:
        for wd in [0,1,2,3,4]:
            R(10,1800,0,0,hr,wd,0,900,"IDLE_HOME","IDLE_HOME")
            R(5,2000,0,0,hr,wd,0,1800,"IDLE_HOME","IDLE_HOME")
            R(20,1700,0,0,hr,wd,0,600,"ARRIVED_HOME","IDLE_HOME")
            R(10,2000,0,0,hr,wd,0,2700,"ARRIVED_HOME","IDLE_HOME")
        for wd in [5,6]:
            R(10,1800,0,0,hr,wd,0,1200,"IDLE_HOME","IDLE_HOME")
            R(15,1900,0,0,hr,wd,0,3600,"IDLE_HOME","IDLE_HOME")
            R(10,2000,0,0,hr,wd,0,1800,"ARRIVED_HOME","IDLE_HOME")
    for hr in [6,7,8,9,10,11,16,22,23,0,1,2]:
        for wd in range(7):
            R(15,1800,0,0,hr,wd,0,900,"NONE","IDLE_HOME")
            R(10,2000,0,0,hr,wd,0,1200,"NONE","IDLE_HOME")

    # COMMUTING_TO_WORK
    for hr in [7,8,9,10,13,14]:
        for wd in [0,1,2,3,4]:
            R(500,1500,100,-120,hr,wd,600,0,"IDLE_HOME","COMMUTING_TO_WORK")
            R(1000,900,200,-250,hr,wd,800,0,"IDLE_HOME","COMMUTING_TO_WORK")
            R(1500,500,300,-350,hr,wd,1000,0,"COMMUTING_TO_WORK","COMMUTING_TO_WORK")
            R(1200,700,150,-180,hr,wd,700,0,"STOPPED_EN_ROUTE","COMMUTING_TO_WORK")
            R(1500,800,320,-360,hr,wd,900,0,"ARRIVED_HOME","COMMUTING_TO_WORK")
            R(800,1200,300,-300,hr,wd,700,0,"IDLE_HOME","COMMUTING_TO_WORK")
    for hr in [18,19,20,21,22,23,0,1]:
        for wd in [0,1,2,3,4]:
            R(800,1200,300,-300,hr,wd,700,0,"IDLE_HOME","COMMUTING_TO_WORK")
            R(1200,600,300,-350,hr,wd,900,0,"IDLE_HOME","COMMUTING_TO_WORK")
            R(1600,200,420,-520,hr,wd,1100,0,"COMMUTING_TO_WORK","COMMUTING_TO_WORK")
            R(1500,400,350,-400,hr,wd,1000,0,"STOPPED_EN_ROUTE","COMMUTING_TO_WORK")

    # ARRIVED_WORK
    for hr in [8,9,10,14,19,20,22,23]:
        for wd in [0,1,2,3,4]:
            R(1900,30,0,0,hr,wd,0,60,"COMMUTING_TO_WORK","ARRIVED_WORK")
            R(2000,15,0,0,hr,wd,0,120,"COMMUTING_TO_WORK","ARRIVED_WORK")
            R(1800,50,-10,10,hr,wd,0,90,"COMMUTING_TO_WORK","ARRIVED_WORK")
            R(2000,8,0,0,hr,wd,0,60,"COMMUTING_TO_WORK","ARRIVED_WORK")
            R(2000,8,0,0,hr,wd,0,60,"STOPPED_EN_ROUTE","ARRIVED_WORK")
            R(1900,15,0,0,hr,wd,0,90,"STOPPED_EN_ROUTE","ARRIVED_WORK")
            R(2000,10,0,0,hr,wd,0,45,"STOPPED_EN_ROUTE","ARRIVED_WORK")
            R(1800,20,0,0,hr,wd,0,120,"STOPPED_EN_ROUTE","ARRIVED_WORK")

    # IDLE_WORK
    for hr in [9,10,11,12,13,14,15,16,17,19,20,21,22,23,0,1]:
        for wd in [0,1,2,3,4]:
            R(2000,20,0,0,hr,wd,0,1800,"ARRIVED_WORK","IDLE_WORK")
            R(1900,30,0,0,hr,wd,0,3600,"IDLE_WORK","IDLE_WORK")
            R(2000,15,0,0,hr,wd,0,900,"COMMUTING_TO_WORK","IDLE_WORK")
            R(1800,50,0,0,hr,wd,0,1200,"IDLE_WORK","IDLE_WORK")
            R(2000,10,0,0,hr,wd,0,2700,"ARRIVED_WORK","IDLE_WORK")

    # COMMUTING_HOME
    for hr in [14,15,16,17,18,19,1,2,3]:
        for wd in [0,1,2,3,4]:
            R(900,1200,-260,290,hr,wd,850,0,"IDLE_WORK","COMMUTING_HOME")
            R(500,1500,-300,350,hr,wd,900,0,"COMMUTING_HOME","COMMUTING_HOME")
            R(1600,300,-480,520,hr,wd,1000,0,"STOPPED_EN_ROUTE","COMMUTING_HOME")
            R(800,1100,-200,240,hr,wd,700,0,"COMMUTING_HOME","COMMUTING_HOME")
            R(400,1600,-200,150,hr,wd,600,0,"OUTING_IDLE","COMMUTING_HOME")
            R(1200,800,-300,300,hr,wd,800,0,"IDLE_WORK","COMMUTING_HOME")
    for hr in [15,16,18,19,20,21,22,23,0,1,2,3]:
        for wd in range(7):
            R(2000,2500,-400,200,hr,wd,900,0,"OUTING_IDLE","COMMUTING_HOME")
            R(1500,2000,-300,150,hr,wd,800,0,"OUTING_IDLE","COMMUTING_HOME")
            R(2500,3000,-500,-200,hr,wd,1000,0,"OUTING_IDLE","COMMUTING_HOME")
            R(1000,1500,-200,100,hr,wd,700,0,"OUTING_IDLE","COMMUTING_HOME")

    # ARRIVED_HOME
    for hr in [15,16,17,18,19,20,1,2,3]:
        for wd in [0,1,2,3,4]:
            R(20,1800,-250,250,hr,wd,0,120,"COMMUTING_HOME","ARRIVED_HOME")
            R(15,1900,-200,220,hr,wd,0,60,"COMMUTING_HOME","ARRIVED_HOME")
            R(30,1750,-180,200,hr,wd,0,90,"COMMUTING_HOME","ARRIVED_HOME")
            R(15,2000,-200,200,hr,wd,0,60,"COMMUTING_HOME","ARRIVED_HOME")
    for hr in [10,11,12,14,15,16,18,19,20,21,22]:
        for wd in range(7):
            R(25,1750,0,0,hr,wd,0,300,"OUTING_IDLE","ARRIVED_HOME")
            R(20,1800,-100,100,hr,wd,0,120,"COMMUTING_HOME","ARRIVED_HOME")
            R(15,1900,-80,90,hr,wd,0,60,"COMMUTING_OUTING","ARRIVED_HOME")
            R(30,1700,0,0,hr,wd,0,180,"OUTING_IDLE","ARRIVED_HOME")
            R(10,1850,-50,50,hr,wd,0,240,"COMMUTING_HOME","ARRIVED_HOME")
            R(15,2000,-400,200,hr,wd,0,60,"COMMUTING_HOME","ARRIVED_HOME")
    for hr in [14,15,16,17,18,19,20,1,2,3]:
        for wd in range(7):
            R(20,1800,0,0,hr,wd,0,60,"STOPPED_EN_ROUTE","ARRIVED_HOME")
            R(15,1900,0,0,hr,wd,0,30,"STOPPED_EN_ROUTE","ARRIVED_HOME")
            R(30,1750,-20,20,hr,wd,0,90,"STOPPED_EN_ROUTE","ARRIVED_HOME")
            R(25,1800,0,0,hr,wd,0,120,"STOPPED_EN_ROUTE","ARRIVED_HOME")
            R(15,2000,-400,200,hr,wd,0,60,"STOPPED_EN_ROUTE","ARRIVED_HOME")

    # STOPPED_EN_ROUTE
    for hr in [7,8,9,10,14,15,16,17,19,20,21,22,23,1,2]:
        for wd in [0,1,2,3,4]:
            R(1000,1000,5,-6,hr,wd,0,25,"COMMUTING_TO_WORK","STOPPED_EN_ROUTE")
            R(900,1100,0,0,hr,wd,0,120,"COMMUTING_TO_WORK","STOPPED_EN_ROUTE")
            R(1100,900,0,0,hr,wd,0,60,"COMMUTING_HOME","STOPPED_EN_ROUTE")
            R(1050,980,0,0,hr,wd,0,180,"COMMUTING_HOME","STOPPED_EN_ROUTE")
            R(1000,1000,0,0,hr,wd,0,300,"COMMUTING_HOME","STOPPED_EN_ROUTE")
            R(1050,980,0,0,hr,wd,0,1200,"STOPPED_EN_ROUTE","STOPPED_EN_ROUTE")
            R(1200,800,0,0,hr,wd,0,900,"STOPPED_EN_ROUTE","STOPPED_EN_ROUTE")
            R(1200,800,0,0,hr,wd,0,300,"COMMUTING_TO_WORK","STOPPED_EN_ROUTE")
            R(2200,1200,0,0,hr,wd,0,300,"COMMUTING_OUTING","STOPPED_EN_ROUTE")
            R(1500,1800,0,0,hr,wd,0,600,"COMMUTING_HOME","STOPPED_EN_ROUTE")
        for wd in [5,6]:
            R(1000,2000,0,0,hr,wd,0,600,"COMMUTING_HOME","STOPPED_EN_ROUTE")
            R(1500,2000,0,0,hr,wd,0,300,"COMMUTING_OUTING","STOPPED_EN_ROUTE")

    # COMMUTING_OUTING
    for hr in [18,19,20,21,22,23]:
        for wd in [0,1,2,3,4]:
            R(200,1700,180,-160,hr,wd,300,0,"ARRIVED_HOME","COMMUTING_OUTING")
            R(200,1700,180,-160,hr,wd,300,0,"IDLE_HOME","COMMUTING_OUTING")
            R(500,2000,250,100,hr,wd,600,0,"IDLE_HOME","COMMUTING_OUTING")
            R(800,2500,300,200,hr,wd,700,0,"COMMUTING_OUTING","COMMUTING_OUTING")
            R(400,1600,150,-50,hr,wd,500,0,"ARRIVED_HOME","COMMUTING_OUTING")
            R(1000,3000,350,300,hr,wd,800,0,"COMMUTING_OUTING","COMMUTING_OUTING")
            R(1800,800,200,300,hr,wd,700,0,"IDLE_WORK","COMMUTING_OUTING")
            R(1600,600,100,400,hr,wd,600,0,"IDLE_WORK","COMMUTING_OUTING")
            R(2000,1000,300,500,hr,wd,800,0,"IDLE_WORK","COMMUTING_OUTING")
            R(2800,1800,300,300,hr,wd,900,0,"STOPPED_EN_ROUTE","COMMUTING_OUTING")
            R(2500,1500,200,200,hr,wd,800,0,"STOPPED_EN_ROUTE","COMMUTING_OUTING")
    for hr in [8,9,10,11,12,13,14,15,16,17,18,19,20]:
        for wd in [5,6]:
            R(600,2500,150,120,hr,wd,900,0,"IDLE_HOME","COMMUTING_OUTING")
            R(600,2500,150,120,hr,wd,900,0,"COMMUTING_HOME","COMMUTING_OUTING")
            R(600,2500,150,120,hr,wd,900,0,"ARRIVED_HOME","COMMUTING_OUTING")
            R(800,3000,200,180,hr,wd,1000,0,"COMMUTING_OUTING","COMMUTING_OUTING")
            R(300,2200,100,80,hr,wd,500,0,"IDLE_HOME","COMMUTING_OUTING")
            R(1200,3500,300,250,hr,wd,800,0,"COMMUTING_OUTING","COMMUTING_OUTING")
            R(500,2800,180,150,hr,wd,700,0,"IDLE_HOME","COMMUTING_OUTING")

    # OUTING_IDLE
    for hr in [10,11,12,14,15,18,19,20,21,22,23,0,1,2,3]:
        for wd in range(7):
            R(4500,3800,0,0,hr,wd,0,900,"COMMUTING_OUTING","OUTING_IDLE")
            R(3000,4000,0,0,hr,wd,0,1200,"COMMUTING_OUTING","OUTING_IDLE")
            R(1300,1300,0,0,hr,wd,0,2400,"COMMUTING_OUTING","OUTING_IDLE")
            R(1300,1300,0,0,hr,wd,0,2400,"ARRIVED_HOME","OUTING_IDLE")
            R(2000,2500,0,0,hr,wd,0,1800,"OUTING_IDLE","OUTING_IDLE")
            R(5000,5000,0,0,hr,wd,0,600,"COMMUTING_OUTING","OUTING_IDLE")
            R(3000,2000,0,0,hr,wd,0,12600,"OUTING_IDLE","OUTING_IDLE")
            R(3000,2000,0,0,hr,wd,0,18000,"OUTING_IDLE","OUTING_IDLE")
            R(900,1200,0,0,hr,wd,0,3600,"STOPPED_EN_ROUTE","OUTING_IDLE")
            R(1500,1800,0,0,hr,wd,0,3600,"STOPPED_EN_ROUTE","OUTING_IDLE")
            R(800,1100,0,0,hr,wd,0,2400,"STOPPED_EN_ROUTE","OUTING_IDLE")
            R(4000,5000,0,0,hr,wd,0,18000,"COMMUTING_OUTING","OUTING_IDLE")

    columns = FEATURES_NUM + [FEATURE_PREV_STATE, LABEL_COL]
    df = pd.DataFrame(rows, columns=columns)
    np.random.seed(42)
    for col in ["distance_from_home_m","distance_from_office_m",
                "delta_dist_home_m","delta_dist_office_m","movement_delta_m","dwell_sec"]:
        vals = df[col].values.astype(float)
        df[col] = vals * np.random.normal(1.0, 0.05, size=len(vals))
    df["is_weekend"] = (df["weekday"]>=5).astype(float)
    df["is_near_home"] = (df["distance_from_home_m"]<100).astype(float)
    df["is_near_office"] = (df["distance_from_office_m"]<100).astype(float)
    return df


# ===================================================================
# MODEL 2: App Suggestion Classifier (NEW)
# ===================================================================
#
# Features (24 total):
#   context_onehot[9]     — which context was predicted by Model 1
#   hour_norm[1]          — hour / 23
#   weekday_norm[1]       — weekday / 6
#   is_weekend[1]         — binary
#   prev_context_onehot[10] — previous context (includes NONE)
#   dwell_norm[1]         — dwell_sec / 3600
#   is_first_boot[1]      — binary (was prev_state NONE?)
#
# Output classes (7):
#   commute_to_work, commute_to_home, navigation,
#   music, anti_stress, mespace, none
# ===================================================================

APP_CLASSES = [
    "anti_stress",
    "commute_to_home",
    "commute_to_work",
    "mespace",
    "music",
    "navigation",
    "none"
]

def build_app_suggestion_dataset(context_classes, prev_state_classes):
    """
    Build training data for the app suggestion model.
    Each row = (context, hour, weekday, is_weekend, prev_context, dwell, is_first_boot, app_label)

    The logic encodes WHAT a well-trained model should learn:
    - IDLE_HOME + first_boot → mespace
    - IDLE_HOME + weekend morning → mespace
    - COMMUTING_TO_WORK → commute_to_work (primary) or music
    - COMMUTING_HOME → commute_to_home (primary) or music
    - STOPPED_EN_ROUTE + long dwell → anti_stress or music
    - STOPPED_EN_ROUTE + short dwell → none
    - COMMUTING_OUTING + weekend → navigation (primary) or music
    - COMMUTING_OUTING + weekday evening → navigation or music
    - OUTING_IDLE → mespace
    - ARRIVED_WORK, ARRIVED_HOME, IDLE_WORK → none
    """
    rows = []

    # ── IDLE_HOME ──
    # First boot → MeSpace
    for hr in [6,7,8,9,10,11,16,22,23]:
        for wd in range(7):
            rows.append(("IDLE_HOME", hr, wd, wd>=5, "NONE", 900, True, "mespace"))
            rows.append(("IDLE_HOME", hr, wd, wd>=5, "NONE", 1200, True, "mespace"))
    # Weekend morning, not first boot → MeSpace
    for hr in [7,8,9,10,11]:
        for wd in [5,6]:
            rows.append(("IDLE_HOME", hr, wd, True, "ARRIVED_HOME", 1800, False, "mespace"))
            rows.append(("IDLE_HOME", hr, wd, True, "IDLE_HOME", 3600, False, "mespace"))
    # Regular idle at home → none
    for hr in [6,7,8,12,13,14,15,16,17,18,19,20,21,22,23]:
        for wd in [0,1,2,3,4]:
            rows.append(("IDLE_HOME", hr, wd, False, "ARRIVED_HOME", 2700, False, "none"))
            rows.append(("IDLE_HOME", hr, wd, False, "IDLE_HOME", 900, False, "none"))

    # ── COMMUTING_TO_WORK ──
    for hr in [7,8,9,10,13,14,19,20,21,22]:
        for wd in [0,1,2,3,4]:
            # 60% commute_to_work, 40% music
            rows.append(("COMMUTING_TO_WORK", hr, wd, False, "IDLE_HOME", 0, False, "commute_to_work"))
            rows.append(("COMMUTING_TO_WORK", hr, wd, False, "IDLE_HOME", 0, False, "commute_to_work"))
            rows.append(("COMMUTING_TO_WORK", hr, wd, False, "IDLE_HOME", 0, False, "commute_to_work"))
            rows.append(("COMMUTING_TO_WORK", hr, wd, False, "IDLE_HOME", 0, False, "music"))
            rows.append(("COMMUTING_TO_WORK", hr, wd, False, "IDLE_HOME", 0, False, "music"))
            rows.append(("COMMUTING_TO_WORK", hr, wd, False, "STOPPED_EN_ROUTE", 0, False, "commute_to_work"))

    # ── COMMUTING_HOME ──
    for hr in [14,15,16,17,18,19,1,2,3]:
        for wd in [0,1,2,3,4]:
            rows.append(("COMMUTING_HOME", hr, wd, False, "IDLE_WORK", 0, False, "commute_to_home"))
            rows.append(("COMMUTING_HOME", hr, wd, False, "IDLE_WORK", 0, False, "commute_to_home"))
            rows.append(("COMMUTING_HOME", hr, wd, False, "IDLE_WORK", 0, False, "commute_to_home"))
            rows.append(("COMMUTING_HOME", hr, wd, False, "IDLE_WORK", 0, False, "music"))
            rows.append(("COMMUTING_HOME", hr, wd, False, "IDLE_WORK", 0, False, "music"))
            rows.append(("COMMUTING_HOME", hr, wd, False, "OUTING_IDLE", 0, False, "commute_to_home"))
            rows.append(("COMMUTING_HOME", hr, wd, False, "STOPPED_EN_ROUTE", 0, False, "music"))
        for wd in [5,6]:
            rows.append(("COMMUTING_HOME", hr, wd, True, "OUTING_IDLE", 0, False, "music"))
            rows.append(("COMMUTING_HOME", hr, wd, True, "OUTING_IDLE", 0, False, "commute_to_home"))

    # ── STOPPED_EN_ROUTE: long wait → anti_stress/music ──
    for hr in [7,8,9,10,14,15,16,17,19,20,21,22]:
        for wd in [0,1,2,3,4]:
            # Long waits (≥600s = 10 min)
            rows.append(("STOPPED_EN_ROUTE", hr, wd, False, "COMMUTING_TO_WORK", 900, False, "anti_stress"))
            rows.append(("STOPPED_EN_ROUTE", hr, wd, False, "COMMUTING_TO_WORK", 900, False, "anti_stress"))
            rows.append(("STOPPED_EN_ROUTE", hr, wd, False, "COMMUTING_TO_WORK", 1200, False, "music"))
            rows.append(("STOPPED_EN_ROUTE", hr, wd, False, "COMMUTING_HOME", 600, False, "anti_stress"))
            rows.append(("STOPPED_EN_ROUTE", hr, wd, False, "COMMUTING_HOME", 800, False, "music"))
            rows.append(("STOPPED_EN_ROUTE", hr, wd, False, "COMMUTING_OUTING", 600, False, "music"))
            # Short waits (<600s) → none
            rows.append(("STOPPED_EN_ROUTE", hr, wd, False, "COMMUTING_TO_WORK", 25, False, "none"))
            rows.append(("STOPPED_EN_ROUTE", hr, wd, False, "COMMUTING_TO_WORK", 60, False, "none"))
            rows.append(("STOPPED_EN_ROUTE", hr, wd, False, "COMMUTING_TO_WORK", 120, False, "none"))
            rows.append(("STOPPED_EN_ROUTE", hr, wd, False, "COMMUTING_HOME", 120, False, "none"))
            rows.append(("STOPPED_EN_ROUTE", hr, wd, False, "COMMUTING_HOME", 180, False, "none"))
            rows.append(("STOPPED_EN_ROUTE", hr, wd, False, "COMMUTING_HOME", 300, False, "none"))
            rows.append(("STOPPED_EN_ROUTE", hr, wd, False, "COMMUTING_OUTING", 300, False, "none"))

    # ── COMMUTING_OUTING ──
    # Weekend → navigation primary
    for hr in [8,9,10,11,12,13,14,15,16,17,18,19,20]:
        for wd in [5,6]:
            rows.append(("COMMUTING_OUTING", hr, wd, True, "IDLE_HOME", 0, False, "navigation"))
            rows.append(("COMMUTING_OUTING", hr, wd, True, "IDLE_HOME", 0, False, "navigation"))
            rows.append(("COMMUTING_OUTING", hr, wd, True, "IDLE_HOME", 0, False, "navigation"))
            rows.append(("COMMUTING_OUTING", hr, wd, True, "IDLE_HOME", 0, False, "music"))
            rows.append(("COMMUTING_OUTING", hr, wd, True, "IDLE_HOME", 0, False, "music"))
    # Weekday evening → navigation or music
    for hr in [18,19,20,21,22,23]:
        for wd in [0,1,2,3,4]:
            rows.append(("COMMUTING_OUTING", hr, wd, False, "IDLE_WORK", 0, False, "navigation"))
            rows.append(("COMMUTING_OUTING", hr, wd, False, "IDLE_WORK", 0, False, "navigation"))
            rows.append(("COMMUTING_OUTING", hr, wd, False, "IDLE_WORK", 0, False, "music"))
            rows.append(("COMMUTING_OUTING", hr, wd, False, "IDLE_HOME", 0, False, "navigation"))
            rows.append(("COMMUTING_OUTING", hr, wd, False, "IDLE_HOME", 0, False, "music"))
            rows.append(("COMMUTING_OUTING", hr, wd, False, "STOPPED_EN_ROUTE", 0, False, "navigation"))

    # ── OUTING_IDLE → mespace ──
    for hr in [10,11,12,14,15,18,19,20,21,22,23,0,1,2,3]:
        for wd in range(7):
            rows.append(("OUTING_IDLE", hr, wd, wd>=5, "COMMUTING_OUTING", 3600, False, "mespace"))
            rows.append(("OUTING_IDLE", hr, wd, wd>=5, "OUTING_IDLE", 7200, False, "mespace"))

    # ── ARRIVED_WORK, ARRIVED_HOME, IDLE_WORK → none ──
    for hr in [8,9,10,14,19,20]:
        for wd in [0,1,2,3,4]:
            rows.append(("ARRIVED_WORK", hr, wd, False, "COMMUTING_TO_WORK", 60, False, "none"))
            rows.append(("ARRIVED_WORK", hr, wd, False, "STOPPED_EN_ROUTE", 60, False, "none"))
    for hr in [15,16,17,18,19,20,1,2]:
        for wd in range(7):
            rows.append(("ARRIVED_HOME", hr, wd, wd>=5, "COMMUTING_HOME", 60, False, "none"))
            rows.append(("ARRIVED_HOME", hr, wd, wd>=5, "STOPPED_EN_ROUTE", 60, False, "none"))
    for hr in [9,10,11,12,13,14,15,16,17,20,21,22]:
        for wd in [0,1,2,3,4]:
            rows.append(("IDLE_WORK", hr, wd, False, "ARRIVED_WORK", 3600, False, "none"))
            rows.append(("IDLE_WORK", hr, wd, False, "IDLE_WORK", 1800, False, "none"))

    cols = ["context","hour","weekday","is_weekend","prev_context","dwell_sec","is_first_boot","app_label"]
    df = pd.DataFrame(rows, columns=cols)
    return df


# ===================================================================
# Normalization / helpers
# ===================================================================
def normalize_context_numeric(X, meta):
    X = X.astype(np.float32).copy()
    X[:,0]/=meta["dist_scale_m"];  X[:,1]/=meta["dist_scale_m"]
    X[:,2]/=meta["delta_dist_scale_m"]; X[:,3]/=meta["delta_dist_scale_m"]
    X[:,4]/=meta["hour_scale"];   X[:,5]/=meta["weekday_scale"]
    X[:,6]/=meta["movement_scale_m"]; X[:,7]/=meta["dwell_scale_s"]
    return X

def one_hot(indices, num_classes):
    out = np.zeros((indices.shape[0], num_classes), dtype=np.float32)
    out[np.arange(indices.shape[0]), indices] = 1.0
    return out


# ===================================================================
# 29-step test (both models)
# ===================================================================
def run_29_step_test(ctx_model, app_model, meta):
    steps = [
        (1,[10,2000,0,0,7,4,0,900],"NONE","IDLE_HOME"),
        (2,[800,1200,300,-300,7,4,700,0],None,"COMMUTING_TO_WORK"),
        (3,[1100,900,0,0,7,4,0,120],None,"STOPPED_EN_ROUTE"),
        (4,[1200,800,0,0,7,4,0,900],None,"STOPPED_EN_ROUTE"),
        (5,[2000,8,0,0,8,4,0,60],None,"ARRIVED_WORK"),
        (6,[2000,10,0,0,13,4,0,3600],None,"IDLE_WORK"),
        (7,[1200,800,-300,300,14,4,800,0],None,"COMMUTING_HOME"),
        (8,[1000,1000,0,0,14,4,0,120],None,"STOPPED_EN_ROUTE"),
        (9,[900,1200,0,0,15,4,0,3600],None,"OUTING_IDLE"),
        (10,[400,1600,-200,150,15,4,600,0],None,"COMMUTING_HOME"),
        (11,[10,2000,-200,200,15,4,0,60],None,"ARRIVED_HOME"),
        (12,[10,2000,0,0,16,4,0,2700],None,"IDLE_HOME"),
        (13,[800,1200,300,-300,19,4,700,0],None,"COMMUTING_TO_WORK"),
        (14,[1200,800,0,0,19,4,0,300],None,"STOPPED_EN_ROUTE"),
        (15,[2000,8,0,0,19,4,0,60],None,"ARRIVED_WORK"),
        (16,[2000,10,0,0,20,4,0,2700],None,"IDLE_WORK"),
        (17,[1800,800,200,300,21,4,700,0],None,"COMMUTING_OUTING"),
        (18,[2200,1200,0,0,21,4,0,300],None,"STOPPED_EN_ROUTE"),
        (19,[2800,1800,300,300,21,4,900,0],None,"COMMUTING_OUTING"),
        (20,[3000,2000,0,0,22,4,0,12600],None,"OUTING_IDLE"),
        (21,[3000,2000,0,0,1,5,0,12600],None,"OUTING_IDLE"),
        (22,[2000,2500,-400,200,1,5,900,0],None,"COMMUTING_HOME"),
        (23,[1000,2000,0,0,1,5,0,600],None,"STOPPED_EN_ROUTE"),
        (24,[10,2000,-400,200,1,5,0,60],None,"ARRIVED_HOME"),
        (25,[10,2000,0,0,9,5,0,1800],None,"IDLE_HOME"),
        (26,[600,2500,200,150,9,5,700,0],None,"COMMUTING_OUTING"),
        (27,[4000,5000,0,0,15,5,0,18000],None,"OUTING_IDLE"),
        (28,[2500,3500,-500,-200,15,5,900,0],None,"COMMUTING_HOME"),
        (29,[10,2000,-400,200,16,5,0,60],None,"ARRIVED_HOME"),
    ]

    psc = meta["prev_state_classes"]
    cn = meta["class_names"]
    app_cn = meta["app_classes"]

    print("\n" + "="*65)
    print("  29-STEP TEST: Context + App Suggestion (both ML models)")
    print("="*65)

    prev = "NONE"; ctx_ok = 0
    for no, r8, po, exp in steps:
        if po is not None: prev = po

        # --- Model 1: Context ---
        iw = 1.0 if r8[5]>=5 else 0.0
        ih = 1.0 if r8[0]<100 else 0.0
        io = 1.0 if r8[1]<100 else 0.0
        raw = np.array([r8 + [iw, ih, io]], dtype=np.float32)
        xn = normalize_context_numeric(raw, meta)
        try: pi = psc.index(prev)
        except: pi = psc.index("NONE")
        xp = one_hot(np.array([pi]), len(psc))
        x1 = np.concatenate([xn, xp], axis=1)
        p1 = ctx_model.predict(x1, verbose=0)[0]
        ctx_idx = int(np.argmax(p1))
        ctx_label = cn[ctx_idx]
        ctx_conf = float(p1[ctx_idx])

        ok = "✓" if ctx_label == exp else "✗"
        if ctx_label == exp: ctx_ok += 1

        # --- Model 2: App suggestion ---
        ctx_oh = one_hot(np.array([cn.index(ctx_label)]), len(cn))
        try: prev_idx = psc.index(prev)
        except: prev_idx = psc.index("NONE")
        prev_oh = one_hot(np.array([prev_idx]), len(psc))
        hr_n = np.array([[r8[4] / 23.0]], dtype=np.float32)
        wd_n = np.array([[r8[5] / 6.0]], dtype=np.float32)
        wk = np.array([[iw]], dtype=np.float32)
        dw_n = np.array([[r8[7] / 3600.0]], dtype=np.float32)
        fb = np.array([[1.0 if prev == "NONE" else 0.0]], dtype=np.float32)
        x2 = np.concatenate([ctx_oh, hr_n, wd_n, wk, prev_oh, dw_n, fb], axis=1)
        p2 = app_model.predict(x2, verbose=0)[0]
        app_idx = int(np.argmax(p2))
        app_label = app_cn[app_idx]
        app_conf = float(p2[app_idx])

        app_str = f"{app_label}({app_conf:.2f})" if app_label != "none" else "(no suggestion)"

        print(f"Step {no:2d}: {ctx_label:22s} {ctx_conf:.3f} {ok}  → {app_str}")
        prev = ctx_label

    print(f"\nContext: {ctx_ok}/29 correct")
    print("="*65)


# ===================================================================
# Main
# ===================================================================
def main():
    # ─── Model 1: Context classifier ───
    print("="*50)
    print("  TRAINING MODEL 1: Context Classifier")
    print("="*50)
    df1 = build_context_dataset()
    print(f"Context dataset: {len(df1)} rows")

    all_num = FEATURES_NUM + FEATURES_DERIVED
    X_num = df1[all_num].values.astype(np.float32)
    y_str = df1[LABEL_COL].astype(str).values
    prev_str = df1[FEATURE_PREV_STATE].astype(str).values

    le_y = LabelEncoder()
    y = le_y.fit_transform(y_str).astype(np.int32)
    class_names = le_y.classes_.tolist()

    prev_universe = sorted(set(prev_str.tolist()) | set(class_names) | {"NONE"})
    prev_to_idx = {s:i for i,s in enumerate(prev_universe)}
    prev_idx = np.array([prev_to_idx.get(s,prev_to_idx["NONE"]) for s in prev_str], dtype=np.int32)

    meta = {
        "schema_version": "3.0",
        "features_numeric_order": all_num,
        "prev_state_classes": prev_universe,
        "class_names": class_names,
        "app_classes": APP_CLASSES,
        "dist_scale_m": 20000.0, "delta_dist_scale_m": 3000.0,
        "hour_scale": 23.0, "weekday_scale": 6.0,
        "movement_scale_m": 3000.0, "dwell_scale_s": 3600.0,
    }

    Xn = normalize_context_numeric(X_num, meta)
    X_prev = one_hot(prev_idx, len(prev_universe))
    X1 = np.concatenate([Xn, X_prev], axis=1).astype(np.float32)

    counts = Counter(y.tolist())
    cw1 = {c: len(y)/(len(class_names)*n) for c,n in counts.items()}

    X1_tr, X1_te, y1_tr, y1_te = train_test_split(X1, y, test_size=0.2, random_state=42, stratify=y)

    tf.random.set_seed(42)
    m1 = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X1.shape[1],)),
        tf.keras.layers.Dense(48, activation="relu"),
        tf.keras.layers.Dropout(0.15),
        tf.keras.layers.Dense(48, activation="relu"),
        tf.keras.layers.Dropout(0.15),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(len(class_names), activation="softmax"),
    ])
    m1.compile(optimizer=tf.keras.optimizers.Adam(0.005),
               loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    m1.fit(X1_tr, y1_tr, epochs=50, batch_size=32, validation_split=0.2,
           class_weight=cw1, verbose=0)
    _, acc1 = m1.evaluate(X1_te, y1_te, verbose=0)
    print(f"Model 1 test accuracy: {acc1:.4f}")

    # ─── Model 2: App suggestion ───
    print(f"\n{'='*50}")
    print("  TRAINING MODEL 2: App Suggestion")
    print("="*50)

    df2 = build_app_suggestion_dataset(class_names, prev_universe)
    print(f"App suggestion dataset: {len(df2)} rows")
    print(f"Label distribution:\n{df2['app_label'].value_counts().to_string()}\n")
    df2.to_csv("app_suggestion_training_data.csv", index=False)

    # Encode features
    ctx_to_idx = {s:i for i,s in enumerate(class_names)}
    prev2_to_idx = {s:i for i,s in enumerate(prev_universe)}

    ctx_indices = df2["context"].map(ctx_to_idx).values.astype(np.int32)
    X2_ctx = one_hot(ctx_indices, len(class_names))

    hr_norm = (df2["hour"].values / 23.0).reshape(-1,1).astype(np.float32)
    wd_norm = (df2["weekday"].values / 6.0).reshape(-1,1).astype(np.float32)
    wk = df2["is_weekend"].values.reshape(-1,1).astype(np.float32)

    prev2_indices = df2["prev_context"].map(lambda s: prev2_to_idx.get(s, prev2_to_idx["NONE"])).values.astype(np.int32)
    X2_prev = one_hot(prev2_indices, len(prev_universe))

    dw_norm = (df2["dwell_sec"].values / 3600.0).reshape(-1,1).astype(np.float32)
    fb = df2["is_first_boot"].values.reshape(-1,1).astype(np.float32)

    X2 = np.concatenate([X2_ctx, hr_norm, wd_norm, wk, X2_prev, dw_norm, fb], axis=1).astype(np.float32)

    le_app = LabelEncoder()
    y2 = le_app.fit_transform(df2["app_label"].values).astype(np.int32)
    app_classes_actual = le_app.classes_.tolist()
    assert app_classes_actual == APP_CLASSES, f"Mismatch: {app_classes_actual} vs {APP_CLASSES}"

    counts2 = Counter(y2.tolist())
    cw2 = {c: len(y2)/(len(APP_CLASSES)*n) for c,n in counts2.items()}

    X2_tr, X2_te, y2_tr, y2_te = train_test_split(X2, y2, test_size=0.2, random_state=42, stratify=y2)

    print(f"App model input dim: {X2.shape[1]}")

    tf.random.set_seed(42)
    m2 = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X2.shape[1],)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.15),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(len(APP_CLASSES), activation="softmax"),
    ])
    m2.compile(optimizer=tf.keras.optimizers.Adam(0.005),
               loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    m2.fit(X2_tr, y2_tr, epochs=60, batch_size=32, validation_split=0.2,
           class_weight=cw2, verbose=0)
    _, acc2 = m2.evaluate(X2_te, y2_te, verbose=0)
    print(f"Model 2 test accuracy: {acc2:.4f}")

    # ─── 29-step dual test ───
    run_29_step_test(m1, m2, meta)

    # ─── Export TFLite ───
    for model, name in [(m1, "context_classifier_v2.tflite"), (m2, "app_suggestion_v1.tflite")]:
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite = conv.convert()
        with open(name, "wb") as f:
            f.write(tflite)
        print(f"Saved: {name} ({len(tflite)} bytes)")

    # ─── Save metadata ───
    meta["app_model_input_dim"] = int(X2.shape[1])
    meta["app_model_feature_order"] = (
        [f"ctx_{c}" for c in class_names] +
        ["hour_norm", "weekday_norm", "is_weekend"] +
        [f"prev_{c}" for c in prev_universe] +
        ["dwell_norm", "is_first_boot"]
    )

    with open("context_model_metadata_v2.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("Saved: context_model_metadata_v2.json")

    print(f"\nModel 1 input dim: {X1.shape[1]} → {len(class_names)} context classes")
    print(f"Model 2 input dim: {X2.shape[1]} → {len(APP_CLASSES)} app classes")
    print("Done!")


if __name__ == "__main__":
    main()
