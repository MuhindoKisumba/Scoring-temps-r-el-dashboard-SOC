############################################################
# AI SOC ENGINE (REAL-TIME + BEHAVIOR + DASHBOARD)
############################################################

import pandas as pd
import numpy as np
import time
from datetime import datetime

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import plotly.express as px

############################################################
# CONFIG
############################################################

class SOCConfig:

    RISK_THRESHOLD = 0.7
    CLUSTERS = 3

############################################################
# BEHAVIORAL AI
############################################################

class BehaviorAI:

    def __init__(self, df):
        self.df = df.copy()

    def train(self):

        features = self.df[[
            "amount",
            "login_attempts",
            "time_diff"
        ]].fillna(0)

        scaler = StandardScaler()
        X = scaler.fit_transform(features)

        model = KMeans(n_clusters=SOCConfig.CLUSTERS, random_state=42)
        self.df["cluster"] = model.fit_predict(X)

        return self.df

############################################################
# GLOBAL RISK SCORING
############################################################

class RiskEngine:

    def __init__(self, df):
        self.df = df.copy()

    def compute(self):

        self.df["risk_score"] = (
            self.df.get("fraud_score", 0) * 0.3 +
            self.df.get("geo_risk_score", 0) * 0.2 +
            self.df.get("vpn_risk_score", 0) * 0.2 +
            (self.df["cluster"] / SOCConfig.CLUSTERS) * 0.3
        )

        self.df["alert"] = (self.df["risk_score"] > SOCConfig.RISK_THRESHOLD).astype(int)

        return self.df

############################################################
# REAL-TIME ENGINE
############################################################

class RealTimeEngine:

    def __init__(self, df):
        self.df = df

    def stream(self):

        print("[INFO] Real-time analysis started")

        for i, row in self.df.iterrows():

            print(f"[EVENT] User={row['user_id']} Risk={row['risk_score']:.2f}")

            if row["alert"] == 1:
                print(f"🚨 ALERT: High risk detected for user {row['user_id']}")

            time.sleep(0.2)

############################################################
# DASHBOARD SOC
############################################################

class SOCDashboard:

    def __init__(self, df):
        self.df = df

    def generate(self):

        fig = px.scatter(
            self.df,
            x="amount",
            y="risk_score",
            color="alert",
            hover_data=["user_id"]
        )

        fig.show()

############################################################
# MAIN
############################################################

if __name__ == "__main__":

    ########################################################
    # SIMULATION DATA
    ########################################################

    data = {
        "user_id": np.random.randint(1, 50, 200),
        "amount": np.random.normal(500, 200, 200),
        "login_attempts": np.random.randint(1, 10, 200),
        "time_diff": np.random.randint(1, 1000, 200),
        "fraud_score": np.random.rand(200),
        "geo_risk_score": np.random.rand(200),
        "vpn_risk_score": np.random.rand(200)
    }

    df = pd.DataFrame(data)

    ########################################################
    # AI BEHAVIOR
    ########################################################

    ai = BehaviorAI(df)
    df = ai.train()

    ########################################################
    # RISK SCORING
    ########################################################

    risk = RiskEngine(df)
    df = risk.compute()

    ########################################################
    # REAL-TIME STREAM
    ########################################################

    realtime = RealTimeEngine(df)
    realtime.stream()

    ########################################################
    # DASHBOARD
    ########################################################

    dashboard = SOCDashboard(df)
    dashboard.generate()
