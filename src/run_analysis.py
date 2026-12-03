"""End-to-end baseline analysis for UCI Default of Credit Card Clients.

Run:
  python src/run_analysis.py --data data/default_of_credit_card_clients.xls

The original UCI workbook has its column names on the second row (header=1).
This script is a clean, documented baseline implementation. Exact metrics may
differ from the historical exploratory run due to model configuration and
package-version differences; see RESEARCH_RESULTS.md for the reported baseline.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, brier_score_loss,
    roc_curve, precision_recall_curve, average_precision_score)
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier
import shap

RANDOM_STATE = 42
TARGET = "default payment next month"
DEMOGRAPHICS = ["SEX", "AGE", "EDUCATION"]
PAYMENT_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
NUMERIC_FEATURES = (["LIMIT_BAL"] + [f"BILL_AMT{i}" for i in range(1, 7)]
                    + [f"PAY_AMT{i}" for i in range(1, 7)])
FEATURES = NUMERIC_FEATURES + PAYMENT_STATUS

def load_data(path):
    df = pd.read_excel(path, header=1)
    df.columns = [str(c).strip() for c in df.columns]
    required = FEATURES + DEMOGRAPHICS + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    return df.dropna(subset=[TARGET]).assign(**{TARGET: lambda x: x[TARGET].astype(int)})

def make_models():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("numeric", numeric, NUMERIC_FEATURES),
                              ("payment_status", categorical, PAYMENT_STATUS)])
    lr = Pipeline([("prep", prep),
                   ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))])
    xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, objective="binary:logistic",
        eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1)
    return lr, xgb

def ece_score(y, p, n_bins=10):
    # Expected Calibration Error using equal-frequency (quantile) bins.
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    ece = 0.0
    for i in range(len(edges)-1):
        mask = (p >= edges[i]) & ((p <= edges[i+1]) if i == len(edges)-2 else (p < edges[i+1]))
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)

def subgroup_metrics(meta, y, pred, prob, col):
    tmp = meta[[col]].copy()
    tmp["y"] = np.asarray(y); tmp["pred"] = np.asarray(pred); tmp["prob"] = np.asarray(prob)
    rows = []
    for group, g in tmp.groupby(col, dropna=False, observed=False):
        tn, fp, fn, tp = confusion_matrix(g.y, g.pred, labels=[0, 1]).ravel()
        rows.append({"Group": str(group), "n": len(g), "default_rate": g.y.mean(),
            "selection_rate_predicted_highrisk": g.pred.mean(),
            "FPR": fp/(fp+tn) if fp+tn else np.nan,
            "FNR": fn/(fn+tp) if fn+tp else np.nan,
            "TPR": tp/(tp+fn) if tp+fn else np.nan,
            "AUC": roc_auc_score(g.y, g.prob) if g.y.nunique() == 2 else np.nan})
    return pd.DataFrame(rows)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    figdir, tabdir = root/"results"/"figures", root/"results"/"tables"
    figdir.mkdir(parents=True, exist_ok=True); tabdir.mkdir(parents=True, exist_ok=True)

    df = load_data(args.data)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.30, random_state=RANDOM_STATE, stratify=y)
    lr, xgb = make_models()
    lr.fit(X_train, y_train); xgb.fit(X_train, y_train)

    models = {"Logistic Regression": lr, "XGBoost": xgb}
    probs, preds, rows = {}, {}, []
    for name, model in models.items():
        p = model.predict_proba(X_test)[:, 1]
        pred = (p >= args.threshold).astype(int)
        probs[name], preds[name] = p, pred
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0,1]).ravel()
        rows.append({"Model": name, "AUC": roc_auc_score(y_test,p),
            "Accuracy": accuracy_score(y_test,pred),
            "Precision": precision_score(y_test,pred,zero_division=0),
            "Recall": recall_score(y_test,pred,zero_division=0),
            "F1": f1_score(y_test,pred,zero_division=0),
            "FPR": fp/(fp+tn), "FNR": fn/(fn+tp),
            "Brier": brier_score_loss(y_test,p),
            "ECE_10_quantile_bins": ece_score(np.asarray(y_test),p),
            "Threshold": args.threshold})
    pd.DataFrame(rows).to_csv(tabdir/"model_metrics_reproduced.csv", index=False)

    # ROC and precision-recall curves
    plt.figure(figsize=(7,6))
    for name,p in probs.items():
        fpr,tpr,_ = roc_curve(y_test,p)
        plt.plot(fpr,tpr,label=f"{name} (AUC={roc_auc_score(y_test,p):.3f})")
    plt.plot([0,1],[0,1],"--",label="Chance"); plt.xlabel("False positive rate")
    plt.ylabel("True positive rate"); plt.title("ROC curves"); plt.legend()
    plt.tight_layout(); plt.savefig(figdir/"roc_curves_reproduced.png",dpi=220); plt.close()

    plt.figure(figsize=(7,6))
    for name,p in probs.items():
        pr,rc,_ = precision_recall_curve(y_test,p)
        plt.plot(rc,pr,label=f"{name} (AP={average_precision_score(y_test,p):.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-recall curves")
    plt.legend(); plt.tight_layout(); plt.savefig(figdir/"precision_recall_curves_reproduced.png",dpi=220); plt.close()

    plt.figure(figsize=(7,6))
    for name,p in probs.items():
        observed, predicted = calibration_curve(y_test,p,n_bins=10,strategy="quantile")
        plt.plot(predicted,observed,marker="o",label=name)
    plt.plot([0,1],[0,1],"--",label="Perfect calibration")
    plt.xlabel("Mean predicted probability"); plt.ylabel("Observed default rate")
    plt.title("Calibration curves"); plt.legend()
    plt.tight_layout(); plt.savefig(figdir/"calibration_curves_reproduced.png",dpi=220); plt.close()

    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,(name,pred) in zip(axes,preds.items()):
        cm=confusion_matrix(y_test,pred,labels=[0,1]); ax.imshow(cm)
        ax.set_title(name); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_xticks([0,1]); ax.set_yticks([0,1])
        for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha="center",va="center")
    plt.tight_layout(); plt.savefig(figdir/"confusion_matrices_reproduced.png",dpi=220); plt.close()

    meta = df.loc[idx_test, DEMOGRAPHICS].copy()
    meta["AGE_GROUP"] = pd.cut(meta["AGE"],[20,29,39,49,120],
        labels=["21-29","30-39","40-49","50+"],include_lowest=True)
    for name in models:
        tag = "xgboost" if name == "XGBoost" else "logistic"
        for col in ["SEX","AGE_GROUP","EDUCATION"]:
            outname = {"SEX":"sex","AGE_GROUP":"age_group","EDUCATION":"education_group"}[col]
            subgroup_metrics(meta,y_test,preds[name],probs[name],col).to_csv(
                tabdir/f"{outname}_{tag}_reproduced.csv",index=False)

    # TreeSHAP for a deterministic sample of up to 1,000 held-out rows.
    sample = X_test.sample(min(1000,len(X_test)),random_state=RANDOM_STATE)
    explainer = shap.TreeExplainer(xgb)
    values = explainer.shap_values(sample)
    if isinstance(values,list): values = values[-1]
    importance = pd.DataFrame({"Feature":FEATURES,
        "Mean absolute SHAP":np.abs(values).mean(axis=0)}).sort_values(
        "Mean absolute SHAP",ascending=False)
    importance.to_csv(tabdir/"shap_importance_reproduced.csv",index=False)
    top=importance.head(15).sort_values("Mean absolute SHAP")
    plt.figure(figsize=(9,7)); plt.barh(top.Feature,top["Mean absolute SHAP"])
    plt.xlabel("Mean absolute SHAP value"); plt.title("XGBoost SHAP feature importance")
    plt.tight_layout(); plt.savefig(figdir/"shap_feature_importance_reproduced.png",dpi=220); plt.close()

    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Outputs saved to {root/'results'}")

if __name__ == "__main__":
    main()
