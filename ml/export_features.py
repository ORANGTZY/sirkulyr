"""Export ml_features_cdu from PostgreSQL to data/raw/ml_features_cdu.csv (tracked by DVC)."""
from config import ROOT, load_features

if __name__ == "__main__":
    out = ROOT / "data" / "raw" / "ml_features_cdu.csv"
    df = load_features("db")
    df.to_csv(out, index=False)
    print(f"wrote {len(df):,} rows -> {out}")
