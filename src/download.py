import os
import pandas as pd
from datasets import load_dataset

def main():
    os.makedirs("data", exist_ok=True)
    if os.path.exists("data/sample.csv"):
        return
    print("Downloading dataset...")
    ds = load_dataset("criteo/criteo-uplift", split="train")
    ds = ds.shuffle(seed=42).select(range(1000000))
    df = ds.to_pandas()
    df.to_csv("data/sample.csv", index=False)
    print("Done downloading.")

if __name__ == "__main__":
    main()
