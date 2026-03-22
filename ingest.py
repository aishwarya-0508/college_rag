import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.ingest import ingest
from utils.config import DATA_DIR
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=DATA_DIR)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    ingest(data_dir=args.data_dir, reset=args.reset)
