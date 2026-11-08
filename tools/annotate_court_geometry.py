"""Launch the isolated v2 desktop annotator from any working directory."""
from pathlib import Path
import argparse
import sys
import tkinter as tk
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from courtvision.court_registration_v2.core import DATA,path
from courtvision.court_registration_v2.gui import GeometryApp

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',default=str(DATA/'manifests/phase1_worklist.json'))
    args=parser.parse_args()
    if not path(args.manifest).exists():parser.error('Run tools/court_registration_v2/prepare_phase1.py first.')
    root=tk.Tk();GeometryApp(root,path(args.manifest));root.mainloop()

if __name__=='__main__':main()
