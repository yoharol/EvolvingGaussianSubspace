"""Download a native capture take without changing the preprocessed solver demo."""
import argparse
import json
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--take',required=True,help='Public ID such as BrownSandwich/take1')
    parser.add_argument('--dest',type=Path,default=Path('data/pokertrace'))
    args=parser.parse_args()
    lock=json.loads((Path(__file__).resolve().parents[1]/'pokertrace_release.json').read_text())
    try:
        from pokertrace import download_take
    except ImportError:
        parser.error("Initialize external/PokeRTrace and install 'external/PokeRTrace[hub]' first")
    take=download_take(lock['dataset_repository'],lock['dataset_revision'],args.take,args.dest)
    print(take.path)

if __name__=='__main__':main()
