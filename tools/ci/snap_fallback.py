"""Select the fallback branch for Scheduler and LLiMa branch snapshots."""
import json
from pathlib import Path
import sys


def fallback_branch(manifest):
    if manifest.get('elxr_version'):
        return f"{manifest['platform-version']}-prep"
    return 'develop'


if __name__ == '__main__':
    print(fallback_branch(json.loads(Path(sys.argv[1]).read_text())))
