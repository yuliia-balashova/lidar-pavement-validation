"""Load explicit outer/inner indices; never silently regenerate frozen splits."""
import json
from common import HERE
def load():return json.loads((HERE/'splits.json').read_text())
