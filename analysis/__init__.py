"""анализаторы писем, доступные из библиотеки и командной строки."""

import sys
from pathlib import Path

# прежние скрипты используют общие модули из analysis по их коротким именам
directory = str(Path(__file__).resolve().parent)
if directory not in sys.path:
    sys.path.insert(0, directory)
