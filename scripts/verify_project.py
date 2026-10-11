from pathlib import Path
import py_compile, sys
root=Path(__file__).resolve().parents[1]
py_files=list(root.rglob("*.py"))
errors=[]
for p in py_files:
    try: py_compile.compile(str(p),doraise=True)
    except Exception as e: errors.append(f"{p}: {e}")
print(f"Python files checked: {len(py_files)}")
if errors:
    print("\n".join(errors)); sys.exit(1)
print("Python syntax verification: PASS")
print("Run `python -m pytest -q` after installing requirements for functional tests.")
