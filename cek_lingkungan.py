import hashlib, importlib, json, platform, sys
import psutil

PUSTAKA = ["numpy", "pandas", "pyarrow", "scikit_learn", "sklearn", "joblib", "dask", "distributed"]
versi = {}
for n in PUSTAKA:
    if n == "scikit_learn":
        continue
    try:
        versi[n] = importlib.import_module(n).__version__
    except ImportError:
        versi[n] = None

gil = getattr(sys, "_is_gil_enabled", lambda: True)()
info = {
    "python": platform.python_version(),
    "gil_aktif": gil,
    "pustaka": versi,
}
print(json.dumps({
    **info,
    "host": platform.node(),
    "os": platform.platform(),
    "cpu": platform.processor() or platform.machine(),
    "core_fisik": psutil.cpu_count(logical=False),
    "core_logis": psutil.cpu_count(logical=True),
    "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
}, indent=2))
print("SIDIK_JARI", hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16])
