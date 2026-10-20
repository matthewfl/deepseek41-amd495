"""CPU-only proof using the current serving loan/pin headers; no engine mutation."""
from pathlib import Path
import subprocess,tempfile
root=Path(__file__).resolve().parents[1]
serving=Path('/home/llm-server/ds41-lucebox-serving/server')
base=Path('/home/llm-server/ds41-lucebox-decode/adaptive/build-async/deps/llama.cpp/ggml/src')
with tempfile.TemporaryDirectory(prefix='ds41-quality-phase-') as tmp:
 output=Path(tmp)/'check'
 args=['/usr/bin/c++','-O2','-g','-std=c++17','-pthread','-I'+str(serving/'src'),'-I'+str(serving/'deps/llama.cpp/ggml/include'),'-I'+str(serving/'deps/llama.cpp/ggml/src'),str(root/'experiments/check_quality_phase_ledger.cpp'),'-L'+str(base),'-L'+str(base/'ggml-cpu'),'-Wl,-rpath,'+str(base),'-Wl,-rpath,'+str(base/'ggml-cpu'),'-lggml-cpu','-lggml-base','-o',str(output)]
 subprocess.run(args,check=True);subprocess.run([str(output)],check=True)
