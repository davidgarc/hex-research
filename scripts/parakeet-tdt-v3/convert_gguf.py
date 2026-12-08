import sys, importlib.util
from pathlib import Path

script, nemo_path, out_f32, slug, repo_id, rev = sys.argv[1:7]
spec = importlib.util.spec_from_file_location("convert_parakeet", Path(script))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.VARIANT_PROFILES[slug]["prefer_direct_load"] = True
mod.convert(nemo_path, Path(out_f32), repo_id=repo_id, revision=rev)
