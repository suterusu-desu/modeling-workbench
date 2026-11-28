"""Isolate native character edits in private candidate directories."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .blender import executable


def fingerprint(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run_native(scene, expression, arguments=(), *, timeout=300, threads=2, progress_dir=None, stall_timeout=180):
    """Start a fresh background Blender with private preferences and CPU threads."""
    with tempfile.TemporaryDirectory(prefix='workbench-trial-') as directory:
        env = os.environ.copy()
        for key in ('PYTHONPATH', 'PYTHONHOME', 'TRIPO_API_KEY', 'FAL_KEY'):
            env.pop(key, None)
        env["MODELING_HOST_PYTHON"] = sys.executable
        for key in ('RESOURCES', 'CONFIG', 'SCRIPTS', 'EXTENSIONS', 'DATAFILES'):
            folder = Path(directory) / key.lower()
            folder.mkdir()
            env['BLENDER_USER_' + key] = str(folder)
        prefix = f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); "
        scene_args = [] if scene is None else [str(Path(scene).resolve(strict=True))]
        cmd = [executable(), '--factory-startup', '-b', *scene_args,
               '--disable-autoexec', '-t', str(threads), '--python-exit-code', '7',
               '--python-expr', prefix + expression, '--', *map(str, arguments)]
        options=dict(cwd=directory,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                     encoding="utf8",errors="replace")
        if progress_dir is None:
            proc=subprocess.run(cmd,**options,timeout=timeout)
            output,error=proc.stdout,proc.stderr
        else:
            import time
            with subprocess.Popen(cmd,**options) as proc:
                started=changed=time.monotonic()
                stamp=None
                try:
                    while True:
                        try:
                            output,error=proc.communicate(timeout=15)
                            break
                        except subprocess.TimeoutExpired:
                            latest=max((p.stat().st_mtime_ns for p in Path(progress_dir).rglob("*.png")),default=0)
                            now=time.monotonic()
                            if latest!=stamp:
                                stamp=latest
                                changed=now
                            if now-changed>stall_timeout or now-started>timeout:
                                raise TimeoutError("Native render exceeded its frame-progress deadline")
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.communicate()
        if proc.returncode:
            raise RuntimeError((output+error)[-3500:])
        return output


def begin(source, destination):
    """Fork one native scene with Blender's relative asset paths remapped."""
    source = Path(source).resolve(strict=True)
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    digest = fingerprint(source)
    candidate = destination / 'candidate.blend'
    run_native(source, "import bpy; bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1], relative_remap=True)", [candidate])
    if fingerprint(source) != digest:
        raise RuntimeError("Source changed during candidate creation")
    (destination / 'source.json').write_text(json.dumps({'path': str(source), 'sha256': digest,
            'candidate_sha256': fingerprint(candidate)}, indent=2), encoding='utf8')
    return candidate
