"""Atomic portable checkpoints with a process-level, nonblocking run lease."""

import json
import os
import re
import time
import uuid
from pathlib import Path

from src.llm.provider import ModelError
from src.storage.artifacts import fingerprint


class RunCheckpoint:
    def __init__(self, directory, run_id=None, *, resume=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id if run_id is not None else uuid.uuid4().hex
        if not isinstance(self.run_id,str) or not re.fullmatch(r'[a-f0-9]{32}', self.run_id):
            raise ModelError('invalid_checkpoint', 'Invalid checkpoint identifier')
        self.path = self.directory / (self.run_id + '.json')
        if resume and not self.path.is_file():
            raise ModelError('checkpoint_missing', 'Checkpoint not found')
        self.handle = (self.directory / (self.run_id + '.lock')).open('a+b')
        try:
            self.handle.seek(0, os.SEEK_END)
            if self.handle.tell() == 0:
                self.handle.write(b'0')
                self.handle.flush()
            self.handle.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            self.handle = None
            raise ModelError('checkpoint_busy', 'This run is still active') from None
        try:
            self.state = json.loads(self.path.read_text(encoding='utf-8')) if resume else None
            if resume and not isinstance(self.state, dict):
                raise ValueError('Invalid checkpoint')
        except Exception:
            self.release()
            raise ModelError('checkpoint_corrupt', 'Checkpoint cannot be read') from None

    def write(self, state):
        temporary = self.path.with_suffix('.tmp')
        # Windows _commit/fsync requires a descriptor opened for writing.
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(state, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(5):
            try:
                os.replace(temporary, self.path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                # A Windows reader may briefly hold the destination without
                # FILE_SHARE_DELETE while the workspace polls run progress.
                time.sleep(.01*(attempt+1))
        self.state = state

    def release(self):
        if self.handle is None:
            return
        try:
            self.handle.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        finally:
            self.handle.close()
            self.handle = None


def list_checkpoints(directory, conversation_id):
    output = []
    for path in Path(directory).glob('*.json'):
        try:
            state = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(state,dict):
                continue
            if state.get('version') != 'multi-research-v2':
                continue  # Legacy diagnostic snapshots lack an execution identity.
            if state.get('identity', {}).get('conversation_id') != conversation_id:
                continue
            if state.get('committed'):
                continue
            output.append({'run_id': state['run_id'], 'status': state['status'],
                'turn_id': state.get('identity',{}).get('turn_id'),
                'question': state.get('input', {}).get('question', ''),
                'completed_tasks': len([t for t in state.get('tasks', []) if t.get('sources')]),
                'model_calls': len(state.get('calls', [])),
                'unknown_calls': sum(c.get('status') in ('unknown','running') for c in state.get('calls', [])),
                'updated': path.stat().st_mtime})
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return sorted(output, key=lambda item:item['updated'], reverse=True)


def implementation_fingerprint():
    root = Path(__file__).resolve().parents[2]
    paths = sorted((root / 'src').rglob('*.py')) + sorted(root.glob('requirements*.txt'))
    import hashlib
    from importlib.metadata import PackageNotFoundError, version
    dependencies = {}
    for name in ('openai','httpx','httpx2','sqlalchemy','numpy','faiss-cpu','sentence-transformers','tokenizers'):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    return fingerprint({'files':{str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                        'dependencies':dependencies})
