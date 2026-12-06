"""Seekable OSS Range I/O with bounded worker-local RAM; never writes to disk."""
import io
import json
import os
import logging
import random
import time
from collections import OrderedDict
from pathlib import Path
from urllib.parse import urlsplit


def is_remote(path):
    return str(path).startswith(('s3://', 'oss://'))


class OssReader:
    block_size = 256 * 1024

    def __init__(self, range_cache_mb=16):
        self.max_blocks = max(0, int(float(range_cache_mb) * 1024**2 // self.block_size))
        self._reset()

    def _reset(self):
        self._pid = os.getpid()
        self._client = None
        self._blocks = OrderedDict()
        self._heads = {}
        self.bytes_read = {}

    def __getstate__(self):
        return {'max_blocks': self.max_blocks}

    def __setstate__(self, state):
        self.max_blocks = state['max_blocks']
        self._reset()

    @property
    def client(self):
        if self._pid != os.getpid():
            self._reset()
        if self._client is None:
            import boto3
            from botocore.config import Config
            self._client = boto3.client('s3', endpoint_url=os.environ.get('AWS_ENDPOINT_URL_S3'),
                config=Config(signature_version='s3', s3={'addressing_style': 'virtual'},
                              connect_timeout=15, read_timeout=120,
                              retries={'max_attempts': 5}))
        return self._client

    def open(self, uri):
        return RangeFile(self, str(uri)) if is_remote(uri) else open(uri, 'rb')

    def text(self, uri):
        with self.open(uri) as stream:
            return stream.read().decode('utf-8')

    def json(self, uri):
        return json.loads(self.text(uri))

    def block(self, stream, number):
        key = (stream.uri, stream.etag, number)
        client = self.client
        if key in self._blocks:
            self._blocks.move_to_end(key)
            return self._blocks[key]
        start = number * self.block_size
        end = min(start + self.block_size, stream.size) - 1
        from botocore.exceptions import (
            ReadTimeoutError, ResponseStreamingError, IncompleteReadError,
            ConnectionClosedError, EndpointConnectionError, ConnectTimeoutError,
        )
        transient = (ReadTimeoutError, ResponseStreamingError, IncompleteReadError,
                     ConnectionClosedError, EndpointConnectionError, ConnectTimeoutError,
                     TimeoutError, ConnectionError)
        # Botocore retries request establishment, but not StreamingBody.read().
        # Retry the SAME block/version, without advancing the caller or caching partial bytes.
        for attempt in range(5):
            body = None
            try:
                response = client.get_object(**stream.location, Range=f'bytes={start}-{end}', IfMatch=stream.etag)
                body = response['Body']
                if (response.get('ResponseMetadata', {}).get('HTTPStatusCode') != 206
                        or response.get('ContentRange') != f'bytes {start}-{end}/{stream.size}'):
                    raise IOError('OSS did not honor Range; refusing whole-object fallback')
                data = body.read(end - start + 1)
                if len(data) != end - start + 1:
                    raise IncompleteReadError(actual_bytes=len(data), expected_bytes=end - start + 1)
                break
            except transient as exc:
                if attempt == 4:
                    raise IOError(f'OSS Range failed after 5 attempts: {stream.uri} bytes={start}-{end}') from exc
                logging.getLogger(__name__).warning(
                    'Retrying OSS Range %s bytes=%d-%d attempt=%d/5 error=%s',
                    stream.uri, start, end, attempt + 1, type(exc).__name__)
            finally:
                if body is not None:
                    body.close()
            time.sleep(min(2 ** attempt, 8) + random.random())
        self.bytes_read[stream.uri] = self.bytes_read.get(stream.uri, 0) + len(data)
        if self.max_blocks:
            self._blocks[key] = data
            while len(self._blocks) > self.max_blocks:
                self._blocks.popitem(last=False)
        return data

    def video(self, uri, indices, size):
        if not is_remote(uri):
            from dexwam.datasets.video import _read_video
            return _read_video(str(uri), indices, size)
        import av
        import torch
        from dexwam.datasets.common import resize_rgb
        indices = [int(i) for i in indices]
        if not indices or min(indices) < 0:
            raise IndexError(indices)
        wanted = set(indices)
        frames = {}
        with self.open(uri) as source, av.open(source, mode='r') as container:
            stream = container.streams.video[0]
            rate = stream.average_rate
            if rate != 30:
                raise ValueError(f'Expected 30fps video: {uri}')
            origin = stream.start_time or 0
            timestamp = origin + int(min(indices) / rate / stream.time_base)
            container.seek(timestamp, stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                if frame.pts is None:
                    raise ValueError('Video frame has no timestamp')
                index = round((frame.pts - origin) * stream.time_base * rate)
                if index in wanted:
                    frames[index] = resize_rgb(frame.to_ndarray(format='rgb24'), size)
                if index >= max(indices):
                    break
        if wanted - frames.keys():
            raise IndexError(f'Missing video frames: {sorted(wanted - frames.keys())}')
        return torch.stack([frames[i] for i in indices], dim=1)


class RangeFile(io.RawIOBase):
    def __init__(self, reader, uri):
        super().__init__()
        self.reader, self.uri, self.position = reader, uri, 0
        parsed = urlsplit(uri)
        if not parsed.netloc or not parsed.path.strip('/') or parsed.query or parsed.fragment:
            raise ValueError(f'Invalid object URI: {uri}')
        self.location = dict(Bucket=parsed.netloc, Key=parsed.path.lstrip('/'))
        client = reader.client
        if uri not in reader._heads:
            reader._heads[uri] = client.head_object(**self.location)
        head = reader._heads[uri]
        self.size, self.etag = head['ContentLength'], head['ETag']

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self._checkClosed()
        if whence not in (0, 1, 2):
            raise ValueError('Invalid whence')
        position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if position < 0:
            raise ValueError('Negative seek')
        self.position = position
        return position

    def read(self, size=-1):
        self._checkClosed()
        end = self.size if size is None or size < 0 else min(self.size, self.position + size)
        chunks = []
        while self.position < end:
            number, offset = divmod(self.position, self.reader.block_size)
            block = self.reader.block(self, number)
            count = min(len(block) - offset, end - self.position)
            chunks.append(block[offset:offset + count])
            self.position += count
        return b''.join(chunks)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def remote_records(dataset, root, task_names, processed=False):
    """Index only the uploaded, prevalidated all-train manifests at startup."""
    from dexwam.datasets.actions import CAMERAS, SPAN
    if not task_names:
        raise ValueError('OSS datasets require explicit task_names')
    task_roots = [Path(str(task)) for task in sorted(set(task_names))]
    records = []
    if processed:
        for attr in ('include_episode_ranges',):
            setattr(dataset, attr, {p.name: getattr(dataset, attr)[p.name]
                                   for p in task_roots if p.name in getattr(dataset, attr)})
    else:
        dataset.task_names = {}
    for task in task_roots:
        if task.name != str(task) or task.name in ('.', '..'):
            raise ValueError('task_names must be simple directory names')
        prefix = root.rstrip('/') + '/' + task.name
        manifest = dataset.oss_reader.json(prefix + '/_training_metadata/dataset.json')
        stats = dataset.oss_reader.json(prefix + '/_training_metadata/action_norm.json')
        if manifest['task'] != task.name or manifest['split'] != 'all' or manifest['val_ratio'] != 0:
            raise ValueError('OSS manifest must describe all eligible training episodes')
        if processed:
            if stats.get('source_schema') != 'dexwam_eef_v1':
                raise ValueError('Unexpected processed manifest schema')
            for attr in ('include_episode_ranges',):
                expected = {task.name: getattr(dataset, attr)[task.name]} if task.name in getattr(dataset, attr) else {}
                if stats.get(attr, {}) != expected:
                    raise ValueError(f'OSS manifest does not match {attr}: {task.name}')
        else:
            raise ValueError("Only preconverted EEF datasets are supported")
        episodes = manifest['episodes']
        indices = [int(e['episode_index']) for e in episodes]
        if len(set(indices)) != len(indices) or indices != manifest['train_episodes']:
            raise ValueError('Inconsistent OSS episode manifest')
        if sum(int(e['frames']) - SPAN for e in episodes) != manifest['train_windows']:
            raise ValueError('Inconsistent OSS window manifest')
        if stats.get('episode_indices_by_task', {}).get(task.name) != indices:
            raise ValueError('OSS normalization and manifest episode lists differ')
        for episode in episodes:
            index, length = int(episode['episode_index']), int(episode['frames'])
            if length <= SPAN:
                raise ValueError('Short episode in OSS manifest')
            if processed:
                episode_root = Path(f'episode_{index}')
                data = prefix + '/' + str(episode_root) + '/data.hdf5'
                videos = {c: prefix + '/' + str(episode_root) + '/videos/' + c + '.mp4' for c in CAMERAS}
            else:
                args = dict(episode_index=index, episode_chunk=index // int(info.get('chunks_size', 1000)))
                data = prefix + '/' + info['data_path'].format(**args)
                videos = {c: prefix + '/' + info['video_path'].format(**args, video_key='observation.images.' + c) for c in CAMERAS}
            record = dict(task_root=task, episode_index=index, length=length, data_path=data, video_paths=videos)
            if processed:
                record['episode_root'] = episode_root
            if length > getattr(dataset, "span", SPAN):
                records.append(record)
    return task_roots, records
