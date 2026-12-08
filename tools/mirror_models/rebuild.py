#!/usr/bin/env python3
"""Rebuild the byte-identical decide mirror using only Python's standard library."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def digest(path):
    sha = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
            size += len(block)
    return {'size': size, 'sha256': sha.hexdigest()}


def verify(path, expected):
    actual = digest(path)
    if actual != {key: expected[key] for key in ('size', 'sha256')}:
        raise ValueError(f'Integrity mismatch for {path}: {actual}; expected {expected}')


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        out.write(data)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def fetch(path, model_id, model, item, cache, source_cache, offline):
    if path.exists():
        verify(path, item)  # A hash mismatch is terminal, including in an existing staging tree.
        return
    candidates = [source_cache / model['source_repo'] / model['source_revision'] / item['source_path']]
    if item['runtime']:
        candidates.append(cache / model_id / model['source_revision'][:12] / path.name)
    source = next((p for p in candidates if p.is_file()), None)
    if source:
        verify(source, item)
    elif offline:
        raise FileNotFoundError(f'Offline source missing: {model_id}/{item["source_path"]}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            if source:
                with source.open('rb') as stream:
                    shutil.copyfileobj(stream, out, length=1024 * 1024)
            else:
                url = (f'https://huggingface.co/{model["source_repo"]}/resolve/'
                       f'{model["source_revision"]}/{item["source_path"]}')
                # Public pinned repositories only. No token is read or forwarded to redirected hosts.
                with urllib.request.urlopen(url, timeout=120) as stream:
                    shutil.copyfileobj(stream, out, length=1024 * 1024)
            out.flush()
            verify(tmp, item)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + '\n').encode()


def generated_files(lock):
    license_bytes = (HERE / lock['license_text']['file']).read_bytes()
    verify(HERE / lock['license_text']['file'], lock['license_text'])
    files = {'LICENSE': license_bytes}
    metadata = ('---\nlicense: apache-2.0\nlicense_link: https://www.apache.org/licenses/LICENSE-2.0\n'
                'tags:\n- text-classification\n- ggml\n- anofox-decide\n---\n')
    notice = ['Anofox Decide model mirror\n',
              'Original model authors retain credit. DataZoo packages unchanged upstream files.\n',
              'The pinned upstream repositories provide Apache-2.0 model cards but no LICENSE or NOTICE files.\n',
              'The included LICENSE is the unmodified Apache-2.0 text from SPDX license-list-data v3.27.0.\n',
              'Original model cards and their attribution are retained as UPSTREAM_README.md in each model folder.\n']
    table = []
    for model_id, model in lock['models'].items():
        repo, revision = model['source_repo'], model['source_revision']
        url = f'https://huggingface.co/{repo}/tree/{revision}'
        attribution = f'{model_id} by {model["authors"]}; source {repo} @ {revision}; Apache-2.0.'
        notice.append(attribution + '\n')
        model_notice = (attribution + '\nMirror: https://huggingface.co/' + lock['repository'] + '\n'
                        'Weights, tokenizers and configs are unchanged; paths are reorganized for anofox-decide.\n'
                        'See UPSTREAM_README.md for the original model card and attribution.\n'
                        'The supplied Apache-2.0 LICENSE text is from SPDX license-list-data v3.27.0.\n')
        files[f'{model_id}/NOTICE'] = model_notice.encode()
        files[f'{model_id}/LICENSE'] = license_bytes
        files[f'{model_id}/README.md'] = (metadata + f'# {model_id}\n\n'
            f'Original authors: **{model["authors"]}**. Source: [{repo}]({url}), '
            f'revision `{revision}`. Weight license: Apache-2.0. '
            'See [LICENSE](LICENSE), [NOTICE](NOTICE), and [the original model card](UPSTREAM_README.md).\n\n'
            f'Stored tensor dtype: **{model["storage_dtype"]}**. No weight conversion, quantization or '
            'repacking was performed. Weights, tokenizers and configuration files are byte-identical to '
            'the pinned upstream files; only their paths are reorganized. The manifest maps every file '
            'back to its source path and records its SHA-256 and size.\n\n'
            'The anofox-decide CPU engine computes in fp32. Any F16 tensors are widened losslessly at load, '
            'using the existing loader. No conversion job runs on first use; the weight-free graphs and '
            'tensor maps are already embedded in the extension.\n\n'
            f'**No quantized variant:** Phase 6 measured **{model["quantized_changed_decisions"]} changed '
            'ticket decisions** for this model with the evaluated q8/q6 packing. This fails the '
            'zero-change gate. Do not add a quantized alias without new passing gate evidence.\n').encode()
        table.append(f'| [{model_id}]({model_id}/README.md) | [{repo}]({url}) | '
                     f'{model["storage_dtype"]} | {model["quantized_changed_decisions"]} |')
    files['NOTICE'] = ''.join(notice).encode()
    files['README.md'] = (metadata + '# Anofox Decide models\n\n'
        'Byte-identical Apache-2.0 model artifacts for anofox-decide, packaged by DataZoo. '
        'The original authors retain credit and licenses. No weight conversion or quantization was performed.\n\n'
        '| Model | Pinned upstream | Stored tensors | Phase 6 changed decisions |\n'
        '| --- | --- | --- | --- |\n' + '\n'.join(table) + '\n\n'
        'Julia-1 stays fp32. The pinned Laya checkpoints contain F16 tensors (not BF16); '
        'the existing engine widens them losslessly to fp32 at load. All runtime file hashes and sizes '
        'match the pre-mirror catalog. The extension ships the weight-free graphs and tensor maps, '
        'so no conversion is needed on first use.\n\n'
        '**Quantization is excluded:** 19/400, 8/400 and 1/48 changed ticket decisions fail '
        'the zero-change gate. There are no q8_0/q6_K defaults or opt-in model aliases. '
        'Reconsider only with new passing gate evidence.\n\n'
        'Each folder contains the original weights, tokenizer/configs, upstream model card, LICENSE, '
        'NOTICE and a mirror model card. [manifest.json](manifest.json) records source revisions, '
        'paths, byte counts and SHA-256 for every payload file; it excludes itself to avoid a circular hash. '
        'Root LICENSE and NOTICE apply to the model artifacts.\n\n'
        'Rebuild with `python3 tools/mirror_models/rebuild.py --output /absolute/staging/anofox-decide-models` '
        'from the anofox-decide repository. The checked-in source lock pins every upstream file. '
        'The rebuild does not upload. Consumers must pin an uploaded commit, never `main`. '
        '`hf_revision` is null until upload; the extension uses an explicit TODO commit placeholder meanwhile '
        'and falls back to the pinned upstream when the mirror returns 404 or is unreachable.\n\n'
        'Existing caches retain `<model>/<upstream-revision-prefix>` and are reused. '
        'A SHA-256 mismatch is terminal and does not trigger fallback. '
        'Julia 1.5 and Julia 2 remain on their existing upstream sources.\n').encode()
    return files


def manifest_for(output, lock):
    models = {}
    for model_id, model in lock['models'].items():
        files = {}
        for path in sorted((output / model_id).rglob('*')):
            if path.is_file():
                name = path.relative_to(output / model_id).as_posix()
                files[name] = digest(path)
                if name in model['files']:
                    files[name]['source_path'] = model['files'][name]['source_path']
                    files[name]['runtime'] = model['files'][name]['runtime']
        models[model_id] = {key: model[key] for key in (
            'source_repo', 'source_revision', 'license', 'authors', 'storage_dtype', 'quantized_changed_decisions')}
        models[model_id].update(files=files, total_bytes=sum(f['size'] for f in files.values()))
    return {'format_version': 1, 'repository': lock['repository'], 'hf_revision': None,
            'files': {name: digest(output / name) for name in ('LICENSE', 'NOTICE', 'README.md')},
            'models': models}


def rebuild(args):
    lock = json.loads((HERE / 'sources.json').read_text())
    if set(lock['models']) != {'julia-1', 'laya-multilingual', 'laya-typed-decisions'}:
        raise ValueError('Only the three approved unquantized decide models may be staged')
    for model in lock['models'].values():
        revision = model['source_revision']
        if model['license'] != 'Apache-2.0' or len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
            raise ValueError('Each model must retain its Apache-2.0 license and pinned commit')
    output = args.output.resolve()
    if output == REPO or REPO in output.parents:
        raise ValueError('The upload staging directory must be outside the source repository')
    generated = generated_files(lock)
    expected = set(generated) | {'manifest.json'}
    for model_id, model in lock['models'].items():
        expected.update(f'{model_id}/{name}' for name in model['files'])
    actual = {p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()}
    if actual - expected:
        raise ValueError(f'Unexpected staging files (remove explicitly): {sorted(actual - expected)}')
    if args.verify_only and actual != expected:
        raise ValueError(f'Missing staging files: {sorted(expected - actual)}')
    for model_id, model in lock['models'].items():
        for name, item in model['files'].items():
            path = output / model_id / name
            if args.verify_only:
                verify(path, item)
            else:
                fetch(path, model_id, model, item, args.cache_dir, args.source_cache, args.offline)
    for name, data in generated.items():
        if args.verify_only:
            if (output / name).read_bytes() != data:
                raise ValueError(f'Generated file differs: {name}')
        else:
            write_atomic(output / name, data)
    manifest = json_bytes(manifest_for(output, lock))
    if args.verify_only:
        if (output / 'manifest.json').read_bytes() != manifest:
            raise ValueError('Manifest differs')
    else:
        write_atomic(output / 'manifest.json', manifest)
    print(f'Verified {len(expected)} files in {output}')
    for name in sorted(expected):
        info = digest(output / name)
        print(f'{info["size"]:>12}  {info["sha256"]}  {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, default=Path.home() / '.cache/anofox-decide')
    parser.add_argument('--source-cache', type=Path, default=Path.home() / '.cache/anofox-decide-mirror-sources')
    parser.add_argument('--offline', action='store_true', help='Require all pinned sources to be cached')
    parser.add_argument('--verify-only', action='store_true', help='Check all bytes and metadata without writing')
    rebuild(parser.parse_args())


if __name__ == '__main__':
    main()
