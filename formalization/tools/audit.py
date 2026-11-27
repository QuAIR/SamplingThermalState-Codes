#!/usr/bin/env python3
# Copyright (c) 2026 QuAIR team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Audit all compiled project declarations against the literature allowlist.

Run from the formalization directory with the pinned Lean dependencies. The
audit builds every production module, including modules omitted from STS.lean,
then asks Lean to read complete private proof terms. Reports are written under
.tmp by default, or to --output. The default roots cover the seventeen
numbered paper results. Use --roots for an explicitly selected set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
import uuid

BUILTINS = frozenset({'propext', 'Classical.choice', 'Quot.sound'})
FINAL_ROOTS = ('STS.Theorem1', 'STS.Theorem2')
PAPER_ROOTS = (
    *FINAL_ROOTS, 'STS.LemmaS1', 'STS.LemmaS2', 'STS.LemmaS3', 'STS.LemmaS4',
    'STS.LemmaS5', 'STS.TheoremS6', 'STS.TheoremS7', 'STS.LemmaS8', 'STS.LemmaS9',
    'STS.LemmaS10', 'STS.LemmaS11', 'STS.LemmaS12', 'STS.LemmaS13', 'STS.LemmaS14',
    'STS.LemmaS15',
)
EXCLUDED = frozenset({'.lake', '.tmp', '.git'})


def production_sources(root: Path) -> dict[str, Path]:
    sources = {}
    for directory, children, files in os.walk(root):
        excluded = EXCLUDED | ({'tools', 'tests'} if Path(directory) == root else set())
        children[:] = sorted(name for name in children if name not in excluded)
        for name in children:
            if (Path(directory) / name).is_symlink():
                raise ValueError(f'production source directory must not be a symlink: {directory}/{name}')
        for name in sorted(files):
            if name.endswith('.lean'):
                path = Path(directory) / name
                relative = path.relative_to(root)
                if path.is_symlink():
                    raise ValueError(f'production source must be a regular file: {relative}')
                module = '.'.join(relative.with_suffix('').parts)
                if module in sources:
                    raise ValueError(f'duplicate module: {module}')
                sources[module] = path
    if not sources:
        raise ValueError('no production Lean modules found')
    return sources


def check_graph(graph: dict, references: list, modules: dict[str, str],
                roots: list[str]) -> dict:
    """Apply trust policy to Lean's actual declaration graph, not source regexes."""
    errors = []
    nodes = {}
    for node in graph['nodes']:
        name = node['name']
        if name in nodes:
            errors.append(f'duplicate graph declaration: {name}')
        nodes[name] = node
    if set(graph['modules']) != set(modules):
        errors.append('compiled module coverage differs from all production sources')
    if graph['missing_constants']:
        errors.append('unresolved compiled constants: ' + ', '.join(graph['missing_constants']))
    actual_project = {name for name, node in nodes.items() if node['module'] in modules}
    if set(graph['project_declarations']) != actual_project:
        errors.append('compiled project declaration inventory is inconsistent')
    registered = {}
    if not isinstance(references, list):
        raise ValueError('REFERENCE.json must contain an array')
    for row in references:
        if not isinstance(row, dict) or set(row) != {'lean', 'file', 'kind', 'reference'}:
            errors.append('reference entry has unexpected or missing fields')
            continue
        name, file, kind = row['lean'], row['file'], row['kind']
        if not all(isinstance(value, str) and value for value in (name, file, kind)):
            errors.append('reference lean, file, and kind must be nonempty strings')
            continue
        if name in registered:
            errors.append(f'duplicate reference: {name}')
            continue
        registered[name] = row
        reference = row['reference']
        if (not isinstance(reference, dict) or set(reference) != {'citation', 'location', 'url'}
                or not all(isinstance(v, str) and v.strip() for v in reference.values())
                or not reference.get('url', '').startswith(('https://', 'http://'))):
            errors.append(f'incomplete citation or precise-location metadata: {name}')
        path = PurePosixPath(file)
        if (path.is_absolute() or '..' in path.parts or '\\' in file
                or path.as_posix() != file or path.parts[:2] != ('STS', 'Util')
                or path.suffix != '.lean'):
            errors.append(f'registered declaration is not in STS/Util/: {name}')
        expected_module = '.'.join(path.with_suffix('').parts)
        if modules.get(expected_module) != file:
            errors.append(f'reference source file is missing: {name}: {file}')
        node = nodes.get(name)
        if node is None:
            errors.append(f'registered declaration does not exist: {name}')
            continue
        if node['module'] != expected_module:
            errors.append(f'reference source owner mismatch: {name}')
        body_sorry = 'sorryAx' in node['body_dependencies']
        type_sorry = 'sorryAx' in node['type_dependencies']
        if kind == 'sorry':
            if node['kind'] != 'theorem' or not node['has_value'] or not body_sorry or type_sorry:
                errors.append(f'registered sorry must be a theorem with a direct proof hole: {name}')
        elif kind == 'axiom':
            if node['kind'] != 'axiom' or node['has_value'] or body_sorry or type_sorry:
                errors.append(f'registered axiom does not match its compiled declaration: {name}')
        else:
            errors.append(f'unknown reference kind: {name}: {kind}')

    direct_unproved = []
    for name, node in nodes.items():
        deps = set(node['dependencies'])
        if not set(node['type_dependencies'] + node['body_dependencies']).issubset(deps):
            errors.append(f'incomplete type/body dependency graph: {name}')
        missing = deps - nodes.keys()
        if missing:
            errors.append(f'incomplete dependency closure: {name}: {sorted(missing)}')
        direct_sorry = 'sorryAx' in deps
        custom_axiom = node['kind'] == 'axiom' and name not in BUILTINS and name != 'sorryAx'
        if node['kind'] in {'theorem', 'opaque', 'definition'} and not node['has_value']:
            errors.append(f'compiled body unavailable for inspection: {name}')
        if direct_sorry or custom_axiom:
            direct_unproved.append(name)
            row = registered.get(name)
            if row is None:
                errors.append(f'unregistered unproved declaration: {name} ({node["module"]})')
            expected = 'sorry' if direct_sorry else 'axiom'
            if row is not None and row['kind'] != expected:
                errors.append(f'unproved declaration kind mismatch: {name}')
            source = modules.get(node['module'], '')
            if not source.startswith('STS/Util/'):
                errors.append(f'unproved declaration outside STS/Util/: {name} ({node["module"]})')

    root_reports = []
    for root in roots:
        if root not in nodes or root not in actual_project:
            errors.append(f'requested project root does not exist: {root}')
            continue
        if root in PAPER_ROOTS and nodes[root]['kind'] != 'theorem':
            errors.append(f'final root must be a theorem declaration: {root}')
        seen, todo = set(), [root]
        while todo:
            name = todo.pop()
            if name in seen:
                continue
            seen.add(name)
            if name in nodes:
                todo.extend(nodes[name]['dependencies'])
        root_reports.append({
            'lean': root,
            'registered_dependencies': sorted(seen & registered.keys()),
            'builtin_axioms': sorted(name for name in seen if name in BUILTINS),
            'unregistered_unproved': sorted((seen & set(direct_unproved)) - registered.keys()),
            'reachable_declarations': len(seen),
        })
    return {
        'status': 'failed' if errors else 'passed',
        'final_roots_checked': set(FINAL_ROOTS).issubset(roots) and not errors,
        'paper_roots_checked': set(PAPER_ROOTS).issubset(roots) and not errors,
        'requested_roots': roots,
        'roots': root_reports,
        'errors': sorted(set(errors)),
        'project_declarations': len(actual_project),
        'reachable_declarations': len(nodes),
        'direct_unproved_declarations': sorted(direct_unproved),
    }


def source_snapshot(root: Path, sources: dict[str, Path]) -> dict[str, str]:
    paths = [*sources.values(), root / 'STS/Util/REFERENCE.json', root / 'lakefile.toml',
             root / 'lean-toolchain', root / 'lake-manifest.json',
             root / 'tools/Audit.lean', root / 'tools/audit.py']
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def audit(root: Path, roots: list[str], output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    sources = production_sources(root)
    before = source_snapshot(root, sources)
    modules = {name: path.relative_to(root).as_posix() for name, path in sources.items()}
    request, graph_path = output / 'request.json', output / 'graph.json'
    request.write_text(json.dumps({'modules': sorted(modules)}, indent=2) + '\n')
    commands = [
        ['lake', 'build', *sorted(modules)],
        ['lake', 'env', 'lean', '--run', 'tools/Audit.lean', str(request), str(graph_path)],
    ]
    steps = []
    report = {'status': 'failed', 'final_roots_checked': False, 'paper_roots_checked': False,
              'requested_roots': roots}
    for index, command in enumerate(commands):
        log_path = output / f'phase-{index + 1}.log'
        with log_path.open('w') as log:
            result = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
        steps.append({'command': command, 'exit_code': result.returncode, 'log': str(log_path)})
        if result.returncode:
            report['errors'] = [f'build or compiled graph extraction failed; see {log_path}']
            break
    else:
        graph = json.loads(graph_path.read_text())
        references = json.loads((root / 'STS/Util/REFERENCE.json').read_text())
        report = check_graph(graph, references, modules, roots)
    after = source_snapshot(root, production_sources(root))
    if before != after:
        report.update(status='failed', final_roots_checked=False, paper_roots_checked=False)
        report.setdefault('errors', []).append('source or trust registry changed during audit')
    report.update(source_before=before, source_after=after, source_unchanged=before == after,
                  phases=steps, module_files=modules)
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--roots', nargs='+', default=list(PAPER_ROOTS))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = (args.output or root.parent / '.tmp/formalization/audit' /
              (time.strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:8])).resolve()
    try:
        report = audit(root, args.roots, output)
    except (ValueError, KeyError, OSError, TypeError) as error:
        print(f'audit failed: {error}', file=sys.stderr)
        return 2
    print(json.dumps({'status': report['status'], 'final_roots_checked': report['final_roots_checked'],
                      'paper_roots_checked': report['paper_roots_checked'],
                      'report': str(output / 'report.json'), 'errors': report.get('errors', [])}, indent=2))
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
