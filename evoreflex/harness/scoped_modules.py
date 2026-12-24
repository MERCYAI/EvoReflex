"""Deterministic task-scoped treatments; no model call or initial-state lookup.

A bundle is atomic: its docs, complete helper library, parameters and route travel
together. Unselected bundles are retained on disk, never injected into context.
The byte cap is an engineering bound, NOT a claim about provider tokenization.
"""
from __future__ import annotations
import copy
import hashlib
import json
import re

FIELDS = frozenset(('system_prompt', 'skills_code', 'skill_params',
    'max_agent_turns', 'max_calls_per_turn', 'finish_recovery_steps',
    'max_no_progress_turns', 'reflex_tasks', 'reflex_all', 'reflex_check_steps',
    'reflex_budget_frac'))
MAX_PROMPT_BYTES = 18000
ROUTES = {'code', 'code_policy', 'code_icl'}


def instruction_key(text):
    return ' '.join(str(text).split()).casefold()


def seal(module):
    body = {k: v for k, v in module.items() if k not in {'sha256', 'enabled'}}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def route_text(route):
    if route == 'code_policy':
        return 'Execution route: code_policy. Code skills and bounded vla_act are available.'
    if route == 'code_icl':
        return 'Execution route: code_icl. Code skills and the authorized training demonstration are available; policy calls are unavailable.'
    return 'Execution route: code. Only code skills are available; vla_act and all policy calls are unavailable.'


def route_prompt(text, route):
    # Only remove the known baseline policy advertisement when policy is off.
    # Do not shorten custom skill contracts, safety conditions or units.
    if route != 'code_policy':
        text = re.sub(r'You also have a learned vision-language-action policy.*?instruction is unusual\.\s*', '', text, flags=re.S)
        text = re.sub(r'  - \{"op": "vla_act".*?then re-observe\.\s*', '', text, flags=re.S)
        text = text.replace('use vla_act for motions that are hard to script (opening a drawer by\n  its handle, turning a stove knob, putting into a basket) or after staging.',
                            'use observable code skills and reobserve after uncertain motions.')
        # YAML literal scalars normally have no leading two spaces.
        text = re.sub(r'- \{"op": "vla_act"[^\n]*\n\s*Stage it with code first[^\n]*\n', '', text)
        text = re.sub(r'use vla_act for motions that are hard to script \(opening a drawer by\s+its handle, turning a stove knob, putting into a basket\) or after staging\.',
                      'use observable code skills and reobserve after uncertain motions.', text)
    elif re.search(r'(?:current route\s*[:=]?\s*code\b|(?:vla_act|pi0[. ]5|π0[. ]5).{0,40}(?:unavailable|not available|forbidden))', text, re.I):
        raise ValueError('policy route contradicts candidate documentation')
    return route_text(route) + '\n' + text


def validate_registry(harness):
    ids, active = set(), set()
    for module in getattr(harness, 'task_modules', []):
        required = {'id', 'suite', 'task_id', 'instruction', 'route', 'fields', 'guidance', 'enabled', 'sha256', 'source'}
        if set(module) != required or not isinstance(module['id'], str) or module['id'] in ids:
            raise ValueError('invalid or duplicate module identity')
        ids.add(module['id'])
        if (type(module['enabled']) is not bool or type(module['task_id']) is not int
                or not module['suite'] or not instruction_key(module['instruction'])
                or module['route'] not in ROUTES or set(module['fields']) - FIELDS
                or seal(module) != module['sha256']):
            raise ValueError('invalid module scope, fields, route or seal')
        if module['route'] == 'code_icl' and not harness.training_demo_path:
            raise ValueError('ICL module requires an explicit authorized demonstration')
        key = (module['suite'], module['task_id'], instruction_key(module['instruction']))
        if module['enabled'] and key in active:
            raise ValueError('multiple active modules for one observable task condition')
        if module['enabled']:
            active.add(key)
        prompt = module['fields'].get('system_prompt', harness.system_prompt)
        prompt = route_prompt(prompt, module['route']) + '\n' + module['guidance']
        if len(prompt.encode('utf-8')) > MAX_PROMPT_BYTES:
            raise ValueError('module prompt exceeds byte budget; contracts must not be truncated')


def resolve(harness, suite, task_id, instruction, *, render_prompt=True):
    """Return an episode-local config. Never mutate the shared runner or registry."""
    validate_registry(harness)
    matches = [m for m in getattr(harness, 'task_modules', []) if m['enabled']
        and (m['suite'], m['task_id'], instruction_key(m['instruction']))
        == (suite, task_id, instruction_key(instruction))]
    local = copy.deepcopy(harness)
    local.task_modules = []
    if not matches:
        return local, None
    module = matches[0]
    for name, value in module['fields'].items():
        setattr(local, name, copy.deepcopy(value))
    local.execution_route = module['route']
    if render_prompt:
        local.system_prompt = route_prompt(local.system_prompt, local.execution_route)
    if render_prompt and module['guidance']:
        local.system_prompt += '\nTask-scoped development guidance; check against current views:\n' + module['guidance']
    # The atomic bundle already includes its guidance; no global memory overlay.
    local.repair_memory_path = ''
    return local, module


def make_module(flat, *, module_id, suite, task_id, instruction, route, guidance='', source=None):
    module = dict(id=module_id, suite=suite, task_id=task_id, instruction=instruction,
        route=route, fields={k: copy.deepcopy(getattr(flat, k)) for k in sorted(FIELDS)},
        guidance=guidance, enabled=False, source=source or {})
    module['sha256'] = seal(module)
    return module


def wrap_candidate(parent, flat, item, route, guidance):
    result = copy.deepcopy(parent)
    result.version = flat.version
    key = (item['task_suite'], item['task_id'], instruction_key(item['instruction']))
    for m in result.task_modules:
        if (m['suite'], m['task_id'], instruction_key(m['instruction'])) == key:
            m['enabled'] = False
    module = make_module(flat, module_id=flat.version, suite=key[0], task_id=key[1],
        instruction=item['instruction'], route=route, guidance=guidance,
        source={'parent': parent.version})
    module['enabled'] = True
    result.task_modules.append(module)
    validate_registry(result)
    return result
