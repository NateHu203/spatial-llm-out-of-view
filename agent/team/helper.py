"""Prompts for the helper (7B) and the student (3B), built only from PolicyInput and protocol_v1.json templates.

Plain: the helper is "blind" in two ways: it never sees the reference answer, and (for the focused note) it never
sees the small model's own guess. Within a domain the ordinary note and the tool note use the same instruction, so
the only difference is the tool's observation.
"""
LETTERS = 'ABCDEFGHIJ'


def question_block(proto, pin):
    P = proto['prompts']
    if pin.kind == 'yn':
        return P['answer_yn'].format(question=pin.question)
    if pin.kind == 'mc':
        opts = '\n'.join(f'({LETTERS[k]}) {o}' for k, o in enumerate(pin.options))
        return P['answer_mc'].format(question=pin.question, options=opts)
    return P['answer_open'].format(question=pin.question)


def extra(proto, cfg):
    return proto['prompts'][cfg['note_extra']] if cfg.get('note_extra') else ''


def note_prompt(proto, cfg, pin):
    return proto['prompts']['note_skip'].format(media=cfg['media'], question_block=question_block(proto, pin),
                                                extra=extra(proto, cfg))


def tool_note_prompt(proto, cfg, pin, observation_text):
    return proto['prompts']['note_tool'].format(media=cfg['media'], observation=observation_text,
                                                question_block=question_block(proto, pin), extra=extra(proto, cfg))


def action_prompt(proto, cfg, pin, forced=False):
    """The helper's tool decision prompt. The forced arm gets a template offering ONLY the tool form (team-v1.1): the
    D2 smoke on team-v1 showed the 7B replying "skip" in 6 of 10 forced cases when skip was offered."""
    t = proto['tools'][cfg['tool']]
    return proto['prompts']['action_forced' if forced else 'action'].format(
        media=cfg['media'], tool_name=cfg['tool'], tool_help=t['help'], question_block=question_block(proto, pin),
        arg_example=t['arg_example'])


def observation_text(proto, cfg, obs):
    t = proto['tools'][cfg['tool']]['observation']
    if cfg['tool'] == 'chart_table':
        return t.format(table=obs.text)
    if cfg['tool'] == 'spatial':
        return t.format(result=obs.text)
    if cfg['tool'] == 'timeline':
        return t.format(events=obs.text)
    return t                                                     # crop: the crop itself is the second image


def with_note(proto, pin, note):
    return proto['prompts']['with_note'].format(note=str(note).strip(), question_block=question_block(proto, pin))


def facts_prompts(proto, cfg, pin, facts=None):
    if facts is None:
        return proto['prompts']['facts_then_answer_facts'].format(media=cfg['media'], question_block=question_block(proto, pin))
    return proto['prompts']['facts_then_answer_answer'].format(media=cfg['media'], facts=facts,
                                                               question_block=question_block(proto, pin))
