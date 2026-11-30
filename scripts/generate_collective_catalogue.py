"""Generate the public bounded parameter catalogue from CeSR's own registry."""
import json
from pathlib import Path
from paretosignal.automl.registry import list_pipelines, default_parameters, suggest_parameters
from paretosignal.automl.experience_params import _SpaceProbe


def main():
    entries = {}
    profile = {'n_features': 8, 'n_rows': 180}
    for spec in list_pipelines(input_kind='tabular', include_optional=False):
        if spec.representation != 'raw' or spec.backend != 'sklearn':
            continue
        probe = _SpaceProbe()
        suggest_parameters(spec, probe, profile)
        params = {key: {'kind':'fixed', 'value':value} for key, value in default_parameters(spec, profile).items()}
        for key, (kind, values, step) in probe.space.items():
            params[key[len(spec.id)+1:]] = {'kind':kind, 'values':list(values), 'step':step}
        entries[spec.id] = {'task':spec.task, 'input_kind':spec.input_kind, 'parameters':params}
    output = {'schema':1, 'pipelines':entries, 'public_catalogue_ids':['dev.synthetic.001','dev.synthetic.002','dev.synthetic.003']}
    text = json.dumps(output,sort_keys=True,indent=2,allow_nan=False)+'\n'
    for directory in ('schemas', 'paretosignal/collective', 'nexus/src'):
        Path(directory, 'public_catalogue_v1.json').write_text(text)
if __name__ == '__main__': main()
